from dataclasses import dataclass
import time

import numpy as np

from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from backend.contracts import VggtBundle, PipelineError

from .flame_model import FlameModel
from .landmarks import AnatomicalLandmarks
from .alignment import estimate_similarity
from .robust_alignment import robust_similarity
from .observations import (
    extract_dense_observation,
    extract_landmark_observation,
    project_world
)
from .validation import validate_bundle


@dataclass(frozen=True)
class FittedView:

    view: object
    transform: object
    head_to_camera: np.ndarray
    points_head: np.ndarray
    landmark_inliers: np.ndarray


@dataclass(frozen=True)
class FitResult:

    vertices: np.ndarray
    beta: np.ndarray
    views: tuple
    report: dict


class FlameFitter:

    def __init__(self, model: FlameModel):

        self.model = model
        self.config = model.config
        self.landmarks = AnatomicalLandmarks(model)

        template = model.template

        self.nose_ids = np.array([0, 5, 6])

        self.landmark_weights = np.ones(7)

        self.landmark_weights[self.nose_ids] = (
            self.config.nose_weight
        )

        self.neck_mask = template[:, 1] < -0.10

        self.neck_basis = model.shapedirs[
            self.neck_mask
        ].astype(np.float64)

        self.surface_ids = np.flatnonzero(
            (template[:, 1] > -0.085)
            & (template[:, 1] < 0.105)
            & (template[:, 2] > 0.005)
        )

        self.surface_template = template[
            self.surface_ids
        ].astype(np.float64)

        self.surface_basis = model.shapedirs[
            self.surface_ids
        ].astype(np.float64)

    def fit(self, bundle: VggtBundle):

        start = time.perf_counter()

        validate_bundle(bundle)

        prepared = []
        rejected = []

        beta = np.zeros(
            self.config.shape_components,
            dtype=np.float64
        )

        source = self.landmarks.from_shape(beta)

        for view in bundle.views:

            dense = extract_dense_observation(
                view, self.config
            )

            anatomical = extract_landmark_observation(
                view
            )

            try:

                alignment = robust_similarity(
                    source,
                    anatomical.points_world,
                    valid=anatomical.valid,
                    threshold_m=0.008,
                    min_inliers=4
                )

            except ValueError as exc:

                rejected.append({
                    "slot": view.slot,
                    "reason": str(exc)
                })

                continue

            prepared.append({
                "view": view,
                "dense": dense,
                "anatomical": anatomical,
                "transform": alignment.transform,
                "inliers": alignment.inliers
            })

        if len(prepared) < 2:

            raise PipelineError(
                "INSUFFICIENT_GEOMETRY",
                "Fewer than two reliable aligned views",
                None
            )

        initial = self.measure(beta, prepared)

        history = []

        for iteration in range(4):

            use_dense = iteration > 0

            correspondences = self.make_correspondences(
                beta, prepared
            ) if use_dense else []

            def residual(parameters):

                return self.residual(
                    parameters,
                    prepared,
                    correspondences
                )

            def jacobian(parameters):

                return self.jacobian(
                    parameters,
                    prepared,
                    correspondences
                )

            solution = least_squares(
                residual,
                beta,
                jac=jacobian,
                bounds=(
                    -self.config.shape_bound,
                    self.config.shape_bound
                ),
                loss="soft_l1",
                f_scale=3.0,
                max_nfev=self.config.max_nfev,
                ftol=1e-5,
                xtol=1e-5
            )

            if not np.isfinite(solution.x).all():

                raise PipelineError(
                    "INSUFFICIENT_GEOMETRY",
                    "Non-finite fitting parameters",
                    None
                )

            change = float(
                np.linalg.norm(solution.x - beta)
            )

            beta = solution.x.copy()

            self.update_alignments(
                beta, prepared
            )

            metrics = self.measure(
                beta, prepared
            )

            history.append({
                "iteration": iteration + 1,
                "dense_enabled": use_dense,
                "dense_correspondences": sum(
                    len(c["ids"])
                    for c in correspondences
                ),
                "cost": float(solution.cost),
                "nfev": int(solution.nfev),
                "solver_success": bool(
                    solution.success
                ),
                "beta_change": change,
                **metrics
            })

            if iteration >= 2 and change < 1e-3:
                break

        vertices = self.model.vertices_from_shape(
            beta
        )

        fitted_views = []

        for item in prepared:

            view = item["view"]

            transform = item["transform"]

            fitted_views.append(
                FittedView(
                    view=view,
                    transform=transform,
                    head_to_camera=(
                        transform.head_to_camera(
                            view.world_to_camera
                        )
                    ),
                    points_head=np.ascontiguousarray(
                        transform.inverse(
                            item["dense"].points_world
                        ),
                        dtype=np.float32
                    ),
                    landmark_inliers=(
                        item["inliers"].copy()
                    )
                )
            )

        final = self.measure(beta, prepared)

        displacement = np.linalg.norm(
            vertices - self.model.template,
            axis=1
        )

        report = {
            "accepted_views": [
                p["view"].slot for p in prepared
            ],
            "rejected_views": rejected,
            "initial": initial,
            "final": final,
            "iterations": history,
            "beta_l2": float(np.linalg.norm(beta)),
            "beta_near_bound": int(
                np.sum(
                    np.abs(beta)
                    >= self.config.shape_bound - 0.01
                )
            ),
            "mean_displacement_nominal_mm": float(
                displacement.mean() * 1000
            ),
            "max_displacement_nominal_mm": float(
                displacement.max() * 1000
            ),
            "elapsed_seconds": (
                time.perf_counter() - start
            )
        }

        return FitResult(
            vertices=vertices,
            beta=beta,
            views=tuple(fitted_views),
            report=report
        )

    def refine_recovery_transform(
        self, source, anatomical, view, transform
    ):
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        valid = (
            anatomical.valid
            & np.isfinite(anatomical.points_world).all(axis=1)
        )

        if valid.sum() < 3:
            return transform

        src = source[valid]
        target = anatomical.points_world[valid]
        target_px = view.landmarks_px[valid]

        if np.linalg.matrix_rank(
            src - src.mean(axis=0)
        ) < 2:
            return transform

        scale = float(transform.scale)
        base_rotation = transform.rotation
        base_translation = transform.translation

        center = src.mean(axis=0)
        center_world = transform.apply(center[None])[0]

        def make_transform(x):
            rotation = (
                base_rotation
                @ Rotation.from_rotvec(x[:3]).as_matrix()
            )

            translation = (
                center_world
                + scale * x[3:]
                - scale * (center @ rotation.T)
            )

            return type(transform)(
                scale, rotation, translation
            )

        def residual(x):
            candidate = make_transform(x)

            predicted = candidate.apply(src)

            error_3d = (
                (predicted - target)
                / scale
                * 1000.0
            )

            pixels, depth = project_world(
                predicted,
                view.camera_k,
                view.world_to_camera
            )

            error_2d = pixels - target_px

            regularization = np.concatenate([
                x[:3] / 0.035,
                x[3:] / 0.002
            ])

            result = np.concatenate([
                error_3d.ravel(),
                error_2d.ravel() * 0.5,
                regularization
            ])

            if not np.all(depth > 0):
                result += 1000.0

            return np.nan_to_num(
                result,
                nan=10000.0,
                posinf=10000.0,
                neginf=-10000.0
            )

        bounds = np.array([
            0.05236, 0.05236, 0.05236,
            0.003, 0.003, 0.003
        ])

        try:
            result = least_squares(
                residual,
                np.zeros(6),
                bounds=(-bounds, bounds),
                loss="soft_l1",
                f_scale=2.0,
                max_nfev=25
            )

            candidate = make_transform(result.x)

            before = np.linalg.norm(
                residual(np.zeros(6))
            )

            after = np.linalg.norm(
                residual(result.x)
            )

            if not np.isfinite(after) or after >= before:
                return transform

            print(
                "RECOVERY OPTIMIZATION:",
                view.slot,
                "BEFORE:", round(float(before), 4),
                "AFTER:", round(float(after), 4)
            )

            return candidate

        except (ValueError, FloatingPointError):
            return transform


    def validate_dense_recovery(
        self, vertices, view, dense, transform
    ):
        """Validate a view using dense geometry only (no facial landmarks required).

        The candidate transform comes from another accepted view in the same
        VGGT world coordinate system. This validator deliberately does not
        inspect anatomical.valid or view.landmarks_px.
        """
        from .texture import rasterize_depth

        def reject(reason, **metrics):
            report = {
                "slot": view.slot,
                "accepted": False,
                "method": "shared_world_dense",
                "reason": reason,
            }
            report.update(metrics)
            return False, report

        world_points = np.asarray(dense.points_world, dtype=np.float64)
        pixels_model = np.asarray(dense.pixels_model, dtype=np.float64)

        if (
            world_points.ndim != 2
            or world_points.shape[1] != 3
            or pixels_model.shape != (len(world_points), 2)
        ):
            return reject("invalid_dense_observation_shapes")

        finite = (
            np.isfinite(world_points).all(axis=1)
            & np.isfinite(pixels_model).all(axis=1)
        )
        if finite.sum() < 1000:
            return reject(
                "insufficient_finite_dense_points",
                finite_dense_points=int(finite.sum()),
            )

        points = transform.inverse(world_points)
        roi = (
            finite
            & np.isfinite(points).all(axis=1)
            & (np.abs(points[:, 0]) < 0.085)
            & (points[:, 1] > -0.085)
            & (points[:, 1] < 0.105)
            & (points[:, 2] > 0.005)
        )

        facial = points[roi]
        facial_pixels = pixels_model[roi]

        if (
            len(facial) < 1000
            or len(facial) / max(int(finite.sum()), 1) < 0.30
        ):
            return reject(
                "insufficient_dense_points_in_face_roi",
                finite_dense_points=int(finite.sum()),
                facial_points=int(len(facial)),
                facial_fraction=float(
                    len(facial) / max(int(finite.sum()), 1)
                ),
            )

        surface_vertices = np.asarray(
            vertices[self.surface_ids], dtype=np.float64
        )
        if len(surface_vertices) < 3 or not np.isfinite(surface_vertices).all():
            return reject("invalid_flame_surface_vertices")

        tree = cKDTree(surface_vertices)
        distances, _ = tree.query(facial, k=1)
        distances *= 1000.0

        surface_median = float(np.median(distances))
        surface_p90 = float(np.percentile(distances, 90))
        surface_within8 = float(np.mean(distances <= 8.0))

        if (
            surface_median > 4.0
            or surface_p90 > 7.0
            or surface_within8 < 0.95
        ):
            return reject(
                "dense_to_flame_surface_mismatch",
                finite_dense_points=int(finite.sum()),
                facial_points=int(len(facial)),
                surface_median_mm=surface_median,
                surface_p90_mm=surface_p90,
                surface_within8_percent=surface_within8 * 100.0,
            )

        h, w = view.face_mask.shape
        camera = transform.head_to_camera(view.world_to_camera)
        camera_vertices = (
            vertices @ camera[:, :3].T + camera[:, 3]
        )

        depth_map = rasterize_depth(
            camera_vertices,
            self.model.faces,
            view.camera_k,
            h,
            w,
        )

        xy = np.rint(facial_pixels).astype(np.int64)
        inside = (
            (xy[:, 0] >= 0)
            & (xy[:, 0] < w)
            & (xy[:, 1] >= 0)
            & (xy[:, 1] < h)
        )

        if inside.sum() < 1000:
            return reject(
                "insufficient_dense_points_inside_image",
                facial_points=int(len(facial)),
                inside_points=int(inside.sum()),
                surface_median_mm=surface_median,
                surface_p90_mm=surface_p90,
            )

        xy_inside = xy[inside]
        facial_inside = facial[inside]

        observed_camera = (
            facial_inside @ camera[:, :3].T + camera[:, 3]
        )
        observed_depth = observed_camera[:, 2]
        predicted_depth = depth_map[
            xy_inside[:, 1], xy_inside[:, 0]
        ]

        overlap = (
            np.isfinite(predicted_depth)
            & np.isfinite(observed_depth)
            & (predicted_depth > 0)
            & (observed_depth > 0)
        )
        overlap_ratio = float(overlap.sum() / max(len(facial), 1))

        if overlap.sum() < 1000 or overlap_ratio < 0.95:
            return reject(
                "insufficient_dense_depth_overlap",
                facial_points=int(len(facial)),
                inside_points=int(inside.sum()),
                depth_overlap_points=int(overlap.sum()),
                depth_overlap_percent=overlap_ratio * 100.0,
                surface_median_mm=surface_median,
                surface_p90_mm=surface_p90,
            )

        depth_error = np.abs(
            predicted_depth[overlap] - observed_depth[overlap]
        ) * 1000.0
        depth_median = float(np.median(depth_error))
        depth_p90 = float(np.percentile(depth_error, 90))

        accepted = depth_median <= 3.0 and depth_p90 <= 8.0
        report = {
            "slot": view.slot,
            "accepted": bool(accepted),
            "method": "shared_world_dense",
            "reason": None if accepted else "dense_depth_mismatch",
            "finite_dense_points": int(finite.sum()),
            "facial_points": int(len(facial)),
            "inside_points": int(inside.sum()),
            "surface_median_mm": surface_median,
            "surface_p90_mm": surface_p90,
            "surface_within8_percent": surface_within8 * 100.0,
            "depth_median_mm": depth_median,
            "depth_p90_mm": depth_p90,
            "depth_overlap_percent": overlap_ratio * 100.0,
            "landmark_inliers": 0,
        }
        return bool(accepted), report

    def realign_geometry(self, fit, vertices, bundle):
        source = self.landmarks.evaluate(vertices)
        prepared = []
        rejected = []

        for view in bundle.views:
            anatomical = extract_landmark_observation(view)
            dense = extract_dense_observation(view, self.config)
            try:
                alignment = robust_similarity(
                    source,
                    anatomical.points_world,
                    valid=anatomical.valid,
                    threshold_m=0.008,
                    min_inliers=4,
                )
                transform, keep = alignment.transform, alignment.inliers
            except ValueError as exc:
                rejected.append((view, anatomical, dense, str(exc)))
                continue
            prepared.append((view, anatomical, dense, transform, keep))

        # A rejected view can be recovered from the shared VGGT world frame.
        # Landmark recovery is preferred; landmark-free profiles must pass the
        # independent dense surface + rendered-depth checks below.
        remaining = []
        recovery_reports = []

        for view, anatomical, dense, reason in rejected:
            candidates = []
            valid = (
                anatomical.valid
                & np.isfinite(anatomical.points_world).all(axis=1)
                & np.isfinite(view.landmarks_px).all(axis=1)
            )

            for _, _, _, base_transform, _ in prepared:
                transform = base_transform
                keep = np.zeros(7, dtype=bool)
                errors = np.full(7, np.inf, dtype=np.float64)
                reproj = np.full(7, np.inf, dtype=np.float64)
                positive_depth = np.zeros(7, dtype=bool)

                if valid.sum() >= 3:
                    transform = self.refine_recovery_transform(
                        source, anatomical, view, base_transform
                    )
                    errors[valid] = np.linalg.norm(
                        transform.inverse(anatomical.points_world[valid])
                        - source[valid],
                        axis=1,
                    )
                    pixels, depth = project_world(
                        transform.apply(source[valid]),
                        view.camera_k,
                        view.world_to_camera,
                    )
                    reproj[valid] = np.linalg.norm(
                        pixels - view.landmarks_px[valid], axis=1
                    )
                    positive_depth[valid] = depth > 0
                    keep = (
                        valid
                        & (errors <= 0.008)
                        & (reproj <= 8.0)
                        & positive_depth
                    )

                print("\n========== CAMERA RECOVERY DIAGNOSTICS ==========")
                print("SLOT:", view.slot)
                print("VALID LANDMARKS:", anatomical.valid.tolist())
                print("3D ERROR MM:", np.round(errors * 1000, 3).tolist())
                print("REPROJECTION PX:", np.round(reproj, 3).tolist())
                print("POSITIVE DEPTH:", positive_depth.tolist())
                print("ACCEPTED LANDMARKS:", keep.tolist())
                print("ACCEPTED COUNT:", int(keep.sum()))

                landmark_geometry_ok = (
                    keep.sum() >= 3
                    and np.linalg.matrix_rank(
                        source[keep] - source[keep].mean(axis=0)
                    ) >= 2
                )

                if landmark_geometry_ok:
                    mean_error = float(np.mean(errors[keep]))
                    candidates.append((
                        (2, int(keep.sum()), -mean_error, 0.0),
                        transform,
                        keep,
                        {
                            "slot": view.slot,
                            "accepted": True,
                            "method": "landmark_recovery",
                            "landmark_inliers": int(keep.sum()),
                            "landmark_mean_error_mm": mean_error * 1000.0,
                        },
                    ))
                    continue

                # No usable landmarks (the normal full-profile fallback) is not
                # an automatic rejection. Validate the dense cloud independently.
                dense_accepted, dense_report = self.validate_dense_recovery(
                    vertices, view, dense, transform
                )
                recovery_reports.append(dense_report)
                print("DENSE RECOVERY:", dense_report)

                if dense_accepted:
                    dense_keep = np.zeros(7, dtype=bool)
                    score = (
                        1,
                        float(dense_report["depth_overlap_percent"]),
                        -float(dense_report["depth_p90_mm"]),
                        -float(dense_report["surface_median_mm"]),
                    )
                    candidates.append((
                        score,
                        transform,
                        dense_keep,
                        dense_report,
                    ))

            if candidates:
                _, transform, keep, selected_report = max(
                    candidates, key=lambda candidate: candidate[0]
                )
                prepared.append((view, anatomical, dense, transform, keep))
                selected_report = dict(selected_report)
                selected_report["selected"] = True
                recovery_reports.append(selected_report)
            else:
                remaining.append({"slot": view.slot, "reason": reason})

        if len(prepared) < 2:
            raise PipelineError(
                "INSUFFICIENT_GEOMETRY",
                "Final geometry has fewer than two reliable views",
                None,
            )

        fitted = []
        errors3, errors2, nose = [], [], []
        for view, anatomical, dense, transform, keep in prepared:
            fitted.append(
                FittedView(
                    view,
                    transform,
                    transform.head_to_camera(view.world_to_camera),
                    np.ascontiguousarray(
                        transform.inverse(dense.points_world), dtype=np.float32
                    ),
                    keep.copy(),
                )
            )
            if keep.any():
                err = np.linalg.norm(
                    source[keep]
                    - transform.inverse(anatomical.points_world[keep]),
                    axis=1,
                ) * 1000.0
                errors3.extend(err.tolist())
                nose.extend(
                    err[np.isin(np.flatnonzero(keep), self.nose_ids)].tolist()
                )
                pixels, _ = project_world(
                    transform.apply(source[keep]),
                    view.camera_k,
                    view.world_to_camera,
                )
                reprojection_error = np.linalg.norm(
                    pixels - view.landmarks_px[keep], axis=1
                )
                errors2.extend(
                    reprojection_error[np.isfinite(reprojection_error)].tolist()
                )

        def rmse(values):
            return (
                float(np.sqrt(np.mean(np.square(values))))
                if len(values)
                else None
            )

        report = dict(fit.report)
        report["pre_safeguard_final"] = report["final"]
        report["accepted_views"] = [v.view.slot for v in fitted]
        report["rejected_views"] = remaining
        report["recovery_diagnostics"] = recovery_reports
        report["final"] = {
            "landmark_rmse_nominal_mm": rmse(errors3),
            "nose_rmse_nominal_mm": rmse(nose),
            "reprojection_rmse_px": rmse(errors2),
            "landmark_count": len(errors3),
        }
        report["beta_represents_pre_safeguard_geometry"] = True
        return FitResult(vertices, fit.beta, tuple(fitted), report)

    def update_alignments(self, beta, prepared):

        source = self.landmarks.from_shape(beta)

        for item in prepared:

            anatomical = item["anatomical"]

            try:

                alignment = robust_similarity(
                    source,
                    anatomical.points_world,
                    valid=anatomical.valid,
                    threshold_m=0.008,
                    min_inliers=4
                )

                item["transform"] = (
                    alignment.transform
                )

                item["inliers"] = alignment.inliers

            except ValueError:

                keep = item["inliers"]

                item["transform"] = (
                    estimate_similarity(
                        source[keep],
                        anatomical.points_world[keep]
                    )
                )

    def make_correspondences(
        self, beta, prepared
    ):

        surface = (
            self.surface_template
            + np.einsum(
                "vck,k->vc",
                self.surface_basis,
                beta
            )
        )

        tree = cKDTree(surface)

        result = []

        for item in prepared:

            points = item["transform"].inverse(
                item["dense"].points_world
            )

            if len(points) == 0:
                continue

            distances, indices = tree.query(
                points, k=1
            )

            keep = (
                np.isfinite(distances)
                & (distances < 0.012)
            )

            if keep.sum() < 30:
                continue

            points = points[keep]
            indices = indices[keep]

            scores = item["dense"].confidence[keep]

            span = np.ptp(scores)

            if span > 1e-12:

                weights = (
                    0.25 + 0.75
                    * (scores - scores.min())
                    / span
                )

            else:

                weights = np.ones(len(scores))

            nose = (
                (np.abs(points[:, 0]) < 0.025)
                & (points[:, 1] > -0.035)
                & (points[:, 1] < 0.035)
                & (points[:, 2] > 0.035)
            )

            weights[nose] *= 2.0

            if len(points) > 1500:

                rng = np.random.default_rng(42)

                probabilities = (
                    weights / weights.sum()
                )

                selected = rng.choice(
                    len(points),
                    size=1500,
                    replace=False,
                    p=probabilities
                )

                points = points[selected]
                indices = indices[selected]
                weights = weights[selected]

            weights = np.sqrt(
                weights / weights.sum()
            ) * np.sqrt(7.0)

            result.append({
                "ids": indices,
                "target": points,
                "weights": weights
            })

        return result

    def residual(
        self, beta, prepared, correspondences
    ):

        predicted = self.landmarks.from_shape(beta)

        terms = []

        for item in prepared:

            keep = item["inliers"]

            target = item["transform"].inverse(
                item["anatomical"].points_world[keep]
            )

            weights = np.sqrt(
                self.landmark_weights[keep]
            )

            delta = (
                predicted[keep] - target
            ) * 1000

            terms.append(
                (delta * weights[:, None]).ravel()
            )

            view = item["view"]

            world = item["transform"].apply(
                predicted[keep]
            )

            pixels, depth = project_world(
                world,
                view.camera_k,
                view.world_to_camera
            )

            error_2d = (
                pixels - view.landmarks_px[keep]
            )

            error_2d = np.nan_to_num(
                error_2d,
                nan=1000.0,
                posinf=1000.0,
                neginf=-1000.0
            )

            terms.append(
                (
                    0.5 * error_2d
                    * weights[:, None]
                ).ravel()
            )

        for match in correspondences:

            ids = match["ids"]

            surface = (
                self.surface_template[ids]
                + np.einsum(
                    "vck,k->vc",
                    self.surface_basis[ids],
                    beta
                )
            )

            delta = (
                surface - match["target"]
            ) * 1000

            terms.append(
                (
                    delta
                    * match["weights"][:, None]
                ).ravel()
            )

        terms.append(
            np.sqrt(
                self.config.shape_regularization
            ) * beta
        )

        if len(self.neck_basis):

            neck = np.einsum(
                "vck,k->vc",
                self.neck_basis,
                beta
            ) * 1000

            factor = np.sqrt(
                self.config.neck_regularization
                / len(self.neck_basis)
            )

            terms.append(
                (neck * factor).ravel()
            )

        return np.concatenate(terms)

    def jacobian(
        self, beta, prepared, correspondences
    ):

        predicted = self.landmarks.from_shape(beta)

        basis = self.landmarks.shape_basis

        n = len(beta)

        terms = []

        for item in prepared:

            keep = item["inliers"]

            weights = np.sqrt(
                self.landmark_weights[keep]
            )

            b = basis[keep]

            terms.append(
                (
                    1000 * b
                    * weights[:, None, None]
                ).reshape(-1, n)
            )

            view = item["view"]

            transform = item["transform"]

            rw = view.world_to_camera[:, :3]
            tw = view.world_to_camera[:, 3]

            world = transform.apply(
                predicted[keep]
            )

            camera = world @ rw.T + tw

            linear = (
                transform.scale
                * rw @ transform.rotation
            )

            k = view.camera_k.astype(np.float64)

            q = camera @ k.T

            derivative = np.einsum(
                "ij,njk->nik",
                k @ linear,
                b
            )

            denominator = q[:, 2]

            safe = np.where(
                np.abs(denominator) > 1e-8,
                denominator,
                1e-8
            )

            j = (
                derivative[:, :2, :]
                * safe[:, None, None]
                - q[:, :2, None]
                * derivative[:, 2:3, :]
            ) / safe[:, None, None] ** 2

            j[camera[:, 2] <= 1e-8] = 0

            terms.append(
                (
                    0.5 * j
                    * weights[:, None, None]
                ).reshape(-1, n)
            )

        for match in correspondences:

            terms.append(
                (
                    1000
                    * self.surface_basis[match["ids"]]
                    * match["weights"][:, None, None]
                ).reshape(-1, n)
            )

        terms.append(
            np.sqrt(
                self.config.shape_regularization
            ) * np.eye(n)
        )

        if len(self.neck_basis):

            factor = np.sqrt(
                self.config.neck_regularization
                / len(self.neck_basis)
            )

            terms.append(
                (
                    self.neck_basis
                    * 1000 * factor
                ).reshape(-1, n)
            )

        return np.vstack(terms)

    def measure(self, beta, prepared):

        predicted = self.landmarks.from_shape(beta)

        errors_3d = []
        errors_2d = []
        nose_errors = []

        for item in prepared:

            keep = item["inliers"]

            transform = item["transform"]

            target = transform.inverse(
                item["anatomical"].points_world[keep]
            )

            errors = np.linalg.norm(
                predicted[keep] - target,
                axis=1
            ) * 1000

            errors_3d.extend(errors.tolist())

            ids = np.flatnonzero(keep)

            nose_errors.extend(
                errors[
                    np.isin(ids, self.nose_ids)
                ].tolist()
            )

            view = item["view"]

            pixels, _ = project_world(
                transform.apply(predicted[keep]),
                view.camera_k,
                view.world_to_camera
            )

            errors = np.linalg.norm(
                pixels - view.landmarks_px[keep],
                axis=1
            )

            errors_2d.extend(
                errors[np.isfinite(errors)].tolist()
            )

        def rmse(values):

            if not values:
                return None

            return float(
                np.sqrt(
                    np.mean(np.square(values))
                )
            )

        return {
            "landmark_rmse_nominal_mm": rmse(
                errors_3d
            ),
            "nose_rmse_nominal_mm": rmse(
                nose_errors
            ),
            "reprojection_rmse_px": rmse(
                errors_2d
            ),
            "landmark_count": len(errors_3d)
        }
