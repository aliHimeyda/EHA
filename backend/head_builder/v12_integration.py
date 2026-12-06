"""Conservative V12 bridge correction on FLAME's existing topology.

Every accepted view is mapped through its own fitted Sim(3), including its
camera. Rejected views are never silently assigned the front camera's fit.
Profile residuals are image consistency measurements, not anatomical truth.
"""
from dataclasses import replace

import numpy as np
import trimesh

from backend.contracts import VggtBundle
from backend.reconstruction.fusion import FusedHead
from backend.reconstruction.nose_relief import refine_nose, PROFILE_CONFIG
from backend.reconstruction.nose_silhouette import face_frame
from backend.reconstruction import silhouette_fit as SF
from .landmarks import AnatomicalLandmarks
from .mesh_quality import MeshQualityGate
from .observations import project_world, extract_landmark_observation
from .nose_refinement import NoseRefiner
from .alignment import SimilarityTransform
from .fitting import FlameFitter, FittedView
from .observations import extract_dense_observation


def canonical_bundle(fit):
    """Model pixels and original images stay unchanged; world units become FLAME units."""
    views = []
    for item in fit.views:
        view = item.view
        points = item.transform.inverse(view.world_points.reshape(-1, 3))
        views.append(replace(
            view,
            world_points=np.ascontiguousarray(points.reshape(view.world_points.shape), dtype=np.float32),
            world_to_camera=item.transform.head_to_camera(view.world_to_camera),
        ))
    views.sort(key=lambda v: v.slot != "front")
    return VggtBundle("flame-canonical", tuple(views))


def landmark_metrics(model, fit, vertices):
    """Final geometry against the same inliers and frozen cameras in both arms."""
    source = AnatomicalLandmarks(model).evaluate(vertices)
    errors, nose, pixels = [], [], []
    for item in fit.views:
        observation = extract_landmark_observation(item.view)
        keep = item.landmark_inliers & observation.valid
        if not keep.any():
            continue
        error = np.linalg.norm(source - item.transform.inverse(observation.points_world), axis=1)
        errors.extend(error[keep])
        nose.extend(error[keep & np.isin(np.arange(7), [0, 5, 6])])
        uv, depth = project_world(source, item.view.camera_k, item.head_to_camera)
        if not np.all(depth[keep] > 0):
            return {"landmark_rmse_nominal_mm": float("inf"),
                    "nose_rmse_nominal_mm": float("inf"), "reprojection_rmse_px": float("inf")}
        pixels.extend(np.linalg.norm(uv[keep] - item.view.landmarks_px[keep], axis=1))
    rmse = lambda x: float(np.sqrt(np.mean(np.square(x)))) if len(x) else None
    return {"landmark_rmse_nominal_mm": None if not errors else 1000 * rmse(errors),
            "nose_rmse_nominal_mm": None if not nose else 1000 * rmse(nose),
            "reprojection_rmse_px": rmse(pixels)}


def _subdivide(vertices, faces):
    for _ in range(2):
        vertices, faces = trimesh.remesh.subdivide(vertices, faces)
    return vertices, faces


def _profile_contexts(bundle, dense_vertices, frame, segment):
    contexts = {}
    for view in bundle.views:
        if view.slot not in SF.PROFILE_SLOTS:
            continue
        cats = np.asarray(segment(view.original_rgb))
        if cats.shape != view.original_rgb.shape[:2]:
            raise ValueError("Category masks must be in original image coordinates")
        transform, camera_report = SF.refine_profile_camera(
            view, cats, dense_vertices, frame, PROFILE_CONFIG, exclude_nose=True
        )
        scale = SF._work_scale(view, PROFILE_CONFIG)
        camera = SF.Camera(view, scale, view.world_to_camera @ transform)
        photo = SF._photo(view, cats, scale)
        side = SF._side(camera, frame)
        lo, hi, io_px = SF._rows(camera, frame, photo.head.shape)
        if hi - lo < 2 or not np.isfinite(io_px) or io_px <= 1:
            continue
        target, skin = SF._photo_extreme(photo, side, lo, hi)
        first, last = SF._nose_rows(camera, frame, lo, hi)
        rows = np.arange(first, last)
        rows = rows[skin[rows] & np.isfinite(target[rows])]
        if len(rows) >= 12:
            contexts[view.slot] = (camera, side, lo, hi, io_px, target, rows, camera_report)
    return contexts


def _profile_errors(vertices, contexts, reference=None):
    result = {}
    for slot, (cam, side, lo, hi, io_px, target, rows, _) in contexts.items():
        uv, depth = cam.project(vertices)
        model = SF._model_extreme(uv[depth > 0], side, lo, hi)
        # Fixed row coverage: a candidate cannot improve by losing hard rows.
        if reference is not None:
            rows = reference[slot]["rows"]
        else:
            rows = rows[np.isfinite(model[rows])]
        error = np.abs(target[rows] - model[rows]) / io_px * 100
        complete = len(rows) > 0 and np.isfinite(error).all()
        result[slot] = {"rows": rows, "mean_pct": float(np.mean(error)) if complete else float("inf"),
                        "p95_pct": float(np.percentile(error, 95)) if complete else float("inf")}
    return result


def recover_profile_views(model, fit, vertices, source_bundle):
    """Try rigid dense alignment outside the nose; retain existing recovery gates.

    This is only for the opt-in V12 profile stage. Fitting, baseline texture
    cameras, and the stored bundle stay unchanged. Thresholds are engineering
    safeguards in nominal template units, not validated clinical tolerances.
    """
    import open3d as o3d
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    accepted = list(fit.views)
    slots = {item.view.slot for item in accepted}
    missing = [v for v in source_bundle.views if v.slot in SF.PROFILE_SLOTS and v.slot not in slots]
    if not missing:
        return fit, []
    dense_vertices, faces = _subdivide(vertices, model.faces)
    mesh = trimesh.Trimesh(dense_vertices, faces, process=False)
    # Exclude the nose from registration so camera alignment cannot absorb its shape.
    tip = vertices[3564]
    region = ((np.abs(dense_vertices[:, 0]) < 0.095) & (dense_vertices[:, 1] > -0.085)
              & (dense_vertices[:, 1] < 0.105) & (dense_vertices[:, 2] > 0.005)
              & (np.linalg.norm(dense_vertices-tip, axis=1) > 0.040))
    reference = dense_vertices[region]
    target = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(reference))
    target.normals = o3d.utility.Vector3dVector(np.asarray(mesh.vertex_normals)[region])
    tree = cKDTree(reference)
    validator = FlameFitter(model)
    reports = []
    for view in missing:
        observation = extract_dense_observation(view, model.config)
        candidates = []
        for seed in fit.views:
            points = seed.transform.inverse(observation.points_world)
            distance, _ = tree.query(points)
            mask = (distance < 0.020) & (np.linalg.norm(points-tip, axis=1) > 0.040)
            if mask.sum() < 1000:
                reports.append({"slot": view.slot, "seed": seed.view.slot,
                                "accepted": False, "reason": "insufficient_non_nose_icp_support"})
                continue
            cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[mask]))
            result = o3d.pipelines.registration.registration_icp(
                cloud, target, 0.015, np.eye(4),
                o3d.pipelines.registration.TransformationEstimationPointToPlane(
                    o3d.pipelines.registration.TukeyLoss(k=0.005)),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60),
            )
            correction = result.transformation
            rotation, translation = correction[:3, :3], correction[:3, 3]
            angle = np.degrees(Rotation.from_matrix(rotation).magnitude())
            shift = np.linalg.norm(translation)
            info = {"slot": view.slot, "seed": seed.view.slot, "rotation_deg": float(angle),
                    "translation_nominal_mm": float(shift*1000), "icp_fitness": result.fitness}
            if not np.isfinite(correction).all() or angle > 12 or shift > 0.015:
                reports.append({**info, "accepted": False, "reason": "icp_correction_exceeds_guard"})
                continue
            base = seed.transform
            candidate_rotation = base.rotation @ rotation.T
            transform = SimilarityTransform(base.scale, candidate_rotation,
                                            base.translation-base.scale*candidate_rotation@translation)
            passed, validation = validator.validate_dense_recovery(vertices, view, observation, transform)
            reports.append({**info, **validation})
            if passed:
                candidates.append((validation["depth_p90_mm"], transform))
        if candidates:
            _, transform = min(candidates, key=lambda c: c[0])
            accepted.append(FittedView(view, transform, transform.head_to_camera(view.world_to_camera),
                                      np.ascontiguousarray(transform.inverse(observation.points_world), dtype=np.float32),
                                      np.zeros(7, bool)))
    return replace(fit, views=tuple(accepted)), reports


def refine_flame_nose(model, fit, vertices, segment_categories, source_bundle=None):
    original = np.asarray(vertices, dtype=np.float32).copy()
    report = {"enabled": True, "applied": False, "upstream_commit": "06e92b8",
              "scale_source": model.config.scale_source,
              "metric_scope": "input photo consistency; no ground-truth anatomy",
              "outside_nose_max_displacement_nominal_mm": 0.0}

    def reject(reason):
        report["reason"] = reason
        return original, report

    if source_bundle is not None:
        fit, recovery = recover_profile_views(model, fit, original, source_bundle)
        report["profile_recovery"] = recovery
    bundle = canonical_bundle(fit)
    slots = {v.slot for v in bundle.views}
    report["accepted_view_slots"] = sorted(slots)
    if not {"front", *SF.PROFILE_SLOTS}.issubset(slots):
        return reject("two_validated_profiles_required")
    frame = face_frame(bundle.views[0])
    if frame is None:
        return reject("invalid_front_face_frame")
    dense, faces = _subdivide(original, model.faces)
    # Keep segmentation deterministic and avoid repeated MediaPipe calls.
    categories = {id(v.original_rgb): segment_categories(v.original_rgb) for v in bundle.views
                  if v.slot in SF.PROFILE_SLOTS}
    segment = lambda rgb: categories[id(rgb)]
    contexts = _profile_contexts(bundle, dense, frame, segment)
    if len(contexts) != 2:
        return reject("insufficient_profile_silhouette_support")
    before = _profile_errors(dense, contexts)
    if any(len(m["rows"]) < 12 for m in before.values()):
        return reject("insufficient_fixed_profile_rows")
    fused = FusedHead(original, np.zeros(original.shape, np.uint8),
                      np.zeros(len(original), np.uint8), np.zeros_like(original), frame.interocular,
                      mesh_vertices=dense, mesh_faces=faces)
    proposed, _, upstream = refine_nose(fused, bundle, segment, bridge_only=True)
    report["upstream"] = upstream
    if not upstream["applied"]:
        return reject("v12_proposed_no_correction")
    roi = NoseRefiner(model).roi_weights > 0
    # Only bridge vertices are eligible. Preserve the tip and alar anatomy exactly.
    tip = original[3564]
    protected = (np.linalg.norm(original - tip, axis=1) <= 0.008) | (original[:, 1] < tip[1])
    protected[AnatomicalLandmarks(model).vertex_ids[[0, 5, 6]].ravel()] = True
    proposed[~roi | protected] = original[~roi | protected]
    before_landmarks = landmark_metrics(model, fit, original)
    report["landmarks_before"] = before_landmarks
    gate = MeshQualityGate(model)
    attempts = []
    for factor in (1.0, 0.5, 0.25):
        candidate = np.asarray(original + factor * (proposed - original), dtype=np.float32)
        local = gate.inspect(original, candidate, local=True)
        global_quality = gate.inspect(model.template, candidate, local=False)
        dense_candidate, _ = _subdivide(candidate, model.faces)
        after = _profile_errors(dense_candidate, contexts, before)
        metrics = landmark_metrics(model, fit, candidate)
        profiles_ok = all(
            np.isfinite(after[s]["mean_pct"]) and np.isfinite(after[s]["p95_pct"])
            and after[s]["mean_pct"] <= before[s]["mean_pct"] + 1e-6
            and after[s]["p95_pct"] <= before[s]["p95_pct"] + 1e-6
            for s in contexts
        )
        gain = sum(before[s]["mean_pct"] - after[s]["mean_pct"] for s in contexts)
        landmarks_ok = all(
            metrics[k] is not None and np.isfinite(metrics[k]) and metrics[k] <= value + 1e-5
            for k, value in before_landmarks.items() if value is not None
        )
        attempts.append({"factor": factor, "profiles_non_regressing": bool(profiles_ok),
                         "landmarks_non_regressing": bool(landmarks_ok), "mean_profile_gain_pct": gain,
                         "local_quality_passed": local["passed"], "global_quality_passed": global_quality["passed"]})
        if profiles_ok and gain > 1e-4 and landmarks_ok and local["passed"] and global_quality["passed"]:
            report.update(applied=True, reason="bilateral_profile_improvement", factor=factor,
                          tip_alar_anchor_vertices_preserved=True,
                          modified_vertices=int(np.any(candidate != original, axis=1).sum()),
                          max_displacement_nominal_mm=float(np.linalg.norm(candidate-original, axis=1).max()*1000),
                          landmarks_after=metrics, final_quality=global_quality)
            break
    else:
        candidate = original
        report["reason"] = "no_non_regressing_candidate"
    report["attempts"] = attempts
    report["profiles"] = {s: {"rows": len(before[s]["rows"]),
                              "before": {k: v for k, v in before[s].items() if k != "rows"},
                              "last_candidate": {k: v for k, v in after[s].items() if k != "rows"},
                              "camera": contexts[s][-1]} for s in contexts}
    return np.ascontiguousarray(candidate, dtype=np.float32), report
