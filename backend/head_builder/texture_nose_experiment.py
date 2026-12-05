from dataclasses import dataclass
import time

import cv2
import numpy as np
import trimesh

from scipy.ndimage import distance_transform_edt

from .flame_model import FlameModel
from .uv_rasterizer import UVRasterizer


@dataclass(frozen=True)
class TextureResult:

    image: np.ndarray
    observed_mask: np.ndarray
    report: dict


def project_camera(points, k):

    q = points @ k.T

    with np.errstate(
        divide="ignore",
        invalid="ignore"
    ):

        pixels = q[:, :2] / q[:, 2:3]

    return pixels, points[:, 2]


def rasterize_depth(
    vertices_camera,
    faces,
    k,
    height,
    width
):

    pixels, depths = project_camera(
        vertices_camera, k
    )

    buffer = np.full(
        (height, width),
        np.inf,
        dtype=np.float32
    )

    for face in faces:

        z = depths[face]

        if np.any(z <= 1e-6):
            continue

        triangle = pixels[face]

        if not np.isfinite(triangle).all():
            continue

        a, b, c = triangle

        low = np.maximum(
            np.ceil(
                triangle.min(axis=0)
            ).astype(int),
            0
        )

        high = np.minimum(
            np.floor(
                triangle.max(axis=0)
            ).astype(int),
            [width - 1, height - 1]
        )

        if np.any(low > high):
            continue

        xx, yy = np.meshgrid(
            np.arange(low[0], high[0] + 1),
            np.arange(low[1], high[1] + 1)
        )

        v0 = b - a
        v1 = c - a

        denominator = (
            v0[0] * v1[1]
            - v1[0] * v0[1]
        )

        if abs(denominator) < 1e-12:
            continue

        dx = xx - a[0]
        dy = yy - a[1]

        w1 = (
            dx * v1[1]
            - dy * v1[0]
        ) / denominator

        w2 = (
            v0[0] * dy
            - v0[1] * dx
        ) / denominator

        w0 = 1.0 - w1 - w2

        inside = (
            (w0 >= -1e-6)
            & (w1 >= -1e-6)
            & (w2 >= -1e-6)
        )

        x = xx[inside]
        y = yy[inside]

        if len(x) == 0:
            continue

        inverse_depth = (
            w0[inside] / z[0]
            + w1[inside] / z[1]
            + w2[inside] / z[2]
        )

        depth = (
            1.0 / inverse_depth
        ).astype(np.float32)

        buffer[y, x] = np.minimum(
            buffer[y, x],
            depth
        )

    return buffer


class NoseTextureBaker:

    def __init__(
        self,
        model: FlameModel,
        rasterizer=None
    ):

        self.model = model

        self.rasterizer = (
            rasterizer
            if rasterizer is not None
            else UVRasterizer(model)
        )

        self.resolution = (
            model.config.texture_resolution
        )

        self._padding_cache = None
        self.adaptive_mode = "nose_aware"


    def bake(self, vertices, fitted_views):

        self._nose_detail_cache = {}
        start = time.perf_counter()

        vertices = np.ascontiguousarray(
            vertices,
            dtype=np.float32
        )

        surface = self.rasterizer.surface

        points = self.rasterizer.evaluate(
            vertices
        )

        mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=self.model.faces,
            process=False
        )

        vertex_normals = np.asarray(
            mesh.vertex_normals,
            dtype=np.float32
        )

        normals = self.rasterizer.evaluate(
            vertex_normals
        )

        normals /= np.maximum(
            np.linalg.norm(
                normals, axis=1,
                keepdims=True
            ),
            1e-8
        )

        count = len(points)

        from .landmarks import AnatomicalLandmarks

        anatomy = AnatomicalLandmarks(self.model)
        landmarks = anatomy.evaluate(vertices)

        def gaussian_region(center, radii):
            delta = (
                points - np.asarray(center, dtype=np.float32)
            ) / np.asarray(radii, dtype=np.float32)

            return np.exp(
                -0.5 * np.sum(delta * delta, axis=1)
            ).astype(np.float32)

        eye_center_a = (
            landmarks[1] * 0.72
            + landmarks[0] * 0.28
        )

        eye_center_b = (
            landmarks[2] * 0.72
            + landmarks[0] * 0.28
        )

        eye_center_a[1] = landmarks[1, 1]
        eye_center_b[1] = landmarks[2, 1]

        eye_region = np.maximum(
            gaussian_region(
                eye_center_a,
                [0.018, 0.014, 0.024]
            ),
            gaussian_region(
                eye_center_b,
                [0.018, 0.014, 0.024]
            )
        )

        mouth_center = (
            landmarks[3] + landmarks[4]
        ) / 2.0

        mouth_region = gaussian_region(
            mouth_center,
            [0.027, 0.013, 0.020]
        )

        nose_center = (
            landmarks[0] * 0.65
            + (landmarks[5] + landmarks[6]) * 0.175
        )

        nose_region = gaussian_region(
            nose_center,
            [0.020, 0.028, 0.024]
        )

        detail_region = np.maximum(
            eye_region,
            mouth_region
        )

        print("Adaptive texture mode:", self.adaptive_mode)
        print("Eye region texels:", int((eye_region > 0.5).sum()))
        print("Mouth region texels:", int((mouth_region > 0.5).sum()))
        print("Nose region texels:", int((nose_region > 0.5).sum()))


        color_sum = np.zeros(
            (count, 3),
            dtype=np.float32
        )

        weight_sum = np.zeros(
            count,
            dtype=np.float32
        )

        view_reports = []

        chunk_size = 200000

        fitted_views = sorted(
            fitted_views,
            key=lambda item: (
                item.view.slot != "front"
            )
        )

        for item in fitted_views:

            view_start = time.perf_counter()

            view = item.view

            extrinsic = np.asarray(
                item.head_to_camera,
                dtype=np.float32
            )

            rotation = extrinsic[:, :3]

            translation = extrinsic[:, 3]

            k = np.asarray(
                view.camera_k,
                dtype=np.float32
            )

            mask = np.asarray(
                view.face_mask,
                dtype=bool
            )

            height, width = mask.shape

            rgb = np.asarray(
                view.original_rgb,
                dtype=np.uint8
            )

            original_height, original_width = (
                rgb.shape[:2]
            )

            inverse_transform = np.linalg.inv(
                view.original_to_model_px
            ).astype(np.float32)

            camera_vertices = (
                vertices @ rotation.T
                + translation
            )

            zbuffer = rasterize_depth(
                camera_vertices,
                self.model.faces,
                k,
                height,
                width
            )

            safe_mask = cv2.erode(
                mask.astype(np.uint8),
                np.ones((3, 3), dtype=np.uint8),
                iterations=1,
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0
            ).astype(bool)

            original_safe_mask = cv2.warpPerspective(
                safe_mask.astype(np.uint8),
                np.asarray(
                    view.original_to_model_px,
                    dtype=np.float64
                ),
                (original_width, original_height),
                flags=(
                    cv2.INTER_NEAREST
                    | cv2.WARP_INVERSE_MAP
                ),
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            ).astype(np.float32)

            mask_distance = cv2.distanceTransform(
                safe_mask.astype(np.uint8),
                cv2.DIST_L2,
                3
            )

            rejected_boundary_samples = 0

            visible_count = 0

            pending = []

            for first in range(
                0, count, chunk_size
            ):

                last = min(
                    first + chunk_size,
                    count
                )

                camera_points = (
                    points[first:last]
                    @ rotation.T
                    + translation
                )

                camera_normals = (
                    normals[first:last]
                    @ rotation.T
                )

                direction = -camera_points

                direction /= np.maximum(
                    np.linalg.norm(
                        direction,
                        axis=1,
                        keepdims=True
                    ),
                    1e-8
                )

                facing = np.sum(
                    camera_normals * direction,
                    axis=1
                )

                pixels, depth = project_camera(
                    camera_points, k
                )

                valid = (
                    np.isfinite(pixels).all(axis=1)
                    & (depth > 1e-6)
                    & (facing > 0.10)
                    & (pixels[:, 0] >= 0)
                    & (pixels[:, 1] >= 0)
                    & (pixels[:, 0] <= width - 1)
                    & (pixels[:, 1] <= height - 1)
                )

                ids = np.flatnonzero(valid)

                if len(ids) == 0:
                    continue

                x = np.rint(
                    pixels[ids, 0]
                ).astype(int)

                y = np.rint(
                    pixels[ids, 1]
                ).astype(int)

                closest_depth = zbuffer[y, x]

                visible = (
                    safe_mask[y, x]
                    & np.isfinite(closest_depth)
                    & (
                        np.abs(
                            depth[ids]
                            - closest_depth
                        ) <= 0.004
                    )
                )

                ids = ids[visible]

                x = x[visible]
                y = y[visible]

                if len(ids) == 0:
                    continue

                homogeneous = np.column_stack([
                    pixels[ids],
                    np.ones(
                        len(ids),
                        dtype=np.float32
                    )
                ])

                original = (
                    homogeneous
                    @ inverse_transform.T
                )

                with np.errstate(
                    divide="ignore",
                    invalid="ignore"
                ):

                    original = (
                        original[:, :2]
                        / original[:, 2:3]
                    )

                inside = (
                    np.isfinite(original).all(axis=1)
                    & (original[:, 0] >= 0)
                    & (original[:, 1] >= 0)
                    & (
                        original[:, 0]
                        <= original_width - 1
                    )
                    & (
                        original[:, 1]
                        <= original_height - 1
                    )
                )

                ids = ids[inside]

                original = original[inside]

                x = x[inside]
                y = y[inside]

                if len(ids) == 0:
                    continue

                # OpenCV remap uses small image blocks.
                colors = []
                mask_support = []

                for begin in range(
                    0, len(ids), 16000
                ):

                    end = min(
                        begin + 16000,
                        len(ids)
                    )

                    sampled = cv2.remap(
                        rgb,
                        original[
                            begin:end, 0
                        ].astype(
                            np.float32
                        ).reshape(-1, 1),
                        original[
                            begin:end, 1
                        ].astype(
                            np.float32
                        ).reshape(-1, 1),
                        interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE
                    )

                    sampled_support = cv2.remap(
                        original_safe_mask,
                        original[
                            begin:end, 0
                        ].astype(
                            np.float32
                        ).reshape(-1, 1),
                        original[
                            begin:end, 1
                        ].astype(
                            np.float32
                        ).reshape(-1, 1),
                        interpolation=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0
                    )

                    mask_support.append(
                        sampled_support.reshape(-1)
                    )

                    colors.append(
                        sampled.reshape(-1, 3)
                    )

                colors = np.concatenate(
                    colors,
                    axis=0
                ).astype(np.float32) / 255.0

                mask_support = np.concatenate(
                    mask_support
                )

                safe_samples = (
                    mask_support >= 0.999999
                )

                rejected_boundary_samples += int(
                    np.sum(~safe_samples)
                )

                original = original[safe_samples]
                ids = ids[safe_samples]
                x = x[safe_samples]
                y = y[safe_samples]
                colors = colors[safe_samples]

                if len(ids) == 0:
                    continue

                if not hasattr(self, "_nose_detail_cache"):
                    self._nose_detail_cache = {}

                cache_key = (view.slot, id(rgb))

                if cache_key not in self._nose_detail_cache:

                    gray = cv2.cvtColor(
                        rgb,
                        cv2.COLOR_RGB2GRAY
                    ).astype(np.float32) / 255.0

                    gx = cv2.Sobel(
                        gray, cv2.CV_32F, 1, 0, ksize=3
                    )

                    gy = cv2.Sobel(
                        gray, cv2.CV_32F, 0, 1, ksize=3
                    )

                    energy = cv2.GaussianBlur(
                        gx * gx + gy * gy,
                        (0, 0),
                        2.0
                    )

                    energy = np.sqrt(
                        np.maximum(energy, 0.0)
                    )

                    self._nose_detail_cache[cache_key] = energy

                detail_map = self._nose_detail_cache[cache_key]

                # Blend in linear RGB.
                colors = np.where(
                    colors <= 0.04045,
                    colors / 12.92,
                    ((colors + 0.055) / 1.055)
                    ** 2.4
                )

                boundary_weight = np.clip(
                    mask_distance[y, x] / 5.0,
                    0.0,
                    1.0
                )

                global_ids = first + ids

                detail = detail_region[global_ids]
                nose = nose_region[global_ids]

                exponent = (
                    4.0 + 4.0 * detail + 3.0 * nose
                )

                weights = (
                    facing[ids] ** exponent
                    * boundary_weight
                ).astype(np.float32)

                if view.slot == "front":
                    weights *= (
                        1.0 + 5.0 * detail
                    )

                elif view.slot in ("right_45", "left_45"):
                    weights *= (
                        1.0 - 0.35 * detail
                    )

                else:
                    weights *= (
                        1.0 - 0.75 * detail
                    )

                if self.adaptive_mode == "nose_aware":

                    nose_alpha = np.clip(
                        nose, 0.0, 1.0
                    ).astype(np.float32)

                    nose_alpha = (
                        nose_alpha * nose_alpha
                        * (3.0 - 2.0 * nose_alpha)
                    )

                    local_detail = []

                    for begin in range(0, len(ids), 16000):

                        end = min(begin + 16000, len(ids))

                        sampled_detail = cv2.remap(
                            detail_map,
                            original[begin:end, 0]
                            .astype(np.float32)
                            .reshape(-1, 1),
                            original[begin:end, 1]
                            .astype(np.float32)
                            .reshape(-1, 1),
                            interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE
                        )

                        local_detail.append(
                            sampled_detail.reshape(-1)
                        )

                    local_detail = np.concatenate(
                        local_detail
                    )

                    sharpness_weight = np.clip(
                        0.85 + 0.30 * local_detail / 0.15,
                        0.85,
                        1.25
                    )

                    nose_exponent = 6.0

                    nose_weights = (
                        facing[ids] ** nose_exponent
                        * boundary_weight
                        * sharpness_weight
                    )

                    if view.slot == "front":
                        nose_weights *= 1.15

                    elif view.slot in (
                        "right_45", "left_45"
                    ):
                        nose_weights *= 1.0

                    else:
                        nose_weights *= 0.85

                    weights = (
                        (1.0 - nose_alpha) * weights
                        + nose_alpha * nose_weights
                    ).astype(np.float32)

                if self.adaptive_mode == "regional_confidence":

                    confidence = np.asarray(
                        view.point_confidence,
                        dtype=np.float32
                    )

                    valid_conf = (
                        mask
                        & np.isfinite(confidence)
                        & (confidence > 0)
                    )

                    values = confidence[valid_conf]

                    if len(values) > 100:

                        low, high = np.percentile(
                            values, [10, 90]
                        )

                        if high > low + 1e-6:

                            local = confidence[y, x]

                            normalized = np.clip(
                                (local - low) / (high - low),
                                0.0,
                                1.0
                            )

                            normalized = np.nan_to_num(
                                normalized,
                                nan=0.0,
                                posinf=1.0,
                                neginf=0.0
                            )

                            weights *= (
                                0.35 + 0.65 * normalized
                            )


                global_ids = first + ids

                pending.append((
                    global_ids,
                    colors,
                    weights
                ))

                visible_count += int(
                    np.sum(weights > 1e-8)
                )

            gain = np.ones(
                3, dtype=np.float32
            )

            overlap_count = 0
            ratio_samples = []

            for ids, colors, weights in pending:

                previous = weight_sum[ids]

                shared = (
                    (previous > 0.10)
                    & (weights > 0.10)
                    & (colors.min(axis=1) > 0.025)
                    & (colors.max(axis=1) < 0.90)
                )

                selected = np.flatnonzero(shared)

                if not len(selected):
                    continue

                overlap_count += len(selected)

                stride = max(
                    1, len(selected) // 5000
                )

                selected = selected[::stride]

                target = (
                    color_sum[ids[selected]]
                    / previous[selected, None]
                )

                current = colors[selected]

                good = (
                    (target.min(axis=1) > 0.025)
                    & (target.max(axis=1) < 0.90)
                )

                if good.any():
                    ratio_samples.append(
                        target[good] / current[good]
                    )

            if ratio_samples:

                ratios = np.concatenate(
                    ratio_samples, axis=0
                )

                if len(ratios) >= 1000:

                    estimated = np.median(
                        ratios, axis=0
                    )

                    estimated = np.clip(
                        estimated, 0.80, 1.25
                    )

                    gain = (
                        1.0 + 0.65 * (estimated - 1.0)
                    ).astype(np.float32)

            for ids, colors, weights in pending:

                corrected = np.clip(
                    colors * gain[None, :],
                    0.0, 1.0
                )

                color_sum[ids] += (
                    corrected * weights[:, None]
                )

                weight_sum[ids] += weights

            view_reports.append({
                "photometric_method":
                    "photometric_overlap_v1",
                "photometric_overlap_texels":
                    int(overlap_count),
                "photometric_gain_rgb":
                    gain.tolist(),
                "slot": view.slot,
                "visible_texels": visible_count,
                "rejected_boundary_samples":
                    rejected_boundary_samples,
                "coverage_percent": (
                    100.0 * visible_count / count
                ),
                "elapsed_seconds": (
                    time.perf_counter()
                    - view_start
                )
            })

        projection_seconds = (
            time.perf_counter() - start
        )

        completion_start = time.perf_counter()

        observed = weight_sum > 1e-8

        if not observed.any():

            raise ValueError(
                "No reliable texture observations"
            )

        colors = np.zeros_like(color_sum)

        colors[observed] = (
            color_sum[observed]
            / weight_sum[observed, None]
        )

        colors = np.clip(colors, 0, 1)

        colors = np.where(
            colors <= 0.0031308,
            12.92 * colors,
            1.055 * colors ** (1.0 / 2.4)
            - 0.055
        )

        colors = np.rint(
            np.clip(colors, 0, 1) * 255
        ).astype(np.uint8)

        size = self.resolution

        texture = np.zeros(
            (size, size, 3),
            dtype=np.uint8
        )

        observed_mask = np.zeros(
            (size, size),
            dtype=bool
        )

        atlas_mask = np.zeros(
            (size, size),
            dtype=bool
        )

        atlas_mask[
            surface.pixel_y,
            surface.pixel_x
        ] = True

        y = surface.pixel_y[observed]
        x = surface.pixel_x[observed]

        texture[y, x] = colors[observed]

        observed_mask[y, x] = True

        # Fill unobserved surface regions with
        # a neutral color estimated from photos.
        # These regions are NOT real observations.

        fallback_color = np.median(
            colors[observed],
            axis=0
        ).astype(np.uint8)

        missing = (
            atlas_mask & ~observed_mask
        )

        texture[missing] = fallback_color

        # Fill small holes near observed colors.
        # Use 3D proximity, not unrelated UV islands.

        from scipy.spatial import cKDTree

        observed_ids = np.flatnonzero(
            observed
        )

        missing_ids = np.flatnonzero(
            ~observed
        )

        if len(missing_ids):

            stride = max(
                1,
                len(observed_ids) // 150000
            )

            sampled_ids = observed_ids[::stride]

            tree = cKDTree(
                points[sampled_ids]
            )

            for first in range(
                0,
                len(missing_ids),
                chunk_size
            ):

                ids = missing_ids[
                    first:first + chunk_size
                ]

                distance, nearest = tree.query(
                    points[ids],
                    k=1,
                    distance_upper_bound=0.006000001,
                    workers=-1
                )

                close = (
                    np.isfinite(distance)
                    & (distance <= 0.006)
                    & (nearest < len(sampled_ids))
                )

                source = sampled_ids[
                    nearest[close]
                ]

                destination = ids[close]

                texture[
                    surface.pixel_y[destination],
                    surface.pixel_x[destination]
                ] = colors[source]

        # Extend island colors into nearby
        # unused atlas pixels for mipmapping.

        completion_seconds = (
            time.perf_counter() - completion_start
        )

        padding_start = time.perf_counter()

        padding_cache_hit = (
            self._padding_cache is not None
        )

        if self._padding_cache is None:

            distance, indices = (
                distance_transform_edt(
                    ~atlas_mask,
                    return_indices=True
                )
            )

            padding = (
                ~atlas_mask
                & (
                    distance
                    <= self.model.config.texture_padding
                )
            )

            dst_y, dst_x = np.nonzero(padding)

            src_y = indices[0][padding]
            src_x = indices[1][padding]

            self._padding_cache = (
                dst_y.astype(np.int32),
                dst_x.astype(np.int32),
                src_y.astype(np.int32),
                src_x.astype(np.int32)
            )

        dst_y, dst_x, src_y, src_x = (
            self._padding_cache
        )

        texture[dst_y, dst_x] = texture[
            src_y, src_x
        ]

        padding_seconds = (
            time.perf_counter() - padding_start
        )

        report = {
            "resolution": size,
            "atlas_texels": count,
            "observed_texels": int(
                observed.sum()
            ),
            "observed_coverage_percent": (
                100.0 * observed.mean()
            ),
            "inferred_texels": int(
                (~observed).sum()
            ),
            "padding_pixels": int(
                len(dst_y)
            ),
            "optimization": self.adaptive_mode,
            "padding_cache_hit": padding_cache_hit,
            "stage_seconds": {
                "projection": float(projection_seconds),
                "completion": float(completion_seconds),
                "padding": float(padding_seconds)
            },
            "views": view_reports,
            "elapsed_seconds": (
                time.perf_counter() - start
            )
        }

        return TextureResult(
            image=texture,
            observed_mask=observed_mask,
            report=report
        )
