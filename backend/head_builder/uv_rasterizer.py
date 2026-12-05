from dataclasses import dataclass

import numpy as np

from .flame_model import FlameModel


@dataclass(frozen=True)
class UVSurface:

    pixel_y: np.ndarray
    pixel_x: np.ndarray
    vertex_ids: np.ndarray
    barycentric: np.ndarray


class UVRasterizer:

    def __init__(self, model: FlameModel):

        self.model = model

        self.resolution = (
            model.config.texture_resolution
        )

        with np.load(
            model.config.uv_atlas_path,
            allow_pickle=False
        ) as data:

            self.mapping = data[
                "render_to_template"
            ].astype(np.int64)

            self.faces = data[
                "render_faces"
            ].astype(np.int64)

            self.uv = data[
                "uv"
            ].astype(np.float64)

        if self.uv.shape != (
            len(self.mapping), 2
        ):

            raise ValueError("Invalid UV shape")

        if self.faces.shape != (9976, 3):

            raise ValueError("Invalid UV faces")

        if (
            self.mapping.min() < 0
            or self.mapping.max() >= 5023
        ):

            raise ValueError("Invalid vertex mapping")

        if (
            self.faces.min() < 0
            or self.faces.max() >= len(self.mapping)
        ):

            raise ValueError("Invalid render indices")

        if not np.isfinite(self.uv).all():

            raise ValueError("Non-finite UV values")

        if (
            self.uv.min() < -1e-6
            or self.uv.max() > 1.000001
        ):

            raise ValueError("UV outside valid range")

        self.gltf_uv = self.uv.copy()

        self.gltf_uv[:, 1] = (
            1.0 - self.gltf_uv[:, 1]
        )

        self.template_faces = (
            self.mapping[self.faces]
        )

        def canonical(faces):

            positions = np.argmin(
                faces, axis=1
            )

            columns = (
                positions[:, None]
                + np.arange(3)
            ) % 3

            rotated = np.take_along_axis(
                faces, columns, axis=1
            )

            order = np.lexsort((
                rotated[:, 2],
                rotated[:, 1],
                rotated[:, 0]
            ))

            return rotated[order]

        if not np.array_equal(
            canonical(self.template_faces),
            canonical(model.faces)
        ):

            raise ValueError(
                "UV topology mismatch"
            )

        self.surface = self.rasterize()

    def rasterize(self):

        size = self.resolution

        face_map = np.full(
            (size, size),
            -1,
            dtype=np.int32
        )

        bary_map = np.zeros(
            (size, size, 3),
            dtype=np.float32
        )

        uv_px = self.gltf_uv * size - 0.5

        overlap_count = 0

        for face_id, face in enumerate(
            self.faces
        ):

            triangle = uv_px[face]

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
                size - 1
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
                (w0 >= -1e-7)
                & (w1 >= -1e-7)
                & (w2 >= -1e-7)
            )

            x = xx[inside]
            y = yy[inside]

            weights = np.stack([
                w0[inside],
                w1[inside],
                w2[inside]
            ], axis=1)

            occupied = face_map[y, x] >= 0

            interior = (
                weights.min(axis=1) > 1e-5
            )

            existing_interior = (
                bary_map[y, x].min(axis=1)
                > 1e-5
            )

            overlap_count += int(np.sum(
                occupied
                & interior
                & existing_interior
            ))

            free = ~occupied

            x = x[free]
            y = y[free]

            face_map[y, x] = face_id

            bary_map[y, x] = weights[free]

        y, x = np.nonzero(face_map >= 0)

        if len(x) == 0:

            raise ValueError("Empty UV raster")

        self.overlap_count = overlap_count

        ids = self.template_faces[
            face_map[y, x]
        ]

        return UVSurface(
            pixel_y=y.astype(np.int32),
            pixel_x=x.astype(np.int32),
            vertex_ids=ids.astype(np.int32),
            barycentric=bary_map[y, x]
        )

    def evaluate(self, vertices):

        vertices = np.asarray(
            vertices,
            dtype=np.float32
        )

        if vertices.shape != (5023, 3):

            raise ValueError(
                "Invalid surface geometry"
            )

        if not np.isfinite(vertices).all():

            raise ValueError(
                "Non-finite surface geometry"
            )

        surface = self.surface

        return np.einsum(
            "nij,ni->nj",
            vertices[surface.vertex_ids],
            surface.barycentric
        )
