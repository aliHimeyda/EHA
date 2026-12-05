import numpy as np

from .flame_model import FlameModel


LANDMARK_NAMES = (
    "nose_tip",
    "eye_outer_right",
    "eye_outer_left",
    "mouth_corner_right",
    "mouth_corner_left",
    "alar_base_right",
    "alar_base_left"
)

MEDIAPIPE_IDS = (
    4, 33, 263, 61, 291, 98, 327
)


class AnatomicalLandmarks:

    def __init__(self, model: FlameModel):

        self.model = model

        with np.load(
            model.config.embedding_path,
            allow_pickle=False
        ) as data:

            ids = data["landmark_indices"].reshape(-1)
            face_ids = data["lmk_face_idx"].reshape(-1)
            bary = data["lmk_b_coords"]

        rows = []

        for mp_id in MEDIAPIPE_IDS:

            matches = np.flatnonzero(ids == mp_id)

            if len(matches) != 1:
                raise ValueError(
                    f"Invalid embedding for MP {mp_id}"
                )

            rows.append(int(matches[0]))

        self.face_ids = np.asarray(
            face_ids[rows],
            dtype=np.int64
        )

        self.bary = np.ascontiguousarray(
            bary[rows],
            dtype=np.float64
        )

        if np.any(self.face_ids < 0):
            raise ValueError("Negative face index")

        if np.any(self.face_ids >= len(model.faces)):
            raise ValueError("Invalid face index")

        if self.bary.shape != (7, 3):
            raise ValueError("Invalid barycentric shape")

        if not np.isfinite(self.bary).all():
            raise ValueError("Invalid barycentric values")

        if not np.allclose(
            self.bary.sum(axis=1),
            1.0,
            atol=1e-5
        ):
            raise ValueError("Invalid barycentric sums")

        if np.any(self.bary < -1e-5):
            raise ValueError("Invalid barycentric range")

        self.vertex_ids = model.faces[self.face_ids]

        self.template_points = self.evaluate(
            model.template
        )

        self.shape_basis = np.einsum(
            "ni,nick->nck",
            self.bary,
            model.shapedirs[self.vertex_ids]
        )

        self.face_ids.setflags(write=False)
        self.bary.setflags(write=False)
        self.vertex_ids.setflags(write=False)
        self.template_points.setflags(write=False)
        self.shape_basis.setflags(write=False)

    def evaluate(self, vertices):

        vertices = np.asarray(
            vertices,
            dtype=np.float64
        )

        if vertices.shape != (5023, 3):
            raise ValueError("Invalid vertex shape")

        points = np.einsum(
            "nij,ni->nj",
            vertices[self.vertex_ids],
            self.bary
        )

        if not np.isfinite(points).all():
            raise ValueError("Invalid landmark geometry")

        return points

    def from_shape(self, beta):

        beta = np.asarray(
            beta,
            dtype=np.float64
        )

        if beta.shape != (
            self.model.config.shape_components,
        ):
            raise ValueError("Invalid shape parameters")

        if not np.isfinite(beta).all():
            raise ValueError("Non-finite shape parameters")

        return self.template_points + np.einsum(
            "nck,k->nc",
            self.shape_basis,
            beta
        )
