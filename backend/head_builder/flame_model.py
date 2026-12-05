import hashlib
import pickle

import numpy as np

from .config import HeadBuilderConfig


class FlameModel:

    def __init__(self, config: HeadBuilderConfig):

        self.config = config

        if not config.model_path.is_file():
            raise FileNotFoundError(config.model_path)

        model_hash = hashlib.sha256(
            config.model_path.read_bytes()
        ).hexdigest()

        if model_hash != config.expected_model_sha256:
            raise ValueError("Unexpected FLAME model hash")

        with config.model_path.open("rb") as f:
            data = pickle.load(f, encoding="latin1")

        self.template = np.ascontiguousarray(
            data["v_template"], dtype=np.float32
        )

        self.faces = np.ascontiguousarray(
            data["f"], dtype=np.uint32
        )

        self.shapedirs = np.ascontiguousarray(
            data["shapedirs"][
                :, :, :config.shape_components
            ],
            dtype=np.float32
        )

        self._validate()

        self.template.setflags(write=False)
        self.faces.setflags(write=False)
        self.shapedirs.setflags(write=False)

    def _validate(self):

        if self.template.shape != (
            self.config.template_vertex_count, 3
        ):
            raise ValueError("Invalid template shape")

        if self.faces.shape != (
            self.config.template_face_count, 3
        ):
            raise ValueError("Invalid face shape")

        if self.faces.max() >= len(self.template):
            raise ValueError("Invalid face indices")

        if not np.isfinite(self.template).all():
            raise ValueError("Non-finite template")

        if not np.isfinite(self.shapedirs).all():
            raise ValueError("Non-finite shape directions")

        expected_shape = (
            len(self.template),
            3,
            self.config.shape_components
        )

        if self.shapedirs.shape != expected_shape:
            raise ValueError("Invalid shape basis")

        face_hash = hashlib.sha256(
            self.faces.astype("<u4").tobytes(order="C")
        ).hexdigest()

        if face_hash != self.config.expected_faces_sha256:
            raise ValueError("Unexpected FLAME topology")

    def vertices_from_shape(
        self,
        beta: np.ndarray
    ) -> np.ndarray:

        beta = np.asarray(beta, dtype=np.float32)

        if beta.shape != (
            self.config.shape_components,
        ):
            raise ValueError("Invalid beta shape")

        if not np.isfinite(beta).all():
            raise ValueError("Non-finite shape parameters")

        vertices = self.template + np.einsum(
            "vck,k->vc",
            self.shapedirs,
            beta
        )

        return np.ascontiguousarray(
            vertices,
            dtype=np.float32
        )
