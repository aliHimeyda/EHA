from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HeadBuilderConfig:

    model_path: Path
    embedding_path: Path
    uv_atlas_path: Path

    contract_version: str = "1.0"
    topology_id: str = "flame2023_open_v1"
    rig_id: str = "nose_v1"

    template_vertex_count: int = 5023
    template_face_count: int = 9976

    shape_components: int = 50
    shape_bound: float = 2.5

    shape_regularization: float = 15.0
    nose_weight: float = 3.0
    neck_regularization: float = 4.0

    max_nfev: int = 30

    dense_max_points_per_view: int = 6000
    confidence_quantile: float = 0.30

    texture_resolution: int = 2048
    texture_padding: int = 8

    scale_source: str = "template_estimate"

    # Opt-in: V12 bilateral profile correction, with frozen-camera checks.
    v12_nose_enabled: bool = False

    expected_model_sha256: str = (
        "e75a0990728ba038c7da2a420ae4396f7"
        "ddd7781366c13026066c5b24f127623"
    )

    expected_faces_sha256: str = (
        "0e1dc70f945eb944daea3a3c23e5700f2"
        "b782e0ec302cd3cfb056c677345475f"
    )
