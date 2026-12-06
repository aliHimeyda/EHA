import json
import time

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from backend.head_builder.config import HeadBuilderConfig
from backend.head_builder.flame_model import FlameModel
from backend.head_builder.fitting import FlameFitter
from backend.head_builder.alignment import SimilarityTransform
from backend.head_builder.observations import project_world


ROOT = Path(__import__("os").environ.get("EHA_ROOT") or Path(__file__).resolve().parents[2])

config = HeadBuilderConfig(
    model_path=ROOT / (
        "models/flame/FLAME2023Open/flame2023_Open.pkl"
    ),
    embedding_path=ROOT / (
        "models/flame/mediapipe_landmark_embedding/"
        "mediapipe_landmark_embedding.npz"
    ),
    uv_atlas_path=ROOT / (
        "results/flame/28_uv_atlas/flame_uv_atlas.npz"
    )
)

start = time.perf_counter()

model = FlameModel(config)
fitter = FlameFitter(model)

true_beta = np.zeros(
    config.shape_components,
    dtype=np.float64
)

true_beta[:6] = [
    1.2, -0.9, 0.7,
    -0.5, 0.8, -0.4
]

true_vertices = model.vertices_from_shape(
    true_beta
)

true_landmarks = fitter.landmarks.from_shape(
    true_beta
)

initial_beta = np.zeros_like(true_beta)

rng = np.random.default_rng(42)

prepared = []

for slot, angle in [
    ("front", 0),
    ("right_45", -45),
    ("left_45", 45)
]:

    rotation = Rotation.from_euler(
        "y", angle, degrees=True
    ).as_matrix()

    transform = SimilarityTransform(
        scale=4.2,
        rotation=rotation,
        translation=np.array([0, 0, 2.0])
    )

    k = np.array([
        [900, 0, 512],
        [0, 900, 512],
        [0, 0, 1]
    ], dtype=np.float32)

    camera = np.eye(
        3, 4, dtype=np.float32
    )

    world_landmarks = transform.apply(
        true_landmarks
    )

    pixels, _ = project_world(
        world_landmarks,
        k,
        camera
    )

    selected = rng.choice(
        fitter.surface_ids,
        size=min(1800, len(fitter.surface_ids)),
        replace=False
    )

    points = transform.apply(
        true_vertices[selected]
    )

    view = SimpleNamespace(
        slot=slot,
        camera_k=k,
        world_to_camera=camera,
        landmarks_px=pixels
    )

    anatomical = SimpleNamespace(
        points_world=world_landmarks,
        valid=np.ones(7, dtype=bool)
    )

    dense = SimpleNamespace(
        points_world=points,
        confidence=np.ones(len(points))
    )

    prepared.append({
        "view": view,
        "anatomical": anatomical,
        "dense": dense,
        "transform": transform,
        "inliers": np.ones(7, dtype=bool)
    })

initial = fitter.measure(
    initial_beta, prepared
)

correspondences = fitter.make_correspondences(
    initial_beta, prepared
)

def residual(beta):

    return fitter.residual(
        beta,
        prepared,
        correspondences
    )

def jacobian(beta):

    return fitter.jacobian(
        beta,
        prepared,
        correspondences
    )

analytic = jacobian(initial_beta)

numeric = np.zeros_like(analytic)

epsilon = 1e-5

for i in range(len(initial_beta)):

    step = np.zeros_like(initial_beta)
    step[i] = epsilon

    numeric[:, i] = (
        residual(initial_beta + step)
        - residual(initial_beta - step)
    ) / (2 * epsilon)

jacobian_error = (
    np.linalg.norm(analytic - numeric)
    / max(np.linalg.norm(numeric), 1e-12)
)

beta = initial_beta.copy()

history = []

for iteration in range(4):

    correspondences = (
        fitter.make_correspondences(
            beta, prepared
        )
        if iteration > 0
        else []
    )

    solution = least_squares(
        residual,
        beta,
        jac=jacobian,
        bounds=(
            -config.shape_bound,
            config.shape_bound
        ),
        loss="soft_l1",
        f_scale=3.0,
        max_nfev=config.max_nfev
    )

    beta = solution.x.copy()

    history.append({
        "iteration": iteration + 1,
        "cost": float(solution.cost),
        "nfev": int(solution.nfev),
        "success": bool(solution.success),
        **fitter.measure(beta, prepared)
    })

final = fitter.measure(beta, prepared)

vertices = model.vertices_from_shape(beta)

initial_mesh_error = np.sqrt(
    np.mean(
        np.sum(
            (model.template - true_vertices) ** 2,
            axis=1
        )
    )
) * 1000

final_mesh_error = np.sqrt(
    np.mean(
        np.sum(
            (vertices - true_vertices) ** 2,
            axis=1
        )
    )
) * 1000

improvement = (
    1 - final_mesh_error / initial_mesh_error
) * 100

checks = {
    "finite_residual":
        np.isfinite(residual(beta)).all(),

    "finite_jacobian":
        np.isfinite(analytic).all(),

    "jacobian_shape":
        analytic.shape[1] == 50,

    "jacobian_accuracy":
        jacobian_error < 1e-4,

    "three_views":
        len(prepared) == 3,

    "dense_correspondences":
        len(correspondences) == 3,

    "landmark_improvement":
        final["landmark_rmse_nominal_mm"]
        < initial["landmark_rmse_nominal_mm"],

    "reprojection_improvement":
        final["reprojection_rmse_px"]
        < initial["reprojection_rmse_px"],

    "nose_improvement":
        final["nose_rmse_nominal_mm"]
        < initial["nose_rmse_nominal_mm"],

    "mesh_improvement":
        final_mesh_error < initial_mesh_error,

    "finite_vertices":
        np.isfinite(vertices).all(),

    "vertex_count_preserved":
        vertices.shape == (5023, 3),

    "shape_bounds":
        np.max(np.abs(beta))
        <= config.shape_bound + 1e-8
}

print("=" * 70)
print("FLAME PERSONALIZATION CORE TEST")
print("=" * 70)

print("\nINITIAL:", initial)

for row in history:
    print("\nITERATION:", row)

print("\nFINAL:", final)

print(
    "\nJACOBIAN RELATIVE ERROR:",
    jacobian_error
)

print(
    "INITIAL MESH RMSE NOMINAL MM:",
    initial_mesh_error
)

print(
    "FINAL MESH RMSE NOMINAL MM:",
    final_mesh_error
)

print(
    "MESH IMPROVEMENT PERCENT:",
    improvement
)

print("\n=== VALIDATION ===")

for name, passed in checks.items():

    print(
        name, ":",
        "PASS" if passed else "FAIL"
    )

passed_count = sum(
    bool(v) for v in checks.values()
)

elapsed = time.perf_counter() - start

print(
    "\nCHECKS:",
    passed_count, "/", len(checks)
)

print("TOTAL SECONDS:", round(elapsed, 4))

print(
    "RESULT:",
    "PASS" if all(checks.values()) else "FAIL"
)

out = ROOT / "results/flame/50_fitting_core"
out.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    out / "50_synthetic_geometry.npz",
    template=model.template,
    true_vertices=true_vertices,
    fitted_vertices=vertices,
    faces=model.faces,
    true_beta=true_beta,
    fitted_beta=beta
)

report = {
    "initial": initial,
    "final": final,
    "history": history,
    "jacobian_relative_error": float(
        jacobian_error
    ),
    "initial_mesh_rmse_nominal_mm": float(
        initial_mesh_error
    ),
    "final_mesh_rmse_nominal_mm": float(
        final_mesh_error
    ),
    "mesh_improvement_percent": float(
        improvement
    ),
    "elapsed_seconds": elapsed,
    "checks": {
        k: bool(v) for k, v in checks.items()
    }
}

(out / "50_fitting_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("REPORT:", out / "50_fitting_report.json")

print("=" * 70)

if not all(checks.values()):
    raise SystemExit(1)
