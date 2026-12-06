import json
import time

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh

from backend.head_builder.config import HeadBuilderConfig
from backend.head_builder.flame_model import FlameModel
from backend.head_builder.fitting import FitResult
from backend.head_builder.nose_refinement import NoseRefiner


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

refiner = NoseRefiner(model)

vertices = model.template.astype(np.float64)

mesh = trimesh.Trimesh(
    vertices=vertices,
    faces=model.faces,
    process=False
)

normals = np.asarray(
    mesh.vertex_normals
)

tip = vertices[3564]

distance = np.linalg.norm(
    vertices - tip,
    axis=1
)

bump = (
    0.003
    * np.exp(
        -0.5 * (distance / 0.012) ** 2
    )
    * refiner.roi_weights
)

target = (
    vertices
    + normals * bump[:, None]
)

target_mesh = trimesh.Trimesh(
    vertices=target,
    faces=model.faces,
    process=False
)

rng = np.random.default_rng(42)

views = []

for slot in [
    "front",
    "right_45",
    "left_45"
]:

    points, _ = trimesh.sample.sample_surface(
        target_mesh,
        60000,
        seed=int(rng.integers(0, 100000))
    )

    keep = (
        np.linalg.norm(
            points - tip,
            axis=1
        ) < 0.055
    )

    points = points[keep]

    points += rng.normal(
        0,
        0.00015,
        points.shape
    )

    views.append(
        SimpleNamespace(
            points_head=points
        )
    )

fit = FitResult(
    vertices=vertices.astype(np.float32),
    beta=np.zeros(
        config.shape_components
    ),
    views=tuple(views),
    report={}
)

result = refiner.refine(fit)

roi = refiner.roi_ids

def rmse(a, b):

    return float(
        np.sqrt(
            np.mean(
                np.sum(
                    (a - b) ** 2,
                    axis=1
                )
            )
        ) * 1000
    )

initial_error = rmse(
    vertices[roi],
    target[roi]
)

final_error = rmse(
    result.vertices[roi],
    target[roi]
)

tip_initial_error = rmse(
    vertices[[3564]],
    target[[3564]]
)

tip_final_error = rmse(
    result.vertices[[3564]],
    target[[3564]]
)

improvement = (
    1 - final_error / initial_error
) * 100

refined_mesh = trimesh.Trimesh(
    vertices=result.vertices,
    faces=model.faces,
    process=False
)

checks = {
    "finite_vertices":
        np.isfinite(result.vertices).all(),

    "vertex_count_preserved":
        result.vertices.shape == (5023, 3),

    "face_count_preserved":
        len(refined_mesh.faces) == 9976,

    "nose_region_modified":
        result.report["modified_vertices"] > 0,

    "outside_region_preserved":
        result.report[
            "outside_roi_max_displacement"
        ] < 1e-7,

    "displacement_limit":
        result.report[
            "max_displacement_nominal_mm"
        ] <= 4.0001,

    "nose_geometry_improved":
        final_error < initial_error,

    "nose_tip_improved":
        tip_final_error < tip_initial_error,

    "no_degenerate_faces":
        np.all(
            refined_mesh.area_faces > 1e-12
        ),

    "winding_consistent":
        refined_mesh.is_winding_consistent
}

single_view = FitResult(
    vertices=fit.vertices,
    beta=fit.beta,
    views=fit.views[:1],
    report={}
)

single_result = refiner.refine(single_view)

checks["single_view_does_not_deform"] = (
    np.max(
        np.abs(single_result.displacement)
    ) < 1e-7
)

print("=" * 70)
print("LOCAL NOSE REFINEMENT TEST")
print("=" * 70)

print("\n=== REFINEMENT REPORT ===")

for key, value in result.report.items():
    print(key, ":", value)

print("\n=== GEOMETRY ACCURACY ===")

print(
    "INITIAL ROI RMSE NOMINAL MM:",
    initial_error
)

print(
    "FINAL ROI RMSE NOMINAL MM:",
    final_error
)

print(
    "ROI IMPROVEMENT PERCENT:",
    improvement
)

print(
    "INITIAL TIP ERROR NOMINAL MM:",
    tip_initial_error
)

print(
    "FINAL TIP ERROR NOMINAL MM:",
    tip_final_error
)

print("\n=== VALIDATION ===")

for key, passed in checks.items():

    print(
        key, ":",
        "PASS" if passed else "FAIL"
    )

out = ROOT / "results/flame/52_nose_refinement"

out.mkdir(
    parents=True,
    exist_ok=True
)

np.savez_compressed(
    out / "52_geometry.npz",
    template=vertices,
    target=target,
    refined=result.vertices,
    faces=model.faces,
    roi_weights=refiner.roi_weights,
    displacement=result.displacement
)

refined_mesh.export(
    out / "52_refined_nose.obj"
)

report = {
    **result.report,
    "initial_roi_rmse_nominal_mm": initial_error,
    "final_roi_rmse_nominal_mm": final_error,
    "roi_improvement_percent": improvement,
    "initial_tip_error_nominal_mm": tip_initial_error,
    "final_tip_error_nominal_mm": tip_final_error,
    "checks": {
        k: bool(v) for k, v in checks.items()
    }
}

(out / "52_refinement_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(
    "\nCHECKS:",
    sum(bool(v) for v in checks.values()),
    "/",
    len(checks)
)

print(
    "TOTAL SECONDS:",
    round(time.perf_counter() - start, 4)
)

print(
    "RESULT:",
    "PASS" if all(checks.values()) else "FAIL"
)

print("REPORT:", out / "52_refinement_report.json")

print("=" * 70)

if not all(checks.values()):
    raise SystemExit(1)
