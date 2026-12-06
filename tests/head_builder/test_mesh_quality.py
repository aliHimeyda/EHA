import json
import time

from pathlib import Path

import numpy as np

from backend.head_builder.config import HeadBuilderConfig
from backend.head_builder.flame_model import FlameModel
from backend.head_builder.mesh_quality import MeshQualityGate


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

gate = MeshQualityGate(model)

with np.load(
    ROOT / (
        "results/flame/50_fitting_core/"
        "50_synthetic_geometry.npz"
    )
) as data:

    fitted = data["fitted_vertices"]

with np.load(
    ROOT / (
        "results/flame/52_nose_refinement/"
        "52_geometry.npz"
    )
) as data:

    refined = data["refined"]

    reference = data["template"].astype(
        np.float32
    )

neutral = gate.inspect(
    model.template,
    model.template,
    local=False
)

fitting = gate.inspect(
    model.template,
    fitted,
    local=False
)

fitting_safe = gate.safeguard(
    model.template,
    fitted,
    local=False
)

refinement = gate.safeguard(
    reference,
    refined,
    local=True
)

moderate = reference + (
    refined - reference
) * 3.0

attenuated = gate.safeguard(
    reference,
    moderate,
    local=True
)

severe = reference.copy()

severe[3564, 2] += 0.100

fallback = gate.safeguard(
    reference,
    severe,
    local=True
)

invalid = reference.copy()

invalid[3564, 0] = np.nan

nan_result = gate.safeguard(
    reference,
    invalid,
    local=True
)

collapsed = reference.copy()

face = model.faces[0]

collapsed[face[1]] = collapsed[face[0]]

collapsed[face[2]] = collapsed[face[0]]

collapsed_report = gate.inspect(
    reference,
    collapsed,
    local=True
)

checks = {
    "neutral_mesh_valid":
        neutral["passed"],

    "fitting_output_safe":
        fitting_safe.accepted,

    "fitting_topology_preserved":
        fitting_safe.vertices.shape == (5023, 3),

    "refinement_accepted":
        refinement.accepted,

    "full_refinement_preserved":
        refinement.refinement_factor == 1.0,

    "moderate_deformation_attenuated":
        0 < attenuated.refinement_factor < 1,

    "attenuated_mesh_valid":
        attenuated.report["final"]["passed"],

    "severe_deformation_rejected":
        not fallback.accepted,

    "fallback_geometry_preserved":
        np.array_equal(
            fallback.vertices,
            reference
        ),

    "nan_geometry_rejected":
        not nan_result.accepted,

    "collapsed_triangle_detected":
        collapsed_report["degenerate_faces"] > 0,

    "collapsed_mesh_rejected":
        not collapsed_report["passed"],

    "final_vertices_finite":
        np.isfinite(
            refinement.vertices
        ).all()
}

print("=" * 70)
print("MESH QUALITY GATE TEST")
print("=" * 70)

print("\n=== NEUTRAL MESH ===")
print(neutral)

print("\n=== FITTED MESH ===")
print(fitting)

for name, result in [
    ("SAFE FITTING", fitting_safe),
    ("LOCAL REFINEMENT", refinement),
    ("MODERATE DEFORMATION", attenuated),
    ("SEVERE DEFORMATION", fallback),
    ("NON-FINITE GEOMETRY", nan_result)
]:

    print("\n===", name, "===")

    print("ACCEPTED:", result.accepted)

    print(
        "REFINEMENT FACTOR:",
        result.refinement_factor
    )

    print(
        "STATUS:",
        result.report["status"]
    )

    print(
        "FINAL QUALITY:",
        result.report["final"]
    )

print("\n=== VALIDATION ===")

for name, passed in checks.items():

    print(
        name, ":",
        "PASS" if passed else "FAIL"
    )

out = ROOT / "results/flame/54_mesh_quality"

out.mkdir(
    parents=True,
    exist_ok=True
)

report = {
    "neutral": neutral,
    "fitting": fitting,
    "safe_fitting": fitting_safe.report,
    "refinement": refinement.report,
    "attenuated": attenuated.report,
    "fallback": fallback.report,
    "nan_result": nan_result.report,
    "collapsed": collapsed_report,
    "checks": {
        k: bool(v)
        for k, v in checks.items()
    }
}

(out / "54_quality_report.json").write_text(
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

print("REPORT:", out / "54_quality_report.json")

print("=" * 70)

if not all(checks.values()):
    raise SystemExit(1)
