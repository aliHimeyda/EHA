"""Reproducible local A/B run; never overwrites an existing experiment.

The bundle is a trusted local pickle created by this project, not an upload API.
V12 changes postprocessing; reusing the same inference bundle is intentional.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import pickle
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import trimesh

from backend.head_builder.builder import HeadBuilder
from backend.head_builder.config import HeadBuilderConfig
from backend.reconstruction.face_analysis import MediaPipeHeadSegmenter
from backend.reconstruction.fusion import fuse_head, FusionConfig
from backend.reconstruction.head_surface import complete_head
from backend.reconstruction.nose_relief import refine_nose


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=json_value), encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def geometry_report(vertices, faces):
    vertices, faces = np.asarray(vertices), np.asarray(faces, dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return {"vertices": len(vertices), "faces": len(faces), "finite_vertices": bool(np.isfinite(vertices).all()),
            "open_edges": int((counts == 1).sum()), "nonmanifold_edges": int((counts > 2).sum()),
            "degenerate_faces": int((mesh.area_faces <= 1e-14).sum()),
            "winding_consistent": bool(mesh.is_winding_consistent), "watertight": bool(mesh.is_watertight),
            "bounds": mesh.bounds.tolist(), "self_intersections": "not evaluated"}


def load_mesh(path):
    scene = trimesh.load(path, force="scene", process=False)
    # Preserve geometry and UV indices exactly as exported.
    return next(iter(scene.geometry.values()))


def dense_run(bundle, segmenter, output):
    import open3d as o3d
    o3d.utility.random.seed(0)
    images = []
    for view in bundle.views:
        h, w = view.face_mask.shape
        rgb = cv2.warpPerspective(view.original_rgb, view.original_to_model_px, (w, h),
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        cats = segmenter.segment_categories(view.original_rgb)
        head = cv2.warpPerspective(np.isin(cats, [1, 2, 3, 5]).astype(np.uint8), view.original_to_model_px,
                                   (w, h), flags=cv2.INTER_NEAREST).astype(bool)
        rgb[~head] = 255
        images.append(rgb)
    fusion_config = FusionConfig(poisson_threads=1)
    fused = fuse_head(bundle, np.stack(images), fusion_config)
    if fused.mesh_vertices is None or fused.mesh_faces is None or not len(fused.mesh_faces):
        raise ValueError("Dense fusion produced no mesh")
    base = trimesh.Trimesh(fused.mesh_vertices.copy(), fused.mesh_faces.copy(),
                           vertex_colors=fused.mesh_colors.copy(), process=False)
    (output / "dense_v3.glb").write_bytes(base.export(file_type="glb"))
    before = geometry_report(fused.mesh_vertices, fused.mesh_faces)
    completed = complete_head(fused, bundle, poisson_threads=1)
    _, vertices, nose = refine_nose(completed, bundle, segmenter.segment_categories, bridge_only=True)
    if nose["applied"]:
        profiles = nose.get("profiles", {})
        acceptable = len(profiles) == 2 and all(
            m.get("rows", 0) >= 12 and "before" in m and "after" in m
            and all(np.isfinite(m["after"][key]) and m["after"][key] <= m["before"][key]
                    for key in ("mean_pct", "p95_pct")) for m in profiles.values()
        )
        if not acceptable:
            vertices = completed.mesh_vertices
            nose = {**nose, "candidate_applied": True, "applied": False,
                    "reason": "bilateral_profile_metrics_regressed; kept pre-nose surface"}
    mesh = trimesh.Trimesh(vertices, completed.mesh_faces, vertex_colors=completed.mesh_colors, process=False)
    mesh.metadata.update(surface_scope="observed outer hair/skin surface plus inferred completion",
                         anatomical_ground_truth=False, scale_source="unscaled_vggt_world")
    (output / "dense_v12.glb").write_bytes(mesh.export(file_type="glb"))
    after = geometry_report(vertices, completed.mesh_faces)
    from tools.reconstruction.make_head_viewer import viewer_transform, write_html
    from backend.reconstruction.fusion import sample_surface
    transform = viewer_transform(bundle, fused.points)
    for label, v, f, c in (("v3", fused.mesh_vertices, fused.mesh_faces, fused.mesh_colors),
                           ("v12", vertices, completed.mesh_faces, completed.mesh_colors)):
        points, colors, ids = sample_surface(v, f, c, fused.points, fused.view_ids, 80000)
        write_html(output / f"dense_{label}.html", bundle.reconstruction_id, transform(points), colors, ids,
                   [view.slot for view in bundle.views], (transform(v), f, c), label)
    write_dense_comparison(bundle, transform, fused, mesh, output)
    return {"v3": before, "v12": after,
            "fusion": fused.stats, "head_completion": completed.stats.get("head_completion"), "nose": nose,
            "fusion_config": asdict(fusion_config), "completion_poisson_threads": 1,
            "quality": {"nonmanifold_regression": after["nonmanifold_edges"] > before["nonmanifold_edges"],
                        "closed_manifold": after["watertight"] and after["nonmanifold_edges"] == 0,
                        "production_approved": False},
            "model_images": "recreated identically for both arms from saved original images and segmentation",
            "limitations": ["dense meshes are separate diagnostics, not rig-compatible FLAME replacements",
                            "completion is inferred; no measured posterior skull anatomy",
                            "beard has no separate semantic class; no strand-level hair geometry",
                            "no underside photo was supplied; nostril geometry is not validated"]}


def write_dense_comparison(bundle, transform, fused, candidate, output):
    """Shared orthographic preview, decimated for plotting only; exports retain full detail."""
    import open3d as o3d
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from backend.reconstruction.nose_silhouette import face_frame

    frame = face_frame(next(v for v in bundle.views if v.slot == "front"))
    nose = transform(frame.to_world(frame.tip[None]))[0]
    base = trimesh.Trimesh(fused.mesh_vertices, fused.mesh_faces, vertex_colors=fused.mesh_colors, process=False)
    ref = transform(fused.points)
    low, high = np.quantile(ref, [0.005, 0.995], axis=0)
    fig, axes = plt.subplots(2, 3, figsize=(13, 9), facecolor="#eceef1")
    for row, source in enumerate([base, candidate]):
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(transform(source.vertices)),
                                        o3d.utility.Vector3iVector(source.faces))
        mesh.vertex_colors = o3d.utility.Vector3dVector(source.visual.vertex_colors[:, :3]/255.0)
        mesh = mesh.simplify_quadric_decimation(50000)
        v, f, c = np.asarray(mesh.vertices), np.asarray(mesh.triangles), np.asarray(mesh.vertex_colors)
        tri = v[f]
        colors = c[f].mean(axis=1)
        for col, (horizontal, depth) in enumerate([(0, 2), (2, 0), (2, 0)]):
            order = np.argsort(tri[:, :, depth].mean(axis=1))
            axes[row, col].add_collection(PolyCollection(tri[order][:, :, [horizontal, 1]],
                                                         facecolors=colors[order], edgecolors="none"))
            if col == 2:
                axes[row, col].set(xlim=(nose[2]-.20, nose[2]+.10), ylim=(nose[1]-.17, nose[1]+.26))
            else:
                axes[row, col].set(xlim=(low[horizontal]-.06, high[horizontal]+.06),
                                   ylim=(low[1]-.06, high[1]+.06))
            axes[row, col].set_aspect("equal")
            axes[row, col].axis("off")
            axes[row, col].set_title(("V3 dense" if row == 0 else "V12 dense + topology cleanup") +
                                     (" / front", " / profile", " / nose")[col])
    fig.suptitle("Shared cameras; simplified preview only. Unseen rear head is inferred.")
    fig.tight_layout()
    fig.savefig(output / "dense_comparison.png", dpi=140)
    plt.close(fig)


def write_comparison(output, report):
    # Small shared-camera preview; image quality here is not an accuracy metric.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    meshes = [load_mesh(output / arm / "head.glb") for arm in ("baseline", "v12")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 9), facecolor="#eceef1")
    for row, mesh in enumerate(meshes):
        v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
        tri = v[f]
        color = np.full((len(f), 3), 0.68)
        if hasattr(mesh.visual, "uv") and mesh.visual.uv is not None:
            image = mesh.visual.material.baseColorTexture
            if image is None:
                image = getattr(mesh.visual.material, "image", None)
            if image is not None:
                tex = np.asarray(image.convert("RGB"))
                uv = mesh.visual.uv[f].mean(axis=1)
                x = np.clip(np.rint(uv[:, 0]*(tex.shape[1]-1)).astype(int), 0, tex.shape[1]-1)
                y = np.clip(np.rint((1-uv[:, 1])*(tex.shape[0]-1)).astype(int), 0, tex.shape[0]-1)
                color = tex[y, x]/255.0
        for col, (horizontal, depth, limits) in enumerate([(0, 2, (-0.12, 0.12, -0.16, 0.15)),
                                                           (2, 0, (-0.10, 0.12, -0.16, 0.15)),
                                                           (2, 0, (0.025, 0.09, -0.035, 0.065))]):
            order = np.argsort(tri[:, :, depth].mean(axis=1))
            polygons = tri[:, :, [horizontal, 1]][order]
            axes[row, col].add_collection(PolyCollection(polygons, facecolors=color[order], edgecolors="none"))
            axes[row, col].set(xlim=limits[:2], ylim=limits[2:], aspect="equal")
            axes[row, col].axis("off")
            axes[row, col].set_title(("Baseline" if row == 0 else "V12 + FLAME") +
                                      (" / front", " / profile", " / nose detail")[col])
    fig.suptitle("Same bundle, FLAME model, texture resolution and preview cameras")
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=ROOT.parent)
    parser.add_argument("--approved", type=Path)
    parser.add_argument("--dense", action="store_true", help="Also evaluate V12 head completion in VGGT world units")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    report = {"status": "running", "date_utc": datetime.now(timezone.utc).isoformat(),
              "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "baseline_commit": "5219b0b", "v12_upstream_commit": "06e92b8",
              "bundle": str(args.bundle.resolve()), "bundle_sha256": digest(args.bundle),
              "metric_scope": "input consistency; no anatomical ground-truth or physical scale reference",
              "vggt_inference_recomputed": False,
              "vggt_weight_provenance": "not recorded in legacy bundle; bundle hash identifies shared inference input",
              "versions": {n: importlib.metadata.version(n) for n in
                           ("numpy", "scipy", "torch", "mediapipe", "open3d", "trimesh")},
              "code_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT / "backend").rglob("*.py"))}}
    if args.approved:
        report["approved"] = {"path": str(args.approved.resolve()), "sha256_before": digest(args.approved)}
    segmenter = None
    try:
        with args.bundle.open("rb") as stream:
            bundle = pickle.load(stream)
        config = HeadBuilderConfig(
            model_path=args.workspace / "models/flame/FLAME2023Open/flame2023_Open.pkl",
            embedding_path=args.workspace / "models/flame/mediapipe_landmark_embedding/mediapipe_landmark_embedding.npz",
            uv_atlas_path=args.workspace / "results/flame/28_uv_atlas/flame_uv_atlas.npz")
        report["config"] = asdict(config)
        report["asset_sha256"] = {key: digest(path) for key, path in
                                 (("flame", config.model_path), ("embedding", config.embedding_path),
                                  ("uv_atlas", config.uv_atlas_path))}
        segmenter = MediaPipeHeadSegmenter(ROOT / "models/selfie_multiclass_256x256.tflite")
        report["segmenter_sha256"] = digest(ROOT / "models/selfie_multiclass_256x256.tflite")
        from dataclasses import replace
        for arm in ("baseline", "v12"):
            directory = args.output / arm
            directory.mkdir()
            builder = HeadBuilder(replace(config, v12_nose_enabled=arm == "v12"),
                                  segment_categories=segmenter.segment_categories)
            result = builder.build_with_report(bundle)
            path = directory / "head.glb"
            path.write_bytes(result.glb_bytes)
            save_json(directory / "diagnostics.json", result.report)
            mesh = load_mesh(path)
            # GLB duplicates seam vertices; weld a copy for topology checks.
            topology = mesh.copy()
            topology.merge_vertices(merge_tex=True, merge_norm=True)
            report[arm] = {"sha256": digest(path), "geometry": geometry_report(topology.vertices, topology.faces),
                           "build_seconds": result.report["build_seconds"],
                           "fitting": result.report["fitting"]["final"],
                           "final_geometry_metrics": result.report["final_geometry_metrics"],
                           "accepted_views": result.report["fitting"]["accepted_views"],
                           "v12_nose": result.report["v12_nose_refinement"]}
        if args.dense:
            report["dense_surface"] = dense_run(bundle, segmenter, args.output)
        baseline, candidate = load_mesh(args.output / "baseline/head.glb"), load_mesh(args.output / "v12/head.glb")
        displacement = np.linalg.norm(candidate.vertices - baseline.vertices, axis=1)
        report["comparison"] = {"changed_render_vertices": int((displacement > 0).sum()),
                                "max_displacement_nominal_mm": float(displacement.max()*1000),
                                "same_faces": bool(np.array_equal(baseline.faces, candidate.faces)),
                                "same_uv": bool(np.array_equal(baseline.visual.uv, candidate.visual.uv)),
                                "anatomical_accuracy": "not established; requires independent reference capture"}
        write_comparison(args.output, report)
        report["status"] = "success"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if segmenter is not None:
            segmenter.close()
        report["elapsed_seconds"] = time.perf_counter() - start
        report["bundle_unchanged"] = digest(args.bundle) == report["bundle_sha256"]
        if args.approved:
            report["approved"]["sha256_after"] = digest(args.approved)
            report["approved"]["unchanged"] = report["approved"]["sha256_before"] == report["approved"]["sha256_after"]
        save_json(args.output / "comparison.json", report)
        print(json.dumps({k: report.get(k) for k in ("status", "error", "elapsed_seconds", "comparison")},
                         default=json_value, indent=2))


if __name__ == "__main__":
    main()
