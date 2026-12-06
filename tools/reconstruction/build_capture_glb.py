"""Build a local, inspectable GLB from one person's five views and optional below.png.

No upload, no remapping of another person's geometry, and no overwrite of prior runs.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict, replace
import gc
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
import trimesh
import torch
from backend.contracts import CaptureSet
from backend.reconstruction.config import ReconstructionConfig
from backend.reconstruction.service import VggtOmegaService
from backend.reconstruction.face_analysis import MediaPipeFaceAnalyzer, MediaPipeHeadSegmenter
from backend.reconstruction.fusion import fuse_head, FusionConfig
from backend.reconstruction.head_surface import complete_head
from backend.reconstruction.nose_relief import refine_nose
from backend.reconstruction.nose_silhouette import face_frame
from backend.reconstruction.nose_underside import blend_under_nose_texture
from backend.head_builder.builder import HeadBuilder
from backend.head_builder.config import HeadBuilderConfig
from tools.reconstruction.make_head_viewer import find_photos, viewer_transform
from tools.reconstruction.compare_flame_v12 import geometry_report, save_json, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse", type=Path, help="Trusted local bundle pickle; no inference is repeated")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    report = {"status": "running", "photos": str(args.photos.resolve()),
              "photo_sha256": {p.name: digest(p) for p in sorted(args.photos.glob("*.png"))},
              "limitations": ["posterior head is inferred", "no measured physical scale",
                              "hair and beard are captured outer surfaces, not individual strands",
                              "eye appearance in dense output is captured surface texture"]}
    segmenter = analyzer = None
    try:
        if args.reuse:
            with args.reuse.open("rb") as stream:
                bundle = pickle.load(stream)
            images = np.load(args.reuse.parent / "model_images.npy")
        else:
            config = ReconstructionConfig(checkpoint_path=ROOT / "models/vggt_omega_1b_512.pt")
            print("Loading VGGT on local GPU", flush=True)
            service = VggtOmegaService(config, flame_compatible_landmarks=True)
            bundle = service.reconstruct(CaptureSet(str(uuid.uuid4()), find_photos(args.photos)))
            images = service.last_model_images.copy()
            save_json(args.output / "vggt_diagnostics.json", asdict(service.last_diagnostics))
            report["checkpoint_sha256"] = digest(config.checkpoint_path)
            service._faces.close()
            service._segmenter.close()
            del service
            gc.collect()
            torch.cuda.empty_cache()
        with (args.output / "vggt_bundle.pkl").open("wb") as stream:
            pickle.dump(bundle, stream, protocol=pickle.HIGHEST_PROTOCOL)
        np.save(args.output / "model_images.npy", images)
        segmenter = MediaPipeHeadSegmenter(ROOT / "models/selfie_multiclass_256x256.tflite")
        analyzer = MediaPipeFaceAnalyzer(ROOT / "models/face_landmarker.task")
        print("Building FLAME and texture", flush=True)
        workspace = ROOT.parent
        config = HeadBuilderConfig(
            model_path=workspace / "models/flame/FLAME2023Open/flame2023_Open.pkl",
            embedding_path=workspace / "models/flame/mediapipe_landmark_embedding/mediapipe_landmark_embedding.npz",
            uv_atlas_path=workspace / "results/flame/28_uv_atlas/flame_uv_atlas.npz",
            v12_nose_enabled=True,
        )
        try:
            result = HeadBuilder(config, segment_categories=segmenter.segment_categories).build_with_report(bundle)
            (args.output / "EHA_Person02_FLAME.glb").write_bytes(result.glb_bytes)
            save_json(args.output / "flame_report.json", result.report)
            report["flame"] = {"success": True, "v12_nose": result.report["v12_nose_refinement"]}
            report["primary_glb"] = str(args.output / "EHA_Person02_FLAME.glb")
        except Exception as exc:
            report["flame"] = {"success": False, "error": f"{type(exc).__name__}: {exc}"}
            print("FLAME could not pass guards:", exc, flush=True)
        print("Building captured head surface", flush=True)
        fused = fuse_head(bundle, images, FusionConfig(poisson_threads=1))
        report["dense_before_completion"] = geometry_report(fused.mesh_vertices, fused.mesh_faces)
        fused = complete_head(fused, bundle, poisson_threads=1)
        vertices, faces, colors = fused.mesh_vertices, fused.mesh_faces, fused.mesh_colors
        _, proposed, nose = refine_nose(fused, bundle, segmenter.segment_categories, bridge_only=True)
        profiles = nose.get("profiles", {})
        accepted = nose["applied"] and len(profiles) == 2 and all(
            p.get("rows", 0) >= 12 and "before" in p and "after" in p and all(
                np.isfinite(p["after"][key]) and p["after"][key] <= p["before"][key]
                for key in ("mean_pct", "p95_pct")) for p in profiles.values())
        if accepted:
            vertices = proposed
        report["dense_nose"] = {**nose, "accepted": bool(accepted)}
        front = next(v for v in bundle.views if v.slot == "front")
        frame = face_frame(front)
        below_path = args.photos / "below.png"
        if below_path.exists() and frame is not None:
            below = np.array(Image.open(below_path).convert("RGB"))
            colors, report["below_texture"] = blend_under_nose_texture(
                vertices, faces, colors, front, analyzer.analyze(front.original_rgb),
                below, analyzer.analyze(below), frame)
        transform = viewer_transform(bundle, fused.points)
        mesh = trimesh.Trimesh(transform(vertices), faces, vertex_colors=colors, process=False)
        mesh.metadata.update(subject="person_02", scale_source="normalized_display_only",
                             unseen_surface="inferred", anatomical_ground_truth=False,
                             role="diagnostic captured surface; not a full FLAME head")
        path = args.output / "EHA_Person02_Captured.glb"
        path.write_bytes(trimesh.exchange.gltf.export_glb(trimesh.Scene(mesh), include_normals=True))
        report["dense_final"] = geometry_report(mesh.vertices, mesh.faces)
        report["head_completion"] = fused.stats.get("head_completion")
        report["captured_glb"] = {"path": str(path), "sha256": digest(path), "diagnostic_only": True}
        # Retain the exact unnormalized surface for later texture baking/registration.
        np.savez_compressed(args.output / "surface_world.npz", vertices=vertices, faces=faces, colors=colors)
        report["status"] = "success" if report["flame"]["success"] else "diagnostic_only"
        print("GLB saved:", path, flush=True)
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if segmenter is not None:
            segmenter.close()
        if analyzer is not None:
            analyzer.close()
        report["seconds"] = time.perf_counter()-started
        save_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
