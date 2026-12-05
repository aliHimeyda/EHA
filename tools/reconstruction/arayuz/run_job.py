"""Yerel arayüz için tek bir fotoğraf oturumunu işler."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "reconstruction"))

import numpy as np
from PIL import Image

from backend.contracts import CaptureSet, MediaFile, PipelineError
from backend.reconstruction.config import ReconstructionConfig
from backend.reconstruction.fusion import fuse_head, sample_surface
from backend.reconstruction.image_io import decode_photo
from backend.reconstruction.nose_relief import refine_nose
from backend.reconstruction.nose_silhouette import face_frame
from backend.reconstruction.service import VggtOmegaService
import make_head_viewer as viewer

VERSIONS = ('v3', 'v10', 'v11', 'v12')


def run(version, photo_dir, out_dir, result):
    if version not in VERSIONS:
        raise ValueError("Bu sürüm dalda bulunmuyor")
    service = VggtOmegaService(ReconstructionConfig())
    capture = CaptureSet(str(uuid.uuid4()), viewer.find_photos(photo_dir))
    bundle = service.reconstruct(capture)
    images = service.last_model_images
    fused = fuse_head(bundle, images)
    if version == "v12":
        from backend.reconstruction.head_surface import complete_head

        fused = complete_head(fused, bundle)
        result["head_completion"] = fused.stats["head_completion"]
    transform = viewer.viewer_transform(bundle, fused.points)
    positions, colors, view_ids = fused.points, fused.colors, fused.view_ids
    vertices, mesh_colors = fused.mesh_vertices, fused.mesh_colors
    nose_focus = None
    messages = []
    if version != "v3" and vertices is not None and len(fused.mesh_faces):
        _, vertices, relief = refine_nose(
            fused, bundle, service._segmenter.segment_categories, detail=version == "v10", bridge_only=version != "v10",
        )
        result["nose_relief"] = relief
        if not relief["applied"]:
            messages.append(relief.get("reason", "Profil düzeltmesi uygulanmadı"))
        front_view = bundle.views[0]
        frame = face_frame(front_view)
        if frame is not None and np.isfinite(frame.rot).all() and frame.interocular > 0:
            if version == "v10":
                from backend.reconstruction.nose_underside import center_tip

                vertices, result["nose_center"] = center_tip(vertices, frame, front_view)
            nose_focus = transform(frame.to_world(frame.tip[None]))[0].tolist()
            below = next((photo for photo in photo_dir.iterdir()
                          if photo.stem == "below" and photo.suffix.lower() in viewer.CONTENT_TYPES), None)
            if below is not None:
                underside = decode_photo(MediaFile(below.read_bytes(), viewer.CONTENT_TYPES[below.suffix.lower()]), "below")
                context = (front_view, service._faces.analyze(front_view.original_rgb),
                           underside, service._faces.analyze(underside), frame)
                if version == "v10":
                    from backend.reconstruction.nose_underside import shape_nostrils

                    vertices, mesh_colors, result["nostrils"] = shape_nostrils(
                        vertices, fused.mesh_faces, mesh_colors, *context,
                    )
                else:
                    from backend.reconstruction.nose_underside import blend_under_nose_texture

                    mesh_colors, result["nostrils"] = blend_under_nose_texture(
                        vertices, fused.mesh_faces, mesh_colors, *context,
                    )
                if not result["nostrils"]["applied"]:
                    messages.append(result["nostrils"]["reason"])
        positions, colors, view_ids = sample_surface(
            vertices, fused.mesh_faces, mesh_colors, fused.points, fused.view_ids, max(len(fused.points), 320_000),
        )
        result["point_source"] = "mesh"
    completion = result.get("head_completion")
    if completion is not None and not completion["applied"]:
        messages.append(completion["reason"])
    mesh = (transform(vertices), fused.mesh_faces, mesh_colors) if vertices is not None and len(fused.mesh_faces) else None
    slots = [view.slot for view in bundle.views]
    viewer.write_html(out_dir / "head_360.html", bundle.reconstruction_id, transform(positions), colors,
                      view_ids, slots, mesh, version, nose_focus=nose_focus)
    Image.fromarray(np.concatenate(list(images), axis=1)).save(out_dir / "model_inputs.jpg")
    result.update(ok=True, message=" · ".join(messages) or "Tamamlandı", views=slots)


def main():
    version, photo_dir, out_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {"version": version, "ok": False}
    started = time.perf_counter()
    try:
        run(version, photo_dir, out_dir, result)
    except PipelineError as error:
        result.update(message=error.message, code=error.code, field=error.field)
    except Exception as error:
        result["message"] = str(error)
    finally:
        result["seconds"] = round(time.perf_counter() - started, 1)
        (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
