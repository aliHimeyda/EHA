"""Gerçek fotoğraflarla ``VggtOmegaService`` çalıştırır, Hüsna ile ortak kontrol çıktıları üretir.

Sözleşme 8. bölüm, test #2 (Emirhan + Hüsna): maske ve 7 noktayı orijinal fotoğraflara geri çizer,
ayrıca ön görünümün yüz noktalarını diğer görünümlere izdüşürür.

Çalıştırma (Windows host, repo kökünde):
    .venv\\Scripts\\python.exe tools\\reconstruction\\run_vggt_bundle.py --front on.jpg --right-45 sag.jpg --left-45 sol.jpg --out out\\deneme

Çıktılar: bundle.npz (Hüsna için tüm alanlar), overlay_<slot>.jpg, face_points.ply, diagnostics.json
"""

from __future__ import annotations

import argparse
import json
import logging
import mimetypes
import sys
import uuid
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo kökü

from backend.contracts import LANDMARK_NAMES, CaptureSet, MediaFile, PipelineError, VggtBundle  # noqa: E402
from backend.reconstruction import geometry, preprocess  # noqa: E402
from backend.reconstruction.config import ReconstructionConfig  # noqa: E402
from backend.reconstruction.service import VggtOmegaService  # noqa: E402

SLOT_ARGS = ("front", "right_45", "left_45", "right_90", "left_90")
COLORS = [(255, 0, 0), (0, 200, 0), (0, 120, 255), (255, 200, 0), (255, 0, 255), (0, 255, 255), (255, 128, 0)]


def media_file(path: Path) -> MediaFile:
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return MediaFile(data=path.read_bytes(), content_type=content_type)


def save_bundle(bundle: VggtBundle, path: Path) -> None:
    arrays: dict[str, np.ndarray] = {"reconstruction_id": np.array(bundle.reconstruction_id)}
    for i, view in enumerate(bundle.views):
        for name, value in vars(view).items():
            arrays[f"view{i}_{name}"] = np.array(value if value is not None else -1)
    np.savez_compressed(path, **arrays)


def draw_overlay(bundle: VggtBundle, out_dir: Path) -> None:
    front = bundle.views[0]
    front_points = front.world_points[front.face_mask]
    stride = max(1, len(front_points) // 4000)
    front_points = front_points[::stride]

    for view in bundle.views:
        image = cv2.cvtColor(view.original_rgb, cv2.COLOR_RGB2BGR).copy()
        model_to_original = np.linalg.inv(view.original_to_model_px.astype(np.float64))
        thickness = max(2, image.shape[1] // 400)

        # 1) yüz maskesinin konturu (model → orijinal)
        contours, _ = cv2.findContours(view.face_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            pts = preprocess.apply_homogeneous(model_to_original, contour[:, 0, :].astype(np.float32))
            cv2.polylines(image, [np.round(pts).astype(np.int32)], True, (0, 255, 0), thickness)

        # 2) ön görünümün 3B yüz noktaları bu görünüme izdüşürülür (kamera tutarlılığı)
        pixels, z = geometry.project_points(front_points, view.camera_k, view.world_to_camera)
        ok = np.isfinite(pixels).all(axis=1)
        original = preprocess.apply_homogeneous(model_to_original, pixels[ok].astype(np.float32))
        for x, y in np.round(original).astype(int)[::3]:
            if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
                cv2.circle(image, (int(x), int(y)), max(1, thickness // 2), (255, 255, 0), -1)

        # 3) sözleşmedeki 7 nokta
        landmarks = preprocess.apply_homogeneous(model_to_original, view.landmarks_px)
        for k, ((x, y), valid) in enumerate(zip(landmarks, view.landmark_valid)):
            if not valid:
                continue
            cv2.circle(image, (int(round(x)), int(round(y))), thickness * 3, COLORS[k][::-1], -1)
            cv2.putText(image, LANDMARK_NAMES[k], (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        thickness * 0.35, COLORS[k][::-1], max(1, thickness // 2))
        cv2.imwrite(str(out_dir / f"overlay_{view.slot}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 90])


def save_ply(bundle: VggtBundle, path: Path) -> None:
    points, colors = [], []
    for view in bundle.views:
        model_to_original = np.linalg.inv(view.original_to_model_px.astype(np.float64))
        ys, xs = np.nonzero(view.face_mask)
        original = preprocess.apply_homogeneous(model_to_original, np.stack([xs, ys], axis=1).astype(np.float32))
        ox = np.clip(np.round(original[:, 0]).astype(int), 0, view.original_rgb.shape[1] - 1)
        oy = np.clip(np.round(original[:, 1]).astype(int), 0, view.original_rgb.shape[0] - 1)
        points.append(view.world_points[ys, xs])
        colors.append(view.original_rgb[oy, ox])
    points_all = np.concatenate(points)
    colors_all = np.concatenate(colors)
    with open(path, "w", encoding="ascii") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(points_all)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for (x, y, z), (r, g, b) in zip(points_all, colors_all):
            handle.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    for slot in SLOT_ARGS:
        parser.add_argument(f"--{slot.replace('_', '-')}", type=Path, required=slot in ("front", "right_45", "left_45"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--background", choices=["white", "keep"], default="white")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    photos = {slot: media_file(getattr(args, slot)) for slot in SLOT_ARGS if getattr(args, slot) is not None}
    capture = CaptureSet(reconstruction_id=str(uuid.uuid4()), photos=photos)
    service = VggtOmegaService(ReconstructionConfig(background_mode=args.background))
    args.out.mkdir(parents=True, exist_ok=True)

    try:
        bundle = service.reconstruct(capture)
    except PipelineError as error:
        print(json.dumps({"error": {"code": error.code, "message": error.message, "field": error.field}},
                         ensure_ascii=False, indent=2))
        print(json.dumps(vars(service.last_diagnostics), ensure_ascii=False, indent=2, default=str))
        return 1

    save_bundle(bundle, args.out / "bundle.npz")
    draw_overlay(bundle, args.out)
    save_ply(bundle, args.out / "face_points.ply")
    diagnostics = vars(service.last_diagnostics)
    (args.out / "diagnostics.json").write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2, default=str),
                                               encoding="utf-8")
    print(json.dumps(diagnostics, ensure_ascii=False, indent=2, default=str))
    print(f"Çıktılar: {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
