"""Görünümler arası geometri tutarlılığı deneyi: kırpma kipleri x sonradan düzeltmeler.

Ölçüt: ön yüz noktaları diğer görünüme izdüşürülür; aynı pikseldeki görünüm noktasıyla 3B fark,
ön yüz bulutunun çapına (p5–p95) bölünerek % verilir. Küçük = daha tutarlı.

Çalıştırma: .venv\\Scripts\\python.exe tools\\reconstruction\\check_view_consistency.py --dir <foto_klasoru>
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo kökü
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend.contracts import CaptureSet, PipelineError  # noqa: E402
from backend.reconstruction import alignment  # noqa: E402
from backend.reconstruction.config import ReconstructionConfig  # noqa: E402
from backend.reconstruction.face_analysis import MediaPipeFaceAnalyzer, MediaPipeHeadSegmenter  # noqa: E402
from backend.reconstruction.service import VggtOmegaService  # noqa: E402
from backend.reconstruction.vggt_omega_runner import VggtOmegaRunner  # noqa: E402
from make_head_viewer import find_photos  # noqa: E402


def gaps(bundle) -> dict[str, float]:
    front = bundle.views[0]
    pts = front.world_points[front.face_mask]
    diameter = float(np.linalg.norm(np.percentile(pts, 95, 0) - np.percentile(pts, 5, 0)))
    out = {}
    for view in bundle.views[1:]:
        target, source = alignment.projected_pairs(front, view)
        out[view.slot] = (float(np.median(np.linalg.norm(source - target, axis=1)) / diameter * 100)
                          if len(source) >= 50 else float("nan"))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--modes", default="head,shared_center,full")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    config = ReconstructionConfig()
    runner = VggtOmegaRunner(config.checkpoint_path)
    faces = MediaPipeFaceAnalyzer(config.face_landmarker_path)
    segmenter = MediaPipeHeadSegmenter(config.head_segmenter_path)
    photos = find_photos(args.dir)
    report = {}
    for mode in args.modes.split(","):
        service = VggtOmegaService(ReconstructionConfig(crop_mode=mode, view_alignment="none"), face_analyzer=faces,
                                   head_segmenter=segmenter, runner=runner)
        try:
            bundle = service.reconstruct(CaptureSet(str(uuid.uuid4()), photos))
        except PipelineError as error:
            print(f"\n== crop_mode={mode}: {error.code} {error.field} {error.message}")
            report[mode] = {"error": error.code}
            continue
        diag = service.last_diagnostics
        focals = [alignment.original_focal_px(v) for v in bundle.views]
        variants = {
            "ham": gaps(bundle),
            "ortak_odak": gaps(alignment.shared_focal(bundle)),
            "sim3": gaps(alignment.register_to_front(bundle)),
            "ortak_odak+sim3": gaps(alignment.register_to_front(alignment.shared_focal(bundle))),
            "servis_sim3": gaps(alignment.register_to_front(
                bundle, max_scale_change=config.alignment_max_scale_change,
                max_rotation_deg=config.alignment_max_rotation_deg)),
        }
        print(f"\n== crop_mode={mode}  model {diag.model_hw}  {diag.inference_ms:.0f} ms ==")
        print("odak (orijinal px): " + ", ".join(f"{v.slot}={f:.0f}" for v, f in zip(bundle.views, focals))
              + f"   (yayılım ±{(max(focals) - min(focals)) / 2 / np.mean(focals) * 100:.0f}%)")
        print("kamera açısı: " + ", ".join(f"{s}={d.get('rotation_from_front_deg', 0)}" for s, d in diag.per_view.items()))
        print("yüz güveni:  " + ", ".join(f"{s}={d['face_conf_median']}" for s, d in diag.per_view.items()))
        for name, values in variants.items():
            print(f"  3B fark % [{name:16s}] " + "  ".join(f"{k}={v:5.1f}" for k, v in values.items())
                  + f"   ort={np.nanmean(list(values.values())):5.1f}")
        report[mode] = {"focals": focals, "gaps": variants,
                        "rotation": {s: d.get("rotation_from_front_deg") for s, d in diag.per_view.items()}}
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
