"""TypeScript dogrulama testleri icin fixture'lar uretir.

Kullanim:
    python make_fixtures.py <flame2023_open.npz> <mirror_map.json> <cikti_klasoru> [kafa_sayisi=30 | minimal]

"minimal": repoya giren kucuk fixture; sadece kafa 0 ve 1 (sablon, simetrize sablon). Render mesh'i
(dikis, sira) tam fixture ile birebir aynidir; rastgele sayilar kafalardan once cekilir.

Render mesh'i sozlesmedeki GLB'yi taklit eder:
  * Goz kureleri cikarilir (sozlesme: goz ayri dugumde olabilir).
  * Bir "UV dikisi" benzetilir: secilen sablon koseleri (burun bolgesindekiler dahil)
    ikinci bir render kopyasina sahip olur; dikisin bir tarafindaki ucgenler kopyayi kullanir.
  * Render kose sirasi karistirilir (ihracattaki yeniden siralama).
Kafalar (metre, Float32):
  0: orijinal sablon, 1: simetrize sablon, 2: x'te +1.5 mm kaydirilmis sablon,
  3..: rastgele FLAME kimlikleri (ilk 100 sekil bileseni ~ N(0,1), +-2.5 ile sinirli, tohum 1234).
Dosyalar: manifest.json, render_to_template.u32, triangles.u32, mirror_map.u32, heads.f32
"""
import json
import sys
from pathlib import Path

import numpy as np


def main(argv):
    if len(argv) < 4:
        print(__doc__)
        return 2
    d = np.load(argv[1])
    mirror = np.array(json.loads(Path(argv[2]).read_text()), dtype=np.int64)
    out = Path(argv[3]); out.mkdir(parents=True, exist_ok=True)
    minimal = len(argv) > 4 and argv[4] == "minimal"
    n_random = 0 if minimal else (int(argv[4]) if len(argv) > 4 else 30)
    rng = np.random.default_rng(1234)

    V = d["v_template"]
    F = d["faces"].astype(np.int64)
    S = d["shapedirs"][:, :, :300]
    eyes = np.concatenate([d["mask_left_eyeball"], d["mask_right_eyeball"]])
    nose = d["mask_nose"]

    # 1) goz kurelerini cikar
    keep_tri = ~np.isin(F, eyes).any(axis=1)
    F = F[keep_tri]
    used = np.unique(F)

    # 2) UV dikisi benzetimi: x>0 yarisinda dikis cizgisi y=-5 mm civarindaki koseler
    #    + burun maskesinden rastgele 40 kose + kafa arkasindan 60 kose
    seam = set(used[(np.abs(V[used, 1] + 0.005) < 0.004) & (V[used, 0] > 0)].tolist())
    seam |= set(rng.choice(np.intersect1d(nose, used), 40, replace=False).tolist())
    back = used[V[used, 2] < -0.05]
    seam |= set(rng.choice(back, 60, replace=False).tolist())
    seam = np.array(sorted(seam))

    render_t = list(used)                      # render kose -> sablon kimligi
    t2r = {int(t): i for i, t in enumerate(used)}
    dup = {}
    for t in seam:
        dup[int(t)] = len(render_t)
        render_t.append(int(t))
    tri_r = np.vectorize(lambda t: t2r[int(t)])(F)
    # dikisin "ust" tarafindaki ucgenler kopyayi kullanir
    cent_y = V[F].mean(axis=1)[:, 1]
    for fi in range(len(F)):
        for k in range(3):
            t = int(F[fi, k])
            if t in dup and cent_y[fi] > V[t, 1]:
                tri_r[fi, k] = dup[t]
    render_t = np.array(render_t, dtype=np.int64)

    # 3) render sirasini karistir
    perm = rng.permutation(len(render_t))      # yeni i -> eski perm[i]
    inv = np.empty_like(perm); inv[perm] = np.arange(len(perm))
    render_t = render_t[perm]
    tri_r = inv[tri_r]

    # kafalar (sablon kimligi uzayinda), sonra render'a dagit
    heads, names = [], []
    heads.append(V); names.append("template")
    R = np.array([-1.0, 1.0, 1.0])
    heads.append(0.5 * (V + V[mirror] * R)); names.append("template_symmetrized")
    if not minimal:
        heads.append(V + np.array([0.0015, 0.0, 0.0])); names.append("template_shift_x_1p5mm")
    for k in range(n_random):
        beta = np.zeros(300)
        beta[:100] = np.clip(rng.standard_normal(100), -2.5, 2.5)
        heads.append(V + S @ beta); names.append(f"flame_random_{k:02d}")

    H = np.stack([h[render_t] for h in heads]).astype(np.float32)   # [K, N, 3]

    render_t.astype(np.uint32).tofile(out / "render_to_template.u32")
    tri_r.astype(np.uint32).tofile(out / "triangles.u32")
    mirror.astype(np.uint32).tofile(out / "mirror_map.u32")
    H.tofile(out / "heads.f32")
    manifest = {
        "template_vertex_count": int(len(V)),
        "render_vertex_count": int(len(render_t)),
        "triangle_count": int(len(tri_r)),
        "seam_duplicates": int(len(seam)),
        "seam_duplicates_in_nose": int(len(np.intersect1d(seam, nose))),
        "heads": names,
        "template_sha256": str(d["flame_sha256"]),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
