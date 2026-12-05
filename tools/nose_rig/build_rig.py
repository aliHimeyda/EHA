"""nose_rig_v1.json ureticisi (cevrimdisi, bir kez calisir).

Kullanim:
    python build_rig.py <flame2023_open.npz> <cikti_klasoru>

Cikti:
    <klasor>/nose_rig_v1.json     rig (sozlesme v1 + onaylanan ek anchor'lar)
    <klasor>/mirror_map.json      sablon ayna eslemesi (dogrulama testleri icin)
    <klasor>/rig_preview_*.png    agirlik ve anchor gorsel kontrolu

Yontem (tasarim notu §2-§4):
  * Sablon x=0'a gore simetrize edilir: Ps[i] = (V[i] + R V[m(i)]) / 2
  * Anchor'lar algoritmik kurallarla secilir (orta cizgi profili + kesitler).
  * Agirliklar 3B uzayda tanimli smootherstep alanlaridir (Oklid mesafesi,
    koruyucu duzlemler). Lipschitz sabiti bilinir -> kendi icine gecmeme kosulu.
  * Agirliklar simetriklestirilir, referans anchor agirligi tam 1 yapilir,
    capraz-sifir kosullari dogrulanir.
Tum uzunluklar bu dosyada mm cinsindendir; JSON'a yalnizca kimlik ve agirlik yazilir.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

# 0.1: ilk surum. 0.2: kemer alani carpim bicimine gecti (93 kose), uc cikikligi/donusu ortak alan
#      (r0=3, r1=22.5), anchor makullugu + simetri + karsilikli ayna kontrolleri zorunlu.
GENERATOR_VERSION = "build_rig.py 0.2"

# ---------------------------------------------------------------------------
# Matematik yardimcilari
# ---------------------------------------------------------------------------

def smootherstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def falloff(d, r0, r1):
    """d <= r0 -> 1, d >= r1 -> 0, arada C2 gecis. Lipschitz = 1.875/(r1-r0)."""
    return 1.0 - smootherstep((d - r0) / (r1 - r0))


def ramp_up(s, s0, s1):
    """s <= s0 -> 0, s >= s1 -> 1 (koruyucu duzlem)."""
    return smootherstep((s - s0) / (s1 - s0))


def seg_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.linalg.norm(N, axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Ayna eslemesi ve simetrizasyon
# ---------------------------------------------------------------------------

def mirror_map(V):
    R = V * np.array([-1.0, 1.0, 1.0])
    m = np.empty(len(V), dtype=np.int64)
    err = np.empty(len(V))
    for i in range(len(V)):
        d = np.linalg.norm(V - R[i], axis=1)
        m[i] = int(d.argmin())
        err[i] = d[m[i]]
    return m, err


def symmetrize(V, m):
    R = np.array([-1.0, 1.0, 1.0])
    return 0.5 * (V + V[m] * R)


# ---------------------------------------------------------------------------
# Anchor secimi
# ---------------------------------------------------------------------------

def pick_anchors(P, F, m, masks):
    """P: simetrize sablon (mm). Kurallar tasarim notu §3."""
    N = vertex_normals(P, F)
    face = masks["face"]
    nose = masks["nose"]
    involutive = m[m] == np.arange(len(P))
    midline = np.array([i for i in face if m[i] == i])
    left = np.array([i for i in face if P[i, 0] > 0.3 and involutive[i] and m[i] != i])

    y_eye = P[masks["left_eyeball"], 1].mean()

    nose_mid = np.intersect1d(midline, nose)
    prn = int(nose_mid[np.argmax(P[nose_mid, 2])])

    # Alin referansi: goz merkezinin 30 mm ustundeki orta cizgi noktasi
    fref = int(midline[np.argmin(np.abs(P[midline, 1] - (y_eye + 30.0)))])

    def depth_below_line(ids, a, b):
        """a->b dogrusundan yuzun icine (arkaya, -z tarafina) dogru uzaklik."""
        d = P[b, 1:] - P[a, 1:]                       # (y, z)
        d = d / np.linalg.norm(d)
        perp = np.array([d[1], -d[0]])                 # (y, z) duzleminde dik
        if perp[1] > 0:                                # arkaya baksin (z negatif)
            perp = -perp
        return (P[ids, 1:] - P[a, 1:]) @ perp

    cand = midline[(P[midline, 1] < P[fref, 1]) & (P[midline, 1] > P[prn, 1] + 5.0)]
    nasion = int(cand[np.argmax(depth_below_line(cand, fref, prn))])

    gc = midline[(P[midline, 1] >= P[nasion, 1] + 8.0) & (P[midline, 1] <= P[nasion, 1] + 25.0)]
    glabella = int(gc[np.argmax(P[gc, 2])])

    lc = midline[(P[midline, 1] <= P[prn, 1] - 15.0) & (P[midline, 1] >= P[prn, 1] - 40.0)]
    ls = int(lc[np.argmax(P[lc, 2])])

    sc = midline[(P[midline, 1] < P[prn, 1] - 3.0) & (P[midline, 1] > P[ls, 1] + 3.0)]
    sn = int(sc[np.argmax(depth_below_line(sc, prn, ls))])

    # Dorsal tepe: n->prn dogrusundan one cikan ic yerel maksimum, yoksa %45 noktasi
    u = P[prn, 1:] - P[nasion, 1:]
    L = np.linalg.norm(u)
    u = u / L
    nh = np.array([u[1], -u[0]])                       # (y, z): one-yukari
    if nh[1] < 0:
        nh = -nh
    prof = midline[(P[midline, 1] < P[nasion, 1]) & (P[midline, 1] > P[prn, 1])]
    s = ((P[prof, 1:] - P[nasion, 1:]) @ u) / L
    order = np.argsort(s)
    prof, s = prof[order], s[order]
    h = (P[prof, 1:] - P[nasion, 1:]) @ nh
    peak, peak_rule = None, "fallback_45pct"
    for k in range(1, len(prof) - 1):
        if 0.2 <= s[k] <= 0.7 and h[k] > h[k - 1] and h[k] > h[k + 1] and h[k] > 0.3:
            if peak is None or h[k] > h[list(prof).index(peak)]:
                peak, peak_rule = int(prof[k]), "interior_local_max"
    if peak is None:
        peak = int(prof[np.argmin(np.abs(s - 0.45))])

    def closest_angle(ids, target_deg):
        ang = np.degrees(np.arctan2(N[ids, 0], N[ids, 2]))
        return int(ids[np.argmin(np.abs(ang - target_deg))])

    tc = left[(np.abs(P[left, 1] - P[prn, 1]) < 2.5) & (P[left, 2] > P[prn, 2] - 12.0)]
    tip_l = closest_angle(tc, 45.0)

    bc = left[(np.abs(P[left, 1] - P[peak, 1]) < 2.5) & (P[left, 2] > P[peak, 2] - 10.0)]
    bridge_l = closest_angle(bc, 40.0)

    # Burun cevresi: orta cizgiden 25 mm icinde ve subnasale'nin en fazla 15 mm gerisinde
    near = (P[left, 0] < 25.0) & (P[left, 2] > P[sn, 2] - 15.0)
    ac = left[near & (P[left, 1] > P[sn, 1]) & (P[left, 1] < P[prn, 1]) & (N[left, 0] > 0.7)]
    xmax = P[ac, 0].max()
    ac = ac[P[ac, 0] > xmax - 0.25]
    alar_l = int(ac[np.argmin(P[ac, 2])])

    anchors = {
        "nose_tip": prn,
        "dorsal_peak": peak,
        "tip_left": tip_l, "tip_right": int(m[tip_l]),
        "alar_base_left": alar_l, "alar_base_right": int(m[alar_l]),
        "bridge_left": bridge_l, "bridge_right": int(m[bridge_l]),
        "nasion": nasion,
        "subnasale": sn,
        "glabella": glabella,
        "labrale_superius": ls,
        "alar_crease_left": alar_l, "alar_crease_right": int(m[alar_l]),
    }
    info = {"y_eye_mm": float(y_eye), "forehead_ref": fref, "dorsal_peak_rule": peak_rule}
    return anchors, info


# ---------------------------------------------------------------------------
# Agirlik alanlari (tasarim notu §4). Parametreler mm.
# ---------------------------------------------------------------------------

PARAMS = {
    # Uc cikikligi ve donusu AYNI alan: birlikte uclarda (-4 mm + 15 deg ~ 9 mm) toplam gradyan
    # 9 * 1.875 / L < 1 olmali -> L >= ~17 mm; dorsal_peak (23 mm) capraz-sifir icin r1 < 23.
    # Yonlu mesafe: d = |(dx/sx, dy/sy, dz/sz)|, sy yukari/asagi ayri. s >= 1 sonumu o yonde uzatir
    # ve egimi azaltir (Lipschitz <= 1.875/((r1-r0)*min(s))... min(s)=1 iken degismez).
    "tip_projection": {"r0": 3.0, "r1": 22.5, "sx": 1.0, "sy_up": 1.0, "sy_down": 1.0, "sz": 1.0},
    "tip_rotation": {"r0": 3.0, "r1": 22.5, "sx": 1.0, "sy_up": 1.0, "sy_down": 1.0, "sz": 1.0},
    # Kemer: sirt boyunca (s), yana (|x|) ve derinlik koruyucusu carpimi. s>0 uca dogru.
    # nose_tip s~23 mm -> along_down < 23 (capraz-sifir); nasion s~-19 mm.
    "dorsal_hump": {"along_plateau": 5.0, "along_up": 17.0, "along_down": 20.0,
                    "lat_plateau": 3.0, "lat_r1": 15.0, "depth0": 8.0, "depth1": 14.0},
    "tip_width": {"r0": 3.0, "r1": 18.0},
    "alar_base_width": {"r0": 6.0, "r1": 22.0, "lateral_margin": 1.0, "lateral_falloff": 8.0,
                        "lip_low": -10.0, "lip_high": -2.0},
    "bridge_width": {"r0": 5.0, "r1": 17.0, "up": 8.0, "down": 4.0,
                     "lateral_margin": 2.0, "lateral_falloff": 7.0},
}


def compute_weights(P, a):
    A = {k: P[v] for k, v in a.items()}
    W = {}

    def tip_field(p):
        q = P - A["nose_tip"]
        sy = np.where(q[:, 1] > 0, p["sy_up"], p["sy_down"])
        d = np.sqrt((q[:, 0] / p["sx"]) ** 2 + (q[:, 1] / sy) ** 2 + (q[:, 2] / p["sz"]) ** 2)
        return falloff(d, p["r0"], p["r1"])

    W["tip_projection"] = tip_field(PARAMS["tip_projection"])
    W["tip_rotation"] = tip_field(PARAMS["tip_rotation"])

    p = PARAMS["dorsal_hump"]
    u = A["nose_tip"] - A["nasion"]; u[0] = 0.0; u /= np.linalg.norm(u)
    nh = np.array([0.0, u[2], -u[1]])
    q = P - A["dorsal_peak"]
    s = q @ u
    f_along = np.where(s < 0, falloff(-s, p["along_plateau"], p["along_up"]), falloff(s, p["along_plateau"], p["along_down"]))
    f_lat = falloff(np.abs(q[:, 0]), p["lat_plateau"], p["lat_r1"])
    depth = -(q @ nh)                         # sirt cizgisinin ne kadar gerisinde (mm)
    g_depth = 1.0 - ramp_up(depth, p["depth0"], p["depth1"])
    W["dorsal_hump"] = f_along * f_lat * g_depth

    p = PARAMS["tip_width"]
    W["tip_width"] = falloff(seg_dist(P, A["tip_right"], A["tip_left"]), p["r0"], p["r1"])

    p = PARAMS["alar_base_width"]
    d = np.minimum(np.linalg.norm(P - A["alar_base_left"], axis=1), np.linalg.norm(P - A["alar_base_right"], axis=1))
    h = A["alar_base_left"][0]
    g_lat = 1.0 - ramp_up(np.abs(P[:, 0]), h + p["lateral_margin"], h + p["lateral_margin"] + p["lateral_falloff"])
    y_sn = A["subnasale"][1]
    g_lip = ramp_up(P[:, 1], y_sn + p["lip_low"], y_sn + p["lip_high"])
    W["alar_base_width"] = falloff(d, p["r0"], p["r1"]) * g_lat * g_lip

    p = PARAMS["bridge_width"]
    top = A["dorsal_peak"] - p["up"] * u
    bot = A["dorsal_peak"] + p["down"] * u
    h = A["bridge_left"][0]
    g_lat = 1.0 - ramp_up(np.abs(P[:, 0]), h + p["lateral_margin"], h + p["lateral_margin"] + p["lateral_falloff"])
    W["bridge_width"] = falloff(seg_dist(P, top, bot), p["r0"], p["r1"]) * g_lat
    return W


TOOL_ANCHORS = {
    "dorsal_hump": ["dorsal_peak"],
    "tip_projection": ["nose_tip"],
    "tip_rotation": ["nose_tip"],
    "tip_width": ["tip_left", "tip_right"],
    "alar_base_width": ["alar_base_left", "alar_base_right"],
    "bridge_width": ["bridge_left", "bridge_right"],
}

# capraz-sifir kosullari (tasarim notu §5): arac -> agirligi 0 olmasi gereken anchor'lar
CROSS_ZERO = {
    "dorsal_hump": ["nose_tip"],
    "tip_rotation": ["dorsal_peak"],
    "tip_projection": ["dorsal_peak"],
    "tip_width": ["alar_base_left", "alar_base_right", "bridge_left", "bridge_right"],
    "alar_base_width": ["tip_left", "tip_right", "bridge_left", "bridge_right"],
    "bridge_width": ["tip_left", "tip_right", "alar_base_left", "alar_base_right"],
}

TOOL_ORDER = ["dorsal_hump", "tip_projection", "tip_rotation", "tip_width", "alar_base_width", "bridge_width"]


def finalize(W, m, anchors, excluded):
    inv = m[m] == np.arange(len(m))
    regions, report = {}, {}
    for tool in TOOL_ORDER:
        w = W[tool].copy()
        ws = np.where(inv, 0.5 * (w + w[m]), w)
        ws[excluded] = 0.0
        ws = np.round(ws, 6)
        ws[ws < 1e-6] = 0.0
        for an in TOOL_ANCHORS[tool]:
            ws[anchors[an]] = 1.0
        bad = [an for an in CROSS_ZERO[tool] if ws[anchors[an]] != 0.0]
        if bad:
            raise SystemExit(f"Capraz-sifir ihlali: {tool} agirligi su anchor'larda sifir degil: {bad}")
        if ws.max() > 1.0:
            raise SystemExit(f"{tool}: agirlik > 1")
        ids = np.nonzero(ws > 0)[0]
        # Simetri: bolgedeki her kosenin ayna eslemesi karsilikli olmali ve agirliklari birebir esit olmali.
        nonmutual = ids[~inv[ids]]
        if len(nonmutual):
            raise SystemExit(f"{tool}: {len(nonmutual)} bolge kosesinin ayna eslemesi karsilikli degil: {nonmutual[:10].tolist()}")
        asym = ids[ws[ids] != ws[m[ids]]]
        if len(asym):
            raise SystemExit(f"{tool}: sol/sag agirlik esit degil: {asym[:10].tolist()}")
        regions[tool] = {"vertex_ids": [int(i) for i in ids], "weights": [float(ws[i]) for i in ids]}
        report[tool] = {"count": int(len(ids)), "plateau_count": int((ws[ids] == 1.0).sum())}
    return regions, report


def save_previews(P, F, anchors, regions, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    face_tris = F
    for tool in TOOL_ORDER:
        w = np.zeros(len(P))
        r = regions[tool]
        w[r["vertex_ids"]] = r["weights"]
        fig, ax = plt.subplots(1, 3, figsize=(15, 5.5))
        views = [("Onden (x sola +)", 0, 1, True), ("Profil (sag: z ileri)", 2, 1, False), ("Alttan (z ileri yukari)", 0, 2, True)]
        for k, (title, i, j, flip) in enumerate(views):
            sel = (np.abs(P[:, 0]) < 35) & (P[:, 1] > -50) & (P[:, 1] < 45) & (P[:, 2] > 30)
            ids = np.nonzero(sel)[0]
            if k == 1:
                ids = ids[P[ids, 0] >= -0.5]
            ax[k].scatter(P[ids, i], P[ids, j], c=w[ids], s=6, cmap="viridis", vmin=0, vmax=1)
            for name, v in anchors.items():
                if k == 1 and P[v, 0] < -0.5:
                    continue
                ax[k].plot(P[v, i], P[v, j], "r+", ms=8)
                ax[k].annotate(name, (P[v, i], P[v, j]), fontsize=6, color="r")
            ax[k].set_aspect("equal"); ax[k].set_title(title)
            if flip:
                ax[k].invert_xaxis()
        fig.suptitle(f"{tool}: agirlik (sari=1, mor=0), {len(r['vertex_ids'])} kose")
        plt.tight_layout()
        plt.savefig(out_dir / f"rig_preview_{tool}.png", dpi=110)
        plt.close(fig)


def check_anchors(P, m, anchors):
    """Anchor makullugu (A1 dersi: yanlis yere dusen kural sessizce gecmesin). mm, simetrize sablon."""
    errs = []
    A = {k: P[v] for k, v in anchors.items()}
    for k in ["nose_tip", "dorsal_peak", "nasion", "subnasale", "glabella", "labrale_superius"]:
        if m[anchors[k]] != anchors[k] or abs(A[k][0]) > 1e-9:
            errs.append(f"{k} orta cizgide degil (x={A[k][0]:.3f})")
    for n in ["tip", "alar_base", "bridge", "alar_crease"]:
        l, r = anchors[f"{n}_left"], anchors[f"{n}_right"]
        if not (m[l] == r and m[r] == l and l != r and A[f"{n}_left"][0] > 0):
            errs.append(f"{n}: sol/sag ayna cifti bozuk")
    for k, a in A.items():
        if not (abs(a[0]) < 25 and -60 < a[1] < 60 and a[2] > A["subnasale"][2] - 20):
            errs.append(f"{k} burun cevresinin disinda: {np.round(a, 1).tolist()}")
    order = ["glabella", "nasion", "dorsal_peak", "nose_tip", "subnasale", "labrale_superius"]
    ys = [A[k][1] for k in order]
    if not all(ys[i] > ys[i + 1] for i in range(len(ys) - 1)):
        errs.append(f"y sirasi bozuk ({order}): {np.round(ys, 1).tolist()}")
    if max(a[2] for a in A.values()) != A["nose_tip"][2]:
        errs.append("nose_tip en onde degil")
    ranges = {"tip": (4, 14), "alar_base": (12, 22), "bridge": (2, 8)}   # yari genislik h (mm)
    for n, (lo, hi) in ranges.items():
        h = A[f"{n}_left"][0]
        if not lo <= h <= hi:
            errs.append(f"{n} yari genisligi {h:.2f} mm, beklenen {lo}-{hi}")
    L = np.linalg.norm(A["nose_tip"] - A["nasion"])
    if not 35 <= L <= 60:
        errs.append(f"burun uzunlugu {L:.1f} mm, beklenen 35-60")
    if errs:
        raise SystemExit("Anchor kontrolu basarisiz:\n  " + "\n  ".join(errs))


def main(argv):
    if len(argv) not in (3, 4):
        print(__doc__)
        return 2
    if len(argv) == 4:   # ince ayar: '{"arac": {"param": deger}, "_relax_cross_zero": {"arac": ["anchor"]}}'
        # '@dosya.json' bicimi: Windows PowerShell 5.1 komut satirinda cift tirnaklari siler.
        txt = Path(argv[3][1:]).read_text(encoding="utf-8-sig") if argv[3].startswith("@") else argv[3]
        over_all = json.loads(txt)
        for tool, names in over_all.pop("_relax_cross_zero", {}).items():
            CROSS_ZERO[tool] = [n for n in CROSS_ZERO[tool] if n not in names]
        for tool, over in over_all.items():
            PARAMS[tool].update(over)
    d = np.load(argv[1])
    out_dir = Path(argv[2]); out_dir.mkdir(parents=True, exist_ok=True)
    V = d["v_template"] * 1000.0           # mm
    F = d["faces"]
    masks = {k[5:]: d[k] for k in d.files if k.startswith("mask_")}

    m, merr = mirror_map(V)
    inv = m[m] == np.arange(len(V))
    P = symmetrize(V, m)
    anchors, info = pick_anchors(P, F, m, masks)
    check_anchors(P, m, anchors)

    W = compute_weights(P, anchors)
    excluded = np.concatenate([masks["left_eyeball"], masks["right_eyeball"]])
    regions, rep = finalize(W, m, anchors, excluded)

    rig = {
        "contract_version": "1.0",
        "topology_id": "flame2023_open_v1",
        "rig_id": "nose_v1",
        "template_vertex_count": int(len(V)),
        "anchors": {k: int(v) for k, v in anchors.items()},
        "regions": regions,
        "generator": {
            "version": GENERATOR_VERSION,
            "template_sha256": str(d["flame_sha256"]),
            "params_mm": PARAMS,
            "cross_zero": CROSS_ZERO,
            "dorsal_peak_rule": info["dorsal_peak_rule"],
        },
    }
    (out_dir / "nose_rig_v1.json").write_text(json.dumps(rig, separators=(",", ":")), encoding="utf-8")
    (out_dir / "mirror_map.json").write_text(json.dumps([int(x) for x in m]), encoding="utf-8")
    save_previews(P, F, anchors, regions, out_dir)

    print("Ayna eslemesi: involusyon orani %.3f, burun max hata %.2f mm" % (inv.mean(), merr[masks["nose"]].max()))
    print("Anchor'lar (id, simetrize konum mm):")
    for k, v in anchors.items():
        print(f"  {k:18s} {v:5d}  {np.round(P[v], 2)}")
    print("Bilgi:", info)
    for t in TOOL_ORDER:
        print(f"  {t:16s} kose={rep[t]['count']:4d}  plato(w=1)={rep[t]['plateau_count']}")
    hw = {n: P[anchors[f'{n}_left'], 0] for n in ["tip", "alar_base", "bridge"]}
    print("Yari genislik h (mm):", {k: round(float(v), 2) for k, v in hw.items()})
    print("Burun uzunlugu n-prn (mm): %.2f" % np.linalg.norm(P[anchors['nose_tip']] - P[anchors['nasion']]))
    print("Dosyalar:", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
