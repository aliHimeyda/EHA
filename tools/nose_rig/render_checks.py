"""Uc deger gorsel kontrolu: TS dogrulama testinin yazdigi deforme geometrileri golgelendirerek cizer.

Kullanim: python render_checks.py <out/validation>
Girdi: base_template_symmetrized.f32, triangles.u32, deformed/<durum>.f32
Cikti: <out/validation>/render_<arac>.png (once | min | max; profil, on, alt)
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

d = Path(sys.argv[1])
T = np.fromfile(d / "triangles.u32", dtype=np.uint32).reshape(-1, 3)
B = np.fromfile(d / "base_template_symmetrized.f32", dtype=np.float32).reshape(-1, 3) * 1000.0

VIEWS = {  # ad: (yatay eksen secici, dikey, derinlik, isik)
    "profil (sag)": (lambda P: P[:, 2], lambda P: P[:, 1], lambda P: P[:, 0], np.array([-0.6, 0.3, 0.7])),
    "on": (lambda P: -P[:, 0], lambda P: P[:, 1], lambda P: P[:, 2], np.array([0.3, 0.4, 0.85])),
    "alt": (lambda P: -P[:, 0], lambda P: P[:, 2], lambda P: -P[:, 1], np.array([0.2, -0.8, 0.5])),
}
LIM = {"profil (sag)": ((35, 85), (-45, 35)), "on": ((-30, 30), (-45, 35)), "alt": ((-30, 30), (35, 85))}


def draw(ax, P, view):
    fx, fy, fd, light = VIEWS[view]
    light = light / np.linalg.norm(light)
    tri = P[T]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    # izleyiciye yon: derinlik ekseninin pozitif tarafi
    view_dir = {"profil (sag)": np.array([-1, 0, 0]), "on": np.array([0, 0, 1]), "alt": np.array([0, -1, 0])}[view]
    vis = n @ view_dir > 0
    depth = fd(tri.reshape(-1, 3)).reshape(-1, 3).mean(1)
    order = np.argsort(depth)
    polys, cols = [], []
    for i in order:
        if not vis[i]:
            continue
        pts = tri[i]
        polys.append(np.stack([fx(pts), fy(pts)], 1))
        s = 0.25 + 0.75 * max(0.0, float(n[i] @ light))
        cols.append((s * 0.93, s * 0.78, s * 0.68))
    ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors=(0, 0, 0, 0.08), linewidths=0.2))
    ax.set_xlim(*LIM[view][0]); ax.set_ylim(*LIM[view][1]); ax.set_aspect("equal"); ax.axis("off")


TOOLS = [("dorsal_hump", -4, 2), ("tip_projection", -4, 4), ("tip_rotation", -15, 15),
         ("tip_width", -3, 1), ("alar_base_width", -4, 2), ("bridge_width", -2, 2)]
for tool, lo, hi in TOOLS:
    fig, ax = plt.subplots(3, 3, figsize=(10, 10))
    for c, (title, f) in enumerate([("once", None), (f"{lo}", f"{tool}={lo}.f32"), (f"+{hi}", f"{tool}={hi}.f32")]):
        P = B if f is None else np.fromfile(d / "deformed" / f, dtype=np.float32).reshape(-1, 3) * 1000.0
        for r, view in enumerate(VIEWS):
            draw(ax[r, c], P, view)
            ax[r, c].set_title(f"{title} | {view}", fontsize=9)
    fig.suptitle(tool)
    plt.tight_layout()
    plt.savefig(d / f"render_{tool}.png", dpi=90)
    plt.close(fig)
for name in ["corner_000000", "corner_111111"]:
    fig, ax = plt.subplots(1, 3, figsize=(10, 4))
    P = np.fromfile(d / "deformed" / f"{name}.f32", dtype=np.float32).reshape(-1, 3) * 1000.0
    for c, view in enumerate(VIEWS):
        draw(ax[c], P, view); ax[c].set_title(view, fontsize=9)
    fig.suptitle(f"{name} ({'tum araclar min' if name.endswith('000000') else 'tum araclar max'})")
    plt.tight_layout(); plt.savefig(d / f"render_{name}.png", dpi=90); plt.close(fig)
print("PNG'ler:", d)
