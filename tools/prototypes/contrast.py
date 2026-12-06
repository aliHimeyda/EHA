"""Light-only contrast fix on E: flatten large-scale lighting patches on skin (L channel only), keep detail & colour."""
import sys, numpy as np, trimesh, cv2
from scipy.sparse import coo_matrix, diags
m = trimesh.load(sys.argv[1], force='mesh', process=False)
V, F = np.asarray(m.vertices), np.asarray(m.faces); C = np.asarray(m.visual.vertex_colors)[:, :3]
lab = cv2.cvtColor(C.astype(np.uint8)[None], cv2.COLOR_RGB2LAB)[0].astype(np.float64)
L, a = lab[:, 0], lab[:, 1]
e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); e = np.r_[e, e[:, ::-1]]
A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V),) * 2).tocsr(); A.data[:] = 1
P = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
# skin weight: reddish and not dark (excludes hair, eyebrows, nostrils, eyes)
skin = np.clip((a - 132) / 6, 0, 1) * np.clip((L - 70) / 25, 0, 1)
num, den = skin * L, skin.copy()
for _ in int(sys.argv[3]) * [0]: num, den = P @ num, P @ den
low = num / np.maximum(den, 1e-6)                     # large-scale skin lightness (lighting)
target = np.average(L, weights=skin)
for k, name in ((0.35, 'F_kontrast_hafif'), (0.7, 'G_kontrast_orta')):
    corr = np.clip(k * (target - low), -18, 18) * np.clip(skin * 1.5, 0, 1)
    out = lab.copy(); out[:, 0] = np.clip(L + corr, 0, 255)
    rgb = cv2.cvtColor(out.astype(np.uint8)[None], cv2.COLOR_LAB2RGB)[0]
    trimesh.Trimesh(V, F, vertex_colors=rgb, process=False).export(f'{sys.argv[2]}/{name}.glb')
    print(name, 'mean |dL| on skin', round(float(np.abs(corr)[skin > .5].mean()), 1), 'max', round(float(np.abs(corr).max()), 1))
