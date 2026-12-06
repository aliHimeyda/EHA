"""Prototype: v20.2 + YOLO surface used directly (no FLAME in the display).
Variants: A raw v20.2 | B harmonised colours + very light Taubin | C harmonised + light Taubin | D = C + nose tip +4 mm (ARAP).
Usage: python proto_v20_direct.py <repo> <out_dir> <photos_dir>
"""
import sys, os, uuid, time, json
repo = sys.argv[1]; sys.path.insert(0, repo); os.chdir(repo)
from pathlib import Path
import numpy as np, cv2, open3d as o3d, trimesh
from backend.api.config import Settings
from backend.api.contracts import CaptureSet, MediaFile
from backend.api.pipeline.team import create_team_pipeline
from backend.reconstruction.nose_silhouette import face_frame

out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); job = Path(sys.argv[3])
service, _ = create_team_pipeline(Settings.from_env())
m = {'front': 'front', 'right_45': 'right_45', 'left_45': 'left_45', 'right_90': 'right_90', 'left_90': 'left_90', 'below': 'base'}
photos = {m[f.stem]: MediaFile(f.read_bytes(), 'image/jpeg') for f in job.iterdir() if f.stem in m}
b = service.reconstruct(CaptureSet(str(uuid.uuid5(uuid.NAMESPACE_URL, job.parent.name)), photos))
s = b.surface
V = np.asarray(s.mesh_vertices, np.float64); F = np.asarray(s.mesh_faces, np.int64); C0 = np.asarray(s.mesh_colors)[:, :3].astype(np.float64)
front = next(v for v in b.views if v.slot == 'front'); fr = face_frame(front); io = fr.interocular
report = {'vertices': len(V)}


def remap(img, p):
    out = np.empty(len(p), np.float32)
    for i in range(0, len(p), 16000):
        b_ = p[i:i+16000]; out[i:i+len(b_)] = cv2.remap(img, b_[:, :1], b_[:, 1:2], cv2.INTER_LINEAR).ravel()
    return out


def normals(v, f):
    t = v[f]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); o = np.zeros_like(v)
    for k in range(3): np.add.at(o, f[:, k], n)
    return o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-12)


# ---------- 1) per-view samples (visibility-checked) ----------
N = normals(V, F)
ray = o3d.t.geometry.RaycastingScene(); ray.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
samples = {}
for view in b.views:
    R, t = view.world_to_camera[:, :3], view.world_to_camera[:, 3]; loc = -R.T @ t
    d = loc - V; dist = np.linalg.norm(d, axis=1); d /= dist[:, None]
    facing = (N * d).sum(1)
    pc = V @ R.T + t; q = pc @ view.camera_k.T
    pix = np.c_[q[:, :2] / q[:, 2:3], np.ones(len(V))] @ np.linalg.inv(view.original_to_model_px).T; xy = pix[:, :2] / pix[:, 2:3]
    h, w = view.original_rgb.shape[:2]
    cand = np.flatnonzero((facing > 0.2) & (pc[:, 2] > 0) & (xy[:, 0] >= 1) & (xy[:, 0] < w - 2) & (xy[:, 1] >= 1) & (xy[:, 1] < h - 2))
    th = ray.cast_rays(o3d.core.Tensor(np.c_[np.broadcast_to(loc, (len(cand), 3)), V[cand] - loc].astype(np.float32)))['t_hit'].numpy()
    vis = cand[np.abs(th - 1) * dist[cand] < 0.01 * io]
    mask = cv2.erode(np.isin(b.segment_categories(view.original_rgb), [1, 2, 3]).astype(np.float32), np.ones((7, 7), np.uint8))
    p = xy[vis].astype(np.float32)
    keep = remap(mask, p) > 0.5
    vis, p = vis[keep], p[keep]
    lab = cv2.cvtColor(view.original_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    col = np.stack([remap(np.ascontiguousarray(lab[..., c]), p) for c in range(3)], 1)
    samples[view.slot] = (vis, col, facing[vis])

# ---------- 2) harmonise each photo to the front (LAB gain+offset on shared vertices) ----------
def fit_to(ref_slot, slot):
    rv, rc, rf = samples[ref_slot]; v, c, f = samples[slot]
    common, ia, ib = np.intersect1d(rv, v, return_indices=True)
    good = (rf[ia] > 0.35) & (f[ib] > 0.35)
    if good.sum() < 300: return None, int(good.sum())
    x, y = c[ib][good], rc[ia][good]
    gains, offs = [], []
    for k in range(3):
        # Lightness: robust gain from percentile spread + offset. Colour (a, b): offset only (no gain blow-up).
        if k == 0:
            g = float(np.clip((np.percentile(y[:, 0], 90) - np.percentile(y[:, 0], 10)) /
                              max(np.percentile(x[:, 0], 90) - np.percentile(x[:, 0], 10), 1e-6), 0.8, 1.25))
        else:
            g = 1.0
        o = float(np.median(y[:, k] - g * x[:, k])); gains.append(g); offs.append(o)
    return (np.array(gains), np.array(offs)), int(good.sum())

harm = {}
for slot, ref in (('right_45', 'front'), ('left_45', 'front'), ('right_90', 'right_45'), ('left_90', 'left_45')):
    if slot not in samples or ref not in samples: continue
    tf, n_shared = fit_to(ref, slot)
    if tf is not None:
        v, c, f = samples[slot]; samples[slot] = (v, c * tf[0] + tf[1], f)
    harm[slot] = {'shared': n_shared, 'gain': None if tf is None else tf[0].round(3).tolist(), 'offset': None if tf is None else tf[1].round(1).tolist()}
report['harmonise'] = harm

acc = np.zeros((len(V), 3)); ws = np.zeros(len(V))
for slot, (v, c, f) in samples.items():
    wgt = f ** 4 * (1.5 if slot == 'front' else 1.0); acc[v] += c * wgt[:, None]; ws[v] += wgt
seen = ws > 1e-9
lab_all = cv2.cvtColor(C0.astype(np.uint8)[None], cv2.COLOR_RGB2LAB)[0].astype(np.float64)
lab_all[seen] = acc[seen] / ws[seen, None]
# gentle global contrast: stretch L of the face to the 2–98 % range of the front photo's face, mild
Lf = samples['front'][1][:, 0]; lo, hi = np.percentile(Lf, [2, 98]); Lm = lab_all[seen, 0]; lo2, hi2 = np.percentile(Lm, [2, 98])
lab_all[seen, 0] = np.clip(lo + (Lm - lo2) * (hi - lo) / max(hi2 - lo2, 1e-6), 0, 255) * 0.5 + Lm * 0.5
C1 = cv2.cvtColor(np.clip(lab_all, 0, 255).astype(np.uint8)[None], cv2.COLOR_LAB2RGB)[0].astype(np.float64)
# Nostrils / nose underside keep the v20.2 basal-photo paint (photos from the front speckle there).
fq = fr.to_face(V) / io; tq = fr.tip / io
under = (np.abs(fq[:, 0] - tq[0]) < 0.45) & (fq[:, 1] > tq[1] - 0.02) & (fq[:, 1] < tq[1] + 0.35) & (fq[:, 2] < tq[2] + 0.02) & (fq[:, 2] > tq[2] - 0.45)
dark = C0.mean(1) < np.percentile(C0[under].mean(1), 35) if under.any() else np.zeros(len(V), bool)
keep0 = under & dark
C1[keep0] = C0[keep0]; report['nostril_kept_vertices'] = int(keep0.sum())
report['seen_fraction'] = round(float(seen.mean()), 3)

# ---------- 3) light Taubin outside the nose ----------
face = fr.to_face(V) / io; tip = fr.tip / io
dn = np.sqrt(((face[:, 0] - tip[0]) / 0.55) ** 2 + ((face[:, 1] - tip[1]) / 0.65) ** 2 + ((face[:, 2] - tip[2]) / 0.6) ** 2)
protect = np.clip(1.5 - dn, 0, 1)                          # 1 inside nose, 0 beyond ~1.5x ellipsoid
def taubin(iters):
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    sm = np.asarray(mesh.filter_smooth_taubin(number_of_iterations=iters).vertices)
    return V + (sm - V) * (1 - protect)[:, None]
VB, VC = taubin(20), taubin(50)
report['taubin_move_io'] = {'B_mean': round(float(np.linalg.norm(VB - V, axis=1).mean() / io), 4),
                            'C_mean': round(float(np.linalg.norm(VC - V, axis=1).mean() / io), 4)}

# ---------- 4) ARAP: nose tip +4 mm forward ----------
mm = io / 63.0
near = np.flatnonzero(np.linalg.norm(face - tip, axis=1) < 1.0)
sub_idx = near; rmp = -np.ones(len(V), int); rmp[sub_idx] = np.arange(len(sub_idx))
sub_f = F[(rmp[F] >= 0).all(1)]; sub_f = rmp[sub_f]
sub = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(VC[sub_idx]), o3d.utility.Vector3iVector(sub_f))
r = np.linalg.norm(face[sub_idx] - tip, axis=1)
static = np.flatnonzero(r > 0.8); handle = np.flatnonzero(r < 0.10)
fwd = fr.rot[2]
pos = np.r_[VC[sub_idx][static], VC[sub_idx][handle] + fwd * 4 * mm]
t0 = time.perf_counter()
moved = np.asarray(sub.deform_as_rigid_as_possible(o3d.utility.IntVector(np.r_[static, handle].astype(np.int32)),
                                                   o3d.utility.Vector3dVector(pos), max_iter=30).vertices)
VD = VC.copy(); VD[sub_idx] = moved
report['arap'] = {'submesh_vertices': len(sub_idx), 'seconds': round(time.perf_counter() - t0, 1),
                  'tip_moved_mm': round(float(np.linalg.norm(VD - VC, axis=1).max() / mm), 2)}

# ---------- export in a y-up, z-forward metric frame for rendering ----------
def to_render(v):
    q = fr.to_face(v) / io * 0.063; return np.c_[q[:, 0], -q[:, 1], q[:, 2]]
for name, v, c in (('A_ham_v20.2', V, C0), ('B_esit_cokaz', VB, C1), ('C_esit_az', VC, C1), ('D_C_burunucu+4mm', VD, C1)):
    trimesh.Trimesh(to_render(v), F, vertex_colors=np.clip(c, 0, 255).astype(np.uint8), process=False).export(out / f'{name}.glb')
(out / 'report.json').write_text(json.dumps(report, indent=1), encoding='utf-8'); print(json.dumps(report))
