"""Prototype: UV photo texture for the V20.2 display surface (instead of per-vertex colour).

Usage: bake_texture.py <repo> <out_dir> <photos_dir> [size]
Step 1 (cached): reconstruct, F finishing (smoothing + skin evening), save cache.pkl.
Step 2: xatlas UVs -> triangle-id raster -> per-texel 3D point -> blend all photos that see it
        (facing^4, front x1.5, visibility ray test, head mask), same skin-lightness evening as F,
        nostril/underside keeps the v20.2 basal paint, unseen texels fall back to vertex colour.
Writes T_doku_<size>.glb (+ F_vertex.glb reference) in a y-up, z-forward metric frame.
"""
import sys, os, uuid, time, json, pickle
repo = sys.argv[1]; sys.path.insert(0, repo); os.chdir(repo)
from pathlib import Path
import numpy as np, cv2, open3d as o3d, trimesh
from PIL import Image

out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); job = Path(sys.argv[3])
SIZE = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
cache = out / 'cache.pkl'
t0 = time.perf_counter()
if not cache.exists():
    from backend.api.config import Settings
    from backend.api.contracts import CaptureSet, MediaFile
    from backend.api.pipeline.team import create_team_pipeline
    from backend.reconstruction.nose_silhouette import face_frame
    from backend.reconstruction.display_surface import finish_display_surface, smooth_outside_nose
    service, _ = create_team_pipeline(Settings.from_env())
    m = {'front': 'front', 'right_45': 'right_45', 'left_45': 'left_45', 'right_90': 'right_90', 'left_90': 'left_90', 'below': 'base'}
    photos = {m[f.stem]: MediaFile(f.read_bytes(), 'image/jpeg') for f in job.iterdir() if f.stem in m}
    b = service.reconstruct(CaptureSet(str(uuid.uuid5(uuid.NAMESPACE_URL, job.parent.name + '-tex')), photos))
    s = b.surface
    fr = face_frame(next(v for v in b.views if v.slot == 'front'))
    V, C, finish = finish_display_surface(s.mesh_vertices, s.mesh_faces, s.mesh_colors, fr)
    views = [dict(slot=v.slot, w2c=np.asarray(v.world_to_camera), K=np.asarray(v.camera_k), o2m=np.asarray(v.original_to_model_px),
                  rgb=v.original_rgb, mask=np.isin(b.segment_categories(v.original_rgb), [1, 2, 3])) for v in b.views]
    pickle.dump(dict(V=V, F=np.asarray(s.mesh_faces), C0=np.asarray(s.mesh_colors)[:, :3], C=C, views=views,
                     io=fr.interocular, tip=fr.tip, rot=fr.rot, origin=getattr(fr, 'origin', None),
                     to_face_probe=(V[:5], fr.to_face(V[:5]))), open(cache, 'wb'))
    del service
d = pickle.load(open(cache, 'rb'))
V, F, C0, C, views, io = d['V'], d['F'].astype(np.int64), d['C0'].astype(np.float64), d['C'].astype(np.float64), d['views'], d['io']
# face frame as an affine map fitted from the probe (to_face is rigid: x -> R(x - o))
P, Q = d['to_face_probe']
A = np.c_[P, np.ones(len(P))]; M = np.linalg.lstsq(A, Q, rcond=None)[0]
to_face = lambda x: np.c_[x, np.ones(len(x))] @ M
tip = d['tip']
print('surface', len(V), 'faces', len(F), 'load', round(time.perf_counter() - t0, 1), flush=True)

# ---------- UVs ----------
t1 = time.perf_counter()
import xatlas
uvc = out / 'uv.npz'
if uvc.exists():
    z = np.load(uvc); vmap, FI, UV = z['vmap'], z['FI'], z['UV']
else:
    vmap, FI, UV = xatlas.parametrize(V.astype(np.float32), F.astype(np.uint32)); np.savez(uvc, vmap=vmap, FI=FI, UV=UV)
print('xatlas', round(time.perf_counter() - t1, 1), 's, uv verts', len(UV), flush=True)

# ---------- triangle-id raster ----------
px = UV * SIZE
tid = np.full((SIZE, SIZE), -1, np.int32)
pts = np.round(px[FI] * 16).astype(np.int32)                 # 4 fractional bits
for i in range(len(FI)):
    cv2.fillPoly(tid, [pts[i]], int(i), lineType=cv2.LINE_8, shift=4)
ys, xs = np.nonzero(tid >= 0); t = tid[ys, xs]
uvp = np.c_[xs + .5, ys + .5]
a, b_, c = px[FI[t, 0]], px[FI[t, 1]], px[FI[t, 2]]
den = (b_[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b_[:, 0]) * (a[:, 1] - c[:, 1])
den = np.where(np.abs(den) < 1e-12, 1e-12, den)
w0 = ((b_[:, 1] - c[:, 1]) * (uvp[:, 0] - c[:, 0]) + (c[:, 0] - b_[:, 0]) * (uvp[:, 1] - c[:, 1])) / den
w1 = ((c[:, 1] - a[:, 1]) * (uvp[:, 0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (uvp[:, 1] - c[:, 1])) / den
W = np.clip(np.c_[w0, w1, 1 - w0 - w1], 0, 1); W /= W.sum(1, keepdims=True)
vi = vmap[FI[t]]                                              # original vertex ids per texel corner
X = np.einsum('nk,nkc->nc', W, V[vi])
def vnormals(v, f):
    tt = v[f]; n = np.cross(tt[:, 1] - tt[:, 0], tt[:, 2] - tt[:, 0]); o = np.zeros_like(v)
    for k in range(3): np.add.at(o, f[:, k], n)
    return o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-12)
Nv = vnormals(V, F)
fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
N = fn[t]                                                     # face normal: visibility/facing per triangle side
# Fold triangles: scan-layer creases whose normal disagrees with the locally smoothed surface.
# Generic (no per-person tuning): compared against a heavily smoothed copy of the same mesh.
_m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F.astype(np.int32)))
Vs = np.asarray(_m.filter_smooth_taubin(number_of_iterations=60).vertices)
Ns = vnormals(Vs, F)
fold_face = (fn * Ns[F].mean(1)).sum(1) < 0.35
fold_v = np.zeros(len(V), bool); fold_v[F[fold_face].ravel()] = True
print('fold faces', round(float(fold_face.mean()), 4), flush=True)
Cv = np.einsum('nk,nkc->nc', W, C[vi])                           # vertex-colour fallback (already F-finished)
C0t = np.einsum('nk,nkc->nc', W, C0[vi])
print('texels', len(X), flush=True)

# ---------- photo blend ----------
def remap(img, p):
    o = np.empty(len(p), np.float32)
    for i in range(0, len(p), 16000):
        q = p[i:i + 16000]; o[i:i + len(q)] = cv2.remap(img, q[:, :1], q[:, 1:2], cv2.INTER_LINEAR).ravel()
    return o
ray = o3d.t.geometry.RaycastingScene(); ray.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
labv = lambda rgb: cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.float32)[None] / 255, cv2.COLOR_RGB2LAB)[0].astype(np.float64)
def blend(Xp, Np, label, ref=None):
    acc = np.zeros((len(Xp), 3)); ws = np.zeros(len(Xp)); best = np.zeros(len(Xp))
    for v in views:
        if v['slot'] == 'base': continue
        R, tt = v['w2c'][:, :3], v['w2c'][:, 3]; loc = -R.T @ tt
        dvec = loc - Xp; dist = np.linalg.norm(dvec, axis=1); dvec /= dist[:, None]
        facing = (Np * dvec).sum(1)
        pc = Xp @ R.T + tt; q = pc @ v['K'].T
        pix = np.c_[q[:, :2] / q[:, 2:3], np.ones(len(Xp))] @ np.linalg.inv(v['o2m']).T; xy = pix[:, :2] / pix[:, 2:3]
        h, w = v['rgb'].shape[:2]
        cand = np.flatnonzero((facing > 0.2) & (pc[:, 2] > 0) & (xy[:, 0] >= 1) & (xy[:, 0] < w - 2) & (xy[:, 1] >= 1) & (xy[:, 1] < h - 2))
        th = np.empty(len(cand), np.float32)
        for i in range(0, len(cand), 2_000_000):
            cc = cand[i:i + 2_000_000]
            th[i:i + len(cc)] = ray.cast_rays(o3d.core.Tensor(np.c_[np.broadcast_to(loc, (len(cc), 3)), Xp[cc] - loc].astype(np.float32)))['t_hit'].numpy()
        vis = cand[np.abs(th - 1) * dist[cand] < 0.01 * io]
        mk = cv2.erode(v['mask'].astype(np.float32), np.ones((7, 7), np.uint8))
        p = xy[vis].astype(np.float32); keep = remap(mk, p) > 0.5; vis, p = vis[keep], p[keep]
        col = np.stack([remap(np.ascontiguousarray(v['rgb'][..., k].astype(np.float32)), p) for k in range(3)], 1)
        wgt = facing[vis] ** 4 * (1.5 if v['slot'] == 'front' else 1.0)
        if ref is not None:
            # misregistered / grazing samples: lightness far from the fused F colour -> rejected
            dl = labv(col)[:, 0] - ref[vis, 0]
            good = np.abs(dl) < 28
            wgt = wgt * good
            print('  ', v['slot'], 'rejected', round(float(1 - good.mean()), 3), flush=True)
        acc[vis] += col * wgt[:, None]; ws[vis] += wgt; best[vis] = np.maximum(best[vis], facing[vis])
    seen = ws > 1e-9
    out_ = np.zeros((len(Xp), 3)); out_[seen] = acc[seen] / ws[seen, None]
    print(label, 'seen', round(float(seen.mean()), 3), flush=True)
    return out_, seen, best
photo, seen, best = blend(X, N, 'texels', ref=labv(Cv))
vphoto, vseen, vbest = blend(V, Nv, 'vertices', ref=labv(C))

# Tone correction on the MESH (not in UV space, where unrelated charts sit side by side):
# per-vertex LAB offset = F-finished vertex colour - photo blend at the vertex, smoothed over the
# surface so only the low-frequency exposure/lighting part is corrected; photo keeps fine detail.
off = np.zeros((len(V), 3)); off[vseen] = labv(C[vseen]) - labv(vphoto[vseen])
from scipy.sparse import coo_matrix, diags
e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); e = np.r_[e, e[:, ::-1]]
Aj = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V),) * 2).tocsr(); Aj.data[:] = 1
Pj = diags(1 / np.maximum(np.asarray(Aj.sum(1)).ravel(), 1)) @ Aj
wv = vseen.astype(np.float64); num, den = off * wv[:, None], wv.copy()
for _ in range(15): num, den = Pj @ num, Pj @ den   # small radius: lighting/shading from F (the more 3D-looking one), only fine detail from the photo
off_s = num / np.maximum(den, 1e-6)[:, None]
off_t = np.einsum('nk,nkc->nc', W, off_s[vi])
# Full photo (sharp, as the first texture version) with the mesh-smoothed tone offset.
# Only where no photo looks at the surface head-on (grazing views in scan grooves -> dark cracks)
# the colour fades to the smooth F vertex colour.
full = labv(photo) + off_t
trust = np.clip((best - 0.5) / 0.3, 0, 1) * (seen & vseen[vi].all(1))
mix = labv(Cv) * (1 - trust[:, None]) + full * trust[:, None]
print('texels full photo', round(float((trust > .99).mean()), 3), 'smooth F', round(float((trust < .01).mean()), 3), flush=True)
res = cv2.cvtColor(mix.astype(np.float32)[None], cv2.COLOR_LAB2RGB)[0] * 255
tex_vals = res.astype(np.float64)
# unseen -> vertex colour; nostril cavities keep the v20.2 basal paint
fq = to_face(X) / io; tq = tip / io
Nf = N @ M[:3]; Nf /= np.maximum(np.linalg.norm(Nf, axis=1, keepdims=True), 1e-12)
nostril = (np.abs(fq[:, 0] - tq[0]) < 0.30) & (fq[:, 1] > tq[1]) & (fq[:, 1] < tq[1] + 0.22) & (fq[:, 2] < tq[2] + 0.02) & (Nf[:, 1] > 0.5)
dark = C0t.mean(1) < (np.percentile(C0t[nostril].mean(1), 40) if nostril.any() else -1)
use_vertex = nostril & dark
print('nostril paint texels', int((nostril & dark).sum()), flush=True)
vcol = C.copy()
vt = np.clip((vbest - 0.5) / 0.3, 0, 1) * vseen
vmix = labv(C) * (1 - vt[:, None]) + (vph_full := (np.where(vseen[:, None], labv(np.maximum(vphoto, 0)), 0) + off_s)) * vt[:, None]
vcol = cv2.cvtColor(vmix.astype(np.float32)[None], cv2.COLOR_LAB2RGB)[0] * 255
wf = (~fold_v).astype(np.float64); numf, denf = vcol * wf[:, None], wf.copy()
for _ in range(25): numf, denf = Pj @ numf, Pj @ denf
fillc = np.where(denf[:, None] > 1e-6, numf / np.maximum(denf, 1e-6)[:, None], vcol)
vcol[fold_v] = fillc[fold_v]
tex_fold = fold_face[t]                         # texels lying on fold triangles
tf = np.einsum('nk,nkc->nc', W, fillc[vi])
tex_vals[tex_fold] = tf[tex_fold]
print('fold texels repainted', int(tex_fold.sum()), flush=True)
tex_vals[use_vertex] = Cv[use_vertex]
tex = np.zeros((SIZE, SIZE, 3), np.float32); tex[ys, xs] = tex_vals
# dilate into gutters so mip-maps / bilinear filtering do not bleed black at chart seams
valid = np.zeros((SIZE, SIZE), bool); valid[ys, xs] = True
filled = valid.copy()
for _ in range(256):
    grow = cv2.dilate(filled.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~filled
    if not grow.any(): break
    blur = cv2.blur(tex * filled[..., None], (3, 3)); cnt = cv2.blur(filled.astype(np.float32), (3, 3))
    tex[grow] = blur[grow] / np.maximum(cnt[grow, None], 1e-6); filled |= grow
print('empty texels after fill', int((~filled).sum()), 'raster texels', int(valid.sum()), flush=True)
tex[~filled] = tex[filled].mean(0)
tex8 = np.clip(tex, 0, 255).astype(np.uint8)
report = {'size': SIZE, 'texels': int(len(X)), 'seen_fraction': round(float(seen.mean()), 3),
          'vertex_fallback_fraction': round(float(use_vertex.mean()), 3), 'seconds': round(time.perf_counter() - t0, 1)}
print(json.dumps(report), flush=True)

def to_render(v):
    q = to_face(v) / io * 0.063; return np.c_[q[:, 0], -q[:, 1], q[:, 2]]
Image.fromarray(tex8).save(out / f'T_doku_{SIZE}.png')
mat = trimesh.visual.material.PBRMaterial(name='Skin', baseColorTexture=Image.fromarray(tex8), metallicFactor=0.0, roughnessFactor=0.85)
# Triangles smaller than ~2 texels (v20.2 densified nose/lip zone) cannot hold a texture at this size:
# they get per-vertex photo colour instead (same blend + same tone offset), the rest is textured.
uva = UV[FI]; tex_area = np.abs(np.cross(uva[:, 1] - uva[:, 0], uva[:, 2] - uva[:, 0])) / 2 * SIZE * SIZE
small = tex_area < 2.0

vfq = to_face(V) / io; Nvf = Nv @ M[:3]; Nvf /= np.maximum(np.linalg.norm(Nvf, axis=1, keepdims=True), 1e-12)
vnos = (np.abs(vfq[:, 0] - tq[0]) < 0.30) & (vfq[:, 1] > tq[1]) & (vfq[:, 1] < tq[1] + 0.22) & (vfq[:, 2] < tq[2] + 0.02) & (Nvf[:, 1] > 0.5)
vdark = C0.mean(1) < (np.percentile(C0[vnos].mean(1), 40) if vnos.any() else -1)
vcol[vnos & vdark] = C[vnos & vdark]
scene = trimesh.Scene()
big_f = FI[~small]; used, inv = np.unique(big_f, return_inverse=True)
scene.add_geometry(trimesh.Trimesh(to_render(V[vmap[used]]), inv.reshape(-1, 3),
    visual=trimesh.visual.TextureVisuals(uv=np.c_[UV[used, 0], 1 - UV[used, 1]], material=mat), process=False), geom_name='Skin_texture')
sm_f = vmap[FI[small]]; used2, inv2 = np.unique(sm_f, return_inverse=True)
scene.add_geometry(trimesh.Trimesh(to_render(V[used2]), inv2.reshape(-1, 3), vertex_colors=np.clip(vcol[used2], 0, 255).astype(np.uint8), process=False), geom_name='Skin_dense_vertex')
scene.export(out / f'T_doku_{SIZE}.glb')
print('dense-zone faces with vertex colour', int(small.sum()), 'of', len(FI), flush=True)
trimesh.Trimesh(to_render(V), F, vertex_colors=np.clip(C, 0, 255).astype(np.uint8), process=False).export(out / 'F_vertex.glb')
(out / f'report_{SIZE}.json').write_text(json.dumps(report, indent=1))
