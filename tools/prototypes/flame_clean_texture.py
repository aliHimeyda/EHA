"""Prototype: FLAME as a clean carrier for the V20.2 shape + a photo texture in FLAME's own UV atlas.

FLAME is NOT used to invent geometry (no back-of-head completion): the shape everywhere comes from the
V20.2 surface (F finishing). FLAME only gives
  - clean, regular topology without fusion folds / grooves (sharper, crack-free shading),
  - a ready, symmetric UV atlas (no 4-minute xatlas, clean texture layout).

Usage: flame_clean_texture.py <repo> <out_dir> <photos_dir> [size] [subdiv]
1. Reconstruct once (cached): fitted FLAME template, V20 F surface in FLAME head frame, views.
2. FLAME render mesh (UV-split) -> midpoint subdivision (UV carried) -> weld by position.
   Base smoothed (Taubin) then shrink-wrapped to V20 along its normal; the signed displacement
   is smoothed on the mesh (folds/grooves are small-scale -> filtered; nose has weak smoothing).
3. Texture in FLAME UV: per texel 3D point -> photos (facing^4, front x1.5, ray visibility on the
   clean mesh, head mask, rejection vs V20 F colour); low-frequency tone from F (mesh-space offset),
   fine detail from the photo; unseen / grazing -> F colour; nostril cavities keep V20 basal paint.
Writes FLAME_clean_tex.glb (+ FLAME_clean_vertex.glb) in FLAME head frame (y up, z fwd, metres).
"""
import sys, os, uuid, time, json, pickle
repo = sys.argv[1]; sys.path.insert(0, repo); os.chdir(repo)
from pathlib import Path
import numpy as np, cv2, open3d as o3d, trimesh
from PIL import Image
from scipy.sparse import coo_matrix, diags

out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); job = Path(sys.argv[3])
SIZE = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
SUBDIV = int(sys.argv[5]) if len(sys.argv) > 5 else 2
TIP_VERTEX = 3564
t0 = time.perf_counter()
cache = out / 'cache_clean.pkl'
if not cache.exists():
    from backend.api.config import Settings
    from backend.api.contracts import CaptureSet, MediaFile
    from backend.api.pipeline.team import create_team_pipeline
    from backend.api.glb import parse_glb, head_node, nose_editor_metadata
    from backend.reconstruction.detail_export import accessor
    from backend.reconstruction.nose_silhouette import face_frame
    from backend.reconstruction.display_surface import finish_display_surface
    service, head_builder = create_team_pipeline(Settings.from_env())
    builder = head_builder._builder
    m = {'front': 'front', 'right_45': 'right_45', 'left_45': 'left_45', 'right_90': 'right_90', 'left_90': 'left_90', 'below': 'base'}
    photos = {m[f.stem]: MediaFile(f.read_bytes(), 'image/jpeg') for f in job.iterdir() if f.stem in m}
    b = service.reconstruct(CaptureSet(str(uuid.uuid5(uuid.NAMESPACE_URL, job.parent.name + '-flameclean')), photos))
    result = b.proxy_result
    canonical = parse_glb(result.glb_bytes)
    h = head_node(canonical); p = canonical.gltf['meshes'][h['mesh']]['primitives'][0]
    render = accessor(canonical, p['attributes']['POSITION'])
    mapping = np.array(nose_editor_metadata(canonical)['render_to_template'])
    template = np.zeros((builder.config.template_vertex_count, 3)); np.add.at(template, mapping, render)
    template /= np.bincount(mapping, minlength=len(template))[:, None]
    transform = next(v.transform for v in result.fit.views if v.view.slot == 'front')
    s = b.surface
    fr = face_frame(next(v for v in b.views if v.slot == 'front'))
    Vw, Cv, _ = finish_display_surface(s.mesh_vertices, s.mesh_faces, s.mesh_colors, fr)
    Vh = transform.inverse(Vw)
    with np.load(builder.model.config.uv_atlas_path, allow_pickle=False) as z:
        atlas = {k: z[k] for k in z.files}
    views = [dict(slot=v.slot, w2c=np.asarray(v.world_to_camera), K=np.asarray(v.camera_k), o2m=np.asarray(v.original_to_model_px),
                  rgb=v.original_rgb, mask=np.isin(b.segment_categories(v.original_rgb), [1, 2, 3])) for v in b.views]
    pickle.dump(dict(template=template, Vw=np.asarray(Vw), Vh=np.asarray(Vh), F=np.asarray(s.mesh_faces), C=np.asarray(Cv),
                     C0=np.asarray(s.mesh_colors)[:, :3], atlas=atlas, views=views, io=fr.interocular), open(cache, 'wb'))
    del service
d = pickle.load(open(cache, 'rb'))
template, Vw, Vh, Fv = d['template'], d['Vw'].astype(np.float64), d['Vh'].astype(np.float64), d['F'].astype(np.int64)
Cv, C0v, atlas, views, io = d['C'].astype(np.float64), d['C0'].astype(np.float64), d['atlas'], d['views'], d['io']
# head frame -> world as an affine map fitted on the V20 vertices (transform is a similarity)
A_h2w = np.linalg.lstsq(np.c_[Vh, np.ones(len(Vh))], Vw, rcond=None)[0]
to_world = lambda x: np.c_[x, np.ones(len(x))] @ A_h2w
print('fit residual mm', round(float(np.abs(to_world(Vh) - Vw).max() * 1000), 3), 'load', round(time.perf_counter() - t0, 1), flush=True)


def vnormals(v, f):
    t_ = v[f]; n = np.cross(t_[:, 1] - t_[:, 0], t_[:, 2] - t_[:, 0]); o = np.zeros_like(v)
    for k in range(3): np.add.at(o, f[:, k], n)
    return o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-12)


def adjacency(n, f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); e = np.unique(np.sort(e, 1), axis=0)
    ij = np.r_[e, e[:, ::-1]]
    return coo_matrix((np.ones(len(ij)), (ij[:, 0], ij[:, 1])), shape=(n, n)).tocsr()


# ---------- FLAME render mesh (UV-split), midpoint subdivision with UVs, weld by position ----------
rv = template[atlas['render_to_template']]; rf = atlas['render_faces'].astype(np.int64); ruv = atlas['uv'].astype(np.float64)
sv, sf = rv, rf; suv = ruv
for _ in range(SUBDIV):
    sv, sf, attr = trimesh.remesh.subdivide(sv, sf, vertex_attributes={'uv': suv})
    suv = attr['uv']
sv = np.asarray(sv, np.float64); sf = np.asarray(sf, np.int64); suv = np.asarray(suv, np.float64)
key = np.round(sv * 1e7).astype(np.int64)
_, first, weld = np.unique(key, axis=0, return_index=True, return_inverse=True); weld = weld.ravel()
wv = sv[first]; wf = weld[sf]
print('FLAME subdivided: split', len(sv), 'welded', len(wv), 'faces', len(wf), flush=True)

# ---------- smooth base (no subdivision facets), then shrink-wrap to V20 ----------
_m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(wv), o3d.utility.Vector3iVector(wf.astype(np.int32)))
base = np.asarray(_m.filter_smooth_taubin(number_of_iterations=10).vertices)
Adj = adjacency(len(base), wf); deg = np.asarray(Adj.sum(1)).ravel(); Lap = diags(deg) - Adj
from scipy.sparse.linalg import spsolve
sn = vnormals(Vh, Fv)
ray_v20 = o3d.t.geometry.RaycastingScene()
ray_v20.add_triangles(o3d.core.Tensor(Vh.astype(np.float32)), o3d.core.Tensor(Fv.astype(np.uint32)))
tip = template[TIP_VERTEX]
dn = np.sqrt(((base[:, 0] - tip[0]) / 0.034) ** 2 + ((base[:, 1] - tip[1]) / 0.050) ** 2 + ((base[:, 2] - tip[2]) / 0.045) ** 2)
nose = np.clip(1.0 - dn ** 2, 0, 1) ** 2
FACE_STIFF, NOSE_STIFF = 3.0, 0.15
stiff = FACE_STIFF * (1 - nose) + NOSE_STIFF * nose
Sd = diags(np.sqrt(stiff))
cur = base.copy()
for it, gate in enumerate([0.030, 0.012, 0.006]):
    n = vnormals(cur, wf)
    hit = ray_v20.compute_closest_points(o3d.core.Tensor(cur.astype(np.float32)))
    q = hit['points'].numpy().astype(np.float64)
    tri = hit['primitive_ids'].numpy(); bb = hit['primitive_uvs'].numpy(); bary = np.c_[1 - bb.sum(1), bb]
    qn = np.einsum('nk,nkc->nc', bary, sn[Fv[tri]]); qn /= np.maximum(np.linalg.norm(qn, axis=1, keepdims=True), 1e-12)
    signed = ((q - cur) * n).sum(1); dist = np.linalg.norm(q - cur, axis=1)
    ok = (dist < gate) & ((n * qn).sum(1) > 0.5)
    w = np.where(ok, 1.0, 0.0) + 1e-3
    disp = spsolve((diags(w) + Sd @ Lap @ Sd).tocsc(), w * np.where(ok, signed, 0.0))
    cur = cur + n * disp[:, None]
    print(f'wrap {it}: matched {ok.mean():.3f}  median |d| {np.median(np.abs(signed[ok])) * 1000:.2f} mm', flush=True)
hit = ray_v20.compute_closest_points(o3d.core.Tensor(cur.astype(np.float32)))
res_mm = np.linalg.norm(hit['points'].numpy() - cur, axis=1) * 1000
print('residual to V20 mm: median', round(float(np.median(res_mm)), 2), 'p95', round(float(np.percentile(res_mm, 95)), 2),
      'nose median', round(float(np.median(res_mm[nose > 0.5])), 2), flush=True)
# FLAME is never shown where V20 has no surface (neck below the scan, ear flaps, ...): faces whose
# vertices did not land on V20 are dropped, the largest connected piece is kept.
on_v20 = res_mm < 2.0
fkeep = on_v20[wf].all(1)
# small off-V20 patches (rough hair, between scan layers) are holes, not missing regions: keep them
offf = np.flatnonzero(~fkeep)
lo = trimesh.graph.connected_component_labels(trimesh.Trimesh(cur, wf[offf], process=False).face_adjacency, node_count=len(offf))
small_patch = np.bincount(lo)[lo] < 400
fkeep[offf[small_patch]] = True
lab =trimesh.graph.connected_component_labels(trimesh.Trimesh(cur, wf[fkeep], process=False).face_adjacency, node_count=int(fkeep.sum()))
kf = np.flatnonzero(fkeep)[lab == np.argmax(np.bincount(lab))]
face_keep = np.zeros(len(wf), bool); face_keep[kf] = True
print('FLAME faces kept on V20', round(float(face_keep.mean()), 3), flush=True)
W_V = cur; Nw = vnormals(W_V, wf)

# reference (F-finished V20) colour at every clean vertex
tri = hit['primitive_ids'].numpy(); bb = hit['primitive_uvs'].numpy(); bary = np.c_[1 - bb.sum(1), bb]
refv = np.einsum('nk,nkc->nc', bary, Cv[Fv[tri]]); ref0v = np.einsum('nk,nkc->nc', bary, C0v[Fv[tri]])
print('surface done', round(time.perf_counter() - t0, 1), 's', flush=True)

# ---------- texel raster in FLAME UV ----------
px = suv * SIZE; px[:, 1] = SIZE - px[:, 1]                       # image rows go down; glTF uv v is flipped on export below
tid = np.full((SIZE, SIZE), -1, np.int32)
pts = np.round(px[sf] * 16).astype(np.int32)
for i in range(len(sf)):
    cv2.fillPoly(tid, [pts[i]], int(i), lineType=cv2.LINE_8, shift=4)
ys, xs = np.nonzero(tid >= 0); t = tid[ys, xs]
uvp = np.c_[xs + .5, ys + .5]
a, b_, c = px[sf[t, 0]], px[sf[t, 1]], px[sf[t, 2]]
den = (b_[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b_[:, 0]) * (a[:, 1] - c[:, 1])
den = np.where(np.abs(den) < 1e-12, 1e-12, den)
w0 = ((b_[:, 1] - c[:, 1]) * (uvp[:, 0] - c[:, 0]) + (c[:, 0] - b_[:, 0]) * (uvp[:, 1] - c[:, 1])) / den
w1 = ((c[:, 1] - a[:, 1]) * (uvp[:, 0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (uvp[:, 1] - c[:, 1])) / den
Wb = np.clip(np.c_[w0, w1, 1 - w0 - w1], 0, 1); Wb /= Wb.sum(1, keepdims=True)
vi = weld[sf[t]]                                                   # welded vertex ids per texel corner
X = np.einsum('nk,nkc->nc', Wb, W_V[vi])
NX = np.einsum('nk,nkc->nc', Wb, Nw[vi]); NX /= np.maximum(np.linalg.norm(NX, axis=1, keepdims=True), 1e-12)
REF = np.einsum('nk,nkc->nc', Wb, refv[vi]); REF0 = np.einsum('nk,nkc->nc', Wb, ref0v[vi])
uva = suv[sf]; tex_area = np.abs(np.cross(uva[:, 1] - uva[:, 0], uva[:, 2] - uva[:, 0])) / 2 * SIZE * SIZE
fa = tex_area[np.isin(np.arange(len(sf)), np.unique(t))]
print('texels', len(X), 'triangle texel area median', round(float(np.median(tex_area)), 1),
      'nose median', round(float(np.median(tex_area[nose[weld[sf]].mean(1) > 0.5])), 1), flush=True)

# ---------- photo blend (world space, visibility on the clean mesh) ----------
Xw, Vcw = to_world(X), to_world(W_V)
Rm = A_h2w[:3]; NXw = NX @ Rm; NXw /= np.linalg.norm(NXw, axis=1, keepdims=True)
Nvw = Nw @ Rm; Nvw /= np.linalg.norm(Nvw, axis=1, keepdims=True)
ray = o3d.t.geometry.RaycastingScene(); ray.add_triangles(o3d.core.Tensor(Vcw.astype(np.float32)), o3d.core.Tensor(wf.astype(np.uint32)))
labv = lambda rgb: cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.float32)[None] / 255, cv2.COLOR_RGB2LAB)[0].astype(np.float64)


def remap(img, p):
    o_ = np.empty(len(p), np.float32)
    for i in range(0, len(p), 16000):
        q_ = p[i:i + 16000]; o_[i:i + len(q_)] = cv2.remap(img, q_[:, :1], q_[:, 1:2], cv2.INTER_LINEAR).ravel()
    return o_


def blend(Xp, Np, ref, label):
    acc = np.zeros((len(Xp), 3)); ws = np.zeros(len(Xp)); best = np.zeros(len(Xp))
    for v in views:
        if v['slot'] == 'base': continue
        R, tt = v['w2c'][:, :3], v['w2c'][:, 3]; loc = -R.T @ tt
        dvec = loc - Xp; dist = np.linalg.norm(dvec, axis=1); dvec /= dist[:, None]
        facing = (Np * dvec).sum(1)
        pc = Xp @ R.T + tt; q_ = pc @ v['K'].T
        pix = np.c_[q_[:, :2] / q_[:, 2:3], np.ones(len(Xp))] @ np.linalg.inv(v['o2m']).T; xy = pix[:, :2] / pix[:, 2:3]
        h_, w_ = v['rgb'].shape[:2]
        cand = np.flatnonzero((facing > 0.2) & (pc[:, 2] > 0) & (xy[:, 0] >= 1) & (xy[:, 0] < w_ - 2) & (xy[:, 1] >= 1) & (xy[:, 1] < h_ - 2))
        th = np.empty(len(cand), np.float32)
        for i in range(0, len(cand), 2_000_000):
            cc = cand[i:i + 2_000_000]
            th[i:i + len(cc)] = ray.cast_rays(o3d.core.Tensor(np.c_[np.broadcast_to(loc, (len(cc), 3)), Xp[cc] - loc].astype(np.float32)))['t_hit'].numpy()
        vis = cand[np.abs(th - 1) * dist[cand] < 0.01 * io]
        mk = cv2.erode(v['mask'].astype(np.float32), np.ones((7, 7), np.uint8))
        p_ = xy[vis].astype(np.float32); keep = remap(mk, p_) > 0.5; vis, p_ = vis[keep], p_[keep]
        col = np.stack([remap(np.ascontiguousarray(v['rgb'][..., k].astype(np.float32)), p_) for k in range(3)], 1)
        good = np.abs(labv(col)[:, 0] - ref[vis, 0]) < 28
        wgt = facing[vis] ** 4 * (1.5 if v['slot'] == 'front' else 1.0) * good
        acc[vis] += col * wgt[:, None]; ws[vis] += wgt; best[vis] = np.maximum(best[vis], facing[vis] * good)
    seen = ws > 1e-9
    o_ = np.zeros((len(Xp), 3)); o_[seen] = acc[seen] / ws[seen, None]
    print(label, 'seen', round(float(seen.mean()), 3), flush=True)
    return o_, seen, best


photo, seen, best = blend(Xw, NXw, labv(REF), 'texels')
vphoto, vseen, vbest = blend(Vcw, Nvw, labv(refv), 'vertices')

# low-frequency tone from F (offset smoothed on the clean mesh), fine detail from the photo
off = np.zeros((len(W_V), 3)); off[vseen] = labv(refv[vseen]) - labv(vphoto[vseen])
Pj = diags(1 / np.maximum(deg, 1)) @ Adj
wv_ = vseen.astype(np.float64); num, dd = off * wv_[:, None], wv_.copy()
edge_mm = float(np.median(np.linalg.norm(W_V[wf[:, 0]] - W_V[wf[:, 1]], axis=1)) * 1000)
iters = max(4, int(round((3.0 / max(edge_mm, 0.1)) ** 2)))        # ~3 mm diffusion radius, as in the A texture
for _ in range(iters): num, dd = Pj @ num, Pj @ dd
off_s = num / np.maximum(dd, 1e-6)[:, None]
off_t = np.einsum('nk,nkc->nc', Wb, off_s[vi])
full = labv(photo) + off_t
trust = np.clip((best - 0.5) / 0.3, 0, 1) * seen
mix = labv(REF) * (1 - trust[:, None]) + full * trust[:, None]
print('edge mm', round(edge_mm, 2), 'tone iters', iters, 'full photo texels', round(float((trust > .99).mean()), 3), 'F-only', round(float((trust < .01).mean()), 3), flush=True)

# nostril cavities: keep the darker V20 basal paint (FLAME nostrils are shallow, photos never see inside)
rel = (X - tip)
Nh = NX
nostril = (np.abs(rel[:, 0]) < 0.019) & (rel[:, 1] < 0) & (rel[:, 1] > -0.016) & (rel[:, 2] > -0.025) & (Nh[:, 1] < -0.5)
mixL = mix[:, 0]; refL = labv(REF0)[:, 0]
dark_nos = nostril & (refL < mixL - 5)
mix[dark_nos, 0] = refL[dark_nos]
print('nostril texels', int(nostril.sum()), 'darkened', int(dark_nos.sum()), flush=True)
tex_vals = cv2.cvtColor(mix.astype(np.float32)[None], cv2.COLOR_LAB2RGB)[0] * 255

tex = np.zeros((SIZE, SIZE, 3), np.float32); tex[ys, xs] = tex_vals
filled = np.zeros((SIZE, SIZE), bool); filled[ys, xs] = True
for _ in range(64):
    grow = cv2.dilate(filled.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~filled
    if not grow.any(): break
    blur = cv2.blur(tex * filled[..., None], (3, 3)); cnt = cv2.blur(filled.astype(np.float32), (3, 3))
    tex[grow] = blur[grow] / np.maximum(cnt[grow, None], 1e-6); filled |= grow
tex[~filled] = tex[filled].mean(0)
tex8 = np.clip(tex, 0, 255).astype(np.uint8)
Image.fromarray(tex8).save(out / f'FLAME_clean_tex_{SIZE}.png')

# per-vertex version (same blend) for comparison
vt = np.clip((vbest - 0.5) / 0.3, 0, 1) * vseen
vmix = labv(refv) * (1 - vt[:, None]) + (labv(vphoto) + off_s) * vt[:, None]
vcol = np.clip(cv2.cvtColor(vmix.astype(np.float32)[None], cv2.COLOR_LAB2RGB)[0] * 255, 0, 255).astype(np.uint8)

# ---------- export (FLAME head frame) ----------
split_pos = W_V[weld]
split_n = Nw[weld]
mat = trimesh.visual.material.PBRMaterial(name='Skin', baseColorTexture=Image.fromarray(tex8), metallicFactor=0.0, roughnessFactor=0.85)
sfk = sf[face_keep]; usd, inv = np.unique(sfk, return_inverse=True)
mesh = trimesh.Trimesh(split_pos[usd], inv.reshape(-1, 3), vertex_normals=split_n[usd],
                       visual=trimesh.visual.TextureVisuals(uv=suv[usd], material=mat), process=False)
mesh.export(out / f'FLAME_clean_tex.glb')
trimesh.Trimesh(W_V, wf[face_keep], vertex_colors=vcol, process=False).export(out / 'FLAME_clean_vertex.glb')
report = {'size': SIZE, 'subdiv': SUBDIV, 'welded_vertices': int(len(W_V)), 'faces': int(len(wf)),
          'residual_mm_median': round(float(np.median(res_mm)), 2), 'residual_mm_p95': round(float(np.percentile(res_mm, 95)), 2),
          'texel_seen': round(float(seen.mean()), 3), 'seconds': round(time.perf_counter() - t0, 1)}
(out / 'report_clean.json').write_text(json.dumps(report, indent=1))
print(json.dumps(report), flush=True)
