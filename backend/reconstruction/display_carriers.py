"""Clean carrier meshes for the textured display modes (all in the FLAME head frame, metres, y up, z fwd).

remesh: template-free. The V20 F surface itself, heavily smoothed and decimated (fold-free, regular),
        UVs unwrapped per scan with xatlas. The whole V20 head is kept (no template shape anywhere).
ict:    ICT-FaceKit Light (MIT, USC ICT) face + back-of-head topology with its own UVs. Aligned to the
        fitted FLAME by 8 anatomical landmarks, then identity PCA (100 modes) fitted to V20, so the
        carrier starts close before the shared shrink-wrap. Only parts lying on V20 are shown.
The shared wrap/bake lives in flame_display.carrier_display_scene.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from .flame_display import TEXTURE_SIZE, _normals

REMESH_TARGET_FACES = 120_000
REMESH_PRE_SMOOTH = 100              # Taubin iterations before decimation: scan grooves must not survive
REMESH_FACE_STIFFNESS = 30.0          # base is V20 itself: fold-scale displacement must be smoothed harder
ICT_SUBDIVISIONS = 1
ICT_DEFAULT_DIR = Path(__file__).resolve().parents[2] / 'models' / 'ict_facekit'
ICT_VERTICES = 11248                    # Face [0:9408] + Head and Neck [9409:11247]
ICT_FACE_VERTICES = 9409
# FLAME mediapipe embedding ids <-> ICT Multi-PIE 68 ids (nose tip, eye corners, mouth corners, nose root)
MEDIAPIPE_IDS = [4, 33, 133, 362, 263, 61, 291, 168]
IBUG68_IDS = [30, 36, 39, 42, 45, 48, 54, 27]
ICT_IBUG68 = [1225, 1888, 1052, 367, 1719, 1722, 2199, 1447, 966, 3661, 4390, 3927, 3924, 2608, 3272, 4088, 3443, 268,
              493, 1914, 2044, 1401, 3615, 4240, 4114, 2734, 2509, 978, 4527, 4942, 4857, 1140, 2075, 1147, 4269, 3360,
              1507, 1542, 1537, 1528, 1518, 1511, 3742, 3751, 3756, 3721, 3725, 3732, 5708, 5695, 2081, 0, 4275, 6200,
              6213, 6346, 6461, 5518, 5957, 5841, 5702, 5711, 5533, 6216, 6207, 6470, 5517, 5966]


def _weld_split(v, f, uv):
    _, first, weld = np.unique(np.round(v * 1e7).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    weld = weld.ravel()
    return v[first], weld[f], weld


# ---------------------------------------------------------------- remesh (template-free)
def remesh_carrier(surface_head, surface_faces, target_faces=REMESH_TARGET_FACES):
    import open3d as o3d
    import xatlas
    t0 = time.perf_counter()
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(surface_head, np.float64)),
                                  o3d.utility.Vector3iVector(np.asarray(surface_faces, np.int32)))
    m = m.filter_smooth_taubin(number_of_iterations=REMESH_PRE_SMOOTH)
    m = m.simplify_quadric_decimation(target_number_of_triangles=int(target_faces))
    m.remove_degenerate_triangles(); m.remove_duplicated_triangles(); m.remove_unreferenced_vertices()
    m.remove_non_manifold_edges(); m.remove_unreferenced_vertices()
    v = np.asarray(m.vertices, np.float64); f = np.asarray(m.triangles, np.int64)
    # decimation slivers (long spikes): drop triangles with an edge far above the typical length
    el = np.linalg.norm(v[f] - v[np.roll(f, 1, axis=1)], axis=2).max(1)
    f = f[el < 6 * np.median(el)]
    used, inv = np.unique(f, return_inverse=True); v, f = v[used], inv.reshape(-1, 3)
    t1 = time.perf_counter()
    atlas = xatlas.Atlas(); atlas.add_mesh(v.astype(np.float32), f.astype(np.uint32))
    chart = xatlas.ChartOptions(); chart.max_iterations = 1
    pack = xatlas.PackOptions(); pack.resolution = TEXTURE_SIZE; pack.padding = 2; pack.bilinear = True
    atlas.generate(chart, pack)
    vmap, fi, uv = atlas[0]
    report = {'remesh_faces': int(len(f)), 'remesh_seconds': round(t1 - t0, 1), 'uv_unwrap_seconds': round(time.perf_counter() - t1, 1)}
    return {'name': 'remesh', 'vertices': v, 'faces': f, 'split_faces': np.asarray(fi, np.int64),
            'uv': np.asarray(uv, np.float64), 'weld': np.asarray(vmap, np.int64),
            'tex_size': (TEXTURE_SIZE, TEXTURE_SIZE), 'drop_off_surface': False, 'report': report,
            'face_stiffness': REMESH_FACE_STIFFNESS, 'pre_smooth': 0}


# ---------------------------------------------------------------- ICT-FaceKit
def ict_dir():
    return Path(os.environ.get('EHA_ICT_FACEKIT') or ICT_DEFAULT_DIR)


def _obj_vertices(path):
    lines = [l[2:] for l in Path(path).read_text().splitlines() if l.startswith('v ')]
    return np.array(' '.join(lines[:ICT_VERTICES]).split(), np.float64).reshape(-1, 3)


def load_ict(directory=None):
    """Neutral + identity basis (metres) and the skin topology with UVs; cached as npz next to the model."""
    directory = Path(directory or ict_dir())
    cache = directory / 'eha_ict_light_cache.npz'
    if cache.exists():
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    obj = directory / 'FaceXModel' / 'generic_neutral_mesh.obj'
    vt, faces_v, faces_t = [], [], []
    material = None
    for line in obj.read_text().splitlines():
        if line.startswith('vt '):
            vt.append([float(x) for x in line.split()[1:3]])
        elif line.startswith('usemtl '):
            material = line.split()[1]
        elif line.startswith('f ') and material in ('M_Face', 'M_BackHead'):
            idx = [p.split('/') for p in line.split()[1:]]
            vv = [int(p[0]) - 1 for p in idx]; tt = [int(p[1]) - 1 for p in idx]
            if max(vv) >= ICT_VERTICES:                            # eyelid / eye-blend parts share the material
                continue
            for k in range(1, len(vv) - 1):                       # fan triangulation of quads
                faces_v.append([vv[0], vv[k], vv[k + 1]]); faces_t.append([tt[0], tt[k], tt[k + 1]])
    neutral = _obj_vertices(obj) * 0.01                              # cm -> m
    ids = np.stack([_obj_vertices(directory / 'FaceXModel' / f'identity{i:03d}.obj') * 0.01 - neutral for i in range(100)])
    data = {'neutral': neutral, 'identity': ids.astype(np.float32), 'vt': np.asarray(vt, np.float64),
            'faces_v': np.asarray(faces_v, np.int64), 'faces_t': np.asarray(faces_t, np.int64)}
    np.savez_compressed(cache, **data)
    return data


def _fill_holes(split_v, split_f, split_uv, welded_f, max_perimeter_m=0.20):
    """Close the eye and mouth openings of the ICT skin (eyeballs / mouth socket are separate parts).
    Boundary loops are found on the welded topology; every loop shorter than max_perimeter_m (eyes, mouth; not the neck rim) is fan-filled
    around its centroid, the centre UV is the mean of the loop's UVs (the opening is empty in UV space)."""
    e = np.concatenate([welded_f[:, [0, 1]], welded_f[:, [1, 2]], welded_f[:, [2, 0]]])
    es = np.concatenate([split_f[:, [0, 1]], split_f[:, [1, 2]], split_f[:, [2, 0]]])
    key = np.sort(e, 1); _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    border = cnt[inv.ravel()] == 1
    nxt = {int(a): (int(b), int(sa), int(sb)) for (a, b), (sa, sb) in zip(e[border], es[border])}
    loops, seen = [], set()
    for start in list(nxt):
        if start in seen:
            continue
        loop, cur = [], start
        while cur not in seen and cur in nxt:
            seen.add(cur); loop.append(nxt[cur]); cur = nxt[cur][0]
        if cur == start and len(loop) > 2:
            loops.append(loop)
    verts, uvs, faces = [split_v], [split_uv], [split_f]
    n = len(split_v); filled = 0
    for loop in loops:                                            # the outer (neck) rim is excluded by its perimeter
        sidx = np.array([[l[1], l[2]] for l in loop])
        per = np.linalg.norm(split_v[sidx[:, 1]] - split_v[sidx[:, 0]], axis=1).sum()
        if per > max_perimeter_m:
            continue
        c = split_v[sidx[:, 0]].mean(0); cu = split_uv[sidx[:, 0]].mean(0)
        verts.append(c[None]); uvs.append(cu[None])
        faces.append(np.c_[sidx[:, 1], sidx[:, 0], np.full(len(sidx), n)]); n += 1; filled += 1
    return np.concatenate(verts), np.concatenate(faces), np.concatenate(uvs), filled


def _similarity(src, dst):
    ms, md = src.mean(0), dst.mean(0); a, b = src - ms, dst - md
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1, 1, d]) @ u.T
    scale = (s * [1, 1, d]).sum() / (a ** 2).sum()
    return scale, r, md - scale * r @ ms


def flame_landmarks(template, template_faces, embedding_path):
    with np.load(embedding_path) as e:
        rows = [int(np.flatnonzero(e['landmark_indices'] == i)[0]) for i in MEDIAPIPE_IDS]
        tri = np.asarray(template_faces)[e['lmk_face_idx'][rows]]; bary = e['lmk_b_coords'][rows]
    return np.einsum('nk,nkc->nc', bary, np.asarray(template, np.float64)[tri])


def ict_carrier(template, template_faces, embedding_path, surface_head, surface_faces, directory=None,
                subdivisions=ICT_SUBDIVISIONS, ridge=1e-2):
    import open3d as o3d
    import trimesh
    t0 = time.perf_counter()
    ict = load_ict(directory)
    neutral, basis = ict['neutral'], ict['identity'].astype(np.float64)
    # 1) similarity from 8 anatomical landmarks (ICT neutral -> fitted FLAME, head frame)
    src = neutral[[ICT_IBUG68[i] for i in IBUG68_IDS]]
    dst = flame_landmarks(template, template_faces, embedding_path)
    s, r, t = _similarity(src, dst)
    lmk_mm = float(np.linalg.norm((s * src @ r.T + t) - dst, axis=1).mean() * 1000)
    # 2) identity PCA + similarity refit to the V20 surface (face region, ICP correspondences)
    sv = np.asarray(surface_head, np.float64); sf = np.asarray(surface_faces, np.int64)
    ray = o3d.t.geometry.RaycastingScene()
    ray.add_triangles(o3d.core.Tensor(sv.astype(np.float32)), o3d.core.Tensor(sf.astype(np.uint32)))
    sn = _normals(sv, sf)
    coeff = np.zeros(len(basis))
    face_ids = np.arange(ICT_FACE_VERTICES)
    for gate in (0.020, 0.010, 0.006, 0.004):
        shape = neutral + np.tensordot(coeff, basis, 1)
        x = s * shape @ r.T + t
        n = _normals(x, ict['faces_v'])
        hit = ray.compute_closest_points(o3d.core.Tensor(x[face_ids].astype(np.float32)))
        q = hit['points'].numpy().astype(np.float64)
        tri = hit['primitive_ids'].numpy(); b = hit['primitive_uvs'].numpy(); bary = np.c_[1 - b.sum(1), b]
        qn = np.einsum('nk,nkc->nc', bary, sn[sf[tri]])
        ok = (np.linalg.norm(q - x[face_ids], axis=1) < gate) & ((n[face_ids] * qn).sum(1) > 0.5)
        sel = face_ids[ok]
        # similarity on current shape
        s, r, t = _similarity(shape[sel], q[ok])
        # identity coefficients: s R (neutral + B c) + t ~= q   (linear in c), ridge-regularised
        a = (s * np.einsum('kvc,dc->vdk', basis[:, sel], r)).reshape(-1, len(basis))
        y = (q[ok] - (s * neutral[sel] @ r.T + t)).ravel()
        coeff = np.linalg.solve(a.T @ a + ridge * len(sel) * 1e-4 * np.eye(len(basis)), a.T @ y)
    shape = neutral + np.tensordot(coeff, basis, 1)
    x = s * shape @ r.T + t
    # 3) UV-split skin mesh (face + back head), tiles packed side by side, midpoint-subdivided
    fv, ft, vt = ict['faces_v'], ict['faces_t'], ict['vt']
    pairs, inv = np.unique(np.stack([fv.ravel(), ft.ravel()], 1), axis=0, return_inverse=True)
    split_v = x[pairs[:, 0]]; split_uv = vt[pairs[:, 1]].copy(); split_f = inv.reshape(-1, 3)
    split_v, split_f, split_uv, filled = _fill_holes(split_v, split_f, split_uv, fv)
    tiles = np.floor(split_uv[:, 0]).astype(int); lo, hi = int(tiles.min()), int(tiles.max()); ntiles = hi - lo + 1
    split_uv[:, 0] = (split_uv[:, 0] - lo) / ntiles
    for _ in range(subdivisions):
        split_v, split_f, attr = trimesh.remesh.subdivide(split_v, split_f, vertex_attributes={'uv': split_uv})
        split_uv = attr['uv']
    split_v = np.asarray(split_v, np.float64); split_f = np.asarray(split_f, np.int64); split_uv = np.asarray(split_uv, np.float64)
    wv, wf, weld = _weld_split(split_v, split_f, split_uv)
    report = {'ict_holes_filled': filled, 'ict_landmark_error_mm': round(lmk_mm, 2), 'ict_identity_norm': round(float(np.linalg.norm(coeff)), 2),
              'ict_uv_tiles': int(ntiles), 'ict_fit_seconds': round(time.perf_counter() - t0, 1),
              'ict_license': 'MIT (USC ICT, ICT-FaceKit Light)'}
    return {'name': 'ict', 'vertices': wv, 'faces': wf, 'split_faces': split_f, 'uv': split_uv, 'weld': weld,
            'tex_size': (TEXTURE_SIZE * ntiles, TEXTURE_SIZE), 'drop_off_surface': True, 'report': report}
