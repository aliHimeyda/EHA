"""Display modes `flame` / `remesh` / `ict` share this module. Mode `flame`: the V20.2 shape carried by a clean FLAME mesh, with a photo texture in FLAME's UV atlas.

FLAME does not invent geometry here: wherever FLAME is shown it lies on the V20.2 surface (F finishing).
FLAME regions without a V20 counterpart (neck below the scan, ear flaps, ...) are dropped.
FLAME only contributes
  - clean, regular topology without the fusion folds / grooves of the scan (crack-free shading),
  - its ready UV atlas (no per-scan UV unwrapping, clean texture layout).

Steps (all geometry in the FLAME head frame, metres, y up, z forward):
1. FLAME render mesh (UV-split) -> midpoint subdivision carrying UVs -> weld by position.
2. Taubin-smoothed base shrink-wrapped to V20 along its normal; the signed displacement is smoothed
   on the mesh (small-scale folds filtered, nose kept with weak smoothing).
3. Texture: every texel -> 3D point -> photos (facing^4, front x1.5, visibility on the clean mesh,
   eroded head mask, samples far from the V20 F colour rejected). Low-frequency tone from F,
   fine detail from the photo; grazing / unseen -> F colour; nostril cavities keep V20's dark paint.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

TIP_VERTEX = 3564
SUBDIVISIONS = 2
TEXTURE_SIZE = 2048
FACE_STIFFNESS = 3.0
NOSE_STIFFNESS = 0.15
WRAP_GATES_M = (0.030, 0.012, 0.006)
ON_SURFACE_MM = 2.0
SMALL_HOLE_FACES = 400
REJECT_DL = 28.0


def _normals(v, f):
    t = v[f]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); out = np.zeros_like(v)
    for k in range(3):
        np.add.at(out, f[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def _adjacency(n, f):
    from scipy.sparse import coo_matrix
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); e = np.unique(np.sort(e, 1), axis=0)
    ij = np.r_[e, e[:, ::-1]]
    return coo_matrix((np.ones(len(ij)), (ij[:, 0], ij[:, 1])), shape=(n, n)).tocsr()


def _lab(rgb):
    return cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.float32)[None] / 255, cv2.COLOR_RGB2LAB)[0].astype(np.float64)


def _rgb(lab):
    return cv2.cvtColor(lab.astype(np.float32)[None], cv2.COLOR_LAB2RGB)[0] * 255


def _components(vertices, faces):
    import trimesh
    if not len(faces):
        return np.zeros(0, np.int64)
    return trimesh.graph.connected_component_labels(trimesh.Trimesh(vertices, faces, process=False).face_adjacency,
                                                    node_count=len(faces))


def subdivided_flame(template, atlas, subdivisions=SUBDIVISIONS):
    """UV-split FLAME render mesh, midpoint-subdivided. Returns split (v, f, uv) and the weld map."""
    import trimesh
    v = np.asarray(template, np.float64)[np.asarray(atlas['render_to_template'], np.int64)]
    f = np.asarray(atlas['render_faces'], np.int64); uv = np.asarray(atlas['uv'], np.float64)
    for _ in range(subdivisions):
        v, f, attr = trimesh.remesh.subdivide(v, f, vertex_attributes={'uv': uv})
        uv = attr['uv']
    v = np.asarray(v, np.float64); f = np.asarray(f, np.int64); uv = np.asarray(uv, np.float64)
    _, first, weld = np.unique(np.round(v * 1e7).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    return v, f, uv, first, weld.ravel()


def wrap_to_surface(base_v, faces, surface_v, surface_f, tip, face_stiffness=FACE_STIFFNESS, pre_smooth=10):
    """Shrink-wrap a clean mesh onto the measured surface; returns vertices and per-vertex residual (mm)."""
    import open3d as o3d
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(base_v), o3d.utility.Vector3iVector(faces.astype(np.int32)))
    cur = np.asarray(mesh.filter_smooth_taubin(number_of_iterations=pre_smooth).vertices) if pre_smooth > 0 else np.array(base_v, np.float64)
    adj = _adjacency(len(cur), faces); lap = diags(np.asarray(adj.sum(1)).ravel()) - adj
    dn = np.sqrt(((cur[:, 0] - tip[0]) / 0.034) ** 2 + ((cur[:, 1] - tip[1]) / 0.050) ** 2 + ((cur[:, 2] - tip[2]) / 0.045) ** 2)
    nose = np.clip(1.0 - dn ** 2, 0, 1) ** 2
    s = diags(np.sqrt(face_stiffness * (1 - nose) + NOSE_STIFFNESS * nose))
    sn = _normals(surface_v, surface_f)
    ray = o3d.t.geometry.RaycastingScene()
    ray.add_triangles(o3d.core.Tensor(surface_v.astype(np.float32)), o3d.core.Tensor(surface_f.astype(np.uint32)))
    for gate in WRAP_GATES_M:
        n = _normals(cur, faces)
        hit = ray.compute_closest_points(o3d.core.Tensor(cur.astype(np.float32)))
        q = hit['points'].numpy().astype(np.float64)
        tri = hit['primitive_ids'].numpy(); b = hit['primitive_uvs'].numpy(); bary = np.c_[1 - b.sum(1), b]
        qn = np.einsum('nk,nkc->nc', bary, sn[surface_f[tri]]); qn /= np.maximum(np.linalg.norm(qn, axis=1, keepdims=True), 1e-12)
        signed = ((q - cur) * n).sum(1)
        ok = (np.linalg.norm(q - cur, axis=1) < gate) & ((n * qn).sum(1) > 0.5)
        w = np.where(ok, 1.0, 0.0) + 1e-3
        disp = spsolve((diags(w) + s @ lap @ s).tocsc(), w * np.where(ok, signed, 0.0))
        cur = cur + n * disp[:, None]
    hit = ray.compute_closest_points(o3d.core.Tensor(cur.astype(np.float32)))
    tri = hit['primitive_ids'].numpy(); b = hit['primitive_uvs'].numpy()
    residual_mm = np.linalg.norm(hit['points'].numpy() - cur, axis=1) * 1000
    return cur, residual_mm, nose, tri, np.c_[1 - b.sum(1), b]


def faces_on_surface(vertices, faces, residual_mm):
    """Faces lying on the measured surface (small off-surface patches count as holes and are kept)."""
    keep = (residual_mm < ON_SURFACE_MM)[faces].all(1)
    off = np.flatnonzero(~keep)
    if len(off):
        lab = _components(vertices, faces[off])
        keep[off[np.bincount(lab)[lab] < SMALL_HOLE_FACES]] = True
    on = np.flatnonzero(keep)
    lab = _components(vertices, faces[on])
    out = np.zeros(len(faces), bool)
    if len(on):
        out[on[lab == np.argmax(np.bincount(lab))]] = True
    return out


def _raster(uv, faces, width, height):
    px = np.c_[uv[:, 0] * width, (1 - uv[:, 1]) * height]
    tid = np.full((height, width), -1, np.int32)
    pts = np.round(px[faces] * 16).astype(np.int32)
    for i in range(len(faces)):
        cv2.fillPoly(tid, [pts[i]], int(i), lineType=cv2.LINE_8, shift=4)
    ys, xs = np.nonzero(tid >= 0); t = tid[ys, xs]
    p = np.c_[xs + .5, ys + .5]
    a, b, c = px[faces[t, 0]], px[faces[t, 1]], px[faces[t, 2]]
    den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    w0 = ((b[:, 1] - c[:, 1]) * (p[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (p[:, 1] - c[:, 1])) / den
    w1 = ((c[:, 1] - a[:, 1]) * (p[:, 0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (p[:, 1] - c[:, 1])) / den
    w = np.clip(np.c_[w0, w1, 1 - w0 - w1], 0, 1); w /= w.sum(1, keepdims=True)
    return ys, xs, t, w


def _remap(img, p):
    out = np.empty(len(p), np.float32)
    for i in range(0, len(p), 16000):
        q = p[i:i + 16000]; out[i:i + len(q)] = cv2.remap(img, q[:, :1], q[:, 1:2], cv2.INTER_LINEAR).ravel()
    return out


def _photo_blend(points, normals, ref_lab, views, masks, ray, interocular):
    import open3d as o3d
    acc = np.zeros((len(points), 3)); ws = np.zeros(len(points)); best = np.zeros(len(points))
    for view, mask in zip(views, masks):
        if view.slot == 'base':
            continue
        r, t = view.world_to_camera[:, :3], view.world_to_camera[:, 3]; loc = -r.T @ t
        dvec = loc - points; dist = np.linalg.norm(dvec, axis=1); dvec /= dist[:, None]
        facing = (normals * dvec).sum(1)
        pc = points @ r.T + t; q = pc @ view.camera_k.T
        pix = np.c_[q[:, :2] / q[:, 2:3], np.ones(len(points))] @ np.linalg.inv(view.original_to_model_px).T
        xy = pix[:, :2] / pix[:, 2:3]
        h, w = view.original_rgb.shape[:2]
        cand = np.flatnonzero((facing > 0.2) & (pc[:, 2] > 0) & (xy[:, 0] >= 1) & (xy[:, 0] < w - 2)
                              & (xy[:, 1] >= 1) & (xy[:, 1] < h - 2))
        th = np.empty(len(cand), np.float32)
        for i in range(0, len(cand), 2_000_000):
            cc = cand[i:i + 2_000_000]
            rays = np.c_[np.broadcast_to(loc, (len(cc), 3)), points[cc] - loc].astype(np.float32)
            th[i:i + len(cc)] = ray.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy()
        vis = cand[np.abs(th - 1) * dist[cand] < 0.01 * interocular]
        p = xy[vis].astype(np.float32); keep = _remap(mask, p) > 0.5; vis, p = vis[keep], p[keep]
        col = np.stack([_remap(np.ascontiguousarray(view.original_rgb[..., k].astype(np.float32)), p) for k in range(3)], 1)
        good = np.abs(_lab(col)[:, 0] - ref_lab[vis, 0]) < REJECT_DL
        wgt = facing[vis] ** 4 * (1.5 if view.slot == 'front' else 1.0) * good
        acc[vis] += col * wgt[:, None]; ws[vis] += wgt; best[vis] = np.maximum(best[vis], facing[vis] * good)
    seen = ws > 1e-9
    out = np.zeros((len(points), 3)); out[seen] = acc[seen] / ws[seen, None]
    return out, seen, best


def flame_carrier(template, atlas, subdivisions=SUBDIVISIONS):
    """Clean FLAME carrier: welded vertices/faces + UV-split faces/uv + split->welded map."""
    split_v, split_f, split_uv, first, weld = subdivided_flame(template, atlas, subdivisions)
    return {'name': 'flame', 'vertices': split_v[first], 'faces': weld[split_f], 'split_faces': split_f,
            'uv': split_uv, 'weld': weld, 'tex_size': (TEXTURE_SIZE, TEXTURE_SIZE), 'drop_off_surface': True}


def flame_display_scene(bundle, template, atlas, transform, surface_vertices, surface_faces, surface_colors,
                        raw_colors, interocular):
    return carrier_display_scene(bundle, flame_carrier(template, atlas), np.asarray(template)[TIP_VERTEX], transform,
                                 surface_vertices, surface_faces, surface_colors, raw_colors, interocular)


def carrier_display_scene(bundle, carrier, tip, transform, surface_vertices, surface_faces, surface_colors,
                          raw_colors, interocular):
    """Wrap a clean carrier mesh (FLAME head frame) onto the V20 F surface and bake the photo texture
    into the carrier's UVs. Returns (trimesh.Scene, report)."""
    import open3d as o3d
    import trimesh
    from PIL import Image
    from scipy.sparse import diags
    t0 = time.perf_counter()
    sv_world = np.asarray(surface_vertices, np.float64); sf = np.asarray(surface_faces, np.int64)
    sv = np.asarray(transform.inverse(sv_world), np.float64)
    colors = np.asarray(surface_colors, np.float64)[:, :3]; raw = np.asarray(raw_colors, np.float64)[:, :3]
    # head frame -> world: affine fitted on the V20 vertices (the transform is a similarity)
    h2w = np.linalg.lstsq(np.c_[sv, np.ones(len(sv))], sv_world, rcond=None)[0]
    to_world = lambda x: np.c_[x, np.ones(len(x))] @ h2w

    wv, wf = np.asarray(carrier['vertices'], np.float64), np.asarray(carrier['faces'], np.int64)
    split_f, split_uv, weld = carrier['split_faces'], carrier['uv'], carrier['weld']
    tw, th = carrier['tex_size']
    tip = np.asarray(tip, np.float64)
    vertices, residual_mm, nose, tri, bary = wrap_to_surface(wv, wf, sv, sf, tip, carrier.get('face_stiffness', FACE_STIFFNESS),
                                                             carrier.get('pre_smooth', 10))
    keep = faces_on_surface(vertices, wf, residual_mm) if carrier.get('drop_off_surface', True) else np.ones(len(wf), bool)
    normals = _normals(vertices, wf)
    ref = np.einsum('nk,nkc->nc', bary, colors[sf[tri]]); ref_raw = np.einsum('nk,nkc->nc', bary, raw[sf[tri]])
    t_geo = time.perf_counter() - t0

    # texel points
    ys, xs, t, w = _raster(split_uv, split_f, tw, th)
    vi = weld[split_f[t]]
    pts = np.einsum('nk,nkc->nc', w, vertices[vi])
    nrm = np.einsum('nk,nkc->nc', w, normals[vi]); nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    ref_t = np.einsum('nk,nkc->nc', w, ref[vi]); ref_raw_t = np.einsum('nk,nkc->nc', w, ref_raw[vi])

    rot = h2w[:3]
    to_wn = lambda n: (lambda m: m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12))(n @ rot)
    vw = to_world(vertices)
    ray = o3d.t.geometry.RaycastingScene()
    ray.add_triangles(o3d.core.Tensor(vw.astype(np.float32)), o3d.core.Tensor(wf[keep].astype(np.uint32)))
    views = list(bundle.views)
    masks = [cv2.erode(np.isin(bundle.segment_categories(v.original_rgb), [1, 2, 3]).astype(np.float32), np.ones((7, 7), np.uint8))
             for v in views]
    photo, seen, best = _photo_blend(to_world(pts), to_wn(nrm), _lab(ref_t), views, masks, ray, interocular)
    vphoto, vseen, _ = _photo_blend(vw, to_wn(normals), _lab(ref), views, masks, ray, interocular)

    # low-frequency tone from F: LAB offset (F - photo) smoothed on the mesh over ~3 mm
    adj = _adjacency(len(vertices), wf); deg = np.asarray(adj.sum(1)).ravel()
    step = diags(1 / np.maximum(deg, 1)) @ adj
    off = np.zeros((len(vertices), 3)); off[vseen] = _lab(ref[vseen]) - _lab(vphoto[vseen])
    num, den = off * vseen[:, None], vseen.astype(np.float64)
    edge_mm = float(np.median(np.linalg.norm(vertices[wf[:, 0]] - vertices[wf[:, 1]], axis=1)) * 1000)
    for _ in range(max(4, int(round((3.0 / max(edge_mm, 0.1)) ** 2)))):
        num, den = step @ num, step @ den
    off_t = np.einsum('nk,nkc->nc', w, (num / np.maximum(den, 1e-6)[:, None])[vi])
    trust = np.clip((best - 0.5) / 0.3, 0, 1) * seen
    mix = _lab(ref_t) * (1 - trust[:, None]) + (_lab(photo) + off_t) * trust[:, None]

    # nostril cavities: photos never see inside, keep the darker V20 basal paint
    rel = pts - tip
    nostril = (np.abs(rel[:, 0]) < 0.019) & (rel[:, 1] < 0) & (rel[:, 1] > -0.016) & (rel[:, 2] > -0.025) & (nrm[:, 1] < -0.5)
    raw_l = _lab(ref_raw_t)[:, 0]
    dark = nostril & (raw_l < mix[:, 0] - 5)
    mix[dark, 0] = raw_l[dark]

    tex = np.zeros((th, tw, 3), np.float32); tex[ys, xs] = _rgb(mix)
    filled = np.zeros((th, tw), bool); filled[ys, xs] = True
    for _ in range(64):  # gutters: bilinear / mip filtering must not pull in black
        grow = cv2.dilate(filled.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~filled
        if not grow.any():
            break
        blur = cv2.blur(tex * filled[..., None], (3, 3)); cnt = cv2.blur(filled.astype(np.float32), (3, 3))
        tex[grow] = blur[grow] / np.maximum(cnt[grow, None], 1e-6); filled |= grow
    tex[~filled] = tex[filled].mean(0)
    image = Image.fromarray(np.clip(tex, 0, 255).astype(np.uint8))

    kept = split_f[keep]; used, inv = np.unique(kept, return_inverse=True)
    name = carrier['name']
    material = trimesh.visual.material.PBRMaterial(name=f'Skin_{name}_UV', baseColorTexture=image,
                                                   metallicFactor=0.0, roughnessFactor=0.85)
    mesh = trimesh.Trimesh(vertices[weld[used]], inv.reshape(-1, 3), vertex_normals=normals[weld[used]],
                           visual=trimesh.visual.TextureVisuals(uv=split_uv[used], material=material), process=False)
    mesh.metadata.update(estimated_geometry=False, photograph_projected=True)
    node = f'V20Detail_{name}Clean'
    scene = trimesh.Scene(); scene.add_geometry(mesh, geom_name=node, node_name=node)
    on = residual_mm[np.unique(wf[keep])]
    uva = split_uv[split_f]
    tex_area = np.abs(np.cross(uva[:, 1] - uva[:, 0], uva[:, 2] - uva[:, 0])) / 2 * tw * th
    report = {'display_mode': name, 'texture_mode': f'{name}_uv', 'texture_size': [int(tw), int(th)],
              'vertices': int(len(used)), 'faces': int(keep.sum()), 'carrier_faces_on_v20': round(float(keep.mean()), 3),
              'residual_to_v20_mm': {'median': round(float(np.median(on)), 2), 'p95': round(float(np.percentile(on, 95)), 2),
                                     'nose_median': round(float(np.median(residual_mm[nose > 0.5])), 2)},
              'triangle_texels_median': round(float(np.median(tex_area[keep])), 2),
              'nose_triangle_texels_median': round(float(np.median(tex_area[keep & (nose[wf].mean(1) > 0.5)])), 2),
              'texels_photo': round(float((trust > .99).mean()), 3), 'nostril_texels_darkened': int(dark.sum()),
              'geometry_seconds': round(t_geo, 1), 'seconds': round(time.perf_counter() - t0, 1),
              'template_shape_used_outside_v20': False, **carrier.get('report', {})}
    return scene, report
