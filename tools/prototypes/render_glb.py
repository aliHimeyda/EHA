"""Render the detail surface of an EHA GLB: front, right profile, basal (underside). Orthographic raycast.
Usage: python render_glb.py out.png a.glb [b.glb ...]  (one row per GLB; left half colour, right half shaded)
"""
import sys
import numpy as np, trimesh, open3d as o3d
from PIL import Image, ImageDraw


def load(path):
    scene = trimesh.load(path, force='scene')
    vs, fs, cs, off = [], [], [], 0
    for name, geom in scene.geometry.items():
        if not isinstance(geom, trimesh.Trimesh):
            continue
        nodes = scene.graph.geometry_nodes.get(name, [])
        tf = scene.graph.get(nodes[0])[0] if nodes else np.eye(4)
        mat = getattr(geom.visual, 'material', None)
        # Skip the transparent FLAME edit proxy
        if mat is not None and getattr(mat, 'name', '') == 'FLAME_EditProxy':
            continue
        try:
            col = (geom.visual.vertex_colors if geom.visual.kind == 'vertex' else geom.visual.to_color().vertex_colors)[:, :3]
        except Exception:
            col = np.full((len(geom.vertices), 3), 180, np.uint8)
        v = trimesh.transform_points(geom.vertices, tf)
        vs.append(v); fs.append(geom.faces + off); cs.append(col); off += len(v)
    return np.concatenate(vs), np.concatenate(fs), np.concatenate(cs).astype(np.float32)


def render(v, f, c, direction, up, size=360, half=0.075, center=None):
    d = direction / np.linalg.norm(direction); u = up - d * (up @ d); u /= np.linalg.norm(u); r = np.cross(d, u)
    center = v.mean(0) if center is None else center
    g = np.linspace(-half, half, size)
    X, Y = np.meshgrid(g, -g)
    origins = center[None] - d * 0.5 + X.reshape(-1, 1) * r + Y.reshape(-1, 1) * u
    rays = np.hstack([origins, np.broadcast_to(d, origins.shape)]).astype(np.float32)
    scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))
    ans = scene.cast_rays(o3d.core.Tensor(rays)); hit = np.isfinite(ans['t_hit'].numpy())
    tid = ans['primitive_ids'].numpy().astype(np.int64); uv = ans['primitive_uvs'].numpy()
    n = ans['primitive_normals'].numpy()
    col = np.full((len(rays), 3), 30, np.float32); sh = col.copy()
    ff = f[tid[hit]]; a, b = uv[hit, :1], uv[hit, 1:2]
    col[hit] = c[ff[:, 0]] * (1 - a - b) + c[ff[:, 1]] * a + c[ff[:, 2]] * b
    light = -d + 0.4 * u + 0.3 * r; light /= np.linalg.norm(light)
    sh[hit] = (np.abs(n[hit] @ light)[:, None] * np.array([230, 220, 210]) + 15)
    return np.hstack([col.reshape(size, size, 3), sh.reshape(size, size, 3)]).clip(0, 255).astype(np.uint8)


rows = []
for path in sys.argv[2:]:
    v, f, c = load(path)
    tip = v[np.argmax(v[:, 2])]          # head frame: +z forward, +y up
    nose = tip + np.array([0, -0.01, -0.02])
    views = [render(v, f, c, np.array([0, 0, -1.]), np.array([0, 1., 0]), center=nose + [0, 0.0, 0]),
             render(v, f, c, np.array([-1., 0, 0]), np.array([0, 1., 0]), center=nose),
             render(v, f, c, np.array([0, 0.85, -0.53]), np.array([0, 0.53, 0.85]), half=0.045, center=nose)]
    row = np.hstack(views); img = Image.fromarray(row); ImageDraw.Draw(img).text((8, 8), path[-60:], fill=(255, 255, 0))
    rows.append(np.asarray(img))
Image.fromarray(np.vstack(rows)).save(sys.argv[1]); print('saved', sys.argv[1])
