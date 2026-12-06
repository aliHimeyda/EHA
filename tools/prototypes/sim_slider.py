"""Simulate the app's nose-editor dorsal_hump on a GLB (FLAME proxy delta -> detail via bindings). Writes before/after GLBs."""
import sys, os, json, numpy as np, trimesh
repo = sys.argv[1]; sys.path.insert(0, repo); os.chdir(repo)
from backend.api.glb import parse_glb, head_node, nose_editor_metadata
from backend.reconstruction.detail_export import accessor
doc = parse_glb(open(sys.argv[2], 'rb').read()); hump = float(sys.argv[3]); out = sys.argv[4]
rig = json.load(open('nose-editor/src/nose/nose_rig_v1.json'))
h = head_node(doc); p = doc.gltf['meshes'][h['mesh']]['primitives'][0]
render = accessor(doc, p['attributes']['POSITION']).astype(np.float64)
r2t = np.array(nose_editor_metadata(doc)['render_to_template'])
V = rig['template_vertex_count']; first = np.full(V, -1); 
for i in range(len(r2t) - 1, -1, -1): first[r2t[i]] = i
P0 = lambda a: render[first[rig['anchors'][a]]]
u = P0('nose_tip') - P0('nasion'); u[0] = 0; u /= np.linalg.norm(u); humpDir = np.array([0, u[2], -u[1]])
D = np.zeros((V, 3)); reg = rig['regions']['dorsal_hump']
D[reg['vertex_ids']] += (hump / 1000) * np.array(reg['weights'])[:, None] * humpDir
Drender = D[r2t]
V_all, F_all, C_all, V_new = [], [], [], []; off = 0
for node in doc.gltf['nodes']:
    if not node.get('extras', {}).get('eha_detail_surface') or 'mesh' not in node: continue
    for q in doc.gltf['meshes'][node['mesh']]['primitives']:
        a = q['attributes']; xyz = accessor(doc, a['POSITION']).astype(np.float64)
        ids = accessor(doc, a['_EHA_BIND_IDS']).astype(int); w = accessor(doc, a['_EHA_BIND_WEIGHTS'])
        col = accessor(doc, a['COLOR_0'])[:, :3] if 'COLOR_0' in a else np.full((len(xyz), 3), 180, np.uint8)
        f = accessor(doc, q['indices']).reshape(-1, 3)
        V_all.append(xyz); V_new.append(xyz + np.einsum('nk,nkc->nc', w, Drender[ids])); F_all.append(f + off); C_all.append(col); off += len(xyz)
V0, V1, F, C = map(np.concatenate, (V_all, V_new, F_all, C_all))
mode = sys.argv[5] if len(sys.argv) > 5 else 'raw'
if mode != 'raw':
    from scipy.sparse import coo_matrix, diags
    d = V1 - V0
    # (1) anatomical cap: hump reduction may at most flatten the dorsum to the nasion-tip line
    nas, tipp = P0('nasion'), P0('nose_tip')
    hgt = (V0 - nas) @ humpDir
    along = d @ humpDir
    if hump < 0:
        cap = -np.maximum(hgt, 0) - 0.0003
        new = np.maximum(along, cap); d += np.outer(new - along, humpDir)
    # (2) smooth the displacement field over the detail surface (no creases at region / triangle edges)
    near = np.linalg.norm(V0 - tipp, axis=1) < 0.05
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); e = np.r_[e, e[:, ::-1]]
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V0),) * 2).tocsr(); A.data[:] = 1
    P = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(int(sys.argv[6]) if len(sys.argv) > 6 else 40):
        d[near] = (P @ d)[near]
    V1 = V0 + d
    print('cap_limited_vertices', int((along < cap).sum()) if hump < 0 else 0, 'max_after_mm', round(float(np.linalg.norm(d, axis=1).max()*1000), 2))
mv = np.linalg.norm(V1 - V0, axis=1) * 1000
print(json.dumps({'region_vertices': len(reg['vertex_ids']), 'max_move_mm': round(float(mv.max()), 2), 'moved_over_0.5mm': int((mv > .5).sum())}))
# display frame of the app is +Y up, +Z forward already
for name, v in (('once', V0), ('sonra', V1)):
    trimesh.Trimesh(v, F, vertex_colors=C, process=False).export(f'{out}_{name}.glb')
np.save(f'{out}_move.npy', mv)
