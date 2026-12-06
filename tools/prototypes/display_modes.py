"""Run the textured display carriers (flame / remesh / ict) on the cached 052213 reconstruction.

Usage: display_modes.py <repo> <out_dir> [modes...]   (cache_clean.pkl from flame_clean_texture.py)
Writes MODE_<name>.glb (FLAME head frame) + report_modes.json.
"""
import sys, os, json, pickle, time
repo = sys.argv[1]; sys.path.insert(0, repo); os.chdir(repo)
from pathlib import Path
from types import SimpleNamespace
import numpy as np

out = Path(sys.argv[2]); modes = sys.argv[3:] or ['flame', 'remesh', 'ict']
from backend.reconstruction.flame_display import carrier_display_scene, flame_carrier, TIP_VERTEX
from backend.reconstruction.display_carriers import remesh_carrier, ict_carrier

d = pickle.load(open(out / 'cache_clean.pkl', 'rb'))
template, Vw, Vh, F = d['template'], d['Vw'].astype(np.float64), d['Vh'].astype(np.float64), d['F'].astype(np.int64)
masks = {}
views = []
for v in d['views']:
    views.append(SimpleNamespace(slot=v['slot'], world_to_camera=v['w2c'], camera_k=v['K'], original_to_model_px=v['o2m'], original_rgb=v['rgb']))
    masks[id(v['rgb'])] = v['mask']
bundle = SimpleNamespace(views=views, segment_categories=lambda rgb: masks[id(rgb)].astype(np.uint8))
w2h = np.linalg.lstsq(np.c_[Vw, np.ones(len(Vw))], Vh, rcond=None)[0]
transform = SimpleNamespace(inverse=lambda x: np.c_[x, np.ones(len(x))] @ w2h)
atlas = d['atlas']
tfaces = atlas['render_to_template'][atlas['render_faces']]
emb = 'models/flame/mediapipe_landmark_embedding/mediapipe_landmark_embedding.npz'
tip = template[TIP_VERTEX]
reports = {}
for mode in modes:
    t0 = time.perf_counter()
    if mode == 'flame':
        carrier = flame_carrier(template, atlas)
    elif mode == 'remesh':
        carrier = remesh_carrier(Vh, F)
    elif mode == 'ict':
        carrier = ict_carrier(template, tfaces, emb, Vh, F)
    print(mode, 'carrier', round(time.perf_counter() - t0, 1), 's', carrier.get('report', {}), flush=True)
    scene, rep = carrier_display_scene(bundle, carrier, tip, transform, Vw, F, d['C'], d['C0'], d['io'])
    rep['total_seconds'] = round(time.perf_counter() - t0, 1)
    scene.export(out / f'MODE_{mode}.glb')
    reports[mode] = rep
    print(mode, json.dumps(rep), flush=True)
(out / 'report_modes.json').write_text(json.dumps(reports, indent=1))
