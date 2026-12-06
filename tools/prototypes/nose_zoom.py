"""Zoomed nose renders (profile, 3/4, front) for several GLBs, shaded + colour. Usage: nose_zoom.py out.png a.glb b.glb ..."""
import sys, importlib.util, numpy as np
from PIL import Image, ImageDraw
spec = importlib.util.spec_from_file_location('r', sys.path[0] + '/render_glb.py')
src = open(sys.path[0] + '/render_glb.py', encoding='utf-8').read().split('rows = []')[0]
ns = {}; exec(src, ns); load, render = ns['load'], ns['render']
rows = []
for path in sys.argv[2:]:
    v, f, c = load(path)
    face = v[:, 1] > np.percentile(v[:, 1], 20)
    tip = v[np.argmax(np.where(face, v[:, 2], -1e9))]
    ctr = tip + np.array([0, 0.012, -0.02])
    views = [render(v, f, c, np.array([-1., 0, 0]), np.array([0, 1., 0]), size=320, half=0.04, center=ctr),
             render(v, f, c, np.array([-0.7, 0, -0.7]), np.array([0, 1., 0]), size=320, half=0.04, center=ctr),
             render(v, f, c, np.array([0, 0, -1.]), np.array([0, 1., 0]), size=320, half=0.04, center=ctr)]
    img = Image.fromarray(np.hstack(views)); ImageDraw.Draw(img).text((6, 6), path[-40:], fill=(255, 255, 0)); rows.append(np.asarray(img))
Image.fromarray(np.vstack(rows)).save(sys.argv[1]); print('saved')
