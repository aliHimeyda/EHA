"""Exercise the real HTTP route and V20/FLAME builder using trusted cached inference."""
import argparse
import asyncio
from dataclasses import replace
from pathlib import Path
import pickle
import sys
import json
import time
import numpy as np
import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.api.config import Settings
from backend.api.main import create_app
from backend.api.pipeline import ReconstructionPipeline
from backend.api.pipeline.team import create_team_pipeline
from backend.api.glb import parse_glb, head_node, verify_reconstruction_glb
from backend.reconstruction.service import ReconstructionDiagnostics
from backend.reconstruction.image_io import decode_photo


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--photos', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    settings = replace(Settings.from_env(), pipeline='team', surface_version='v20')
    service, builder = create_team_pipeline(settings)
    with (args.cache/'vggt_bundle.pkl').open('rb') as stream:raw = pickle.load(stream)
    images = np.load(args.cache/'model_images.npy')
    def reuse(capture):
        for view in raw.views:
            assert np.array_equal(decode_photo(capture.photos[view.slot], view.slot), view.original_rgb)
        service._service.last_model_images = images
        service._service.last_diagnostics = ReconstructionDiagnostics(reconstruction_id=capture.reconstruction_id,
            per_view={v.slot:{} for v in raw.views})
        return replace(raw, reconstruction_id=capture.reconstruction_id)
    service._service.reconstruct = reuse
    pipeline = ReconstructionPipeline(service, builder, label='team (v20 cached-inference validation)', kind='team')
    app = create_app(settings, pipeline)
    files = {}
    for path in args.photos.iterdir():
        if path.suffix.lower() not in ('.png','.jpg','.jpeg'):continue
        slot = 'base' if path.stem == 'below' else path.stem
        files[slot] = (path.name, path.read_bytes(), 'image/png' if path.suffix == '.png' else 'image/jpeg')
    start = time.perf_counter()
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://local') as client:
            health = (await client.get('/health')).json()
            response = await client.post('/reconstructions', files=files, timeout=None)
    if response.status_code != 200:raise RuntimeError(response.text)
    assert response.headers['x-surface-version'] == 'v20'
    rid = response.headers['x-reconstruction-id']
    verify_reconstruction_glb(response.content, rid)
    doc = parse_glb(response.content)
    meta = head_node(doc)['extras']['eha_reconstruction']
    assert meta['surface_version'] == 'v20'
    assert meta['bound_vertices'] > 10000
    (args.output/'EHA_V20_API.glb').write_bytes(response.content)
    report = {'status':200,'health':health,'headers':dict(response.headers), 'detail':meta,
              'seconds':time.perf_counter()-start,'inference_reused_from':str(args.cache),
              'validation':'real API POST + V20 surface + FLAME + photo materials; VGGT inference reused'}
    (args.output/'api_check.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(args.output/'EHA_V20_API.glb', flush=True)


if __name__ == '__main__':asyncio.run(main())
