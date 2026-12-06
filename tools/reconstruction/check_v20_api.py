"""Exercise the real HTTP route and V20/FLAME builder using trusted cached inference."""
import argparse
import asyncio
from dataclasses import replace
from pathlib import Path
import pickle
import sys
import json
import time
import faulthandler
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
    p.add_argument('--cache', type=Path)
    p.add_argument('--live-inference', action='store_true')
    p.add_argument('--skip-base',action='store_true')
    p.add_argument('--surface-cache',type=Path)
    p.add_argument('--repair-skin-gaps',action='store_true')
    p.add_argument('--photos', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    settings = replace(Settings.from_env(), pipeline='team', surface_version='v20')
    if args.live_inference:
        service,builder = create_team_pipeline(settings)
    else:
        if args.cache is None:raise ValueError('--cache or --live-inference required')
        from unittest.mock import patch
        from types import SimpleNamespace
        with patch('backend.reconstruction.vggt_omega_runner.VggtOmegaRunner',return_value=SimpleNamespace()):
            service,builder = create_team_pipeline(settings)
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
        def reuse_extended(capture, extra):
            if not any(v.slot == 'below' for v in raw.views):
                raise ValueError('This five-view cache has no inferred underside. Use --live-inference for a base photograph.')
            return reuse(replace(capture, photos={**capture.photos, **extra}))
        service._service.reconstruct_extended = reuse_extended
    original = service.reconstruct
    if args.surface_cache:
        from types import SimpleNamespace
        import backend.reconstruction.v20 as surface_module
        saved = np.load(args.surface_cache/'surface_world.npz')
        stats = json.loads((args.surface_cache/'surface_report.json').read_text(encoding='utf-8'))
        if args.repair_skin_gaps:stats['repair_skin_gaps'] = True
        surface_module.build_v20_surface = lambda *a,**k:SimpleNamespace(mesh_vertices=saved['vertices'],
            mesh_faces=saved['faces'],mesh_colors=saved['colors'],stats=stats)
    def record(capture):
        result = original(capture)
        np.savez_compressed(args.output/'surface_world.npz',vertices=result.surface.mesh_vertices,
            faces=result.surface.mesh_faces,colors=result.surface.mesh_colors)
        (args.output/'surface_report.json').write_text(json.dumps(result.surface.stats,indent=2),encoding='utf-8')
        from backend.contracts import VggtBundle
        with (args.output/'vggt_bundle.pkl').open('wb') as stream:
            pickle.dump(VggtBundle(result.reconstruction_id,result.views),stream)
        np.save(args.output/'model_images.npy',service._service.last_model_images)
        return result
    service.reconstruct = record
    pipeline = ReconstructionPipeline(service, builder, label='team (v20 cached-inference validation)', kind='team')
    app = create_app(settings, pipeline)
    files = {}
    for path in args.photos.iterdir():
        if path.suffix.lower() not in ('.png','.jpg','.jpeg'):continue
        slot = 'base' if path.stem == 'below' else path.stem
        if args.skip_base and slot == 'base':continue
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
              'seconds':time.perf_counter()-start,'inference_reused_from':None if args.live_inference else str(args.cache),
              'surface_reused_from':str(args.surface_cache) if args.surface_cache else None,
              'validation':'real API POST + V20 surface + FLAME + photo materials; '+('fresh inference' if args.live_inference else 'VGGT inference reused')}
    (args.output/'api_check.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(args.output/'EHA_V20_API.glb', flush=True)


if __name__ == '__main__':
    faulthandler.dump_traceback_later(45,repeat=True)
    try:asyncio.run(main())
    finally:faulthandler.cancel_dump_traceback_later()
