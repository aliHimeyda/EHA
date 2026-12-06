from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import trimesh
from backend.api.glb import parse_glb, serialize_glb, head_node, verify_reconstruction_glb
from backend.api.config import Settings
from backend.api.pipeline.team import TeamVggtService, create_team_pipeline
from backend.contracts import CaptureSet, MediaFile, VggtBundle
from backend.reconstruction.detail_export import accessor, bind_detail


def test_detail_glb_keeps_canonical_contract_and_dense_positions():
    mesh = trimesh.Trimesh([[0,0,0],[1,0,0],[0,1,0]], [[0,1,2]], process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=np.zeros((3,2)), material=trimesh.visual.material.PBRMaterial())
    source = parse_glb(trimesh.exchange.gltf.export_glb(trimesh.Scene({'Head':mesh})))
    rid = '00000000-0000-0000-0000-000000000001'
    h = head_node(source)
    h['extras'] = {'nose_editor': {'contract_version':'1.0','topology_id':'flame2023_open_v1','rig_id':'nose_v1',
        'reconstruction_id':rid,'template_vertex_count':3,'render_to_template':[0,1,2],'scale_source':'template_estimate'}}
    detail = mesh.copy(); detail.vertices += [0,0,.2]
    glb, report = bind_detail(serialize_glb(source), trimesh.Scene({'DetailedFace':detail}))
    verify_reconstruction_glb(glb, rid)
    result = parse_glb(glb)
    canonical_p = result.gltf['meshes'][h['mesh']]['primitives'][0]
    np.testing.assert_array_equal(accessor(result, canonical_p['attributes']['POSITION']), mesh.vertices)
    count = 0
    for m in result.gltf['meshes']:
        for p in m['primitives']:
            if '_EHA_BIND_IDS' not in p['attributes']:continue
            ids = accessor(result, p['attributes']['_EHA_BIND_IDS'])
            weights = accessor(result, p['attributes']['_EHA_BIND_WEIGHTS'])
            assert np.all((ids >= 0)&(ids < 3))
            np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-6)
            np.testing.assert_allclose(accessor(result, p['attributes']['POSITION']), detail.vertices, atol=1e-6)
            count += len(ids)
    assert count == report['bound_vertices'] == 3
    assert head_node(result)['extras']['eha_edit_proxy']


def test_team_factory_defaults_to_v20_raw_landmarks(monkeypatch):
    import backend.reconstruction.service as service_module
    import backend.head_builder.builder as builder_module
    seen = {}
    def service(config, **kwargs):seen.update(kwargs); return object()
    monkeypatch.setattr(service_module, 'VggtOmegaService', service)
    monkeypatch.setattr(builder_module, 'HeadBuilder', lambda config: SimpleNamespace(build_edit_proxy_with_report=lambda b:None))
    wrapper, _ = create_team_pipeline(Settings())
    assert wrapper.surface_version == 'v20'
    assert seen['flame_compatible_landmarks'] is False


def test_api_v20_passes_base_to_shared_surface_builder(monkeypatch):
    import backend.reconstruction.v20 as module
    import backend.reconstruction.image_io as io
    image = np.zeros((4,4,3), np.uint8)
    raw = VggtBundle('id', (SimpleNamespace(slot='front', original_rgb=image),))
    seen = {}
    def process(bundle, images, segment, analyze, *, base_rgb):
        seen['base'] = base_rgb
        return SimpleNamespace()
    monkeypatch.setattr(module, 'build_v20_surface', process)
    monkeypatch.setattr(io, 'decode_photo', lambda media, slot: image)
    class Service:
        _faces = SimpleNamespace(analyze=lambda rgb: object())
        _segmenter = SimpleNamespace(segment_categories=lambda rgb: np.zeros(rgb.shape[:2]))
        last_model_images = np.zeros((1,4,4,3))
        last_diagnostics = object()
        def reconstruct(self, capture):
            assert 'base' not in capture.photos
            return raw
        def reconstruct_extended(self, capture, extra):
            assert extra == {'below': capture_with_base.photos['base']}
            seen['extended'] = True
            return VggtBundle('id', (*raw.views, SimpleNamespace(slot='below', original_rgb=image)))
        def _adapt_flame_landmarks(self, bundle, prepared, diagnostics):return bundle
    service = TeamVggtService(Service(), surface_version='v20')
    capture_with_base = CaptureSet('id', {'front':MediaFile(b'x','image/png'),'base':MediaFile(b'y','image/png')})
    result = service.reconstruct(capture_with_base)
    assert seen['base'] is image
    assert seen['extended']
    assert [v.slot for v in result.views] == ['front', 'below']
    assert [v.slot for v in result.flame_bundle.views] == ['front']
    assert isinstance(result, module.V20Bundle)
