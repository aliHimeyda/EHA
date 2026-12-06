from types import SimpleNamespace
import numpy as np
import pytest
from backend.reconstruction.silhouette_fit import _photo_extreme, _model_extreme
from backend.reconstruction.photo_materials import photo_scene
from backend.api.pipeline.team import TeamVggtService
from backend.contracts import VggtBundle, CaptureSet, MediaFile, PipelineError
from backend.reconstruction.backing import clip_neck


def test_empty_silhouette_rows_and_invalid_uv_do_not_cast_nan_or_infinity():
    photo = SimpleNamespace(head=np.zeros((3,5),bool),cats=np.zeros((3,5),np.uint8))
    with np.errstate(all='raise'):
        ext, skin = _photo_extreme(photo, 1, 0, 3)
        model = _model_extreme(np.array([[0,np.nan],[0,np.inf],[np.inf,1],[0,1e300],[2,1]]),1,0,3)
    assert not skin.any() and np.isneginf(ext).all()
    assert model[1] == 2


def test_neck_clip_is_planar_and_does_not_require_optional_packages():
    vertices = np.array([[0,-.2,0],[1,0,0],[0,0,1]],float)
    original = vertices.copy()
    mesh = clip_neck(vertices,np.array([[0,1,2]]),height=-.1)
    assert len(mesh.faces) == 2
    assert mesh.vertices[:,1].min() == pytest.approx(-.1)
    assert np.isfinite(mesh.vertices).all()
    np.testing.assert_array_equal(vertices,original)


def test_unsupported_proxy_alignment_fails_before_expensive_surface(monkeypatch):
    import backend.reconstruction.v20 as module
    image = np.zeros((4,4,3),np.uint8)
    raw = VggtBundle('id',(SimpleNamespace(slot='front',original_rgb=image),))
    class Service:
        _faces = SimpleNamespace(analyze=lambda rgb:object())
        _segmenter = SimpleNamespace(segment_categories=lambda rgb:np.zeros(rgb.shape[:2]))
        last_diagnostics = object()
        def reconstruct(self,capture):return raw
        def _adapt_flame_landmarks(self,*args):return raw
    def forbidden(*args,**kwargs):raise AssertionError('fusion should not start')
    def reject(bundle):raise PipelineError('INSUFFICIENT_GEOMETRY','Bad front alignment','front')
    monkeypatch.setattr(module,'build_v20_surface',forbidden)
    wrapper = TeamVggtService(Service(),surface_version='v20',proxy_builder=reject)
    with pytest.raises(PipelineError) as error:
        wrapper.reconstruct(CaptureSet('id',{'front':MediaFile(b'x','image/png')}))
    assert error.value.field == 'front'


def test_refined_camera_changes_photo_uv_without_changing_geometry(monkeypatch):
    from backend.reconstruction import nose_silhouette
    monkeypatch.setattr(nose_silhouette,'face_frame',lambda v:SimpleNamespace(interocular=1.))
    camera = np.c_[np.eye(3),np.zeros(3)]
    view = SimpleNamespace(slot='front',world_to_camera=camera,camera_k=np.array([[50,0,50],[0,50,50],[0,0,1]]),
        original_to_model_px=np.eye(3),original_rgb=np.full((100,100,3),128,np.uint8))
    bundle = SimpleNamespace(views=[view])
    vertices = np.array([[0,0,1],[.2,0,1],[0,.2,1]],np.float32)
    faces = np.array([[0,1,2]],np.int32); colors = np.full((3,3),128,np.uint8)
    segmentation = lambda rgb:np.full(rgb.shape[:2],3,np.uint8)
    a,_ = photo_scene(bundle,vertices,faces,colors,lambda p:p,segmentation)
    changed = camera.copy();changed[0,3] = .1
    b,report = photo_scene(bundle,vertices,faces,colors,lambda p:p,segmentation,camera_overrides={'front':changed})
    np.testing.assert_array_equal(a.geometry['V20Detail_front'].vertices,b.geometry['V20Detail_front_nose'].vertices)
    np.testing.assert_allclose(b.geometry['V20Detail_front_nose'].visual.uv[:,0]-a.geometry['V20Detail_front'].visual.uv[:,0],.05,atol=1e-6)
    assert report['refined_texture_camera_slots'] == ['front']
