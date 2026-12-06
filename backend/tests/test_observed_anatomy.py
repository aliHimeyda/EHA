from types import SimpleNamespace
import numpy as np
import pytest

from backend.reconstruction.nose_relief import _profile_acceptance
from backend.reconstruction.photo_materials import photo_scene


def profiles(target=1.):
    camera = SimpleNamespace(project=lambda xyz: (xyz[:, :2], None))
    row = np.arange(20)
    projection = (camera, 1, 0, 20, 100., np.full(20, target), None,
                  np.ones(20, bool), row)
    return {slot: (projection, {}) for slot in ('left_90', 'right_90')}


def contour(x):
    return np.c_[np.full(20, x), np.arange(20), np.ones(20)]


def test_profile_update_needs_improvement_on_both_fixed_views():
    accepted, report = _profile_acceptance(profiles(), contour(.8), contour(.95))
    assert accepted and all(v['accepted'] for v in report.values())
    conflicting = profiles()
    projection, meta = conflicting['right_90']
    projection = list(projection); projection[5] = np.zeros(20)
    conflicting['right_90'] = (tuple(projection), meta)
    accepted, report = _profile_acceptance(conflicting, contour(.8), contour(.95))
    assert not accepted and not report['right_90']['accepted']


@pytest.mark.parametrize('candidate', [contour(1.4), contour(.95)[:8], contour(np.nan)])
def test_worse_or_disappearing_nasal_contour_is_rejected(candidate):
    accepted, _ = _profile_acceptance(profiles(), contour(.8), candidate)
    assert not accepted


def test_sharper_visible_photo_wins_over_front_priority(monkeypatch):
    from backend.reconstruction import nose_silhouette
    monkeypatch.setattr(nose_silhouette, 'face_frame', lambda v: SimpleNamespace(interocular=1.))
    camera = np.c_[np.eye(3), np.zeros(3)]
    def view(slot, focal):
        return SimpleNamespace(slot=slot, world_to_camera=camera,
            camera_k=np.array([[focal,0,50],[0,focal,50],[0,0,1]]),
            original_to_model_px=np.eye(3), original_rgb=np.full((100,100,3),128,np.uint8))
    bundle = SimpleNamespace(views=[view('front',30), view('left_45',90)])
    vertices = np.array([[0,0,1],[.2,0,1],[0,.2,1]],np.float32)
    scene, report = photo_scene(bundle, vertices, np.array([[0,1,2]],np.int32),
        np.full((3,3),128,np.uint8), lambda p:p,
        lambda rgb:np.full(rgb.shape[:2],3,np.uint8))
    assert report['triangle_counts'] == {'V20Detail_left_45':1}
    np.testing.assert_array_equal(scene.geometry['V20Detail_left_45'].vertices, vertices)
