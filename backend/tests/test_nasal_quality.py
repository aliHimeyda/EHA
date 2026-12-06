import numpy as np
import pytest
from types import SimpleNamespace
from backend.reconstruction.nasal_quality import reliable_nasal_registration, guarded_nostrils


@pytest.mark.parametrize('report', [{}, {'rms_io': .03, 'tip_error_io': .02},
    {'rms_io': .02, 'tip_error_io': .07}, {'rms_io': np.nan, 'tip_error_io': .01}])
def test_unreliable_underside_cannot_pass_carving_gate(report):
    assert not reliable_nasal_registration(report)


def test_gate_accepts_usable_alignment():
    assert reliable_nasal_registration({'rms_io': .02, 'tip_error_io': .03, 'nasal_base_max_error_width':.02})
    assert not reliable_nasal_registration({'rms_io': .02, 'tip_error_io': .03, 'nasal_base_max_error_width':.10})


def test_failed_alignment_preserves_both_nose_geometry_and_colors(monkeypatch):
    from backend.reconstruction import nose_underside as module
    monkeypatch.setattr(module, '_register', lambda *a, **k: (None, {'rms_io': .03, 'tip_error_io': .07}))
    def forbidden(*a, **k):raise AssertionError('Unsafe nasal painting/carving was attempted')
    monkeypatch.setattr(module, 'blend_under_nose_texture', forbidden)
    monkeypatch.setattr(module, 'rebuild_nostrils', forbidden)
    v, f, c = np.zeros((3,3)), np.array([[0,1,2]]), np.full((3,3), 127, np.uint8)
    out = guarded_nostrils(v, f, c, None, SimpleNamespace(), np.zeros((10,10,3)), SimpleNamespace(), None)
    assert out[0] is v and out[1] is f and out[2] is c
    assert not out[3]['applied']


def test_carving_failure_rolls_back_preliminary_paint(monkeypatch):
    from backend.reconstruction import nose_underside as module
    monkeypatch.setattr(module, '_register', lambda *a, **k: (None, {'rms_io': .02, 'tip_error_io': .03, 'nasal_base_max_error_width':.02}))
    monkeypatch.setattr(module, 'blend_under_nose_texture', lambda v,f,c,*a,**k: (np.zeros_like(c), {}))
    monkeypatch.setattr(module, 'rebuild_nostrils', lambda v,f,c,*a,**k: (v,f,c,{'applied':False}))
    v, f, c = np.zeros((3,3)), np.array([[0,1,2]]), np.full((3,3), 127, np.uint8)
    out = guarded_nostrils(v, f, c, None, SimpleNamespace(), np.zeros((10,10,3)), SimpleNamespace(), None)
    assert out[2] is c
