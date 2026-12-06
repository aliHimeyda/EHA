import numpy as np
import trimesh

from backend.reconstruction.display_surface import even_skin_lightness, smooth_outside_nose


class _Frame:
    interocular = 0.063
    tip = np.array([0.0, 0.0, 0.09])

    def to_face(self, v):
        return np.asarray(v)


def test_smoothing_keeps_nose_and_moves_the_rest_a_little():
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.09)
    v = np.asarray(sphere.vertices) + np.random.default_rng(0).normal(0, 0.0005, (len(sphere.vertices), 3))
    out, report = smooth_outside_nose(v, sphere.faces, _Frame())
    near_tip = np.linalg.norm(v - _Frame.tip, axis=1) < 0.01   # well inside the protected ellipsoid
    assert np.abs(out[near_tip] - v[near_tip]).max() < 1e-9
    assert 0 < report['mean_move_io'] < 0.05


def test_skin_evening_changes_lightness_only_on_skin():
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.09)
    v = np.asarray(sphere.vertices)
    skin = np.array([200, 150, 130], np.uint8); hair = np.array([40, 35, 30], np.uint8)
    colors = np.where((v[:, 1] > 0.06)[:, None], hair, skin).astype(np.float64)
    colors[v[:, 0] > 0] *= 0.8                 # one side lit darker
    out, report = even_skin_lightness(colors, sphere.faces)
    is_hair = v[:, 1] > 0.06
    assert np.abs(out[is_hair].astype(int) - colors[is_hair].astype(np.uint8).astype(int)).max() <= 2   # LAB round-trip rounding
    skin_idx = ~is_hair
    before = colors[skin_idx].mean(1); after = out[skin_idx].astype(float).mean(1)
    assert after.std() < before.std()
    assert report['mean_abs_dL_skin'] > 0


def test_display_mode_override_is_scoped(monkeypatch):
    from backend.reconstruction.display_surface import display_mode, display_mode_override
    monkeypatch.setenv('EHA_DISPLAY', 'flame')
    with display_mode_override('remesh'):
        assert display_mode() == 'remesh'
    assert display_mode() == 'flame'
    with display_mode_override('bogus'):
        assert display_mode() == 'flame'
