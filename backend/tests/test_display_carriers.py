import numpy as np
import pytest
import trimesh

from backend.reconstruction.display_carriers import _fill_holes, _similarity, ict_dir, remesh_carrier


def test_similarity_recovers_scale_rotation_translation():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(8, 3))
    r = trimesh.transformations.rotation_matrix(0.4, [0.2, 1, 0.1])[:3, :3]
    dst = 0.01 * src @ r.T + [0.1, -0.2, 0.3]
    s, rr, t = _similarity(src, dst)
    assert abs(s - 0.01) < 1e-9 and np.allclose(rr, r) and np.allclose(t, [0.1, -0.2, 0.3])


def test_fill_holes_closes_small_openings_but_not_the_rim():
    grid = trimesh.creation.box().subdivide().subdivide()               # closed cube, then open two holes
    v, f = np.asarray(grid.vertices), np.asarray(grid.faces)
    c = v[f].mean(1)
    hole = (np.abs(c[:, 0]) < 0.2) & (np.abs(c[:, 1]) < 0.2) & (c[:, 2] > 0.49)   # small hole on top
    rim = c[:, 2] < -0.49                                                       # whole bottom face removed
    f = f[~hole & ~rim]
    uv = np.c_[v[:, 0] + 0.5, v[:, 1] + 0.5]
    nv, nf, nuv, filled = _fill_holes(v, f, uv, f, max_perimeter_m=2.0)
    assert filled == 1                                                          # top hole only (bottom rim 4.0 long)
    assert len(nv) == len(v) + 1 and len(nuv) == len(nv) and len(nf) > len(f)
    e = np.sort(np.concatenate([nf[:, [0, 1]], nf[:, [1, 2]], nf[:, [2, 0]]]), 1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    assert (cnt == 1).sum() == 16                                               # only the bottom rim stays open


def test_remesh_carrier_keeps_shape_and_gives_valid_uvs():
    sphere = trimesh.creation.icosphere(subdivisions=5, radius=0.09)
    c = remesh_carrier(sphere.vertices, sphere.faces, target_faces=4000)
    assert c['name'] == 'remesh' and len(c['faces']) <= 4000
    r = np.linalg.norm(c['vertices'], axis=1)
    assert np.abs(r - 0.09).max() < 0.01                                        # smoothing/decimation keep the shape
    assert c['uv'].min() >= 0 and c['uv'].max() <= 1
    assert c['weld'].max() < len(c['vertices']) and len(c['weld']) == len(c['uv'])


@pytest.mark.skipif(not (ict_dir() / 'FaceXModel' / 'generic_neutral_mesh.obj').exists(), reason='ICT-FaceKit not downloaded')
def test_ict_model_loads_skin_with_uvs():
    from backend.reconstruction.display_carriers import load_ict, ICT_VERTICES
    d = load_ict()
    assert d['neutral'].shape == (ICT_VERTICES, 3) and d['identity'].shape == (100, ICT_VERTICES, 3)
    assert d['faces_v'].max() < ICT_VERTICES and d['faces_t'].max() < len(d['vt'])
    assert 0.12 < np.ptp(d['neutral'][:, 0]) < 0.30                              # metres, head width
