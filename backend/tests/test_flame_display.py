import numpy as np
import trimesh

from backend.reconstruction.flame_display import faces_on_surface, subdivided_flame, wrap_to_surface


def test_wrap_lands_on_measured_surface_and_drops_unmatched_regions():
    # clean "FLAME" sphere r=0.09; measured surface = only the front half of a slightly larger, bumpy sphere
    clean = trimesh.creation.icosphere(subdivisions=4, radius=0.09)
    measured = trimesh.creation.icosphere(subdivisions=5, radius=0.093)
    mv = np.asarray(measured.vertices); front = measured.faces[(mv[measured.faces][:, :, 2] > 0).all(1)]
    tip = np.array([0.0, 0.0, 0.09])
    out, residual_mm, _, _, _ = wrap_to_surface(np.asarray(clean.vertices), np.asarray(clean.faces), mv, front, tip)
    front_v = np.asarray(clean.vertices)[:, 2] > 0.03
    assert np.median(residual_mm[front_v]) < 0.5            # front wrapped onto the measured surface
    keep = faces_on_surface(out, np.asarray(clean.faces), residual_mm)
    centers = out[clean.faces].mean(1)
    assert keep[centers[:, 2] > 0.03].mean() > 0.95         # front kept
    assert keep[centers[:, 2] < -0.03].mean() < 0.05        # back (no measurement) not shown as FLAME


def test_small_off_surface_patch_is_kept_as_hole_fill():
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.09)
    v, f = np.asarray(sphere.vertices), np.asarray(sphere.faces)
    residual = np.zeros(len(v)); residual[np.argmax(v[:, 2])] = 10.0   # one vertex off the surface
    keep = faces_on_surface(v, f, residual)
    assert keep.all()


def test_subdivision_keeps_uv_seams_welded():
    # two triangles sharing an edge, UV-split along that edge
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    atlas = {'render_to_template': np.array([0, 1, 2, 1, 3, 2]),
             'render_faces': np.array([[0, 1, 2], [3, 4, 5]]),
             'uv': np.array([[0, 0], [.4, 0], [0, .4], [.6, 0], [1, 1], [.6, .4]], float)}
    sv, sf, suv, first, weld = subdivided_flame(v, atlas, subdivisions=1)
    assert len(sf) == 8 and suv.shape == (len(sv), 2)
    assert len(first) == 9                                    # 4 corners + 5 edge midpoints, seam welded
    assert np.allclose(sv[first][weld], sv)
