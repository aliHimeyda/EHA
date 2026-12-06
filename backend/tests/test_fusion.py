"""v3 füzyon (kenar temizleme, güvene göre seçim, renk eşitleme, yüzey) birim testleri."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from backend.contracts import VggtBundle
from backend.reconstruction import alignment, fusion
from backend.tests.test_reconstruction_unit import RID, _sphere_view

pytest.importorskip("open3d")


def _images(n, h=96, w=72, value=150):
    return np.full((n, h, w, 3), value, np.uint8)


def test_depth_jump_mask_flags_step_only():
    depth = np.full((10, 10), 2.0)
    depth[:, 5:] = 2.5  # %25 sıçrama
    jump = fusion.depth_jump_mask(depth, rel=0.02)
    assert jump[:, 4:6].all()
    assert not jump[:, :4].any() and not jump[:, 6:].any()


def test_grid_normals_face_the_camera():
    view = _sphere_view()
    normals = fusion.grid_normals(view.world_points, np.zeros(3))
    to_cam = -view.world_points.astype(np.float64)
    assert ((normals[2:-2, 2:-2] * to_cam[2:-2, 2:-2]).sum(-1) > 0).all()


def test_overlap_keeps_one_layer_per_cell():
    front = _sphere_view()
    # aynı yüzeyin hafif kaymış ikinci katmanı (hizalama artığı gibi), güveni düşük
    shifted = alignment.apply_similarity(_sphere_view("right_45"), 1.0, np.eye(3), np.array([0.0, 0.0, 0.004]))
    shifted = replace(shifted, point_confidence=np.full_like(shifted.point_confidence, 0.5))
    bundle = VggtBundle(RID, (front, shifted))
    fused = fusion.fuse_head(bundle, _images(2), fusion.FusionConfig(conf_percentile=0), build_mesh=False)
    per_view = fused.stats["per_view"]
    assert per_view["right_45"]["after_selection"] < 0.2 * per_view["right_45"]["after_cleanup"]
    assert per_view["front"]["after_selection"] > 0.9 * per_view["front"]["after_cleanup"]
    both = np.concatenate([front.world_points.reshape(-1, 3), shifted.world_points.reshape(-1, 3)])
    assert fusion.surface_thickness_pct(fused.points, fused.diameter) < \
        fusion.surface_thickness_pct(both, fused.diameter)


def test_color_gain_matches_reference_view():
    front = _sphere_view()
    other = _sphere_view("right_45")
    images = np.stack([_images(1, value=200)[0], _images(1, value=160)[0]])
    fused = fusion.fuse_head(VggtBundle(RID, (front, other)), images, fusion.FusionConfig(conf_percentile=0),
                             build_mesh=False)
    gain = fused.stats["per_view"]["right_45"]["color_gain"]
    assert np.allclose(gain, 200 / 160, atol=0.02)


def test_white_background_and_edges_are_removed():
    view = _sphere_view()
    images = _images(1)
    images[0, :, :10] = 255  # sol şerit beyaz = arka plan
    fused = fusion.fuse_head(VggtBundle(RID, (view,)), images, fusion.FusionConfig(conf_percentile=0),
                             build_mesh=False)
    stats = fused.stats["per_view"]["front"]
    assert stats["removed_edge"] > 0
    pixels, _ = alignment.geometry.project_points(fused.points.astype(np.float64), view.camera_k, view.world_to_camera)
    assert pixels[:, 0].min() >= 10 + fusion.FusionConfig().edge_erode_px - 1


def test_mesh_is_built_and_close_to_points():
    view = _sphere_view(H=128, W=96)
    fused = fusion.fuse_head(VggtBundle(RID, (view,)), _images(1, 128, 96), fusion.FusionConfig(conf_percentile=0))
    assert fused.mesh_faces is not None and len(fused.mesh_faces) > 1000
    assert fused.mesh_faces.max() < len(fused.mesh_vertices)
    assert fused.mesh_colors.shape == fused.mesh_vertices.shape and fused.mesh_colors.dtype == np.uint8


# ---------------------------------------------------------------------------------------------- v4
def test_register_detail_recovers_similarity():
    front = _sphere_view()
    R = np.array([[np.cos(0.05), 0, np.sin(0.05)], [0, 1, 0], [-np.sin(0.05), 0, np.cos(0.05)]])
    detail = alignment.apply_similarity(_sphere_view(), 0.8, R, np.array([0.01, -0.02, 0.03]))
    s, R_fit, t, report = alignment.register_detail(front, detail)
    back = detail.world_points.reshape(-1, 3).astype(np.float64) @ (s * R_fit).T + t
    assert np.abs(back - front.world_points.reshape(-1, 3)).max() < 1e-4
    assert abs(report["scale"] - 1 / 0.8) < 1e-3 and abs(report["rotation_deg"] - np.degrees(0.05)) < 0.05
    assert report["gap_pct"] < 0.01


def test_detail_views_own_the_face_region():
    front = _sphere_view()
    # ayrıntı geçişi: aynı yüzey, hafif kaymış ve farklı güven ölçeğinde
    detail = alignment.apply_similarity(_sphere_view(), 1.0, np.eye(3), np.array([0.0, 0.0, 0.004]))
    detail = replace(detail, point_confidence=np.full_like(detail.point_confidence, 0.1))
    fused = fusion.fuse_head(VggtBundle(RID, (front,)), _images(1), fusion.FusionConfig(conf_percentile=0),
                             build_mesh=False, detail=(VggtBundle(RID, (detail,)), _images(1)))
    per_view = fused.stats["per_view"]
    assert fused.stats["view_slots"] == ["front", "front_detail"]
    assert per_view["front"]["after_selection"] < 0.05 * per_view["front"]["after_cleanup"]
    assert per_view["front_detail"]["after_selection"] > 0.5 * per_view["front_detail"]["after_cleanup"]


def _synthetic_face(nose_height):
    """Yüz çerçevesinde (yan, aşağı, ileri) noktalar: orta hatta burun tümseği, yanda düz yanak."""
    rows = np.arange(-0.5, 1.2, 0.004)
    fwd = nose_height * np.exp(-((rows - 0.5) / 0.12) ** 2) + 0.05 * np.exp(-((rows - 1.0) / 0.05) ** 2)
    mid = np.stack([np.repeat(np.linspace(-0.04, 0.04, 5), len(rows)), np.tile(rows, 5), np.tile(fwd, 5)], 1)
    cheek = np.stack([np.full(len(rows), 0.5), rows, np.full(len(rows), -0.05)], 1)
    return np.concatenate([mid, cheek])


def test_nose_profile_correction_moves_midline_to_target():
    from backend.reconstruction import nose_silhouette as ns

    cfg = ns.NoseSilhouetteConfig()
    frame = ns.FaceFrame(np.zeros(3), np.eye(3), 1.0, np.array([0.0, 0.5, 0.4]), 0.9)
    q = _synthetic_face(0.4)
    tall = _synthetic_face(0.55)
    mid, tall_mid = ns.midline(q, frame, cfg), ns.midline(tall, frame, cfg)
    target_poly, _ = ns.nose_polyline(*tall_mid, cfg.bins * 4)
    target_d, _ = ns.nose_curve(*tall_mid, cfg.bins)
    before = ns.compare(ns.nose_curve(*mid, cfg.bins)[0], target_d)
    moved, info = ns._deform(q, frame, *mid, target_poly, cfg)
    after = ns.compare(ns.nose_curve(*ns.midline(moved, frame, cfg), cfg.bins)[0], target_d)
    assert before["rms"] > 0.02 and after["rms"] < 0.3 * before["rms"]
    cheek = q[:, 0] == 0.5
    assert np.allclose(moved[cheek], q[cheek])  # yanak (orta hattan uzak) yerinde kalır


# -------------------------------------------------------------- v6 silüet zorlaması
class _View:
    def __init__(self, slot, points=None):
        self.slot = slot
        self.world_to_camera = np.eye(4, dtype=np.float32)
        self.camera_k = np.array([[500, 0, 250], [0, 500, 250], [0, 0, 1]], np.float32)
        self.original_to_model_px = np.eye(3, dtype=np.float32)
        self.original_rgb = np.zeros((500, 500, 3), np.uint8)
        self.world_points = points


def _disk_categories(radius=100):
    yy, xx = np.mgrid[:500, :500]
    return np.where((xx - 250) ** 2 + (yy - 250) ** 2 < radius ** 2, 3, 0).astype(np.uint8)


def test_carve_removes_points_outside_photo_silhouette():
    from types import SimpleNamespace
    from backend.reconstruction import silhouette_fit as sf

    inside = np.array([[0.0, 0.0, 2.0], [0.1, 0.05, 2.0]])
    outside = np.array([[0.75, 0.0, 2.0]])  # u = 250 + 500*0.375 = 437 px: maskenin dışı
    bundle = SimpleNamespace(views=[_View("front")])
    keep = sf.carve(np.concatenate([inside, outside]), bundle, {"front": _disk_categories()},
                    sf.SilhouetteConfig(carve_max_removed=0.5), stats := {})
    assert keep.tolist() == [True, True, False]
    assert stats["carve"]["front"]["outside"] == 1 and stats["carve"]["removed"] == 1


def test_camera_fix_keeps_view_points_on_their_pixels():
    from backend.reconstruction import silhouette_fit as sf

    rng = np.random.default_rng(1)
    pts = (rng.normal(size=(50, 3)) * 0.1 + [0, 0, 2]).astype(np.float32)
    view = _View("right_90", pts)
    T = np.eye(4)
    T[:3, :3] = sf._rot(3.0, -4.0, 2.0)
    T[:3, 3] = [0.02, -0.01, 0.05]
    # apply_camera_fix ile aynı dönüşüm: noktalar T⁻¹ ile, kamera w2c ∘ T ile
    inv = np.linalg.inv(T)
    moved = pts.astype(np.float64) @ inv[:3, :3].T + inv[:3, 3]
    old_uv, _ = sf.Camera(view, 1.0).project(pts.astype(np.float64))
    new_uv, _ = sf.Camera(view, 1.0, view.world_to_camera.astype(np.float64) @ T).project(moved)
    assert np.allclose(old_uv, new_uv, atol=1e-6)


def test_nostril_zone_is_below_tip_and_excludes_rest_of_face():
    from backend.reconstruction import nose_silhouette as ns
    from backend.reconstruction import silhouette_fit as sf

    frame = ns.FaceFrame(np.zeros(3), np.eye(3), 1.0, np.array([0.0, 0.5, 0.4]), 0.9)
    q = np.array([[0.0, 0.65, 0.3],    # burun ucu altı: içeride
                  [0.0, 0.0, 0.0],     # göz hizası: dışarıda
                  [0.8, 0.65, 0.3],    # yanak: dışarıda
                  [0.0, 0.85, 0.2]])   # dudak: dışarıda
    assert sf.nostril_zone(q, frame, sf.SilhouetteConfig()).tolist() == [True, False, False, False]


def test_carve_needs_two_views_when_configured():
    from types import SimpleNamespace
    from backend.reconstruction import silhouette_fit as sf

    pts = np.array([[0.0, 0.0, 2.0], [0.75, 0.0, 2.0]])
    one = SimpleNamespace(views=[_View("front")])
    cfg = sf.SilhouetteConfig(carve_max_removed=0.6, carve_min_views=2)
    assert sf.carve(pts, one, {"front": _disk_categories()}, cfg, {}).tolist() == [True, True]  # tek görünüm yetmez
    two = SimpleNamespace(views=[_View("front"), _View("right_45")])
    cats = {"front": _disk_categories(), "right_45": _disk_categories()}
    assert sf.carve(pts, two, cats, cfg, {}).tolist() == [True, False]


def test_below_fill_adds_only_zone_points_in_gaps(monkeypatch):
    """v8: alttan görünüm yalnız burun deliği bölgesinde ve mevcut noktalardan uzak olan noktaları ekler."""
    from backend.reconstruction import fusion as fu
    from backend.reconstruction import silhouette_fit as sf

    existing = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    below_pts = np.array([[0.0, 0.0, 0.001],   # bölgede ama mevcut noktanın üstünde → eklenmez
                          [0.0, 0.5, 0.0],     # bölgede, boşlukta → eklenir
                          [3.0, 3.0, 3.0]])    # bölge dışında (yanak/dudak) → eklenmez
    zone = np.array([True, True, False])
    monkeypatch.setattr(sf, "fit_below", lambda pts, ref, frame, cfg: (np.eye(4), zone, {"status": "ok"}))
    stash = (5, {"points": below_pts, "colors": np.full((3, 3), 200, np.uint8), "normals": np.tile([0, 0, 1.0], (3, 1))})
    sil = {"model": existing, "frame": None, "cfg": sf.V8}
    stats = {}
    pts, cols, nrm, ids = fu._fill_from_below(existing, np.zeros((2, 3), np.uint8), np.zeros((2, 3)),
                                              np.zeros(2, np.uint8), stash, sil, voxel=0.1, stats=stats)
    assert len(pts) == 3 and np.allclose(pts[:2], existing) and np.allclose(pts[2], [0.0, 0.5, 0.0])
    assert ids.tolist() == [0, 0, 5] and stats["below"]["added_points"] == 1


@pytest.mark.parametrize("direction", [-1, 1])
def test_nose_relief_preserves_outside_points_and_depth_order(direction):
    from backend.reconstruction import nose_relief
    from backend.reconstruction.nose_silhouette import FaceFrame

    frame = FaceFrame(np.zeros(3), np.eye(3), 1.0, np.array([0.0, 0.45, 0.5]), 0.9)
    depth = np.linspace(0.0, 0.6, 301)
    stack = np.column_stack((np.zeros_like(depth), np.full_like(depth, 0.4), depth))
    outside = np.array([[0.45, 0.4, 0.5], [0.0, -0.12, 0.5], [0.0, 0.7, 0.5]])
    points = np.concatenate([stack, outside])
    y = np.array([-0.12, 0.4, 0.7])
    shifts = np.array([0.0, direction * nose_relief.MAX_SHIFT_IO, 0.0])
    moved, count = nose_relief._deform(points, frame, y, shifts, np.full(3, 0.5))

    assert count > 0
    np.testing.assert_array_equal(moved[:, :2], points[:, :2])
    np.testing.assert_array_equal(moved[-3:], outside)
    assert np.all(np.diff(moved[:-3, 2]) > 0)
    assert moved[-4, 2] - points[-4, 2] == pytest.approx(shifts[1])


def test_profile_fit_shift_skips_conflicts_and_pulls_back_conservatively():
    from backend.reconstruction import nose_relief

    y = np.linspace(-0.4, 0.8, 41)
    first = np.full(41, 0.04)
    second = np.full(41, 0.04)
    first[20], second[20] = 0.05, -0.05        # iki profil çelişiyor → o satır oynamamalı (yumuşatma payı hariç)
    first[30:33], second[30:33] = -0.06, -0.02  # ikisi de geri çek diyor → azı (-0.02) uygulanmalı
    delta = nose_relief._profile_fit_shift(np.stack([first, second]), y, y[0], y[-1])
    assert abs(delta[20]) < 0.03
    assert -0.03 < delta[31] < 0.0
    assert np.all(np.abs(delta) <= nose_relief.PROFILE_FIT_MAX_IO + 1e-9)
    assert delta[0] == pytest.approx(0.0) and delta[-1] == pytest.approx(0.0)


def test_surface_points_share_the_mesh_and_its_colors():
    vertices = np.array([[0, 0, 2], [2, 0, 2], [0, 2, 2]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    colors = np.array([[0, 0, 80], [200, 0, 80], [0, 200, 80]], dtype=np.uint8)
    points, sampled, labels = fusion.sample_surface(
        vertices, faces, colors, vertices, np.array([0, 1, 2], dtype=np.uint8), 2000,
    )
    assert points.shape == (2000, 3)
    np.testing.assert_allclose(points[:, 2], 2.0, atol=1e-6)
    assert np.all(points[:, :2] >= 0) and np.all(points[:, :2].sum(axis=1) <= 2.000001)
    np.testing.assert_array_equal(sampled[:, 2], 80)
    np.testing.assert_allclose(sampled[:, :2], 100 * points[:, :2], atol=0.5001)
    assert set(labels) == {0, 1, 2}


def test_bridge_shift_respects_tip_and_requires_agreeing_profiles():
    from backend.reconstruction.nose_relief import _bridge_shift

    rows = np.linspace(-0.12, 0.7, 65)
    first = np.full_like(rows, 0.10)
    second = np.full_like(rows, 0.04)
    delta = _bridge_shift(np.stack((first, second)), rows, 0.59)
    assert delta.max() == pytest.approx(0.022)
    np.testing.assert_array_equal(delta[rows >= 0.49], 0.0)
    np.testing.assert_array_equal(_bridge_shift(np.stack((first, -second)), rows, 0.59), 0.0)


def test_dorsum_shift_separates_bridge_curvature_from_profile_offset():
    from backend.reconstruction.nose_relief import _dorsum_shift

    y = np.linspace(-0.12, 0.72, 81)
    bump = 0.03 * np.exp(-((y - 0.30) / 0.067) ** 2)
    first = bump + 0.04 + 0.015 * y
    second = bump - 0.03 - 0.018 * y
    shift = _dorsum_shift(np.stack([first, second]), y, 0.59)
    assert 0.017 < shift.max() < 0.035
    np.testing.assert_array_equal(shift[y >= 0.505], 0)
    assert abs(shift[y < 0.11]).max() < 0.005


def test_rear_scalp_estimate_stays_behind_the_face_and_uses_both_sides():
    from backend.reconstruction.head_surface import _extend_rear_scalp

    height = np.linspace(-0.93, 0.42, 220)
    recorded = np.vstack([
        np.column_stack([np.full_like(height, -0.55), height, np.full_like(height, -1.24)]),
        np.column_stack([np.full_like(height, 0.55), height, np.full_like(height, -1.24)]),
    ])
    probes = np.array([[0.0, -0.2, -0.94], [0.0, -0.2, 0.45]])
    directions = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]])
    estimated = _extend_rear_scalp(probes, directions, np.full(2, 0.4), recorded,
                                   np.ones(len(recorded), bool), np.zeros(3), np.ones(3))
    assert estimated[0, 2] < probes[0, 2]
    np.testing.assert_array_equal(estimated[1], probes[1])


def test_rebuild_nostrils_helpers_subdivide_locally_and_mirror_shapes():
    import numpy as np
    from backend.reconstruction.nose_underside import _match_cavities, _sample, _subdivide_zone

    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    colors = np.full((4, 3), 100, np.uint8)
    inside = np.array([True, False, False, False])
    v2, f2, c2 = _subdivide_zone(vertices, faces, colors, inside, 1)
    assert len(f2) == 5  # yalnız 0. köşeye değen üçgen dörde bölündü, öbürü aynen kaldı
    assert np.allclose(c2, 100)
    big = np.random.default_rng(0).random((40000, 2)).astype(np.float32) * 9
    image = np.arange(100, dtype=np.float32).reshape(10, 10)
    assert _sample(image, big).shape[0] == 40000
    left = np.zeros((5, 11), np.float32); left[:, 1:3] = 1
    right = np.zeros((5, 11), np.float32); right[:, 7:10] = 1
    matched = _match_cavities([(-1, None, left, 0), (1, None, right, 0)], None, None, 1.0)
    assert np.allclose(matched[0][2].sum(), right.sum()) and np.allclose(matched[1][2].sum(), left.sum())


def test_flatten_nose_base_moves_only_near_the_nose_base():
    import numpy as np
    from types import SimpleNamespace
    from backend.reconstruction.nose_underside import flatten_nose_base

    xs, zs = np.meshgrid(np.linspace(-1, 1, 41), np.linspace(-1, 0.2, 31))
    rng = np.random.default_rng(1)
    # Aşağı bakan yatay bir taban (y sabit) üzerinde gürültü; yüz çerçevesi birim.
    vertices = np.column_stack([xs.ravel(), 0.1 + 0.01 * rng.standard_normal(xs.size), zs.ravel()])
    rows, cols = xs.shape
    ids = np.arange(xs.size).reshape(rows, cols)
    faces = np.concatenate([np.column_stack([ids[:-1, :-1].ravel(), ids[1:, :-1].ravel(), ids[:-1, 1:].ravel()]),
                            np.column_stack([ids[1:, :-1].ravel(), ids[1:, 1:].ravel(), ids[:-1, 1:].ravel()])])
    frame = SimpleNamespace(interocular=1.0, origin=np.zeros(3), rot=np.eye(3), tip=np.array([0.0, 0.0, 0.0]),
                            mouth_down=0.3)
    moved, report = flatten_nose_base(vertices, faces, frame, iterations=50, lip_iterations=0)
    far = np.abs(vertices[:, 0]) > 0.5
    assert report["applied"] and np.isfinite(moved).all()
    assert np.allclose(moved[far], vertices[far])


def test_fit_tip_round_leaves_mesh_alone_without_tip_surface():
    import numpy as np
    from types import SimpleNamespace
    from backend.reconstruction.nose_relief import _fit_tip_round

    frame = SimpleNamespace(interocular=1.0, origin=np.zeros(3), rot=np.eye(3), tip=np.array([0.0, 0.0, 0.0]),
                            to_face=lambda p: p, to_world=lambda p: p)
    mesh = np.array([[3.0, 3.0, 0.0], [3.1, 3.0, 0.0], [3.0, 3.1, 0.0]])
    moved, report = _fit_tip_round(mesh, np.array([[0, 1, 2]]), frame, {}, {})
    assert not report["applied"] and np.array_equal(moved, mesh)
