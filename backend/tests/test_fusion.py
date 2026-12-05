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
