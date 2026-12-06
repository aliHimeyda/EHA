"""Coordinate and fallback regressions; no model weights or CUDA required."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from backend.contracts import VggtBundle, ViewObservation
from backend.head_builder.alignment import SimilarityTransform
from backend.head_builder.fitting import FitResult, FittedView
from backend.head_builder.observations import project_world
from backend.head_builder.v12_integration import canonical_bundle, refine_flame_nose, _profile_errors
from backend.reconstruction.nose_silhouette import face_frame


def front_view():
    pixels = np.array([[4, 4], [2, 2], [6, 2], [2, 6], [6, 6], [3, 4], [5, 4]], np.float32)
    y, x = np.mgrid[:9, :9]
    points = np.stack([(x-4)*0.02, (y-2)*0.02, np.full_like(x, 2, dtype=float)], axis=-1).astype(np.float32)
    return ViewObservation("front", None, np.zeros((9, 9, 3), np.uint8), np.eye(3, dtype=np.float32),
                           np.ones((9, 9), bool), pixels, np.ones(7, bool),
                           np.array([[100, 0, 4], [0, 100, 2], [0, 0, 1]], np.float32),
                           np.eye(4, dtype=np.float32)[:3], points, np.ones((9, 9), np.float32))


@pytest.mark.parametrize("angle", [0, 95, 180])
def test_face_forward_tracks_camera_after_world_rotation(angle):
    view = front_view()
    r = Rotation.from_euler("y", angle, degrees=True).as_matrix()
    shift = np.array([0.2, -0.4, 0.7])
    moved = replace(view, world_points=(view.world_points @ r.T + shift).astype(np.float32),
                    world_to_camera=np.column_stack([r.T, -r.T @ shift]).astype(np.float32))
    a, b = face_frame(view), face_frame(moved)
    assert a is not None and b is not None
    np.testing.assert_allclose(b.rot, a.rot @ r.T, atol=2e-6)
    np.testing.assert_allclose(b.tip, a.tip, atol=1e-6)
    center = -moved.world_to_camera[:, :3].T @ moved.world_to_camera[:, 3]
    assert b.rot[2] @ (center-b.origin) > 0


@pytest.mark.parametrize("bad", ["nan", "outside", "coincident"])
def test_invalid_face_reference_is_rejected(bad):
    view = front_view()
    pixels = view.landmarks_px.copy()
    if bad == "nan":
        pixels[0] = np.nan
    elif bad == "outside":
        pixels[0] = [-10, -10]
    else:
        pixels[2] = pixels[1]
    assert face_frame(replace(view, landmarks_px=pixels)) is None


def test_canonical_sim3_preserves_projected_model_pixels_per_view():
    view = front_view()
    transforms = [SimilarityTransform(1.7, Rotation.from_euler("xyz", [5, 18, -12], degrees=True).as_matrix(),
                                      np.array([0.3, -0.6, 0.4])),
                  SimilarityTransform(0.6, Rotation.from_euler("y", -30, degrees=True).as_matrix(),
                                      np.array([-0.1, 0.2, -0.2]))]
    fitted = []
    for slot, transform in zip(["front", "right_90"], transforms):
        v = replace(view, slot=slot)
        fitted.append(FittedView(v, transform, transform.head_to_camera(v.world_to_camera),
                                np.empty((0, 3)), np.zeros(7, bool)))
    fit = FitResult(np.empty((0, 3)), np.empty(0), tuple(fitted), {})
    bundle = canonical_bundle(fit)
    for old, new in zip(fitted, bundle.views):
        before, _ = project_world(old.view.world_points.reshape(-1, 3), old.view.camera_k, old.view.world_to_camera)
        after, _ = project_world(new.world_points.reshape(-1, 3), new.camera_k, new.world_to_camera)
        np.testing.assert_allclose(before, after, atol=2e-5)
        assert new.original_rgb is old.view.original_rgb
        assert new.face_mask is old.view.face_mask
        np.testing.assert_array_equal(new.landmarks_px, old.view.landmarks_px)


def test_missing_profiles_returns_original_exactly_without_segmenting():
    model = SimpleNamespace(config=SimpleNamespace(scale_source="template_estimate"))
    vertices = np.arange(30, dtype=np.float32).reshape(10, 3)
    fit = FitResult(vertices, np.empty(0), (), {})
    def forbidden(_):
        raise AssertionError("No segmenter call is needed for rejected views")
    output, report = refine_flame_nose(model, fit, vertices, forbidden)
    np.testing.assert_array_equal(output, vertices)
    assert not report["applied"]
    assert report["reason"] == "two_validated_profiles_required"
    assert not np.shares_memory(output, vertices)


def test_candidate_cannot_improve_by_dropping_difficult_profile_rows():
    class Camera:
        def project(self, vertices):
            return vertices[:, :2], np.ones(len(vertices))
    target = np.full(20, 4.0)
    rows = np.arange(2, 18)
    context = {"right_90": (Camera(), 1, 0, 20, 10.0, target, rows, {})}
    vertices = np.column_stack([np.full(16, 3.0), rows, np.zeros(16)])
    before = _profile_errors(vertices, context)
    after = _profile_errors(vertices[:5], context, before)
    assert np.isfinite(before["right_90"]["mean_pct"])
    assert np.isinf(after["right_90"]["mean_pct"])
    assert np.isinf(after["right_90"]["p95_pct"]) or np.isnan(after["right_90"]["p95_pct"])


def test_v12_requires_explicit_segmenter():
    from backend.head_builder.builder import HeadBuilder
    config = SimpleNamespace(v12_nose_enabled=True)
    with pytest.raises(ValueError, match="category segmenter"):
        HeadBuilder(config)


def test_completion_cleanup_does_not_confuse_closed_edges_with_manifoldness():
    o3d = pytest.importorskip("open3d")
    from backend.reconstruction.head_surface import _clean_topology, _open_edges
    # Three triangles sharing an edge: all vertices must retain their positions.
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]], float)
    faces = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]], np.int32)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces))
    assert not mesh.is_edge_manifold(allow_boundary_edges=True)
    assert _clean_topology(mesh) >= 1
    assert mesh.is_edge_manifold(allow_boundary_edges=True)
    assert trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles), process=False).is_winding_consistent
    assert _open_edges(np.asarray(mesh.triangles)) > 0
    for point in np.asarray(mesh.vertices):
        assert np.any(np.all(vertices == point, axis=1))
