import numpy as np
import trimesh

from backend.head_builder.alignment import SimilarityTransform
from backend.head_builder.surface_fit import fit_shape_to_surface


def _setup(seed=0):
    sphere = trimesh.creation.icosphere(subdivisions=5, radius=0.09)
    template = np.asarray(sphere.vertices, np.float64)
    faces = np.asarray(sphere.faces, np.int64)
    rng = np.random.default_rng(seed)
    # Smooth shape basis: low-order polynomial displacements along the normal.
    normals = template / np.linalg.norm(template, axis=1, keepdims=True)
    x, y, z = (template / 0.09).T
    fields = np.stack([x, y, z, x * y, y * z, x * z, x * x - y * y, z * z], axis=1)
    basis = normals[:, :, None] * fields[:, None, :] * 0.004
    return template, faces, basis, rng


def test_fit_recovers_shape_and_reduces_residual():
    template, faces, basis, _ = _setup()
    beta_true = np.array([1.0, -0.8, 0.6, 0.0, 0.5, -0.4, 0.3, 0.0])
    target = template + np.einsum('vck,k->vc', basis, beta_true)
    identity = SimilarityTransform(1.0, np.eye(3), np.zeros(3))
    vertices, beta, tf, report = fit_shape_to_surface(template, basis, faces, identity, target, faces,
                                                      refine_similarity=False, prior_strength=1e-4)
    assert report['applied']
    assert report['rms_mm_after'] < 0.5 * report['rms_mm_before']
    assert np.abs(beta - beta_true).max() < 0.25
    assert tf is identity


def test_fit_leaves_matching_template_unchanged():
    template, faces, basis, _ = _setup()
    identity = SimilarityTransform(1.0, np.eye(3), np.zeros(3))
    # Target already equals the template: the fit must not invent shape.
    vertices, beta, tf, report = fit_shape_to_surface(template, basis, faces, identity, template, faces,
                                                      refine_similarity=False)
    assert np.abs(beta).max() < 1e-3
    assert np.abs(vertices - template).max() < 1e-5
