"""Subject-relative cleanup must preserve geometry outside the proposed region."""
import numpy as np
from backend.reconstruction.detail_cleanup import bounded_cleanup
from tools.reconstruction.polish_v20_geometry import no_regression


def patch():
    y, x = np.mgrid[:13, :13]
    vertices = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)].astype(float) / 20
    faces = []
    for j in range(12):
        for i in range(12):
            a = j*13+i
            faces += [[a, a+1, a+13], [a+1, a+14, a+13]]
    vertices[6*13+7, 2] = .04
    return vertices, np.array(faces)


def test_spike_reduction_is_bounded_and_open_rim_is_fixed():
    vertices, faces = patch()
    result, report = bounded_cleanup(vertices, faces, np.ones(len(vertices)), 1)
    assert result[6*13+7, 2] < vertices[6*13+7, 2]
    assert report['moved_vertices'] > 0
    assert np.linalg.norm(result-vertices, axis=1).max() <= .006+1e-12
    rim = (vertices[:, 0] == 0) | (vertices[:, 1] == 0) | (vertices[:, 0] == .6) | (vertices[:, 1] == .6)
    np.testing.assert_array_equal(result[rim], vertices[rim])


def test_scaling_subject_does_not_change_relative_cleanup():
    vertices, faces = patch()
    weights = np.ones(len(vertices))
    weights[:len(vertices)//2] = 0
    result, _ = bounded_cleanup(vertices, faces, weights, 1)
    scaled, _ = bounded_cleanup(vertices*3 + [4, 5, 6], faces, weights, 3)
    np.testing.assert_allclose((scaled-[4,5,6])/3, result, atol=1e-12)
    np.testing.assert_array_equal(result[weights == 0], vertices[weights == 0])


def test_photo_guard_rejects_a_single_worse_view_or_missing_view():
    before = {'left': {'mean_io': .01, 'p95_io': .03}, 'right': {'mean_io': .02, 'p95_io': .04}}
    assert no_regression(before, before)
    assert not no_regression(before, {'left': before['left']})
    assert not no_regression(before, {**before, 'right': {'mean_io': .019, 'p95_io': .041}})
