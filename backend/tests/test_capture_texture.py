"""Photo-sampling and underside regressions, without inference or model weights."""
import cv2
import numpy as np
import pytest
from backend.reconstruction.nose_underside import _cavities
from tools.reconstruction.bake_capture_texture import sample, linear, fill_atlas_gutters


@pytest.mark.parametrize("radius", [20, 30])
def test_distinct_nostril_components_work_for_small_and_close_captures(radius):
    rgb = np.full((512, 512, 3), 210, np.uint8)
    landmarks = np.zeros((478, 2), np.float32)
    landmarks[33], landmarks[263] = [100, 100], [400, 100]
    landmarks[64], landmarks[294], landmarks[1] = [156, 256], [356, 256], [256, 256]
    for x in [202, 310]:
        cv2.ellipse(rgb, (x, 280), (radius, radius), 0, 0, 360, (20, 20, 20), -1)
    cavities, _ = _cavities(rgb, landmarks)
    assert len(cavities) == 2
    assert {c[0] for c in cavities} == {-1, 1}


def test_uniform_dark_region_is_not_interpreted_as_nostrils():
    rgb = np.full((512, 512, 3), 20, np.uint8)
    landmarks = np.zeros((478, 2), np.float32)
    landmarks[33], landmarks[263] = [100, 100], [400, 100]
    landmarks[64], landmarks[294], landmarks[1] = [156, 256], [356, 256], [256, 256]
    assert _cavities(rgb, landmarks)[0] == []


def test_photo_sampler_handles_more_than_opencv_short_limit():
    image = np.full((10, 10, 3), [31, 89, 141], np.uint8)
    points = np.tile([[5, 5]], (40000, 1)).astype(np.float32)
    result = sample(image, points)
    assert result.shape == (40000, 3)
    np.testing.assert_array_equal(result, np.broadcast_to([31, 89, 141], result.shape))


def test_mask_sampling_retains_fractional_boundary_support():
    mask = np.array([[0, 1], [0, 1]], np.float32)
    sampled = sample(mask, np.array([[.5, 0]], np.float32))
    assert sampled[0, 0] == pytest.approx(.5)
    np.testing.assert_allclose(linear(np.array([[0, 255, 255]], np.uint8)), [[0, 1, 1]])


def test_uv_padding_cannot_turn_into_black_skin_speckles():
    image = np.zeros((16, 16, 3), np.uint8)
    occupied = np.zeros((16, 16), bool)
    occupied[7:9, 7:9] = True
    image[occupied] = [145, 102, 81]
    filled = fill_atlas_gutters(image, occupied)
    np.testing.assert_array_equal(filled[occupied], image[occupied])
    assert (filled == [145, 102, 81]).all()
