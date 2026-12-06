"""GPU ve model gerektirmeyen birim testleri (sahte yüz analizi ve sahte VGGT)."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from backend.contracts import CaptureSet, MediaFile, PipelineError
from backend.reconstruction import geometry, preprocess
from backend.reconstruction.config import ReconstructionConfig
from backend.reconstruction.face_analysis import FaceAnalysis, estimate_yaw_deg
from backend.reconstruction.image_io import decode_photo
from backend.reconstruction.service import VggtOmegaService, expected_landmark_valid
from backend.reconstruction.vggt_omega_runner import RawPrediction

RID = "d8a80ae1-a19b-4e11-8c3d-c949b58793e8"


def encode(rgb: np.ndarray, fmt: str = "JPEG", **kwargs) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format=fmt, **kwargs)
    return buffer.getvalue()


def photo(seed: int, size=(900, 600), fmt="JPEG") -> MediaFile:
    rng = np.random.default_rng(seed)
    rgb = rng.integers(0, 255, (size[0], size[1], 3), dtype=np.uint8)
    return MediaFile(encode(rgb, fmt), "image/jpeg" if fmt == "JPEG" else "image/png")


# ------------------------------------------------------------------ image_io
def test_decode_rejects_unsupported_type():
    with pytest.raises(PipelineError) as error:
        decode_photo(MediaFile(b"x", "image/heic"), "front")
    assert (error.value.code, error.value.field) == ("UNSUPPORTED_INPUT", "front")


def test_decode_rejects_corrupt_bytes():
    with pytest.raises(PipelineError) as error:
        decode_photo(MediaFile(b"\xff\xd8\xff not a jpeg", "image/jpeg"), "right_45")
    assert (error.value.code, error.value.field) == ("INVALID_IMAGE", "right_45")


def test_decode_rejects_content_type_mismatch():
    png = photo(0, fmt="PNG").data
    with pytest.raises(PipelineError) as error:
        decode_photo(MediaFile(png, "image/jpeg"), "front")
    assert error.value.code == "UNSUPPORTED_INPUT"


def test_decode_applies_exif_orientation_and_alpha():
    rgb = np.zeros((300, 400, 3), dtype=np.uint8)
    image = Image.fromarray(rgb)
    exif = image.getexif()
    exif[0x0112] = 6  # 90° saat yönünde döndür
    data = encode(rgb, "JPEG", exif=exif.tobytes())
    decoded = decode_photo(MediaFile(data, "image/jpeg"), "front")
    assert decoded.shape == (400, 300, 3) and decoded.dtype == np.uint8 and decoded.flags.c_contiguous

    rgba = np.zeros((300, 300, 4), dtype=np.uint8)  # tamamen saydam → beyaz
    decoded = decode_photo(MediaFile(encode(rgba, "PNG"), "image/png"), "front")
    assert decoded.shape == (300, 300, 3) and decoded.min() == 255


# ---------------------------------------------------------------- preprocess
def test_model_input_shape_balanced_512():
    assert preprocess.model_input_shape(512, 16, 4 / 3) == (592, 448)
    assert preprocess.model_input_shape(512, 16, 1.0) == (512, 512)


def test_crop_matrix_matches_actual_pixels():
    """Orijinalde tek parlak piksel, matrisin söylediği model pikselinde görünmeli."""
    rgb = np.zeros((800, 600, 3), dtype=np.uint8)
    rgb[300:304, 250:254] = 255  # 4x4 kare, merkezi (251.5, 301.5)
    box = preprocess.CropBox(c0=100, r0=150, width=300, height=400)
    model_hw = (592, 448)
    matrix = preprocess.crop_to_model_matrix(box, model_hw)
    out = preprocess.crop_and_resize(rgb, box, model_hw).astype(np.float64).mean(axis=2)
    ys, xs = np.nonzero(out > 40)
    weights = out[ys, xs]
    centroid = np.array([np.average(xs, weights=weights), np.average(ys, weights=weights)])
    predicted = preprocess.apply_homogeneous(matrix, np.array([[251.5, 301.5]], dtype=np.float32))[0]
    assert np.allclose(centroid, predicted, atol=0.35)


def test_crop_outside_image_is_white_and_masked():
    rgb = np.zeros((400, 300, 3), dtype=np.uint8)
    box = preprocess.CropBox(c0=-100, r0=-50, width=300, height=400)
    model_hw = (592, 448)
    matrix = preprocess.crop_to_model_matrix(box, model_hw)
    out = preprocess.crop_and_resize(rgb, box, model_hw)
    content = preprocess.valid_content_mask(rgb.shape[:2], box, matrix, model_hw)
    assert out[5, 5].tolist() == [255, 255, 255] and not content[5, 5]
    assert out[-5, -5].tolist() == [0, 0, 0] and content[-5, -5]


# ------------------------------------------------------------------ geometry
def test_unproject_then_project_returns_pixel_grid():
    """Sözleşme 3. bölüm ilk entegrasyon kontrolü: P_world → K[R|t] → aynı piksel."""
    rng = np.random.default_rng(1)
    S, H, W = 2, 12, 16
    K = np.array([[20.0, 0, W / 2], [0, 22.0, H / 2], [0, 0, 1]], dtype=np.float32)
    camera_k = np.stack([K, K])
    angle = np.radians(40)
    R1 = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
    world_to_camera = np.stack([np.hstack([np.eye(3), np.zeros((3, 1))]),
                                np.hstack([R1, [[0.3], [-0.1], [0.5]]])]).astype(np.float32)
    depth = rng.uniform(1.0, 3.0, (S, H, W)).astype(np.float32)
    world = geometry.unproject_depth(depth, camera_k, world_to_camera)
    ys, xs = np.mgrid[0:H, 0:W]
    for s in range(S):
        pixels, z = geometry.project_points(world[s].reshape(-1, 3), camera_k[s], world_to_camera[s])
        assert np.allclose(pixels[:, 0], xs.ravel(), atol=1e-3)
        assert np.allclose(pixels[:, 1], ys.ravel(), atol=1e-3)
        assert np.allclose(z, depth[s].ravel(), atol=1e-4)
    assert abs(geometry.relative_rotation_deg(world_to_camera[0], world_to_camera[1]) - 40) < 1e-3


# -------------------------------------------------------------- face / views
def test_yaw_sign_convention():
    mesh = np.zeros((478, 3), dtype=np.float32)
    mesh[33] = [100, 0, 0]  # kişinin sağ gözü (görüntünün solu)
    mesh[263] = [200, 0, 0]
    assert abs(estimate_yaw_deg(mesh)) < 1e-6
    mesh[263, 2] = -100  # kişinin sol gözü kameraya yaklaştı → baş kişinin sağına döndü
    assert estimate_yaw_deg(mesh) == pytest.approx(45.0)


def test_landmark_visibility_by_yaw():
    config = ReconstructionConfig()
    assert expected_landmark_valid(0, config).all()
    # sağa 45°: kişinin sağ kanat tabanı (indeks 5) görünmez, diğerleri görünür
    assert expected_landmark_valid(45, config).tolist() == [True, True, True, True, True, False, True]
    # sola 90°: kişinin sol tarafı tamamen görünmez
    assert expected_landmark_valid(-90, config).tolist() == [True, True, False, True, False, True, False]


class FakeFaces:
    """Fotoğraf baytından bağımsız, alan adına göre yaw veren sahte analiz."""

    def __init__(self, yaws):
        self.yaws = list(yaws)

    def analyze(self, rgb):
        h, w = rgb.shape[:2]
        cx, cy, r = w / 2, h / 2, min(h, w) / 4
        angles = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        oval = np.stack([cx + r * 0.8 * np.cos(angles), cy + r * np.sin(angles)], axis=1).astype(np.float32)
        landmarks = np.array([[cx, cy], [cx - 40, cy - 40], [cx + 40, cy - 40], [cx - 30, cy + 50],
                              [cx + 30, cy + 50], [cx - 15, cy + 10], [cx + 15, cy + 10]], dtype=np.float32)
        return FaceAnalysis(
            mesh_px=np.zeros((478, 3), np.float32), landmarks_px=landmarks, face_oval_px=oval,
            bbox_xyxy=np.array([cx - r, cy - r, cx + r, cy + r], np.float32), yaw_deg=self.yaws.pop(0),
            sharpness=100.0, num_faces=1,
        )


class FakeSegmenter:
    def segment_head(self, rgb):
        mask = np.zeros(rgb.shape[:2], bool)
        mask[100:-100, 80:-80] = True
        return mask

    def segment_categories(self, rgb):
        """Sola bakan profil: yüz cildi görüntünün solunda, saç sağında."""
        h, w = rgb.shape[:2]
        categories = np.zeros((h, w), np.uint8)
        categories[h // 4: 3 * h // 4, w // 5: w // 2] = 3
        categories[h // 6: 3 * h // 4, w // 2: 4 * w // 5] = 1
        return categories


class NoFaceOnProfiles(FakeFaces):
    def analyze(self, rgb):
        result = super().analyze(rgb)
        return None if abs(result.yaw_deg) >= 60 else result


def test_profile_fallback_uses_segmentation():
    service = VggtOmegaService(ReconstructionConfig(), face_analyzer=NoFaceOnProfiles([0, 40, -40, 90]),
                               head_segmenter=FakeSegmenter(), runner=FakeRunner())
    bundle = service.reconstruct(capture(("front", "right_45", "left_45", "right_90")))
    profile = bundle.views[3]
    assert profile.slot == "right_90" and not profile.landmark_valid.any() and profile.face_mask.any()
    assert service.last_diagnostics.per_view["right_90"]["face_source"] == "segmentation"


def test_profile_fallback_detects_wrong_side():
    service = VggtOmegaService(ReconstructionConfig(), face_analyzer=NoFaceOnProfiles([0, 40, -40, -90]),
                               head_segmenter=FakeSegmenter(), runner=FakeRunner())
    with pytest.raises(PipelineError) as error:
        service.reconstruct(capture(("front", "right_45", "left_45", "left_90")))
    assert (error.value.code, error.value.field) == ("WRONG_VIEW", "left_90")


def test_profile_fit_consistency():
    from backend.reconstruction.face_analysis import is_profile_fit_consistent

    base = FakeFaces([80]).analyze(np.zeros((400, 300, 3), np.uint8))  # burun kutu ortasında
    assert not is_profile_fit_consistent(base)
    good = FaceAnalysis(**{**vars(base), "landmarks_px": base.landmarks_px.copy()})
    good.landmarks_px[0, 0] = base.bbox_xyxy[0] + 2  # burun sol kenarda → sağa dönüş tutarlı
    assert is_profile_fit_consistent(good)


class FakeRunner:
    def __init__(self, rotation_step_deg=40.0):
        self.step = rotation_step_deg
        self.calls = []

    def predict(self, images):
        self.calls.append(images.copy())
        S, H, W, _ = images.shape
        extrinsics = []
        for s in range(S):
            a = np.radians(self.step * s)
            R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            extrinsics.append(np.hstack([R, [[0.0], [0.0], [1.0]]]))
        K = np.array([[500.0, 0, W / 2], [0, 500.0, H / 2], [0, 0, 1]])
        return RawPrediction(
            depth=np.full((S, H, W), 2.0, np.float32), depth_conf=np.full((S, H, W), 3.0, np.float32),
            camera_k=np.repeat(K[None], S, 0).astype(np.float32),
            world_to_camera=np.stack(extrinsics).astype(np.float32), inference_ms=1.0, peak_vram_gb=0.0,
        )


def make_service(yaws, runner=None, **config):
    return VggtOmegaService(ReconstructionConfig(**config), face_analyzer=FakeFaces(yaws),
                            head_segmenter=FakeSegmenter(), runner=runner or FakeRunner())


def capture(slots=("front", "right_45", "left_45"), video=None):
    return CaptureSet(RID, {slot: photo(i) for i, slot in enumerate(slots)}, video)


def test_bundle_matches_contract_types_and_order():
    slots = ("left_90", "front", "left_45", "right_45")  # sözlük sırası karışık gelse de
    service = make_service([0, 40, -40, -80])
    bundle = service.reconstruct(capture(slots))
    assert bundle.reconstruction_id == RID
    assert [v.slot for v in bundle.views] == ["front", "right_45", "left_45", "left_90"]
    H, W = service.model_hw
    expected = {
        "original_rgb": (np.uint8, (900, 600, 3)),
        "original_to_model_px": (np.float32, (3, 3)),
        "face_mask": (np.bool_, (H, W)),
        "landmarks_px": (np.float32, (7, 2)),
        "landmark_valid": (np.bool_, (7,)),
        "camera_k": (np.float32, (3, 3)),
        "world_to_camera": (np.float32, (3, 4)),
        "world_points": (np.float32, (H, W, 3)),
        "point_confidence": (np.float32, (H, W)),
    }
    for view in bundle.views:
        assert view.frame_time_ms is None
        for name, (dtype, shape) in expected.items():
            value = getattr(view, name)
            assert isinstance(value, np.ndarray) and value.dtype == dtype, name
            assert value.shape == shape and value.flags.c_contiguous, name
        assert view.face_mask.any()
        assert np.all(view.landmarks_px[~view.landmark_valid] == 0)
    assert bundle.views[3].landmark_valid.tolist() == [True, True, False, True, False, True, False]


def test_background_is_whitened_outside_head():
    runner = FakeRunner()
    make_service([0, 40, -40], runner=runner).reconstruct(capture())
    images = runner.calls[0]
    assert images[:, 5, 5].tolist() == [[255, 255, 255]] * 3


def test_missing_required_photo():
    with pytest.raises(PipelineError) as error:
        make_service([0, 40]).reconstruct(capture(("front", "left_45")))
    assert (error.value.code, error.value.field) == ("MISSING_INPUT", "right_45")


def test_video_is_unsupported():
    with pytest.raises(PipelineError) as error:
        make_service([0, 40, -40]).reconstruct(capture(video=MediaFile(b"v", "video/mp4")))
    assert (error.value.code, error.value.field) == ("UNSUPPORTED_INPUT", "video")


@pytest.mark.parametrize(
    "yaws, field, fragment",
    [
        ([0, 2, -40], "right_45", "önden"),
        ([0, -40, -40], "right_45", "aynalama"),
        ([35, 40, -40], "front", "Ön fotoğrafta"),
    ],
)
def test_wrong_view(yaws, field, fragment):
    with pytest.raises(PipelineError) as error:
        make_service(yaws).reconstruct(capture())
    assert (error.value.code, error.value.field) == ("WRONG_VIEW", field)
    assert fragment in error.value.message


def test_static_cameras_are_insufficient_geometry():
    with pytest.raises(PipelineError) as error:
        make_service([0, 40, -40], runner=FakeRunner(rotation_step_deg=1.0)).reconstruct(capture())
    assert (error.value.code, error.value.field) == ("INSUFFICIENT_GEOMETRY", "right_45")


# ------------------------------------------------------------ görünüm hizalama
from backend.contracts import VggtBundle, ViewObservation  # noqa: E402
from backend.reconstruction import alignment  # noqa: E402


def _sphere_view(slot="front", H=96, W=72):
    """Kamera kimlik, önünde küre yüzeyi: gerçekçi eğrilikli yüz yerine geçer."""
    K = np.array([[120.0, 0, W / 2], [0, 120.0, H / 2], [0, 0, 1]], np.float32)
    w2c = np.hstack([np.eye(3), np.zeros((3, 1))]).astype(np.float32)
    y, x = np.mgrid[0:H, 0:W].astype(np.float64)
    u, v = (x - W / 2) / 120.0, (y - H / 2) / 120.0
    depth = 3.0 - np.sqrt(np.clip(1.0 - (u * 3) ** 2 - (v * 3) ** 2, 0, None))
    world = geometry.unproject_depth(depth[None].astype(np.float32), K[None], w2c[None])[0]
    return ViewObservation(
        slot=slot, frame_time_ms=None, original_rgb=np.zeros((H, W, 3), np.uint8),
        original_to_model_px=np.eye(3, dtype=np.float32), face_mask=np.ones((H, W), bool),
        landmarks_px=np.zeros((7, 2), np.float32), landmark_valid=np.zeros(7, bool), camera_k=K,
        world_to_camera=w2c, world_points=np.ascontiguousarray(world, np.float32),
        point_confidence=np.ones((H, W), np.float32),
    )


def _rot_y(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def _misaligned(scale, deg):
    """Ölçek/dönüş yüz merkezinin çevresinde (gerçek hatalar gibi), üstüne küçük kayma."""
    front = _sphere_view()
    center = front.world_points.reshape(-1, 3).mean(0)
    R = _rot_y(deg)
    t = center - scale * R @ center + np.array([0.03, -0.02, 0.05])
    other = alignment.apply_similarity(_sphere_view("right_45"), scale, R, t)
    return VggtBundle(RID, (front, other))


def test_sim3_alignment_removes_known_misalignment():
    bundle = _misaligned(1.1, 5.0)
    report = {}
    aligned = alignment.register_to_front(bundle, max_scale_change=0.35, max_rotation_deg=25, report=report)
    info = report["right_45"]
    assert info["status"] == "applied"
    assert info["gap_after_pct"] < 0.4 * info["gap_before_pct"]
    gap, pairs = alignment.consistency_gap(aligned.views[0], aligned.views[1])
    assert pairs > 1000
    # izdüşüm ilişkisi korunur: hizalanmış noktalar kendi kamerasında aynı piksele düşer
    view = aligned.views[1]
    pixels, _ = geometry.project_points(view.world_points.reshape(-1, 3), view.camera_k, view.world_to_camera)
    grid = np.stack(np.meshgrid(np.arange(72), np.arange(96)), -1).reshape(-1, 2)
    assert np.abs(pixels - grid).max() < 1e-2


def test_sim3_alignment_guard_rejects_large_scale():
    bundle = _misaligned(1.8, 3.0)
    report = {}
    aligned = alignment.register_to_front(bundle, max_scale_change=0.35, max_rotation_deg=25, report=report)
    assert report["right_45"]["status"] == "rejected_scale"
    assert np.array_equal(aligned.views[1].world_points, bundle.views[1].world_points)


def test_service_reports_alignment_and_can_disable_it():
    service = make_service([0, 40, -40])
    service.reconstruct(capture())
    assert "alignment" in service.last_diagnostics.per_view["right_45"]
    off = make_service([0, 40, -40], view_alignment="none")
    off.reconstruct(capture())
    assert "alignment" not in off.last_diagnostics.per_view["right_45"]
    with pytest.raises(ValueError):
        make_service([0], view_alignment="bad")


# --------------------------------------------------------- yüz maskesi düzeltmeleri
class GlassesSegmenter(FakeSegmenter):
    """Yüz cildi ortada, üstünde aksesuar (gözlük) bandı."""

    def segment_categories(self, rgb):
        h, w = rgb.shape[:2]
        categories = np.zeros((h, w), np.uint8)
        categories[h // 6: 5 * h // 6, w // 6: 5 * w // 6] = 3
        band = int(0.7 * h)  # sahte yüz ovalinin içinden geçer
        categories[band - 10: band + 10, :] = 5
        return categories


def test_accessory_pixels_are_removed_from_face_mask():
    def run(**cfg):
        service = VggtOmegaService(ReconstructionConfig(**cfg), face_analyzer=FakeFaces([0, 40, -40]),
                                   head_segmenter=GlassesSegmenter(), runner=FakeRunner())
        bundle = service.reconstruct(capture())
        return bundle.views[0].face_mask, service.last_diagnostics.per_view["front"]

    kept, _ = run(exclude_accessories_from_face=False)
    removed, stats = run()
    row = int(0.7 * removed.shape[0])
    assert kept[row].any() and not removed[row].any()
    assert stats["accessory_fraction_in_face"] > 0


def test_profile_face_mask_adds_segmentation_skin():
    def run(**cfg):
        service = VggtOmegaService(ReconstructionConfig(**cfg), face_analyzer=FakeFaces([0, 40, -40, 80]),
                                   head_segmenter=GlassesSegmenter(), runner=FakeRunner())
        return service.reconstruct(capture(("front", "right_45", "left_45", "right_90"))).views

    oval_only = run(profile_mask_from_segmentation=False)
    merged = run()
    assert merged[3].face_mask.sum() > oval_only[3].face_mask.sum()
    assert np.array_equal(merged[1].face_mask, oval_only[1].face_mask)  # 45° görünüm değişmez


def test_profile_aligns_to_neighbor_45():
    front = _sphere_view()
    right_45 = _sphere_view("right_45")
    right_90 = alignment.apply_similarity(_sphere_view("right_90"), 1.05, _rot_y(3.0), np.array([0.02, 0.0, 0.03]))
    report = {}
    alignment.register_to_front(VggtBundle(RID, (front, right_45, right_90)), max_scale_change=0.35,
                                max_rotation_deg=25, report=report)
    assert report["right_45"]["reference"] == "front"
    assert report["right_90"]["reference"] == "right_45"
    assert report["right_90"]["status"] == "applied"


def test_guard_rejects_alignment_that_worsens_front_gap(monkeypatch):
    """Komşuya göre iyileşip ön yüze göre kötüleşen hizalama reddedilir (kisi4 profil vakası)."""
    front = _sphere_view()
    right_45 = _sphere_view("right_45")
    right_90 = alignment.apply_similarity(_sphere_view("right_90"), 1.05, _rot_y(3.0), np.array([0.02, 0.0, 0.03]))
    bundle = VggtBundle(RID, (front, right_45, right_90))
    real_gap = alignment.consistency_gap

    def fake_gap(reference, view):
        gap, pairs = real_gap(reference, view)
        if reference.slot == "front" and view.slot == "right_90" and view is not right_90:
            return gap + 1.0, pairs  # hizalanmış profil ön yüze göre kötüleşmiş gibi
        return gap, pairs

    monkeypatch.setattr(alignment, "consistency_gap", fake_gap)
    report = {}
    aligned = alignment.register_to_front(bundle, max_scale_change=0.35, max_rotation_deg=25, report=report)
    assert report["right_90"]["status"] == "rejected_no_gain"
    assert aligned.views[2] is right_90


# -------------------------------------------------------------- v5 ek görünümler
def test_extended_capture_adds_extra_views_after_contract_views():
    service = VggtOmegaService(ReconstructionConfig(), face_analyzer=FakeFaces([0, 40, -40, 5]),
                               head_segmenter=FakeSegmenter(), runner=FakeRunner(rotation_step_deg=30.0))
    bundle = service.reconstruct_extended(capture(), {"below": photo(5)})
    assert [v.slot for v in bundle.views] == ["front", "right_45", "left_45", "below"]
    assert service.last_diagnostics.per_view["below"]["face_source"] == "mesh"


def test_extended_capture_rejects_removed_top_and_back():
    service = make_service([0, 40, -40])
    for slot in ("top", "back"):
        with pytest.raises(ValueError):
            service.reconstruct_extended(capture(), {slot: photo(6)})


def test_contract_reconstruct_rejects_extra_slots():
    service = make_service([0, 40, -40])
    with pytest.raises(ValueError):
        service.reconstruct(CaptureSet(RID, {"front": photo(0), "right_45": photo(1), "left_45": photo(2),
                                             "back": photo(3)}))
    with pytest.raises(ValueError):
        service.reconstruct_extended(capture(), {"side": photo(4)})
