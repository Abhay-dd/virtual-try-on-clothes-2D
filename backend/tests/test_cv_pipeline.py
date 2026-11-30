import cv2
import numpy as np
import pytest

from app.cv_pipeline import (
    BodyGeometry,
    Landmark,
    PipelineError,
    _dense_mesh_warp,
    _foreground_arm_mask,
    _replacement_mask,
    analyze_garment,
    decode_image,
    image_quality,
)


def test_decode_rejects_invalid_image():
    with pytest.raises(PipelineError):
        decode_image(b"not an image")


def test_decode_scales_large_image():
    im = np.full((2100, 1200, 3), 120, np.uint8)
    ok, data = cv2.imencode(".png", im)
    assert ok
    decoded = decode_image(data.tobytes())
    assert max(decoded.shape[:2]) == 1800


def test_quality_reports_resolution_and_blur():
    quality = image_quality(np.full((200, 300, 3), 120, np.uint8))
    assert quality["width"] == 300
    assert quality["height"] == 200
    assert quality["blur_variance"] == 0


def test_garment_mask_and_anchors_from_flat_background():
    im = np.full((420, 340, 3), 245, np.uint8)
    # Shirt-like polygon with sleeves and torso.
    poly = np.array(
        [
            [100, 80],
            [135, 55],
            [205, 55],
            [240, 80],
            [300, 140],
            [265, 170],
            [240, 145],
            [240, 340],
            [100, 340],
            [100, 145],
            [75, 170],
            [40, 140],
        ],
        np.int32,
    )
    cv2.fillPoly(im, [poly], (35, 90, 180))

    garment = analyze_garment(im)
    assert cv2.countNonZero(garment.mask) > 15000
    assert {
        "shoulder_left",
        "shoulder_right",
        "neck_left",
        "neck_right",
        "hem_left",
        "hem_right",
        "center",
    } <= set(garment.anchors)
    assert {
        "armhole_left",
        "armhole_right",
        "side_left",
        "side_right",
        "hem_center",
    } <= set(garment.anchors)
    assert garment.torso_mask is not None
    assert garment.left_sleeve_mask is not None
    assert garment.right_sleeve_mask is not None
    assert cv2.countNonZero(garment.torso_mask) > 0
    assert cv2.countNonZero(garment.left_sleeve_mask) > 0
    assert cv2.countNonZero(garment.right_sleeve_mask) > 0
    assert not np.any((garment.torso_mask > 0) & (garment.left_sleeve_mask > 0))


def test_dense_warp_uses_the_same_mesh_for_rgb_and_silhouette():
    image = np.zeros((32, 32, 3), np.uint8)
    image[:] = (20, 80, 180)
    mask = np.zeros((32, 32), np.uint8)
    cv2.rectangle(mask, (7, 5), (24, 27), 255, -1)
    rows, cols = 6, 6
    xs = np.linspace(0, 31, cols, dtype=np.float32)
    ys = np.linspace(0, 31, rows, dtype=np.float32)
    mesh = np.stack(np.meshgrid(xs, ys), axis=-1).astype(np.float32)

    warped, warped_mask = _dense_mesh_warp(image, mask, (32, 32), mesh, mesh.copy())
    assert np.array_equal(warped_mask, mask)
    assert np.array_equal(warped[mask > 0], image[mask > 0])


def test_replacement_and_foreground_masks_respect_low_confidence_and_protected_face():
    seg = np.zeros((100, 100), np.uint8)
    cv2.rectangle(seg, (8, 8), (92, 96), 255, -1)
    torso = np.zeros_like(seg)
    cv2.rectangle(torso, (25, 28), (75, 92), 255, -1)
    pts = {
        "left_shoulder": (27, 38),
        "right_shoulder": (73, 38),
        "left_elbow": (18, 57),
        "right_elbow": (82, 57),
        "left_wrist": (12, 72),
        "right_wrist": (88, 72),
        "left_hip": (38, 88),
        "right_hip": (62, 88),
        "nose": (50, 16),
    }
    confidence = {
        "left_shoulder": 0.9,
        "right_shoulder": 0.9,
        "left_elbow": 0.2,
        "right_elbow": 0.8,
        "left_wrist": 0.1,
        "right_wrist": 0.8,
        "left_hip": 0.8,
        "right_hip": 0.8,
        "nose": 0.9,
    }
    landmarks = {
        name: Landmark(name, (x / 100, y / 100), (x, y), confidence[name])
        for name, (x, y) in pts.items()
    }
    body = BodyGeometry(
        landmarks,
        46,
        40,
        50,
        (50, 63),
        0,
        seg,
        torso,
        np.zeros_like(seg),
        np.zeros_like(seg),
        "test",
    )

    arms = cv2.max(
        _foreground_arm_mask(body, "left", 46),
        _foreground_arm_mask(body, "right", 46),
    )
    replace = _replacement_mask(body, 46, 25, arms)
    assert cv2.countNonZero(arms) > 0
    assert cv2.countNonZero(replace[:25]) == 0
    assert not np.any((replace > 0) & (arms > 0))
    assert cv2.countNonZero(replace) > 0
