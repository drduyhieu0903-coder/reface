"""Geometry-aware ArUco sticker removal (module3d) on a synthetic lit face patch.

The scene is a skin-coloured bump (a cheekbone) under a frontal light, meshed and projected
orthographically, with a printed ArUco sticker and its soft cast shadow glued on the bump top.
The hidden skin is known exactly, so the repaired frame can be compared with the truth.
"""
import importlib

import cv2
import numpy as np
import pytest

ENGINES = ("cpu", "gpu")
H = W = 320
CENTER = np.array([170.0, 165.0])
BROW_LEFT = (46, 53, 52, 65, 55, 70, 63, 105, 66, 107)


def _module(engine):
    return importlib.import_module(f"api.engines.{engine}.pipeline.module3d_marker_geometry")


def _to_srgb(lin):
    return np.power(np.clip(lin, 0, 1), 1 / 2.2) * 255.0


def _scene(with_brow=False):
    """Return (frame with sticker, true skin frame, marker corners, mapping, landmarks_2d, sticker mask)."""
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    amp, sigma = 60.0, 45.0

    def height(x, y):
        return amp * np.exp(-((x - CENTER[0]) ** 2 + (y - CENTER[1]) ** 2) / (2 * sigma ** 2))

    def normal(x, y):
        z = height(x, y)
        fx = -(x - CENTER[0]) / sigma ** 2 * z
        fy = -(y - CENTER[1]) / sigma ** 2 * z
        n = np.stack([-fx, -fy, np.ones_like(z)], axis=-1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    light = np.array([0.15, -0.1, 1.0])
    light /= np.linalg.norm(light)
    shading = 0.12 + 0.88 * np.clip(normal(xs, ys) @ light, 0, None)

    rng = np.random.default_rng(3)
    pores = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.0)
    pores = 1.0 + 0.05 * pores / pores.std()
    albedo = np.power(np.array([112, 142, 196], dtype=np.float64) / 255.0, 2.2)
    skin_lin = albedo[None, None, :] * (shading * pores)[:, :, None]
    truth = _to_srgb(skin_lin)

    frame = truth.copy()
    landmarks = np.full((478, 2), np.nan)
    if with_brow:
        # Grey-black brow strands ending a few pixels above the sticker paper.
        for i in range(14):
            x = 128 + 6 * i
            cv2.line(frame, (x, 110), (x + 7, 117), (44, 44, 50), 2, cv2.LINE_AA)
        hull = np.array([[124, 106], [150, 104], [176, 104], [210, 108], [214, 120],
                         [180, 121], [150, 121], [126, 120], [140, 112], [196, 113]], dtype=np.float64)
        landmarks[list(BROW_LEFT)] = hull

    # Sticker: 44 px ArUco body inside a 12 px white paper margin, rotated on the bump top.
    body = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 3, 44)
    sticker = np.pad(body, 12, constant_values=255).astype(np.float64)
    size = sticker.shape[0]
    rot = cv2.getRotationMatrix2D((size / 2, size / 2), 11.0, 1.0)
    rot[:, 2] += CENTER - size / 2
    paper = cv2.warpAffine(np.ones((size, size), np.float32), rot, (W, H), flags=cv2.INTER_LINEAR) > 0.5
    ink = cv2.warpAffine(sticker.astype(np.float32), rot, (W, H), flags=cv2.INTER_LINEAR)
    paper_lin = np.power(np.array([236, 239, 241]) / 255.0, 2.2)[None, None, :] * (ink / 255.0)[:, :, None] ** 2.2
    paper_px = _to_srgb(paper_lin * shading[:, :, None] * 1.08)
    # Soft cast shadow below-right of the lifted paper edge.
    cast = cv2.warpAffine(paper.astype(np.float32), np.float32([[1, 0, 4], [0, 1, 4]]), (W, H))
    cast = cv2.GaussianBlur(cast * (~paper), (0, 0), 1.5)
    frame = frame * (1.0 - 0.3 * cast[:, :, None])
    frame[paper] = paper_px[paper]
    corners = cv2.transform(np.array([[[12, 12], [56, 12], [56, 56], [12, 56]]], np.float64), rot)[0]

    # Mesh: grid over the frame, projected orthographically (pixel = mesh x, y).
    step = 4
    gy, gx = np.mgrid[0:H + step:step, 0:W + step:step].astype(np.float64)
    vertices = np.column_stack([gx.ravel(), gy.ravel(), height(gx, gy).ravel()])
    normals = normal(gx, gy).reshape(-1, 3)
    rows, cols = gx.shape
    idx = np.arange(rows * cols).reshape(rows, cols)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    triangles = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    proj_m = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    mapping = dict(px=vertices[:, 0], py=vertices[:, 1], triangles=triangles, vertex_normals=normals,
                   vertices=vertices, proj_m=proj_m)

    as_u8 = lambda arr: np.clip(np.rint(arr), 0, 255).astype(np.uint8)  # noqa: E731
    return as_u8(frame), as_u8(truth), corners, mapping, landmarks, paper


def _detected_ids(img):
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    _, ids, _ = detector.detectMarkers(img)
    return [] if ids is None else ids.ravel().tolist()


def _luma(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)


@pytest.mark.parametrize("engine", ENGINES)
def test_geometry_removal_erases_sticker_and_restores_hidden_skin(engine):
    frame, truth, corners, mapping, landmarks, paper = _scene()
    assert _detected_ids(frame) == [3]

    clean, mask, stats = _module(engine).remove_markers_for_texture_frame(
        frame, corners=[corners], ids=[3], mapping=mapping, landmarks_2d=landmarks)

    assert stats["method"] == "geometry"
    assert stats["markers_removed"] == 1
    assert _detected_ids(clean) == []
    assert mask[paper].all(), "the whole sticker paper must be repainted"
    # Low-pass colour under the sticker matches the hidden skin.
    blur = lambda img: cv2.GaussianBlur(img.astype(np.float64), (0, 0), 4.0)  # noqa: E731
    error = np.abs(blur(clean) - blur(truth))[paper]
    assert error.mean() < 6.0, error.mean()


@pytest.mark.parametrize("engine", ENGINES)
def test_geometry_removal_leaves_no_seam_or_shadow_trail(engine):
    frame, truth, corners, mapping, landmarks, paper = _scene()
    clean, mask, _ = _module(engine).remove_markers_for_texture_frame(
        frame, corners=[corners], ids=[3], mapping=mapping, landmarks_2d=landmarks)

    repaired = mask > 0
    kernel = np.ones((5, 5), np.uint8)
    edge = (cv2.dilate(repaired.astype(np.uint8), kernel) > 0) & ~(cv2.erode(repaired.astype(np.uint8), kernel) > 0)
    def grad(img):
        y = cv2.GaussianBlur(_luma(img), (0, 0), 1.0)
        return np.hypot(cv2.Sobel(y, cv2.CV_64F, 1, 0), cv2.Sobel(y, cv2.CV_64F, 0, 1))
    assert grad(clean)[edge].mean() <= 1.5 * grad(truth)[edge].mean() + 2.0
    # The cast shadow beside the paper is gone too.
    shadow_band = (cv2.dilate(paper.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & ~paper
    assert np.abs(_luma(clean) - _luma(truth))[shadow_band].mean() < 5.0


@pytest.mark.parametrize("engine", ENGINES)
def test_mesh_normals_bring_back_shading_peak_hidden_by_sticker(engine):
    """The bump top is brighter than its rim: an interpolation from the rim cannot know it, the mesh can."""
    frame, truth, corners, mapping, landmarks, paper = _scene()
    flat = dict(mapping, vertex_normals=np.tile([0.0, 0.0, 1.0], (len(mapping["vertices"]), 1)))
    clean, mask, stats = _module(engine).remove_markers_for_texture_frame(
        frame, corners=[corners], ids=[3], mapping=mapping, landmarks_2d=landmarks)
    without_shape, flat_mask, _ = _module(engine).remove_markers_for_texture_frame(
        frame, corners=[corners], ids=[3], mapping=flat, landmarks_2d=landmarks)

    assert stats["markers"][0]["shading_order"] >= 1
    smooth = lambda img: cv2.GaussianBlur(_luma(img), (0, 0), 5.0)  # noqa: E731
    cy, cx = np.rint(CENTER[::-1]).astype(int)

    def peak_gain(img, repaired_mask):
        repaired = repaired_mask > 0
        rim = (cv2.dilate(repaired.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~repaired
        return smooth(img)[cy, cx] - smooth(img)[rim].mean()

    true_gain = peak_gain(truth, mask)
    assert true_gain > 8.0
    # The shading fit is ridge-regularized (real meshes are noisy), so only part of the peak returns.
    assert peak_gain(clean, mask) > 1.5
    assert peak_gain(clean, mask) > peak_gain(without_shape, flat_mask) + 2.0
    error = lambda img: np.abs(smooth(img) - smooth(truth))[mask > 0].mean()  # noqa: E731
    assert error(clean) < error(without_shape)


@pytest.mark.parametrize("engine", ENGINES)
def test_geometry_removal_keeps_brow_strands_next_to_paper(engine):
    frame, truth, corners, mapping, landmarks, paper = _scene(with_brow=True)
    strands = (_luma(frame) < 90) & ~paper
    away = cv2.distanceTransform((~paper).astype(np.uint8), cv2.DIST_L2, 5) > 4
    kept = strands & away
    assert kept.sum() > 50

    clean, _, _ = _module(engine).remove_markers_for_texture_frame(
        frame, corners=[corners], ids=[3], mapping=mapping, landmarks_2d=landmarks)

    assert np.abs(clean.astype(int) - frame.astype(int))[kept].max() <= 6
    assert _detected_ids(clean) == []


@pytest.mark.parametrize("engine", ENGINES)
def test_without_mesh_mapping_falls_back_to_legacy_inpaint(engine):
    frame, _, corners, _, landmarks, paper = _scene()
    clean, mask, stats = _module(engine).remove_markers_for_texture_frame(
        frame, corners=[corners], ids=[3], mapping=None, landmarks_2d=landmarks)

    assert stats["method"] == "inpaint"
    assert _detected_ids(clean) == []
    assert (mask > 0)[paper].mean() > 0.9


@pytest.mark.parametrize("engine", ENGINES)
def test_view_direction_points_at_camera(engine):
    _, _, _, mapping, _, _ = _scene()
    toward = _module(engine).view_direction(mapping["proj_m"], vertex_normals=mapping["vertex_normals"])
    np.testing.assert_allclose(toward, [0.0, 0.0, 1.0], atol=1e-9)
    flipped = _module(engine).view_direction(mapping["proj_m"], vertex_normals=-mapping["vertex_normals"])
    np.testing.assert_allclose(flipped, [0.0, 0.0, -1.0], atol=1e-9)


@pytest.mark.parametrize("runner", ("api.engines.cpu.run_cpu_pipeline", "api.engines.gpu.run_gpu_pipeline"))
def test_cli_defaults_to_geometry_marker_removal(runner):
    module = importlib.import_module(runner)
    parser = module.build_arg_parser()
    assert parser.parse_args(["--video", "v.mp4", "--output", "o"]).marker_removal == "geometry"
    assert parser.parse_args(["--video", "v.mp4", "--output", "o", "--marker_removal", "inpaint"]).marker_removal == "inpaint"
