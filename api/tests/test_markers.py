"""Integration tests for the real ArUco marker generator and printable sheets."""

import cv2
import numpy as np

from api.tests.conftest import AUTH


def test_marker_sheets(client):
    items = client.get("/api/v1/markers/sheets", headers=AUTH).json()["items"]
    assert {i["name"] for i in items} == {"ARUCO_A4_6x30mm_6x15mm_HQ.pdf", "ARUCO_A4_8x30mm_8x15mm_HQ.pdf"}
    r = client.get(f"/api/v1/markers/sheets/{items[0]['name']}", headers=AUTH)
    assert r.content.startswith(b"%PDF")
    assert client.get("/api/v1/markers/sheets/app.py", headers=AUTH).status_code == 404


def test_generated_marker_is_detectable_and_sized(client):
    r = client.post("/api/v1/markers", headers=AUTH, json={"dictionary": "DICT_4X4_50", "marker_id": 7, "size_mm": 30, "dpi": 300})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_GRAYSCALE)
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    corners, ids, _ = detector.detectMarkers(img)
    assert ids is not None and ids.flatten().tolist() == [7]
    side_px = np.linalg.norm(corners[0][0][0] - corners[0][0][1])
    assert abs(side_px - 30 / 25.4 * 300) < 6  # 30 mm at 300 DPI ≈ 354 px


def test_marker_validation(client):
    bad_dict = client.post("/api/v1/markers", headers=AUTH, json={"dictionary": "DICT_NOPE"})
    assert bad_dict.json()["error"]["code"] == "invalid_marker"
    bad_id = client.post("/api/v1/markers", headers=AUTH, json={"dictionary": "DICT_4X4_50", "marker_id": 50})
    assert bad_id.json()["error"]["code"] == "invalid_marker"
