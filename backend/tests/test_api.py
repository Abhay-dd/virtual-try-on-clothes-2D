from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_upload_rejects_non_image_mime():
    response = client.post(
        "/api/person/analyze",
        files={"person_image": ("x.txt", b"abc", "text/plain")},
    )
    assert response.status_code == 415


def test_upload_rejects_corrupt_image_bytes():
    response = client.post(
        "/api/person/analyze",
        files={"person_image": ("x.jpg", b"not an image", "image/jpeg")},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] in {"invalid_size", "invalid_image"}
