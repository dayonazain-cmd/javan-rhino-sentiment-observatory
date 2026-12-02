import io
from fastapi.testclient import TestClient
from web_dashboard.api import app

client = TestClient(app)

def test_health_endpoint():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "healthy"

def test_overview_and_empty_filter_nan_safety():
    res = client.get("/api/overview?period=ALL&channel=ALL")
    assert res.status_code == 200
    assert res.json()["total"] > 0

    # Uji kombinasi filter kosong yang sebelumnya memicu ValueError NaN
    res_empty = client.get("/api/overview?period=2011-2016&channel=Jaya%20Edutainment%202")
    assert res_empty.status_code == 200
    assert res_empty.json()["total"] == 0

def test_single_prediction():
    res = client.post("/api/predict", json={"text": "Semoga badak jawa tetap lestari di Ujung Kulon"})
    assert res.status_code == 200
    body = res.json()
    assert body["prediction"] in ["Negatif", "Netral", "Positif"]

def test_batch_csv_prediction():
    csv_content = "text_original\nJangan pindahkan badak demi tambang\nSemoga konservasi berhasil\n"
    files = {"file": ("test.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    res = client.post("/api/predict_batch", files=files)
    assert res.status_code == 200
    assert "Prediksi_Sentimen" in res.text

def test_export_csv():
    res = client.get("/api/export/csv?period=ALL&channel=ALL")
    assert res.status_code == 200
    assert "Sentimen_Badak_Jawa_" in res.headers.get("content-disposition", "")
