"""
test_api.py
Pengujian otomatis end-to-end untuk endpoint FastAPI AgroControl ML Dashboard.
Jalankan setelah `python train_models.py`:
    python test_api.py
"""

from fastapi.testclient import TestClient

from backend.main import app, load_artifacts


def run_tests() -> None:
    load_artifacts()
    client = TestClient(app)

    # 1. Health check & static frontend
    r = client.get("/api/health")
    assert r.status_code == 200, f"Health check gagal: {r.text}"
    health = r.json()
    print("[PASS] /api/health:", health)

    r_html = client.get("/")
    assert r_html.status_code == 200 and "AgroControl" in r_html.text
    print("[PASS] GET / menyajikan frontend AgroControl")

    # 2. Metrics & Datasets
    if health["metrics_loaded"]:
        rm = client.get("/api/metrics")
        assert rm.status_code == 200
        m = rm.json()
        assert "classification" in m and "clustering" in m and "regression" in m
        print("[PASS] /api/metrics terverifikasi")

    if health["datasets_loaded"]:
        rd = client.get("/api/datasets")
        assert rd.status_code == 200
        assert len(rd.json()["datasets"]) == 3
        print("[PASS] /api/datasets terverifikasi (3 dataset)")

    # 3. Valid & Invalid Classification
    cls_valid = {
        "Area": 28395, "Perimeter": 610.291, "MajorAxisLength": 208.1781,
        "MinorAxisLength": 173.8887, "AspectRation": 1.1972, "Eccentricity": 0.5498,
        "ConvexArea": 28715, "EquivDiameter": 190.1411, "Extent": 0.7639,
        "Solidity": 0.9889, "roundness": 0.9580, "Compactness": 0.9134,
        "ShapeFactor1": 0.007332, "ShapeFactor2": 0.003147,
        "ShapeFactor3": 0.8342, "ShapeFactor4": 0.9987,
    }
    if health["models_loaded"]["classification"]:
        rc = client.post("/predict/classification", json=cls_valid)
        assert rc.status_code == 200, rc.text
        print("[PASS] /predict/classification (valid):", rc.json()["predicted_class"])

    cls_invalid = dict(cls_valid, Area=-100)
    rc_bad = client.post("/predict/classification", json=cls_invalid)
    assert rc_bad.status_code == 422, f"Seharusnya 422, dapat {rc_bad.status_code}"
    print("[PASS] /predict/classification (invalid Area=-100 -> 422)")

    # 4. Valid & Invalid Clustering
    clu_valid = {
        "CO(GT)": 1.1, "PT08.S1(CO)": 940, "C6H6(GT)": 4.5,
        "PT08.S2(NMHC)": 720, "NOx(GT)": 140, "PT08.S3(NOx)": 1020,
        "NO2(GT)": 92, "PT08.S4(NO2)": 1120, "PT08.S5(O3)": 760,
        "T": 12.4, "RH": 52.0, "AH": 0.75,
    }
    if health["models_loaded"]["clustering"]:
        rclu = client.post("/predict/clustering", json=clu_valid)
        assert rclu.status_code == 200, rclu.text
        print("[PASS] /predict/clustering (valid):", rclu.json()["category"])

    clu_invalid = dict(clu_valid, RH=150)
    rclu_bad = client.post("/predict/clustering", json=clu_invalid)
    assert rclu_bad.status_code == 422, f"Seharusnya 422, dapat {rclu_bad.status_code}"
    print("[PASS] /predict/clustering (invalid RH=150 -> 422)")

    # 5. Valid & Invalid Regression
    reg_valid = {
        "Net_Profit_Margin (%)": 18.5, "Burn_Rate_Ratio": 0.84,
        "Transaction_Count": 165, "Avg_Historical_Rating": 4.65,
        "Review_Volatility": 0.32, "Business_Tenure_Months": 36,
        "Repeat_Order_Rate (%)": 42.5, "Digital_Adoption_Score": 78.0,
        "Peak_Hour_Latency": "Low", "Location_Competitiveness": 7,
        "Sentiment_Score": 0.62, "model_variant": "filter",
    }
    if health["models_loaded"]["regression"]:
        rreg = client.post("/predict/regression", json=reg_valid)
        assert rreg.status_code == 200, rreg.text
        print("[PASS] /predict/regression (filter):", rreg.json()["predicted_monthly_revenue"])

        reg_base = dict(reg_valid, model_variant="baseline")
        rreg_b = client.post("/predict/regression", json=reg_base)
        assert rreg_b.status_code == 200, rreg_b.text
        print("[PASS] /predict/regression (baseline):", rreg_b.json()["predicted_monthly_revenue"])

    reg_invalid = dict(reg_valid, Peak_Hour_Latency="UltraHigh")
    rreg_bad = client.post("/predict/regression", json=reg_invalid)
    assert rreg_bad.status_code == 422, f"Seharusnya 422, dapat {rreg_bad.status_code}"
    print("[PASS] /predict/regression (invalid Peak_Hour_Latency -> 422)")

    print("\nSemua pengujian selesai dengan sukses!")


if __name__ == "__main__":
    run_tests()
