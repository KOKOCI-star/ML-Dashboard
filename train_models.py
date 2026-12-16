"""
train_models.py
Melatih ulang ketiga model Machine Learning sesuai notebook asli,
menyimpan model & pipeline preprocessing ke folder artifacts/ menggunakan joblib,
serta menghasilkan metrics.json dan datasets_summary.json untuk dashboard.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE, SelectKBest, chi2
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    classification_report,
    confusion_matrix,
    davies_bouldin_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

try:
    from imblearn.over_sampling import RandomOverSampler
    HAS_IMBLEARN = True
except ImportError:
    HAS_IMBLEARN = False

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def round_dict(d: dict[str, Any], digits: int = 4) -> dict[str, Any]:
    out = {}
    for k, v in d.items():
        if isinstance(v, (float, np.floating)):
            out[k] = round(float(v), digits)
        elif isinstance(v, (int, np.integer)):
            out[k] = int(v)
        elif isinstance(v, dict):
            out[k] = round_dict(v, digits)
        else:
            out[k] = v
    return out


def df_describe_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    desc = df.describe().T.reset_index().rename(columns={"index": "feature"})
    records = []
    for _, row in desc.iterrows():
        records.append({
            "feature": str(row["feature"]),
            "count": int(row["count"]),
            "mean": round(float(row["mean"]), 4),
            "std": round(float(row["std"]), 4),
            "min": round(float(row["min"]), 4),
            "p25": round(float(row["25%"]), 4),
            "median": round(float(row["50%"]), 4),
            "p75": round(float(row["75%"]), 4),
            "max": round(float(row["max"]), 4),
        })
    return records


def train_classification() -> tuple[dict[str, Any], dict[str, Any]]:
    print("[1/3] Melatih model Classification (Dry Bean Dataset)...")
    excel_path = DATA_DIR / "Dry_Bean_Dataset.xlsx"
    df_raw = pd.read_excel(excel_path, sheet_name="Dry_Beans_Dataset")
    raw_rows = len(df_raw)
    duplicates_removed = int(df_raw.duplicated().sum())
    df = df_raw.drop_duplicates().reset_index(drop=True)

    feature_names = [c for c in df.columns if c != "Class"]
    X = df[feature_names]
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Skenario 1: Original Decision Tree (Model Terbaik)
    dt_s1 = DecisionTreeClassifier(random_state=42)
    dt_s1.fit(X_train, y_train)
    y_pred_s1 = dt_s1.predict(X_test)
    rep_s1 = classification_report(y_test, y_pred_s1, output_dict=True)
    cm_s1 = confusion_matrix(y_test, y_pred_s1, labels=dt_s1.classes_)

    experiments = [
        {
            "scenario": "Original Decision Tree",
            "features_count": len(feature_names),
            "train_rows": int(len(X_train)),
            "accuracy": round(float(accuracy_score(y_test, y_pred_s1)), 4),
            "precision_macro": round(float(rep_s1["macro avg"]["precision"]), 4),
            "recall_macro": round(float(rep_s1["macro avg"]["recall"]), 4),
            "f1_macro": round(float(rep_s1["macro avg"]["f1-score"]), 4),
            "is_best": True,
        }
    ]

    # Skenario 2: Random Over Sampling
    if HAS_IMBLEARN:
        ros = RandomOverSampler(random_state=42)
        X_train_bal, y_train_bal = ros.fit_resample(X_train, y_train)
        dt_s2 = DecisionTreeClassifier(random_state=42)
        dt_s2.fit(X_train_bal, y_train_bal)
        y_pred_s2 = dt_s2.predict(X_test)
        rep_s2 = classification_report(y_test, y_pred_s2, output_dict=True)
        experiments.append({
            "scenario": "Random Over Sampling",
            "features_count": len(feature_names),
            "train_rows": int(len(X_train_bal)),
            "accuracy": round(float(accuracy_score(y_test, y_pred_s2)), 4),
            "precision_macro": round(float(rep_s2["macro avg"]["precision"]), 4),
            "recall_macro": round(float(rep_s2["macro avg"]["recall"]), 4),
            "f1_macro": round(float(rep_s2["macro avg"]["f1-score"]), 4),
            "is_best": False,
        })

    # Skenario 3A: Original + Chi-Square (k=10)
    selector_s3a = SelectKBest(score_func=chi2, k=10)
    X_train_s3a = selector_s3a.fit_transform(X_train, y_train)
    X_test_s3a = selector_s3a.transform(X_test)
    dt_s3a = DecisionTreeClassifier(random_state=42)
    dt_s3a.fit(X_train_s3a, y_train)
    y_pred_s3a = dt_s3a.predict(X_test_s3a)
    rep_s3a = classification_report(y_test, y_pred_s3a, output_dict=True)
    experiments.append({
        "scenario": "Original + Chi-Square",
        "features_count": 10,
        "train_rows": int(len(X_train)),
        "accuracy": round(float(accuracy_score(y_test, y_pred_s3a)), 4),
        "precision_macro": round(float(rep_s3a["macro avg"]["precision"]), 4),
        "recall_macro": round(float(rep_s3a["macro avg"]["recall"]), 4),
        "f1_macro": round(float(rep_s3a["macro avg"]["f1-score"]), 4),
        "is_best": False,
    })

    # Skenario 3B: Balancing + Chi-Square (k=10)
    if HAS_IMBLEARN:
        ros_s3b = RandomOverSampler(random_state=42)
        X_train_bal_s3b, y_train_bal_s3b = ros_s3b.fit_resample(X_train, y_train)
        selector_s3b = SelectKBest(score_func=chi2, k=10)
        X_train_s3b = selector_s3b.fit_transform(X_train_bal_s3b, y_train_bal_s3b)
        X_test_s3b = selector_s3b.transform(X_test)
        dt_s3b = DecisionTreeClassifier(random_state=42)
        dt_s3b.fit(X_train_s3b, y_train_bal_s3b)
        y_pred_s3b = dt_s3b.predict(X_test_s3b)
        rep_s3b = classification_report(y_test, y_pred_s3b, output_dict=True)
        experiments.append({
            "scenario": "Balancing + Chi-Square",
            "features_count": 10,
            "train_rows": int(len(X_train_bal_s3b)),
            "accuracy": round(float(accuracy_score(y_test, y_pred_s3b)), 4),
            "precision_macro": round(float(rep_s3b["macro avg"]["precision"]), 4),
            "recall_macro": round(float(rep_s3b["macro avg"]["recall"]), 4),
            "f1_macro": round(float(rep_s3b["macro avg"]["f1-score"]), 4),
            "is_best": False,
        })

    # Simpan model terbaik (Skenario 1)
    model_bundle = {
        "model": dt_s1,
        "feature_names": feature_names,
        "classes": dt_s1.classes_.tolist(),
    }
    model_path = ARTIFACTS_DIR / "classification_model.joblib"
    joblib.dump(model_bundle, model_path)

    # Verifikasi model hasil load
    loaded = joblib.load(model_path)
    sample_X = X_test.iloc[[0]]
    assert loaded["model"].predict(sample_X)[0] == y_pred_s1[0], "Verifikasi classification gagal!"

    per_class_report = []
    for cls in dt_s1.classes_:
        m = rep_s1[cls]
        per_class_report.append({
            "class": cls,
            "precision": round(float(m["precision"]), 4),
            "recall": round(float(m["recall"]), 4),
            "f1_score": round(float(m["f1-score"]), 4),
            "support": int(m["support"]),
        })

    class_dist = df["Class"].value_counts().to_dict()

    metrics = {
        "best_scenario": "Original Decision Tree",
        "raw_rows": raw_rows,
        "clean_rows": int(len(df)),
        "duplicates_removed": duplicates_removed,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "features": feature_names,
        "classes": dt_s1.classes_.tolist(),
        "experiments": experiments,
        "confusion_matrix": {
            "labels": dt_s1.classes_.tolist(),
            "matrix": cm_s1.tolist(),
        },
        "classification_report": per_class_report,
        "macro_avg": round_dict(rep_s1["macro avg"]),
        "weighted_avg": round_dict(rep_s1["weighted avg"]),
        "accuracy": round(float(accuracy_score(y_test, y_pred_s1)), 4),
        "class_distribution": {str(k): int(v) for k, v in class_dist.items()},
    }

    dataset_summary = {
        "id": "dry_bean",
        "name": "Dry Bean Dataset",
        "file": "Dry_Bean_Dataset.xlsx",
        "task": "Classification",
        "target": "Class (7 varietas kacang)",
        "rows": int(len(df)),
        "raw_rows": raw_rows,
        "columns": int(df.shape[1]),
        "features_count": len(feature_names),
        "column_names": df.columns.tolist(),
        "preview": df.head(15).round(4).to_dict(orient="records"),
        "descriptive_stats": df_describe_records(X),
        "distribution": [{"label": str(k), "count": int(v)} for k, v in class_dist.items()],
    }

    print(f"  -> Classification selesai. Accuracy S1: {metrics['accuracy']:.4f}")
    return metrics, dataset_summary


def train_clustering() -> tuple[dict[str, Any], dict[str, Any]]:
    print("[2/3] Melatih model Clustering (Air Quality UCI)...")
    csv_path = DATA_DIR / "AirQualityUCI.csv"
    df_raw = pd.read_csv(csv_path, sep=";", decimal=",")
    df_raw = df_raw.dropna(axis=1, how="all").dropna(how="all")
    raw_rows = int(len(df_raw))

    df_clean = df_raw.copy()
    df_clean.replace(-200, np.nan, inplace=True)
    df_clean["Hour"] = pd.to_datetime(df_clean["Time"], format="%H.%M.%S").dt.hour
    df_clean.drop(columns=["NMHC(GT)", "Date", "Time"], inplace=True)
    df_clean.dropna(inplace=True)
    df_clean = df_clean.reset_index(drop=True)

    features = [col for col in df_clean.columns if col != "Hour"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_clean[features])

    # Evaluasi k=2..8
    k_evaluations = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        k_evaluations.append({
            "k": k,
            "inertia": round(float(km.inertia_), 2),
            "silhouette": round(float(silhouette_score(X_scaled, labels)), 4),
            "davies_bouldin": round(float(davies_bouldin_score(X_scaled, labels)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(X_scaled, labels)), 2),
        })

    # Model final k=3
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df_clean["Cluster"] = kmeans.fit_predict(X_scaled)

    # Pemetaan label berdasarkan rata-rata CO(GT) menaik (sesuai notebook)
    order = df_clean.groupby("Cluster")["CO(GT)"].mean().sort_values().index.tolist()
    label_map = {
        int(order[0]): "Polusi Rendah",
        int(order[1]): "Polusi Sedang",
        int(order[2]): "Polusi Tinggi",
    }
    english_map = {
        "Polusi Rendah": "Low Pollution",
        "Polusi Sedang": "Medium Pollution",
        "Polusi Tinggi": "High Pollution",
    }
    df_clean["Kategori"] = df_clean["Cluster"].map(label_map)

    # PCA 2D
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    df_clean["PCA1"] = X_pca[:, 0]
    df_clean["PCA2"] = X_pca[:, 1]

    # Simpan model & pipeline
    clustering_bundle = {
        "scaler": scaler,
        "kmeans": kmeans,
        "pca": pca,
        "features": features,
        "label_map": label_map,
        "english_map": english_map,
    }
    bundle_path = ARTIFACTS_DIR / "clustering_bundle.joblib"
    joblib.dump(clustering_bundle, bundle_path)

    # Verifikasi load & inference
    loaded = joblib.load(bundle_path)
    sample_scaled = loaded["scaler"].transform(df_clean[features].iloc[[0]])
    pred_cluster = int(loaded["kmeans"].predict(sample_scaled)[0])
    assert pred_cluster == int(df_clean["Cluster"].iloc[0]), "Verifikasi clustering gagal!"

    # Profil rata-rata tiap cluster
    profile_df = df_clean.groupby("Kategori")[features].mean().round(2)
    profiles = []
    for kat in ["Polusi Rendah", "Polusi Sedang", "Polusi Tinggi"]:
        row = profile_df.loc[kat].to_dict()
        profiles.append({
            "category": kat,
            "category_en": english_map[kat],
            "count": int((df_clean["Kategori"] == kat).sum()),
            "means": {k: round(float(v), 2) for k, v in row.items()},
        })

    # Sample PCA points (450 titik agar ringan di frontend)
    pca_points = []
    for kat in ["Polusi Rendah", "Polusi Sedang", "Polusi Tinggi"]:
        sub = df_clean[df_clean["Kategori"] == kat]
        sample_n = min(150, len(sub))
        sampled = sub.sample(n=sample_n, random_state=42)
        for _, r in sampled.iterrows():
            pca_points.append({
                "x": round(float(r["PCA1"]), 3),
                "y": round(float(r["PCA2"]), 3),
                "category": kat,
            })

    k3_eval = next(item for item in k_evaluations if item["k"] == 3)
    cluster_dist = df_clean["Kategori"].value_counts().to_dict()

    metrics = {
        "raw_rows": raw_rows,
        "clean_rows": int(len(df_clean)),
        "n_clusters": 3,
        "features": features,
        "k_evaluations": k_evaluations,
        "final_metrics": k3_eval,
        "label_map": {str(k): v for k, v in label_map.items()},
        "cluster_profiles": profiles,
        "cluster_distribution": {str(k): int(v) for k, v in cluster_dist.items()},
        "pca_explained_variance": [
            round(float(pca.explained_variance_ratio_[0] * 100), 2),
            round(float(pca.explained_variance_ratio_[1] * 100), 2),
        ],
        "pca_points": pca_points,
    }

    dataset_summary = {
        "id": "air_quality",
        "name": "Air Quality UCI",
        "file": "AirQualityUCI.csv",
        "task": "Clustering",
        "target": "Cluster 0–2 (Low / Medium / High Pollution)",
        "rows": int(len(df_clean)),
        "raw_rows": raw_rows,
        "columns": len(features) + 1,
        "features_count": len(features),
        "column_names": features + ["Hour"],
        "preview": df_clean[features + ["Hour", "Kategori"]].head(15).round(3).to_dict(orient="records"),
        "descriptive_stats": df_describe_records(df_clean[features]),
        "distribution": [
            {"label": kat, "count": int(cluster_dist.get(kat, 0))}
            for kat in ["Polusi Rendah", "Polusi Sedang", "Polusi Tinggi"]
        ],
    }

    print(f"  -> Clustering selesai. Clean rows: {len(df_clean)}, Silhouette (k=3): {k3_eval['silhouette']}")
    return metrics, dataset_summary


def train_regression() -> tuple[dict[str, Any], dict[str, Any]]:
    print("[3/3] Melatih model Regression (Synthetic UMKM Data)...")
    csv_path = DATA_DIR / "synthetic_umkm_data.csv"
    df = pd.read_csv(csv_path, encoding="latin1")

    target = "Monthly_Revenue"
    raw_features = [
        "Net_Profit_Margin (%)",
        "Burn_Rate_Ratio",
        "Transaction_Count",
        "Avg_Historical_Rating",
        "Review_Volatility",
        "Business_Tenure_Months",
        "Repeat_Order_Rate (%)",
        "Digital_Adoption_Score",
        "Peak_Hour_Latency",
        "Location_Competitiveness",
        "Sentiment_Score",
    ]
    X = df[raw_features]
    y = df[target]

    X_encode = pd.get_dummies(X, drop_first=True)
    encoded_columns = X_encode.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X_encode, y, test_size=0.2, random_state=42
    )

    # 1. Baseline
    dt_base = DecisionTreeRegressor(max_depth=5, random_state=42)
    dt_base.fit(X_train, y_train)
    y_pred_base = dt_base.predict(X_test)
    mae_base = float(mean_absolute_error(y_test, y_pred_base))
    rmse_base = float(np.sqrt(mean_squared_error(y_test, y_pred_base)))
    r2_base = float(r2_score(y_test, y_pred_base))

    # 2. Filter Method
    train_df = X_train.copy()
    train_df["Monthly_Revenue"] = y_train
    corr_target = train_df.corr()["Monthly_Revenue"].abs().sort_values(ascending=False)
    filter_features = corr_target.index[1:6].tolist()
    dt_filter = DecisionTreeRegressor(max_depth=5, random_state=42)
    dt_filter.fit(X_train[filter_features], y_train)
    y_pred_filter = dt_filter.predict(X_test[filter_features])
    mae_filter = float(mean_absolute_error(y_test, y_pred_filter))
    rmse_filter = float(np.sqrt(mean_squared_error(y_test, y_pred_filter)))
    r2_filter = float(r2_score(y_test, y_pred_filter))

    # 3. Embedded Method
    imp_df = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": dt_base.feature_importances_,
    }).sort_values(by="Importance", ascending=False)
    embedded_features = imp_df["Feature"].head(5).tolist()
    dt_embedded = DecisionTreeRegressor(max_depth=5, random_state=42)
    dt_embedded.fit(X_train[embedded_features], y_train)
    y_pred_embedded = dt_embedded.predict(X_test[embedded_features])
    mae_embedded = float(mean_absolute_error(y_test, y_pred_embedded))
    rmse_embedded = float(np.sqrt(mean_squared_error(y_test, y_pred_embedded)))
    r2_embedded = float(r2_score(y_test, y_pred_embedded))

    # 4. Wrapper Method (RFE)
    rfe_selector = RFE(
        DecisionTreeRegressor(max_depth=5, random_state=42),
        n_features_to_select=5,
        step=1,
    )
    rfe_selector.fit(X_train, y_train)
    wrapper_features = X_train.columns[rfe_selector.support_].tolist()
    dt_wrapper = DecisionTreeRegressor(max_depth=5, random_state=42)
    dt_wrapper.fit(X_train[wrapper_features], y_train)
    y_pred_wrapper = dt_wrapper.predict(X_test[wrapper_features])
    mae_wrapper = float(mean_absolute_error(y_test, y_pred_wrapper))
    rmse_wrapper = float(np.sqrt(mean_squared_error(y_test, y_pred_wrapper)))
    r2_wrapper = float(r2_score(y_test, y_pred_wrapper))

    # Simpan model baseline & filter (karena Filter memiliki R² tertinggi = 0.3361)
    reg_bundle = {
        "baseline_model": dt_base,
        "filter_model": dt_filter,
        "raw_features": raw_features,
        "encoded_columns": encoded_columns,
        "filter_features": filter_features,
        "embedded_features": embedded_features,
        "wrapper_features": wrapper_features,
    }
    bundle_path = ARTIFACTS_DIR / "regression_bundle.joblib"
    joblib.dump(reg_bundle, bundle_path)

    # Verifikasi load & inference
    loaded = joblib.load(bundle_path)
    assert np.isclose(
        loaded["filter_model"].predict(X_test[filter_features].iloc[[0]])[0],
        y_pred_filter[0],
    ), "Verifikasi regression gagal!"

    experiments = [
        {
            "scenario": "Baseline Model",
            "features_count": len(encoded_columns),
            "features": encoded_columns,
            "mae": round(mae_base, 2),
            "rmse": round(rmse_base, 2),
            "r2": round(r2_base, 4),
            "is_best": False,
        },
        {
            "scenario": "Filter Method",
            "features_count": len(filter_features),
            "features": filter_features,
            "mae": round(mae_filter, 2),
            "rmse": round(rmse_filter, 2),
            "r2": round(r2_filter, 4),
            "is_best": True,
        },
        {
            "scenario": "Embedded Method",
            "features_count": len(embedded_features),
            "features": embedded_features,
            "mae": round(mae_embedded, 2),
            "rmse": round(rmse_embedded, 2),
            "r2": round(r2_embedded, 4),
            "is_best": False,
        },
        {
            "scenario": "Wrapper Method (RFE)",
            "features_count": len(wrapper_features),
            "features": wrapper_features,
            "mae": round(mae_wrapper, 2),
            "rmse": round(rmse_wrapper, 2),
            "r2": round(r2_wrapper, 4),
            "is_best": False,
        },
    ]

    metrics = {
        "rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "raw_features_count": len(raw_features),
        "encoded_features_count": len(encoded_columns),
        "encoded_columns": encoded_columns,
        "experiments": experiments,
        "feature_importances": [
            {"feature": str(r["Feature"]), "importance": round(float(r["Importance"]), 4)}
            for _, r in imp_df.iterrows()
        ],
    }

    numeric_cols = [c for c in raw_features if c != "Peak_Hour_Latency"] + [target]
    latency_dist = df["Peak_Hour_Latency"].value_counts().to_dict()
    dataset_summary = {
        "id": "umkm",
        "name": "Synthetic UMKM Data",
        "file": "synthetic_umkm_data.csv",
        "task": "Regression",
        "target": "Monthly_Revenue",
        "rows": int(len(df)),
        "raw_rows": int(len(df)),
        "columns": int(df.shape[1]),
        "features_count": len(raw_features),
        "encoded_features_count": len(encoded_columns),
        "column_names": raw_features + [target],
        "preview": df[raw_features + [target]].head(15).round(3).to_dict(orient="records"),
        "descriptive_stats": df_describe_records(df[numeric_cols]),
        "distribution": [
            {"label": f"Latency: {k}", "count": int(v)} for k, v in latency_dist.items()
        ],
    }

    print(f"  -> Regression selesai. Filter R²: {r2_filter:.4f}, Baseline R²: {r2_base:.4f}")
    return metrics, dataset_summary


def main() -> None:
    cls_metrics, cls_ds = train_classification()
    clu_metrics, clu_ds = train_clustering()
    reg_metrics, reg_ds = train_regression()

    metrics_payload = {
        "classification": cls_metrics,
        "clustering": clu_metrics,
        "regression": reg_metrics,
    }
    datasets_payload = {
        "datasets": [cls_ds, clu_ds, reg_ds],
    }

    with open(ARTIFACTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

    with open(ARTIFACTS_DIR / "datasets_summary.json", "w", encoding="utf-8") as f:
        json.dump(datasets_payload, f, indent=2, ensure_ascii=False)

    print("\nSemua model dan artefak berhasil disimpan ke:", ARTIFACTS_DIR)


if __name__ == "__main__":
    main()
