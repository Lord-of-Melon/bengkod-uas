"""Melatih ulang model terbaik (Voting Classifier tuned) dari notebook
dan menyimpan Pipeline lengkap (`model.joblib`) beserta metadata ringkas
(`model_metadata.json`) untuk aplikasi Streamlit.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from preprocessing import (
    ALL_FEATURES,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    ORDINAL_FEATURES,
    ORDINAL_ORDERS,
    build_preprocessor,
    clean_raw_data,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "UAS_DS_BENGKOD.csv"
MODEL_PATH = BASE_DIR / "model.joblib"
METADATA_PATH = BASE_DIR / "model_metadata.json"


def _round_float(val: float, digits: int = 4) -> float:
    return round(float(val), digits)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA_PATH}")

    print(f"Memuat dataset dari: {DATA_PATH}")
    raw = pd.read_csv(DATA_PATH)
    X, y, cleaning_info = clean_raw_data(raw)
    X = X[ALL_FEATURES]

    print(
        f"Data mentah: {cleaning_info['rows_raw']:,} | "
        f"Duplikat dihapus: {cleaning_info['duplicates_removed']:,} | "
        f"Sisa bersih: {cleaning_info['rows_clean']:,}"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    # Hyperparameter terbaik dari Cell 35 notebook (Voting Classifier)
    best_params = {
        "lr__C": 1,
        "rf__n_estimators": 200,
        "rf__max_depth": 20,
        "xgb__n_estimators": 200,
        "xgb__max_depth": 7,
        "xgb__learning_rate": 0.05,
        "voting": "soft",
        "scale_pos_weight": _round_float(pos_weight, 4),
    }

    lr = LogisticRegression(
        C=1,
        max_iter=500,
        random_state=42,
        class_weight="balanced",
    )
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=7,
        learning_rate=0.05,
        random_state=42,
        eval_metric="logloss",
        scale_pos_weight=pos_weight,
        n_jobs=-1,
    )

    voting_clf = VotingClassifier(
        estimators=[("lr", lr), ("rf", rf), ("xgb", xgb)],
        voting="soft",
    )

    pipeline = Pipeline(
        [
            ("pre", build_preprocessor()),
            ("clf", voting_clf),
        ]
    )

    print("Melatih Voting Classifier (Preprocessing + Hyperparameter Tuning)...")
    t0 = time.time()
    pipeline.fit(X_train, y_train)
    train_seconds = time.time() - t0
    print(f"Training selesai dalam {train_seconds:.1f} detik.")

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": _round_float(accuracy_score(y_test, y_pred)),
        "precision": _round_float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "recall": _round_float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "f1_score": _round_float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": _round_float(roc_auc_score(y_test, y_proba)),
    }
    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(
        y_test, y_pred, target_names=["Tetap (0)", "Ingin Pindah (1)"], output_dict=True
    )

    print("\n=== Evaluasi pada Data Uji ===")
    for k, v in metrics.items():
        print(f"{k:10s}: {v:.4f}")
    print("Confusion Matrix:", cm)

    # Kurva ROC ringkas (downsample maks ~120 titik agar JSON ringan)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    if len(fpr) > 120:
        idx = np.linspace(0, len(fpr) - 1, 120, dtype=int)
        fpr, tpr = fpr[idx], tpr[idx]
    roc_data = {
        "fpr": [_round_float(x, 4) for x in fpr],
        "tpr": [_round_float(x, 4) for x in tpr],
    }

    # Permutation importance (top 15) seperti Cell 41
    print("\nMenghitung permutation importance...")
    perm = permutation_importance(
        pipeline, X_test, y_test, scoring="f1", n_repeats=3, random_state=42, n_jobs=-1
    )
    perm_series = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(
        ascending=False
    )
    perm_importance = [
        {"fitur": k, "importance": _round_float(v, 5)}
        for k, v in perm_series.head(15).items()
    ]

    # Importance bawaan komponen RF (top 12) seperti Cell 41
    feat_names_out = pipeline.named_steps["pre"].get_feature_names_out()
    rf_fitted = pipeline.named_steps["clf"].named_estimators_["rf"]
    rf_imp = pd.Series(rf_fitted.feature_importances_, index=feat_names_out).sort_values(
        ascending=False
    )
    rf_importance = [
        {"fitur": k, "importance": _round_float(v, 5)}
        for k, v in rf_imp.head(12).items()
    ]

    # Statistik ringkas untuk UI & visualisasi (tanpa menyimpan CSV mentah)
    numeric_stats = {}
    for col in NUMERIC_FEATURES:
        s = X[col].dropna()
        numeric_stats[col] = {
            "min": _round_float(s.min(), 3),
            "p05": _round_float(s.quantile(0.05), 3),
            "p25": _round_float(s.quantile(0.25), 3),
            "median": _round_float(s.median(), 3),
            "mean": _round_float(s.mean(), 3),
            "p75": _round_float(s.quantile(0.75), 3),
            "p95": _round_float(s.quantile(0.95), 3),
            "max": _round_float(s.max(), 3),
        }

    # Nilai kategori valid & default (modus dari training)
    categorical_options = {}
    default_values = {}
    for col in NUMERIC_FEATURES:
        default_values[col] = _round_float(X_train[col].median(), 2)
    for col in ORDINAL_FEATURES:
        categorical_options[col] = ORDINAL_ORDERS[col]
        default_values[col] = str(X_train[col].mode().iloc[0])
    for col in NOMINAL_FEATURES:
        vals = sorted(X[col].dropna().astype(str).unique().tolist())
        categorical_options[col] = vals
        default_values[col] = str(X_train[col].mode().iloc[0])

    # Lookup median indeks pembangunan kota per kode_kota
    city_index_map = (
        X.dropna(subset=["kode_kota", "indeks_pembangunan_kota"])
        .groupby("kode_kota")["indeks_pembangunan_kota"]
        .median()
        .round(3)
        .to_dict()
    )

    # Ringkasan distribusi kelas & tingkat pindah kerja pada fitur utama
    class_counts = {
        "tetap": int((y == 0).sum()),
        "ingin_pindah": int((y == 1).sum()),
        "proporsi_ingin_pindah": _round_float(y.mean(), 4),
    }

    target_rate_by_cat = {}
    for col in [
        "akses_lamaran_linkedin",
        "ukuran_perusahaan",
        "tipe_perusahaan",
        "pendidikan",
        "pengalaman_relevan",
        "status_kuliah",
        "jurusan",
        "departemen",
        "wilayah_departemen",
        "sertifikasi_it",
    ]:
        tmp = pd.DataFrame({col: X[col].fillna("tidak diketahui"), "target": y})
        grp = (
            tmp.groupby(col)["target"]
            .agg(["count", "mean"])
            .sort_values("mean", ascending=False)
        )
        target_rate_by_cat[col] = [
            {
                "kategori": str(idx),
                "jumlah": int(row["count"]),
                "rasio_pindah": _round_float(row["mean"], 4),
            }
            for idx, row in grp.iterrows()
        ]

    # Distribusi histogram ringkas untuk fitur numerik utama
    histograms = {}
    for col in [
        "skor_kepuasan_kerja",
        "persentase_kenaikan_gaji",
        "indeks_pembangunan_kota",
        "estimasi_gaji_bulanan_juta",
    ]:
        df_sub = pd.DataFrame({col: X[col], "target": y}).dropna()
        bins = np.linspace(df_sub[col].min(), df_sub[col].max(), 13)
        c0, _ = np.histogram(df_sub.loc[df_sub["target"] == 0, col], bins=bins)
        c1, _ = np.histogram(df_sub.loc[df_sub["target"] == 1, col], bins=bins)
        labels = [f"{bins[i]:.1f}-{bins[i+1]:.1f}" for i in range(len(bins) - 1)]
        histograms[col] = {
            "labels": labels,
            "tetap": c0.tolist(),
            "ingin_pindah": c1.tolist(),
        }

    # Perbandingan model dihitung ulang secara konsisten pada split & environment yang sama
    print("\nMenghitung tabel perbandingan 3 model x 2 skenario (lokal)...")
    def _eval_pipeline(clf_est):
        pipe = Pipeline([("pre", build_preprocessor()), ("clf", clf_est)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        return {
            "accuracy": _round_float(accuracy_score(y_test, pred)),
            "precision": _round_float(precision_score(y_test, pred, pos_label=1, zero_division=0)),
            "recall": _round_float(recall_score(y_test, pred, pos_label=1, zero_division=0)),
            "f1_score": _round_float(f1_score(y_test, pred, pos_label=1, zero_division=0)),
        }

    candidates = [
        (
            "Voting Classifier",
            "3. Preprocessing + Tuning",
            metrics,
            True,
        ),
        (
            "Random Forest",
            "3. Preprocessing + Tuning",
            _eval_pipeline(
                RandomForestClassifier(
                    n_estimators=300,
                    min_samples_split=2,
                    min_samples_leaf=4,
                    max_features="sqrt",
                    max_depth=30,
                    random_state=42,
                    class_weight="balanced",
                    n_jobs=-1,
                )
            ),
            False,
        ),
        (
            "Logistic Regression",
            "3. Preprocessing + Tuning",
            _eval_pipeline(
                LogisticRegression(
                    C=0.1, max_iter=500, random_state=42, class_weight="balanced"
                )
            ),
            False,
        ),
        (
            "Voting Classifier",
            "2. Preprocessing",
            _eval_pipeline(
                VotingClassifier(
                    estimators=[
                        ("lr", LogisticRegression(max_iter=500, random_state=42, class_weight="balanced")),
                        ("rf", RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced", n_jobs=-1)),
                        ("xgb", XGBClassifier(random_state=42, eval_metric="logloss", scale_pos_weight=pos_weight, n_jobs=-1)),
                    ],
                    voting="soft",
                )
            ),
            False,
        ),
        (
            "Random Forest",
            "2. Preprocessing",
            _eval_pipeline(
                RandomForestClassifier(
                    n_estimators=100, random_state=42, class_weight="balanced", n_jobs=-1
                )
            ),
            False,
        ),
        (
            "Logistic Regression",
            "2. Preprocessing",
            _eval_pipeline(
                LogisticRegression(max_iter=500, random_state=42, class_weight="balanced")
            ),
            False,
        ),
    ]

    model_comparison = [
        {
            "model": m_name,
            "skenario": sken,
            "accuracy": m_dict["accuracy"],
            "precision": m_dict["precision"],
            "recall": m_dict["recall"],
            "f1_score": m_dict["f1_score"],
            "selected": is_best,
        }
        for m_name, sken, m_dict, is_best in candidates
    ]
    model_comparison.sort(key=lambda r: r["f1_score"], reverse=True)
    # Tandai model yang dideploy (Voting Classifier hasil tuning Cell 35/40 notebook)
    for row in model_comparison:
        row["selected"] = (
            row["model"] == "Voting Classifier"
            and row["skenario"] == "3. Preprocessing + Tuning"
        )

    metadata = {
        "model_name": "Voting Classifier (Soft Voting)",
        "scenario": "3. Preprocessing + Tuning",
        "components": ["LogisticRegression", "RandomForestClassifier", "XGBClassifier"],
        "best_params": best_params,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_seconds": _round_float(train_seconds, 2),
        "cleaning_info": cleaning_info,
        "metrics": metrics,
        "confusion_matrix": cm,
        "classification_report": report,
        "roc_curve": roc_data,
        "permutation_importance": perm_importance,
        "rf_importance": rf_importance,
        "class_counts": class_counts,
        "numeric_stats": numeric_stats,
        "categorical_options": categorical_options,
        "default_values": default_values,
        "city_index_map": city_index_map,
        "target_rate_by_cat": target_rate_by_cat,
        "histograms": histograms,
        "model_comparison": model_comparison,
        "library_versions": {
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
    }

    print(f"\nMenyimpan pipeline model ke: {MODEL_PATH}")
    joblib.dump(pipeline, MODEL_PATH, compress=3)
    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"Ukuran model.joblib: {size_mb:.2f} MB")

    print(f"Menyimpan metadata ke: {METADATA_PATH}")
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    meta_kb = METADATA_PATH.stat().st_size / 1024
    print(f"Ukuran model_metadata.json: {meta_kb:.1f} KB")

    # Smoke test load & single prediction
    loaded = joblib.load(MODEL_PATH)
    sample = X_test.iloc[[0]]
    pred = int(loaded.predict(sample)[0])
    proba = float(loaded.predict_proba(sample)[0, 1])
    print(f"\nSmoke test berhasil! Contoh prediksi: kelas={pred}, probabilitas={proba:.4f}")


if __name__ == "__main__":
    main()
