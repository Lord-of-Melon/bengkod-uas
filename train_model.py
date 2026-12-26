"""Melatih, melakukan hyperparameter tuning (sesuai untitled10 (2).py),
memilih model terbaik dengan 10 fitur terpilih, dan menyimpan Pipeline
lengkap (`model.joblib`) beserta metadata (`model_metadata.json`).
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
from sklearn.base import clone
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
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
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


def _clean_param_dict(params: dict) -> dict:
    cleaned = {}
    for k, v in params.items():
        key = k.replace("clf__", "")
        if isinstance(v, (np.integer,)):
            cleaned[key] = int(v)
        elif isinstance(v, (np.floating,)):
            cleaned[key] = float(v)
        else:
            cleaned[key] = v
    return cleaned


def _eval_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": _round_float(accuracy_score(y_test, pred)),
        "precision": _round_float(
            precision_score(y_test, pred, pos_label=1, zero_division=0)
        ),
        "recall": _round_float(
            recall_score(y_test, pred, pos_label=1, zero_division=0)
        ),
        "f1_score": _round_float(f1_score(y_test, pred, pos_label=1, zero_division=0)),
        "roc_auc": _round_float(roc_auc_score(y_test, proba)),
    }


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
    print(f"Jumlah fitur setelah seleksi: {X.shape[1]}")
    print(f"Fitur terpilih: {list(X.columns)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    pre_bersih = build_preprocessor()

    # Skenario 2: Preprocessing (Cell 31)
    lr_p = LogisticRegression(max_iter=500, random_state=42, class_weight="balanced")
    rf_p = RandomForestClassifier(
        n_estimators=100, random_state=42, class_weight="balanced", n_jobs=-1
    )
    xgb_p = XGBClassifier(
        random_state=42,
        eval_metric="logloss",
        scale_pos_weight=pos_weight,
        n_jobs=-1,
    )
    vote_p = VotingClassifier(
        [("lr", clone(lr_p)), ("rf", clone(rf_p)), ("xgb", clone(xgb_p))],
        voting="soft",
    )

    model_dasar = {
        "Logistic Regression": lr_p,
        "Random Forest": rf_p,
        "Voting Classifier": vote_p,
    }

    print("\n=== Skenario 2: Preprocessing (10 fitur) ===")
    models_bersih = {}
    t_start_all = time.time()
    for nama, clf in model_dasar.items():
        t0 = time.time()
        models_bersih[nama] = Pipeline(
            [("pre", clone(pre_bersih)), ("clf", clone(clf))]
        ).fit(X_train, y_train)
        m = _eval_model(models_bersih[nama], X_test, y_test)
        print(
            f"{nama:20s} | {time.time()-t0:5.1f}s | "
            f"Acc={m['accuracy']:.4f} P={m['precision']:.4f} "
            f"R={m['recall']:.4f} F1={m['f1_score']:.4f} AUC={m['roc_auc']:.4f}"
        )

    # Skenario 3: Hyperparameter Tuning (Cell 33-36)
    print("\n=== Skenario 3: Hyperparameter Tuning (10 fitur, 3-fold CV) ===")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    n_iter = 8

    grid_lr = {"clf__C": [0.01, 0.1, 1, 10, 100]}
    grid_rf = {
        "clf__n_estimators": [100, 200, 300],
        "clf__max_depth": [None, 10, 20, 30],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__max_features": ["sqrt", "log2"],
    }
    grid_vote = {
        "clf__lr__C": [0.1, 1, 10],
        "clf__rf__n_estimators": [100, 200],
        "clf__rf__max_depth": [None, 20],
        "clf__xgb__n_estimators": [100, 200, 300],
        "clf__xgb__max_depth": [3, 5, 7],
        "clf__xgb__learning_rate": [0.05, 0.1, 0.2],
    }

    def buat_pipeline(nama: str) -> Pipeline:
        return Pipeline([("pre", clone(pre_bersih)), ("clf", clone(model_dasar[nama]))])

    pencarian = {
        "Logistic Regression": GridSearchCV(
            buat_pipeline("Logistic Regression"),
            grid_lr,
            scoring="f1",
            cv=cv,
            n_jobs=-1,
        ),
        "Random Forest": RandomizedSearchCV(
            buat_pipeline("Random Forest"),
            grid_rf,
            n_iter=n_iter,
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            random_state=42,
        ),
        "Voting Classifier": RandomizedSearchCV(
            buat_pipeline("Voting Classifier"),
            grid_vote,
            n_iter=n_iter,
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            random_state=42,
        ),
    }

    models_tuned = {}
    tuning_summary = {}
    for nama, cari in pencarian.items():
        t0 = time.time()
        cari.fit(X_train, y_train)
        elapsed = time.time() - t0
        models_tuned[nama] = clone(cari.best_estimator_).fit(X_train, y_train)
        m = _eval_model(models_tuned[nama], X_test, y_test)
        tuning_summary[nama] = {
            "best_cv_f1": _round_float(cari.best_score_),
            "best_params": _clean_param_dict(cari.best_params_),
            "seconds": _round_float(elapsed, 1),
        }
        print(
            f"{nama:20s} | CV={cari.best_score_:.4f} | {elapsed:5.1f}s | "
            f"Acc={m['accuracy']:.4f} P={m['precision']:.4f} "
            f"R={m['recall']:.4f} F1={m['f1_score']:.4f} AUC={m['roc_auc']:.4f}"
        )
        print(f"   Best params: {tuning_summary[nama]['best_params']}")

    # Gabungkan 6 kandidat (Cell 40) & pilih F1-Score tertinggi
    model_comparison = []
    model_lookup = {}
    for sken_label, model_dict in [
        ("2. Preprocessing", models_bersih),
        ("3. Preprocessing + Tuning", models_tuned),
    ]:
        for nama, pipe in model_dict.items():
            m = _eval_model(pipe, X_test, y_test)
            model_comparison.append(
                {
                    "model": nama,
                    "skenario": sken_label,
                    "accuracy": m["accuracy"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1_score": m["f1_score"],
                    "roc_auc": m["roc_auc"],
                    "selected": False,
                }
            )
            model_lookup[(nama, sken_label)] = (pipe, m)

    model_comparison.sort(key=lambda r: r["f1_score"], reverse=True)
    model_comparison[0]["selected"] = True
    best_row = model_comparison[0]
    best_name = best_row["model"]
    best_scenario = best_row["skenario"]
    pipeline, metrics = model_lookup[(best_name, best_scenario)]
    train_seconds = time.time() - t_start_all

    print("\n=== Model Terbaik Terpilih (Cell 40: F1-Score tertinggi) ===")
    print(f"Model    : {best_name} ({best_scenario})")
    for k, v in metrics.items():
        print(f"{k:10s}: {v:.4f}")

    clf_best = pipeline.named_steps["clf"]
    if isinstance(clf_best, VotingClassifier):
        components = ["LogisticRegression", "RandomForestClassifier", "XGBClassifier"]
        model_display_name = "Voting Classifier (Soft Voting)"
        if best_scenario.startswith("3"):
            best_params = {
                **tuning_summary[best_name]["best_params"],
                "voting": "soft",
                "scale_pos_weight": _round_float(pos_weight, 4),
            }
        else:
            best_params = {
                "lr__C": 1.0,
                "rf__n_estimators": 100,
                "rf__class_weight": "balanced",
                "xgb__n_estimators": 100,
                "voting": "soft",
                "scale_pos_weight": _round_float(pos_weight, 4),
            }
    elif isinstance(clf_best, RandomForestClassifier):
        components = ["RandomForestClassifier"]
        model_display_name = "Random Forest Classifier"
        best_params = (
            tuning_summary[best_name]["best_params"]
            if best_scenario.startswith("3")
            else {"n_estimators": 100, "class_weight": "balanced"}
        )
    else:
        components = ["LogisticRegression"]
        model_display_name = "Logistic Regression"
        best_params = (
            tuning_summary[best_name]["best_params"]
            if best_scenario.startswith("3")
            else {"C": 1.0, "class_weight": "balanced"}
        )

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(
        y_test,
        y_pred,
        target_names=["Tetap (0)", "Ingin Pindah (1)"],
        output_dict=True,
    )
    print("Confusion Matrix:", cm)

    # Kurva ROC ringkas
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    if len(fpr) > 120:
        idx = np.linspace(0, len(fpr) - 1, 120, dtype=int)
        fpr, tpr = fpr[idx], tpr[idx]
    roc_data = {
        "fpr": [_round_float(x, 4) for x in fpr],
        "tpr": [_round_float(x, 4) for x in tpr],
    }

    # Permutation importance (seluruh 10 fitur terpilih)
    print("\nMenghitung permutation importance...")
    perm = permutation_importance(
        pipeline, X_test, y_test, scoring="f1", n_repeats=5, random_state=42, n_jobs=-1
    )
    perm_series = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(
        ascending=False
    )
    perm_importance = [
        {"fitur": k, "importance": _round_float(v, 5)}
        for k, v in perm_series.items()
    ]

    # Feature importance bawaan model (Cell 41)
    feat_names_out = pipeline.named_steps["pre"].get_feature_names_out()
    if isinstance(clf_best, VotingClassifier):
        imp_est = clf_best.named_estimators_["rf"]
        imp_source = "komponen Random Forest dalam Voting"
        imp_vals = imp_est.feature_importances_
    elif hasattr(clf_best, "feature_importances_"):
        imp_source = type(clf_best).__name__
        imp_vals = clf_best.feature_importances_
    else:
        imp_source = type(clf_best).__name__
        imp_vals = np.abs(clf_best.coef_[0])

    model_imp_series = pd.Series(imp_vals, index=feat_names_out).sort_values(
        ascending=False
    )
    model_importance = [
        {"fitur": k, "importance": _round_float(v, 5)}
        for k, v in model_imp_series.head(12).items()
    ]

    # Statistik ringkas untuk UI & visualisasi (tanpa CSV mentah)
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
        "jurusan",
        "lama_pengalaman_thn",
        "wilayah_departemen",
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

    histograms = {}
    for col in NUMERIC_FEATURES:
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

    metadata = {
        "model_name": model_display_name,
        "model_short_name": best_name,
        "scenario": best_scenario,
        "is_voting": isinstance(clf_best, VotingClassifier),
        "components": components,
        "best_params": best_params,
        "tuning_summary": tuning_summary,
        "selected_features": ALL_FEATURES,
        "feature_groups": {
            "numerik": NUMERIC_FEATURES,
            "ordinal": ORDINAL_FEATURES,
            "nominal": NOMINAL_FEATURES,
        },
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_seconds": _round_float(train_seconds, 2),
        "cleaning_info": cleaning_info,
        "metrics": metrics,
        "confusion_matrix": cm,
        "classification_report": report,
        "roc_curve": roc_data,
        "permutation_importance": perm_importance,
        "rf_importance": model_importance,
        "rf_importance_source": imp_source,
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
    print(
        f"\nSmoke test berhasil! Fitur input={list(sample.columns)} | "
        f"kelas={pred}, probabilitas={proba:.4f}"
    )


if __name__ == "__main__":
    main()
