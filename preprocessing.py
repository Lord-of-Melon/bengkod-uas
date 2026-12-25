"""Modul preprocessing bersama untuk training dan aplikasi Streamlit.

Berisi custom transformer `IQRClipper` serta helper pembersihan data
agar sesuai persis dengan pipeline di notebook dan aman saat dimuat
kembali dari `model.joblib`.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

TARGET = "ingin_pindah_kerja"

ORDINAL_ORDERS = {
    "pendidikan": ["sd", "sma", "s1", "s2", "s3"],
    "lama_pengalaman_thn": ["<1"] + [str(i) for i in range(1, 21)] + [">20"],
    "jeda_pindah_kerja_thn": ["belum pernah", "1", "2", "3", "4", ">4"],
}

NUMERIC_FEATURES = [
    "indeks_pembangunan_kota",
    "jam_pelatihan",
    "skor_tes_awal",
    "jumlah_modul_selesai",
    "skor_kepuasan_kerja",
    "persentase_kenaikan_gaji",
    "jarak_rumah_ke_kantor_km",
    "estimasi_gaji_bulanan_juta",
    "tahun_daftar",
    "bulan_daftar",
]

ORDINAL_FEATURES = list(ORDINAL_ORDERS.keys())

NOMINAL_FEATURES = [
    "kode_kota",
    "jenis_kelamin",
    "pengalaman_relevan",
    "status_kuliah",
    "jurusan",
    "ukuran_perusahaan",
    "tipe_perusahaan",
    "sumber_info",
    "kegiatan_ekstrakurikuler",
    "akses_lamaran_linkedin",
    "sertifikasi_it",
    "departemen",
    "wilayah_departemen",
]

ALL_FEATURES = [
    "kode_kota",
    "indeks_pembangunan_kota",
    "jenis_kelamin",
    "pengalaman_relevan",
    "status_kuliah",
    "pendidikan",
    "jurusan",
    "lama_pengalaman_thn",
    "ukuran_perusahaan",
    "tipe_perusahaan",
    "jeda_pindah_kerja_thn",
    "jam_pelatihan",
    "sumber_info",
    "skor_tes_awal",
    "jumlah_modul_selesai",
    "skor_kepuasan_kerja",
    "persentase_kenaikan_gaji",
    "jarak_rumah_ke_kantor_km",
    "kegiatan_ekstrakurikuler",
    "akses_lamaran_linkedin",
    "estimasi_gaji_bulanan_juta",
    "sertifikasi_it",
    "departemen",
    "wilayah_departemen",
    "tahun_daftar",
    "bulan_daftar",
]


class IQRClipper(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """Membatasi outlier; batas bawah/atas dihitung dari data latih saja."""

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        self.n_features_in_ = X_arr.shape[1]
        q1, q3 = np.nanpercentile(X_arr, [25, 75], axis=0)
        iqr = q3 - q1
        self.low_ = q1 - 1.5 * iqr
        self.high_ = q3 + 1.5 * iqr
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        return np.clip(X_arr, self.low_, self.high_)


def clean_raw_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Membersihkan dataset mentah persis seperti Cell 25, 26, dan 28 notebook."""
    data = df.copy()
    rows_before = len(data)

    for col in data.select_dtypes(exclude="number").columns:
        data[col] = data[col].map(
            lambda v: v.lower().strip() if isinstance(v, str) else v
        )
    data = data.replace(["?", "-", "tidak diisi", "nan", "none", ""], np.nan)
    data = data.where(pd.notna(data), np.nan)

    data["ukuran_perusahaan"] = data["ukuran_perusahaan"].replace({"oct-49": "10-49"})
    data["lama_pengalaman_thn"] = data["lama_pengalaman_thn"].str.replace(
        " tahun", "", regex=False
    )
    data["kode_departemen_asal"] = data["kode_departemen_asal"].str.replace(
        "_", "-", regex=False
    )

    data.loc[data["indeks_pembangunan_kota"] > 1, "indeks_pembangunan_kota"] /= 10.0
    data["jam_pelatihan"] = data["jam_pelatihan"].abs()
    data.loc[data["jam_pelatihan"] > 336, "jam_pelatihan"] /= 60.0
    data.loc[data["skor_tes_awal"] > 100, "skor_tes_awal"] = np.nan
    data.loc[data["estimasi_gaji_bulanan_juta"] == 0, "estimasi_gaji_bulanan_juta"] = (
        np.nan
    )

    subset_cols = [c for c in data.columns if c != "id_peserta"]
    data = data.drop_duplicates(subset=subset_cols).reset_index(drop=True)
    rows_after = len(data)

    bagian = data["kode_departemen_asal"].str.split("-", expand=True)
    data["departemen"] = bagian[0]
    data["wilayah_departemen"] = bagian[1]

    tgl = pd.to_datetime(data["tanggal_daftar"], errors="coerce")
    data["tahun_daftar"] = tgl.dt.year
    data["bulan_daftar"] = tgl.dt.month

    kolom_buang = [
        "id_peserta",
        "tanggal_daftar",
        "sudah_ajukan_resign",
        "kode_departemen_asal",
    ]
    X = data.drop(columns=kolom_buang + [TARGET])
    y = data[TARGET].astype(int)

    cleaning_info = {
        "rows_raw": int(rows_before),
        "duplicates_removed": int(rows_before - rows_after),
        "rows_clean": int(rows_after),
        "dropped_columns": kolom_buang,
    }
    return X, y, cleaning_info


def build_preprocessor() -> ColumnTransformer:
    """Membangun ColumnTransformer `pre_bersih` persis seperti Cell 30 notebook."""
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("clip", IQRClipper()),
                        ("sc", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "ord",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        (
                            "oe",
                            OrdinalEncoder(
                                categories=list(ORDINAL_ORDERS.values()),
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                            ),
                        ),
                        ("sc", StandardScaler()),
                    ]
                ),
                ORDINAL_FEATURES,
            ),
            (
                "nom",
                Pipeline(
                    [
                        (
                            "imp",
                            SimpleImputer(strategy="constant", fill_value="unknown"),
                        ),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                NOMINAL_FEATURES,
            ),
        ]
    )
