"""Aplikasi Streamlit: Prediksi Keinginan Pindah Kerja Peserta.

Menggunakan pipeline terbaik dari evaluasi & hyperparameter tuning notebook
(Voting Classifier: Logistic Regression + Random Forest + XGBoost).
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import preprocessing  # noqa: F401 - diperlukan agar IQRClipper dapat di-unpickle
from preprocessing import ALL_FEATURES

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
METADATA_PATH = BASE_DIR / "model_metadata.json"

st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Label manusiawi untuk seluruh fitur dan kategori
DEPT_LABELS = {
    "fin": "FIN — Keuangan (Finance)",
    "hr": "HR — Sumber Daya Manusia",
    "it": "IT — Teknologi Informasi",
    "mkt": "MKT — Pemasaran (Marketing)",
    "ops": "OPS — Operasional",
}

REGION_LABELS = {
    "btn": "BTN — Banten",
    "dki": "DKI — DKI Jakarta",
    "jbr": "JBR — Jawa Barat",
    "jtg": "JTG — Jawa Tengah",
    "jtm": "JTM — Jawa Timur",
}

PENDIDIKAN_LABELS = {
    "sd": "SD",
    "sma": "SMA",
    "s1": "S1",
    "s2": "S2",
    "s3": "S3",
}

JEDA_LABELS = {
    "belum pernah": "Belum pernah pindah kerja",
    "1": "1 tahun",
    "2": "2 tahun",
    "3": "3 tahun",
    "4": "4 tahun",
    ">4": "> 4 tahun",
}

BULAN_LABELS = {
    1: "1 — Januari",
    2: "2 — Februari",
    3: "3 — Maret",
    4: "4 — April",
    5: "5 — Mei",
    6: "6 — Juni",
    7: "7 — Juli",
    8: "8 — Agustus",
    9: "9 — September",
    10: "10 — Oktober",
    11: "11 — November",
    12: "12 — Desember",
}

CAT_DISPLAY_MAP = {
    "akses_lamaran_linkedin": "Akses Lamaran LinkedIn",
    "ukuran_perusahaan": "Ukuran Perusahaan",
    "tipe_perusahaan": "Tipe Perusahaan",
    "pendidikan": "Pendidikan Terakhir",
    "pengalaman_relevan": "Pengalaman Relevan",
    "status_kuliah": "Status Kuliah",
    "jurusan": "Jurusan",
    "departemen": "Departemen Asal",
    "wilayah_departemen": "Wilayah Departemen",
    "sertifikasi_it": "Sertifikasi IT",
}

NUM_DISPLAY_MAP = {
    "skor_kepuasan_kerja": "Skor Kepuasan Kerja",
    "persentase_kenaikan_gaji": "Persentase Kenaikan Gaji (%)",
    "indeks_pembangunan_kota": "Indeks Pembangunan Kota",
    "estimasi_gaji_bulanan_juta": "Estimasi Gaji Bulanan (Juta Rp)",
}

FEATURE_INFO = [
    ("kode_kota", "Nominal", "Kode identitas kota tempat tinggal peserta (mis. k103)."),
    ("indeks_pembangunan_kota", "Numerik", "Indeks pembangunan kota skala 0–1 (diambil dari data kota)."),
    ("jenis_kelamin", "Nominal", "Jenis kelamin peserta."),
    ("pengalaman_relevan", "Nominal", "Apakah peserta memiliki pengalaman kerja yang relevan."),
    ("status_kuliah", "Nominal", "Status perkuliahan peserta saat ini."),
    ("pendidikan", "Ordinal", "Jenjang pendidikan terakhir (SD < SMA < S1 < S2 < S3)."),
    ("jurusan", "Nominal", "Bidang/jurusan pendidikan peserta."),
    ("lama_pengalaman_thn", "Ordinal", "Total lama pengalaman kerja dalam tahun (<1 hingga >20)."),
    ("ukuran_perusahaan", "Nominal", "Jumlah karyawan di perusahaan saat ini."),
    ("tipe_perusahaan", "Nominal", "Jenis perusahaan (swasta, startup, sektor publik, dll.)."),
    ("jeda_pindah_kerja_thn", "Ordinal", "Jeda tahun sejak terakhir kali pindah kerja."),
    ("jam_pelatihan", "Numerik", "Total jam pelatihan yang diikuti peserta."),
    ("sumber_info", "Nominal", "Sumber informasi peserta mengetahui program."),
    ("skor_tes_awal", "Numerik", "Skor tes awal peserta (skala 0–100)."),
    ("jumlah_modul_selesai", "Numerik", "Jumlah modul pelatihan yang telah diselesaikan."),
    ("skor_kepuasan_kerja", "Numerik", "Tingkat kepuasan kerja saat ini (skala 30–90)."),
    ("persentase_kenaikan_gaji", "Numerik", "Persentase kenaikan gaji terakhir (0–20%)."),
    ("jarak_rumah_ke_kantor_km", "Numerik", "Jarak tempat tinggal ke kantor dalam kilometer."),
    ("kegiatan_ekstrakurikuler", "Nominal", "Kegiatan ekstrakurikuler yang diikuti peserta."),
    ("akses_lamaran_linkedin", "Nominal", "Frekuensi peserta mengakses lamaran kerja di LinkedIn."),
    ("estimasi_gaji_bulanan_juta", "Numerik", "Estimasi gaji bulanan saat ini dalam juta rupiah."),
    ("sertifikasi_it", "Nominal", "Kepemilikan sertifikasi atau bootcamp di bidang IT/data."),
    ("departemen", "Nominal", "Departemen asal (hasil ekstraksi dari `kode_departemen_asal`)."),
    ("wilayah_departemen", "Nominal", "Wilayah departemen (hasil ekstraksi dari `kode_departemen_asal`)."),
    ("tahun_daftar", "Numerik", "Tahun pendaftaran peserta (ekstraksi dari `tanggal_daftar`)."),
    ("bulan_daftar", "Numerik", "Bulan pendaftaran peserta (ekstraksi dari `tanggal_daftar`)."),
]

PRESETS = {
    "Default (Nilai Tengah Data)": {},
    "Profil Cenderung Tetap": {
        "akses_lamaran_linkedin": "tidak pernah",
        "skor_kepuasan_kerja": 85.0,
        "persentase_kenaikan_gaji": 17.5,
        "indeks_pembangunan_kota": 0.92,
        "kode_kota": "k103",
        "ukuran_perusahaan": "1000-4999",
        "tipe_perusahaan": "swasta (pt)",
        "estimasi_gaji_bulanan_juta": 28.0,
        "lama_pengalaman_thn": "12",
        "pengalaman_relevan": "ada",
        "status_kuliah": "tidak kuliah",
    },
    "Profil Cenderung Pindah": {
        "akses_lamaran_linkedin": "sering",
        "skor_kepuasan_kerja": 38.0,
        "persentase_kenaikan_gaji": 2.0,
        "indeks_pembangunan_kota": 0.55,
        "kode_kota": "k21",
        "ukuran_perusahaan": "<10",
        "tipe_perusahaan": "startup tahap awal",
        "estimasi_gaji_bulanan_juta": 7.5,
        "lama_pengalaman_thn": "3",
        "pengalaman_relevan": "tidak ada",
        "status_kuliah": "kuliah penuh waktu",
    },
}


@st.cache_resource(show_spinner="Memuat model machine learning...")
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_metadata() -> dict:
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _fmt_title(val: str) -> str:
    return val.replace("_", " ").title()


def _safe_index(options: list, value, fallback: int = 0) -> int:
    try:
        return options.index(value)
    except ValueError:
        return fallback


def _risk_band(prob: float) -> tuple[str, str, str]:
    if prob >= 0.60:
        return "Tinggi", "error", "Prioritaskan retensi: evaluasi kompensasi, kepuasan kerja, dan jalur karier."
    if prob >= 0.35:
        return "Sedang", "warning", "Pantau secara berkala: lakukan diskusi 1-on-1 untuk menjaga keterlibatan."
    return "Rendah", "success", "Risiko pindah kerja rendah: pertahankan lingkungan kerja dan apresiasi yang baik."


def _get_component_probabilities(model, input_df: pd.DataFrame) -> list[dict]:
    """Mengambil probabilitas kelas 1 dari tiap model di dalam VotingClassifier."""
    pre = model.named_steps["pre"]
    clf = model.named_steps["clf"]
    X_trans = pre.transform(input_df)
    labels = {
        "lr": "Logistic Regression",
        "rf": "Random Forest",
        "xgb": "XGBoost",
    }
    rows = []
    for (key, _), est in zip(clf.estimators, clf.estimators_):
        p = float(est.predict_proba(X_trans)[0, 1])
        rows.append({"Model": labels.get(key, key), "Probabilitas Pindah": p})
    return rows


def render_sidebar(meta: dict) -> None:
    metrics = meta["metrics"]
    with st.sidebar:
        st.header("Ringkasan Model")
        st.markdown(f"**Model:** {meta['model_name']}")
        st.markdown(f"**Skenario:** {meta['scenario']}")
        st.markdown(
            "**Komponen Ensemble:**\n"
            "- Logistic Regression\n"
            "- Random Forest\n"
            "- XGBoost"
        )
        st.divider()
        st.subheader("Metrik Data Uji")
        c1, c2 = st.columns(2)
        c1.metric("F1-Score", f"{metrics['f1_score']:.4f}")
        c2.metric("Recall", f"{metrics['recall']:.4f}")
        c3, c4 = st.columns(2)
        c3.metric("Precision", f"{metrics['precision']:.4f}")
        c4.metric("Accuracy", f"{metrics['accuracy']:.4f}")
        st.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
        st.divider()
        st.caption(
            f"Data latih: {meta['train_rows']:,} baris | "
            f"Data uji: {meta['test_rows']:,} baris\n\n"
            f"Total data bersih: {meta['cleaning_info']['rows_clean']:,} baris "
            f"({meta['cleaning_info']['duplicates_removed']:,} duplikat dihapus)."
        )
        st.caption(
            "Catatan: Fitur `sudah_ajukan_resign` tidak digunakan untuk mencegah *target leakage*."
        )


def render_prediction_tab(model, meta: dict) -> None:
    defaults = meta["default_values"]
    opts = meta["categorical_options"]
    stats = meta["numeric_stats"]
    city_map = meta["city_index_map"]

    st.subheader("Formulir Input Profil Peserta")
    st.caption(
        "Isi seluruh fitur di bawah sesuai profil peserta, lalu klik **Prediksi**. "
        "Anda dapat memilih contoh profil cepat di bawah ini."
    )

    preset_name = st.selectbox(
        "Contoh Profil Cepat (Opsional)",
        list(PRESETS.keys()),
        index=0,
        help="Memilih preset akan mengisi nilai awal formulir untuk memudahkan simulasi.",
    )
    active_defaults = {**defaults, **PRESETS[preset_name]}

    city_options = sorted(opts["kode_kota"])
    default_city = active_defaults.get("kode_kota", city_options[0])
    default_ipk = float(
        active_defaults.get(
            "indeks_pembangunan_kota",
            city_map.get(default_city, stats["indeks_pembangunan_kota"]["median"]),
        )
    )

    with st.form("form_prediksi"):
        st.markdown("#### 1. Profil & Pendidikan")
        c1, c2, c3 = st.columns(3)
        with c1:
            jk_opts = opts["jenis_kelamin"]
            jenis_kelamin = st.selectbox(
                "Jenis Kelamin",
                jk_opts,
                index=_safe_index(jk_opts, active_defaults["jenis_kelamin"]),
                format_func=_fmt_title,
            )
            pend_opts = opts["pendidikan"]
            pendidikan = st.selectbox(
                "Pendidikan Terakhir",
                pend_opts,
                index=_safe_index(pend_opts, active_defaults["pendidikan"]),
                format_func=lambda x: PENDIDIKAN_LABELS.get(x, x.upper()),
            )
        with c2:
            jur_opts = opts["jurusan"]
            jurusan = st.selectbox(
                "Jurusan",
                jur_opts,
                index=_safe_index(jur_opts, active_defaults["jurusan"]),
                format_func=_fmt_title,
            )
            kuliah_opts = opts["status_kuliah"]
            status_kuliah = st.selectbox(
                "Status Kuliah",
                kuliah_opts,
                index=_safe_index(kuliah_opts, active_defaults["status_kuliah"]),
                format_func=_fmt_title,
            )
        with c3:
            ekskul_opts = opts["kegiatan_ekstrakurikuler"]
            kegiatan_ekstrakurikuler = st.selectbox(
                "Kegiatan Ekstrakurikuler",
                ekskul_opts,
                index=_safe_index(ekskul_opts, active_defaults["kegiatan_ekstrakurikuler"]),
                format_func=_fmt_title,
            )
            sert_opts = opts["sertifikasi_it"]
            sertifikasi_it = st.selectbox(
                "Sertifikasi IT",
                sert_opts,
                index=_safe_index(sert_opts, active_defaults["sertifikasi_it"]),
                format_func=_fmt_title,
            )

        st.markdown("#### 2. Pengalaman & Kondisi Pekerjaan")
        c1, c2, c3 = st.columns(3)
        with c1:
            peng_opts = opts["pengalaman_relevan"]
            pengalaman_relevan = st.selectbox(
                "Pengalaman Relevan",
                peng_opts,
                index=_safe_index(peng_opts, active_defaults["pengalaman_relevan"]),
                format_func=_fmt_title,
            )
            lama_opts = opts["lama_pengalaman_thn"]
            lama_pengalaman_thn = st.selectbox(
                "Lama Pengalaman (Tahun)",
                lama_opts,
                index=_safe_index(lama_opts, active_defaults["lama_pengalaman_thn"]),
            )
            jeda_opts = opts["jeda_pindah_kerja_thn"]
            jeda_pindah_kerja_thn = st.selectbox(
                "Jeda Pindah Kerja Terakhir",
                jeda_opts,
                index=_safe_index(jeda_opts, active_defaults["jeda_pindah_kerja_thn"]),
                format_func=lambda x: JEDA_LABELS.get(x, x),
            )
        with c2:
            ukuran_opts = opts["ukuran_perusahaan"]
            ukuran_perusahaan = st.selectbox(
                "Ukuran Perusahaan",
                ukuran_opts,
                index=_safe_index(ukuran_opts, active_defaults["ukuran_perusahaan"]),
            )
            tipe_opts = opts["tipe_perusahaan"]
            tipe_perusahaan = st.selectbox(
                "Tipe Perusahaan",
                tipe_opts,
                index=_safe_index(tipe_opts, active_defaults["tipe_perusahaan"]),
                format_func=_fmt_title,
            )
            dept_opts = opts["departemen"]
            departemen = st.selectbox(
                "Departemen Asal",
                dept_opts,
                index=_safe_index(dept_opts, active_defaults["departemen"]),
                format_func=lambda x: DEPT_LABELS.get(x, x.upper()),
            )
        with c3:
            wil_opts = opts["wilayah_departemen"]
            wilayah_departemen = st.selectbox(
                "Wilayah Departemen",
                wil_opts,
                index=_safe_index(wil_opts, active_defaults["wilayah_departemen"]),
                format_func=lambda x: REGION_LABELS.get(x, x.upper()),
            )
            li_opts = opts["akses_lamaran_linkedin"]
            akses_lamaran_linkedin = st.selectbox(
                "Frekuensi Akses Lamaran LinkedIn",
                li_opts,
                index=_safe_index(li_opts, active_defaults["akses_lamaran_linkedin"]),
                format_func=_fmt_title,
                help="Salah satu fitur paling berpengaruh terhadap keinginan pindah kerja.",
            )
            jarak_rumah_ke_kantor_km = st.number_input(
                "Jarak Rumah ke Kantor (km)",
                min_value=0.0,
                max_value=150.0,
                value=float(active_defaults["jarak_rumah_ke_kantor_km"]),
                step=1.0,
            )

        st.markdown("#### 3. Kepuasan, Kompensasi & Lokasi Kota")
        c1, c2, c3 = st.columns(3)
        with c1:
            skor_kepuasan_kerja = st.slider(
                "Skor Kepuasan Kerja",
                min_value=30.0,
                max_value=90.0,
                value=float(np.clip(active_defaults["skor_kepuasan_kerja"], 30.0, 90.0)),
                step=0.5,
                help="Skala 30 (sangat tidak puas) hingga 90 (sangat puas).",
            )
            persentase_kenaikan_gaji = st.slider(
                "Persentase Kenaikan Gaji (%)",
                min_value=0.0,
                max_value=20.0,
                value=float(np.clip(active_defaults["persentase_kenaikan_gaji"], 0.0, 20.0)),
                step=0.5,
            )
        with c2:
            estimasi_gaji_bulanan_juta = st.number_input(
                "Estimasi Gaji Bulanan (Juta Rp)",
                min_value=1.0,
                max_value=100.0,
                value=float(active_defaults["estimasi_gaji_bulanan_juta"]),
                step=0.5,
            )
            kode_kota = st.selectbox(
                "Kode Kota",
                city_options,
                index=_safe_index(city_options, default_city),
                format_func=lambda x: x.upper(),
                help="Kode kota sesuai dataset (mis. K103). Referensi indeks kota dapat dilihat di catatan bawah.",
            )
        with c3:
            indeks_pembangunan_kota = st.slider(
                "Indeks Pembangunan Kota",
                min_value=0.40,
                max_value=1.00,
                value=float(np.clip(default_ipk, 0.40, 1.00)),
                step=0.005,
                help=f"Median kota {default_city.upper()}: {city_map.get(default_city, '-')}",
            )
            gunakan_ipk_kota = st.checkbox(
                "Otomatis sesuaikan indeks pembangunan dengan median Kode Kota",
                value=False,
                help="Jika dicentang, indeks pembangunan kota akan otomatis memakai nilai median dari Kode Kota yang dipilih.",
            )

        st.markdown("#### 4. Pelatihan & Informasi Pendaftaran")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            jam_pelatihan = st.number_input(
                "Jam Pelatihan",
                min_value=0.0,
                max_value=400.0,
                value=float(active_defaults["jam_pelatihan"]),
                step=1.0,
            )
            jumlah_modul_selesai = st.number_input(
                "Jumlah Modul Selesai",
                min_value=0,
                max_value=100,
                value=int(round(active_defaults["jumlah_modul_selesai"])),
                step=1,
            )
        with c2:
            skor_tes_awal = st.slider(
                "Skor Tes Awal",
                min_value=0.0,
                max_value=100.0,
                value=float(np.clip(active_defaults["skor_tes_awal"], 0.0, 100.0)),
                step=0.5,
            )
        with c3:
            sumber_opts = opts["sumber_info"]
            sumber_info = st.selectbox(
                "Sumber Info Program",
                sumber_opts,
                index=_safe_index(sumber_opts, active_defaults["sumber_info"]),
                format_func=_fmt_title,
            )
        with c4:
            tahun_daftar = st.selectbox(
                "Tahun Daftar",
                [2023, 2024, 2025, 2026],
                index=_safe_index([2023, 2024, 2025, 2026], int(round(active_defaults["tahun_daftar"]))),
            )
            bulan_daftar = st.selectbox(
                "Bulan Daftar",
                list(range(1, 13)),
                index=_safe_index(list(range(1, 13)), int(round(active_defaults["bulan_daftar"]))),
                format_func=lambda x: BULAN_LABELS[x],
            )

        submitted = st.form_submit_button(
            "Prediksi Keinginan Pindah Kerja",
            type="primary",
            width="stretch",
        )

    if not submitted:
        return

    ipk_final = (
        float(city_map[kode_kota])
        if gunakan_ipk_kota and kode_kota in city_map
        else float(indeks_pembangunan_kota)
    )

    input_row = {
        "kode_kota": kode_kota,
        "indeks_pembangunan_kota": ipk_final,
        "jenis_kelamin": jenis_kelamin,
        "pengalaman_relevan": pengalaman_relevan,
        "status_kuliah": status_kuliah,
        "pendidikan": pendidikan,
        "jurusan": jurusan,
        "lama_pengalaman_thn": lama_pengalaman_thn,
        "ukuran_perusahaan": ukuran_perusahaan,
        "tipe_perusahaan": tipe_perusahaan,
        "jeda_pindah_kerja_thn": jeda_pindah_kerja_thn,
        "jam_pelatihan": float(jam_pelatihan),
        "sumber_info": sumber_info,
        "skor_tes_awal": float(skor_tes_awal),
        "jumlah_modul_selesai": int(jumlah_modul_selesai),
        "skor_kepuasan_kerja": float(skor_kepuasan_kerja),
        "persentase_kenaikan_gaji": float(persentase_kenaikan_gaji),
        "jarak_rumah_ke_kantor_km": float(jarak_rumah_ke_kantor_km),
        "kegiatan_ekstrakurikuler": kegiatan_ekstrakurikuler,
        "akses_lamaran_linkedin": akses_lamaran_linkedin,
        "estimasi_gaji_bulanan_juta": float(estimasi_gaji_bulanan_juta),
        "sertifikasi_it": sertifikasi_it,
        "departemen": departemen,
        "wilayah_departemen": wilayah_departemen,
        "tahun_daftar": int(tahun_daftar),
        "bulan_daftar": int(bulan_daftar),
    }

    input_df = pd.DataFrame([input_row])[ALL_FEATURES]

    pred_class = int(model.predict(input_df)[0])
    prob_pindah = float(model.predict_proba(input_df)[0, 1])
    prob_tetap = 1.0 - prob_pindah
    risk_label, risk_level, recommendation = _risk_band(prob_pindah)

    st.divider()
    st.subheader("Hasil Prediksi")

    col_res, col_detail = st.columns([1.2, 1])
    with col_res:
        if pred_class == 1:
            st.error("### Prediksi: Ingin Pindah Kerja (1)")
        else:
            st.success("### Prediksi: Tetap Bertahan (0)")

        m1, m2, m3 = st.columns(3)
        m1.metric("Prob. Pindah", f"{prob_pindah * 100:.1f}%")
        m2.metric("Prob. Tetap", f"{prob_tetap * 100:.1f}%")
        m3.metric("Tingkat Risiko", risk_label)

        st.progress(prob_pindah, text=f"Skor probabilitas pindah kerja: {prob_pindah * 100:.2f}%")
        getattr(st, risk_level)(f"**Rekomendasi:** {recommendation}")

    with col_detail:
        st.markdown("**Kontribusi Probabilitas Komponen Ensemble**")
        comp_rows = _get_component_probabilities(model, input_df)
        comp_df = pd.DataFrame(comp_rows)

        fig, ax = plt.subplots(figsize=(5, 2.8))
        colors = ["#4C78A8" if p < 0.5 else "#E45756" for p in comp_df["Probabilitas Pindah"]]
        bars = ax.barh(comp_df["Model"], comp_df["Probabilitas Pindah"] * 100, color=colors)
        ax.axvline(50, color="gray", linestyle="--", linewidth=1, label="Ambang 50%")
        ax.set_xlim(0, 108)
        ax.set_xlabel("Probabilitas Ingin Pindah (%)")
        ax.invert_yaxis()
        for bar, p in zip(bars, comp_df["Probabilitas Pindah"]):
            pct = p * 100
            if pct >= 70:
                ax.text(
                    pct - 2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{pct:.1f}%",
                    va="center",
                    ha="right",
                    fontsize=9,
                    color="white",
                    fontweight="bold",
                )
            else:
                ax.text(
                    pct + 2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{pct:.1f}%",
                    va="center",
                    ha="left",
                    fontsize=9,
                    color="#1f2937",
                )
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=8)
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # Ringkasan faktor utama peserta vs median dataset
    st.markdown("**Ringkasan Faktor Utama Peserta**")
    f_cols = st.columns(4)
    f_cols[0].metric(
        "Akses LinkedIn",
        akses_lamaran_linkedin.title(),
    )
    f_cols[1].metric(
        "Skor Kepuasan Kerja",
        f"{skor_kepuasan_kerja:.1f}",
        delta=f"{skor_kepuasan_kerja - stats['skor_kepuasan_kerja']['median']:+.1f} vs median",
    )
    f_cols[2].metric(
        "Kenaikan Gaji",
        f"{persentase_kenaikan_gaji:.1f}%",
        delta=f"{persentase_kenaikan_gaji - stats['persentase_kenaikan_gaji']['median']:+.1f}% vs median",
    )
    f_cols[3].metric(
        "Indeks Pembangunan Kota",
        f"{ipk_final:.3f}",
        delta=f"{ipk_final - stats['indeks_pembangunan_kota']['median']:+.3f} vs median",
    )

    with st.expander("Lihat data input & unduh hasil prediksi (CSV)"):
        display_input = input_df.T.rename(columns={0: "Nilai Input"}).astype(str)
        st.dataframe(display_input, width="stretch")
        export_df = input_df.copy()
        export_df["prediksi_kelas"] = pred_class
        export_df["label_prediksi"] = "Ingin Pindah Kerja" if pred_class == 1 else "Tetap Bertahan"
        export_df["probabilitas_pindah"] = round(prob_pindah, 4)
        export_df["tingkat_risiko"] = risk_label
        st.download_button(
            label="Unduh Hasil Prediksi (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi_pindah_kerja.csv",
            mime="text/csv",
        )


def render_evaluation_tab(meta: dict) -> None:
    st.subheader("Perbandingan Model & Evaluasi")
    comp_df = pd.DataFrame(meta["model_comparison"])
    comp_display = comp_df.rename(
        columns={
            "model": "Model",
            "skenario": "Skenario",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1_score": "F1-Score",
            "selected": "Dipilih",
        }
    )
    comp_display["Dipilih"] = comp_display["Dipilih"].map({True: "Ya (Model Aktif)", False: "-"})
    st.dataframe(
        comp_display.style.format(
            {
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1-Score": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Seluruh metrik pada tabel di atas dihitung ulang pada split & versi library yang sama agar adil. "
        "Model yang digunakan adalah **Voting Classifier (3. Preprocessing + Tuning)** sesuai hasil "
        "seleksi *cross-validation* di notebook (dengan *Recall* tertinggi di antara kandidat Voting Classifier). "
        "Skenario *1. Direct Modeling* tidak diikutsertakan karena mengandung duplikat dan fitur `sudah_ajukan_resign` (*target leakage*)."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Confusion Matrix (Data Uji)")
        cm = np.array(meta["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(4.8, 3.8))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], labels=["Tetap (0)", "Pindah (1)"])
        ax.set_yticks([0, 1], labels=["Tetap (0)", "Pindah (1)"])
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        thresh = cm.max() / 2
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=12,
                    fontweight="bold",
                )
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.markdown("#### Kurva ROC (Data Uji)")
        roc = meta["roc_curve"]
        auc_val = meta["metrics"]["roc_auc"]
        fig, ax = plt.subplots(figsize=(4.8, 3.8))
        ax.plot(roc["fpr"], roc["tpr"], color="#2E86AB", lw=2, label=f"Voting Classifier (AUC = {auc_val:.4f})")
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1, label="Tebakan Acak")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate (Recall)")
        ax.set_title("Receiver Operating Characteristic")
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("#### Arsitektur Pipeline & Hyperparameter")
        st.markdown(
            """
            1. **Numerik (10 fitur):** `SimpleImputer(median)` → `IQRClipper` → `StandardScaler`
            2. **Ordinal (3 fitur):** `SimpleImputer(most_frequent)` → `OrdinalEncoder` → `StandardScaler`
            3. **Nominal (13 fitur):** `SimpleImputer(constant='unknown')` → `OneHotEncoder(handle_unknown='ignore')`
            4. **Classifier:** `VotingClassifier(voting='soft')` dengan Logistic Regression, Random Forest, dan XGBoost
            """
        )
        st.json(meta["best_params"])

    with c4:
        st.markdown("#### Classification Report")
        rep = meta["classification_report"]
        rows = []
        for label in ["Tetap (0)", "Ingin Pindah (1)", "macro avg", "weighted avg"]:
            d = rep[label]
            rows.append(
                {
                    "Kelas / Rata-rata": label,
                    "Precision": d["precision"],
                    "Recall": d["recall"],
                    "F1-Score": d["f1-score"],
                    "Support": int(d["support"]),
                }
            )
        st.dataframe(
            pd.DataFrame(rows).style.format(
                {"Precision": "{:.4f}", "Recall": "{:.4f}", "F1-Score": "{:.4f}"}
            ),
            width="stretch",
            hide_index=True,
        )


def render_insights_tab(meta: dict) -> None:
    st.subheader("Visualisasi & Fitur Paling Berpengaruh")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Permutation Importance (Top 15)")
        perm_df = pd.DataFrame(meta["permutation_importance"]).sort_values(
            "importance", ascending=True
        )
        fig, ax = plt.subplots(figsize=(6, 4.6))
        ax.barh(perm_df["fitur"], perm_df["importance"], color="#3B82F6")
        ax.set_xlabel("Penurunan F1 saat fitur diacak")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.markdown("#### Distribusi Kelas Target (Data Bersih)")
        cc = meta["class_counts"]
        fig, ax = plt.subplots(figsize=(5.5, 4.6))
        labels = ["Tetap (0)", "Ingin Pindah (1)"]
        values = [cc["tetap"], cc["ingin_pindah"]]
        bars = ax.bar(labels, values, color=["#66C2A5", "#FC8D62"])
        total = sum(values)
        for bar, v in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + total * 0.015,
                f"{v:,}\n({v / total * 100:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        ax.set_ylim(0, max(values) * 1.18)
        ax.set_ylabel("Jumlah Peserta")
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.divider()
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("#### Rasio Ingin Pindah per Kategori")
        cat_key = st.selectbox(
            "Pilih fitur kategorikal:",
            list(CAT_DISPLAY_MAP.keys()),
            format_func=lambda k: CAT_DISPLAY_MAP[k],
        )
        cat_df = pd.DataFrame(meta["target_rate_by_cat"][cat_key]).sort_values(
            "rasio_pindah", ascending=True
        )
        fig, ax = plt.subplots(figsize=(6, max(3.4, 0.42 * len(cat_df))))
        bars = ax.barh(
            cat_df["kategori"].str.title(),
            cat_df["rasio_pindah"] * 100,
            color="#F59E0B",
        )
        for bar, r, n in zip(bars, cat_df["rasio_pindah"], cat_df["jumlah"]):
            ax.text(
                r * 100 + 0.8,
                bar.get_y() + bar.get_height() / 2,
                f"{r * 100:.1f}% (n={n:,})",
                va="center",
                fontsize=8.5,
            )
        ax.set_xlim(0, max(cat_df["rasio_pindah"] * 100) * 1.32)
        ax.set_xlabel("Persentase Ingin Pindah (%)")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c4:
        st.markdown("#### Distribusi Fitur Numerik terhadap Target")
        num_key = st.selectbox(
            "Pilih fitur numerik:",
            list(NUM_DISPLAY_MAP.keys()),
            format_func=lambda k: NUM_DISPLAY_MAP[k],
        )
        h = meta["histograms"][num_key]
        x_idx = np.arange(len(h["labels"]))
        width = 0.4
        fig, ax = plt.subplots(figsize=(6, 4.2))
        ax.bar(x_idx - width / 2, h["tetap"], width, label="Tetap (0)", color="#66C2A5")
        ax.bar(x_idx + width / 2, h["ingin_pindah"], width, label="Ingin Pindah (1)", color="#FC8D62")
        ax.set_xticks(x_idx, labels=h["labels"], rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Jumlah Peserta")
        ax.set_xlabel(NUM_DISPLAY_MAP[num_key])
        ax.legend(fontsize=9)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("Importance Bawaan Komponen Random Forest (Top 12 Fitur One-Hot/Scaled)"):
        rf_df = pd.DataFrame(meta["rf_importance"]).sort_values("importance", ascending=True)
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        ax.barh(rf_df["fitur"], rf_df["importance"], color="#6366F1")
        ax.set_xlabel("Feature Importance (Gini)")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def render_features_tab(meta: dict) -> None:
    st.subheader("Penjelasan Fitur yang Digunakan Model")
    rows = []
    stats = meta["numeric_stats"]
    opts = meta["categorical_options"]
    for name, ftype, desc in FEATURE_INFO:
        if ftype == "Numerik":
            s = stats[name]
            detail = f"Rentang: {s['min']} – {s['max']} | Median: {s['median']}"
        else:
            vals = opts[name]
            if len(vals) <= 8:
                detail = ", ".join(vals)
            else:
                detail = f"{len(vals)} kategori unik (contoh: {', '.join(vals[:5])}, ...)"
        rows.append(
            {
                "Nama Fitur": name,
                "Tipe": ftype,
                "Deskripsi": desc,
                "Rentang / Nilai": detail,
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.markdown("#### Kolom yang Dihapus / Ditransformasi")
    st.markdown(
        """
        - **`id_peserta`** — dihapus karena hanya merupakan pengenal unik.
        - **`sudah_ajukan_resign`** — dihapus karena berpotensi *target leakage* (terjadi setelah keputusan pindah kerja).
        - **`kode_departemen_asal`** — dipecah menjadi `departemen` dan `wilayah_departemen` agar tidak *high-cardinality* / *overfitting*.
        - **`tanggal_daftar`** — diekstrak menjadi `tahun_daftar` dan `bulan_daftar`.
        """
    )


def main() -> None:
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        st.error(
            "File `model.joblib` atau `model_metadata.json` belum ditemukan. "
            "Jalankan `python train_model.py` terlebih dahulu."
        )
        st.stop()

    model = load_model()
    meta = load_metadata()

    render_sidebar(meta)

    st.title("Prediksi Keinginan Pindah Kerja Peserta")
    st.markdown(
        "Aplikasi web berbasis **Streamlit** untuk memprediksi apakah seorang peserta "
        "cenderung **tetap bertahan** atau **ingin pindah kerja** menggunakan model "
        "**Voting Classifier** (preprocessing + hyperparameter tuning)."
    )

    tab_pred, tab_eval, tab_insight, tab_feat = st.tabs(
        [
            "Prediksi",
            "Evaluasi & Model",
            "Visualisasi & Insight",
            "Penjelasan Fitur",
        ]
    )

    with tab_pred:
        render_prediction_tab(model, meta)
    with tab_eval:
        render_evaluation_tab(meta)
    with tab_insight:
        render_insights_tab(meta)
    with tab_feat:
        render_features_tab(meta)


if __name__ == "__main__":
    main()
