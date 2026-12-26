# Prediksi Keinginan Pindah Kerja (Streamlit)

Aplikasi web **Streamlit** untuk memprediksi apakah seorang peserta cenderung **tetap bertahan (0)** atau **ingin pindah kerja (1)** menggunakan **10 fitur terpilih** (hasil *Permutation Importance* pada `untitled10 (2).py`) dan pipeline machine learning terbaik dari evaluasi serta hyperparameter tuning.

## Ringkasan Model Terbaik (10 Fitur Terpilih)
- **Model:** `RandomForestClassifier` (`3. Preprocessing + Tuning`)
  - `n_estimators=100`, `max_depth=20`, `min_samples_split=5`, `min_samples_leaf=1`, `max_features='sqrt'`, `class_weight='balanced'`
- **Metrik Data Uji (3.832 baris):**
  - F1-Score: `0.7261` | Recall: `0.7759` | Precision: `0.6823` | Accuracy: `0.8541` | ROC-AUC: `0.8958`
- **10 Fitur Input Model:**
  - Numerik (3): `skor_kepuasan_kerja`, `indeks_pembangunan_kota`, `persentase_kenaikan_gaji`
  - Ordinal (1): `lama_pengalaman_thn`
  - Nominal (6): `akses_lamaran_linkedin`, `ukuran_perusahaan`, `kode_kota`, `jurusan`, `tipe_perusahaan`, `wilayah_departemen`
- **Pipeline Preprocessing** (tersimpan utuh di `model.joblib`, ukuran ~4,6 MB):
  - Numerik: `SimpleImputer(median)` → `IQRClipper` → `StandardScaler`
  - Ordinal: `SimpleImputer(most_frequent)` → `OrdinalEncoder` → `StandardScaler`
  - Nominal: `SimpleImputer(constant='unknown')` → `OneHotEncoder(handle_unknown='ignore')`

## Struktur File
```
.
├── app.py                 # Aplikasi Streamlit (prediksi 10 fitur, evaluasi, visualisasi, penjelasan fitur)
├── preprocessing.py       # Custom transformer IQRClipper & fungsi pembersihan data
├── train_model.py         # Skrip evaluasi, CV tuning, seleksi model terbaik & penyimpanan artefak
├── model.joblib           # Pipeline lengkap (preprocessing + RandomForestClassifier)
├── model_metadata.json    # Statistik ringkas, metrik evaluasi, ROC, dan feature importance
├── requirements.txt       # Dependensi untuk lokal & Streamlit Cloud
├── .gitignore             # Mengabaikan dataset mentah CSV dan file sementara
└── README.md
```

## Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

Jika ingin melatih ulang model dari dataset `UAS_DS_BENGKOD.csv` (taruh di folder yang sama):
```bash
python train_model.py
```

## Aplikasi Publik
- **URL Streamlit Cloud:** https://bengkod-uas-envlaqbqtboimumkuwq4qm.streamlit.app/
- **Repositori GitHub:** https://github.com/Lord-of-Melon/bengkod-uas
