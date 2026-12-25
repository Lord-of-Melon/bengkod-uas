# Prediksi Keinginan Pindah Kerja (Streamlit)

Aplikasi web **Streamlit** untuk memprediksi apakah seorang peserta cenderung **tetap bertahan (0)** atau **ingin pindah kerja (1)** menggunakan pipeline machine learning terbaik dari proses evaluasi dan hyperparameter tuning.

## Ringkasan Model Terbaik
- **Model:** `VotingClassifier` (`voting='soft'`)
  - `LogisticRegression(C=1, class_weight='balanced', max_iter=500)`
  - `RandomForestClassifier(n_estimators=200, max_depth=20, class_weight='balanced')`
  - `XGBClassifier(n_estimators=200, max_depth=7, learning_rate=0.05, scale_pos_weight=pos_weight)`
- **Skenario:** `3. Preprocessing + Tuning` (tanpa duplikat dan tanpa fitur *target leakage* `sudah_ajukan_resign`)
- **Pipeline Preprocessing** (tersimpan utuh di `model.joblib`):
  - Numerik (10 fitur): `SimpleImputer(median)` → `IQRClipper` → `StandardScaler`
  - Ordinal (3 fitur): `SimpleImputer(most_frequent)` → `OrdinalEncoder` → `StandardScaler`
  - Nominal (13 fitur): `SimpleImputer(constant='unknown')` → `OneHotEncoder(handle_unknown='ignore')`

## Struktur File
```
.
├── app.py                 # Aplikasi Streamlit (prediksi, evaluasi, visualisasi, penjelasan fitur)
├── preprocessing.py       # Custom transformer IQRClipper & fungsi pembersihan data
├── train_model.py         # Skrip training ulang & penyimpanan model.joblib + metadata
├── model.joblib           # Pipeline lengkap (preprocessing + VotingClassifier)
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

## Deployment ke Streamlit Cloud
1. Unggah proyek ini ke repositori GitHub **Public**.
2. Buka [share.streamlit.io](https://share.streamlit.io), login dengan akun GitHub.
3. Klik **Create app** → pilih repositori, branch (`main`), dan main file path `app.py`.
4. Klik **Deploy**.
