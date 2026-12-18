# Understanding Intrusion Detection — Reimplementation

Implementasi ulang klasifikasi lima kelas trafik jaringan dengan Python berdasarkan notebook Anirudh Thatipelli (2021): [Understanding Intrusion detection](https://www.kaggle.com/code/anirudh257/understanding-intrusion-detection), yang diturunkan dari notebook Nidhi Rastogi. Notebook referensi dirilis dengan lisensi Apache-2.0.

## Cara menjalankan

1. Unduh `Train_data.csv` dan `test_data.csv` dari tab Input sumber dan simpan ke folder `data/`.
2. Buat virtual environment dan instal dependensi.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python ids.py --quick
```

Alternatif: buka `Intrusion_Detection.ipynb` dari direktori proyek di Jupyter dan jalankan semua sel. Pelatihan penuh (khususnya Gradient Boosting dan MLP) dapat memerlukan waktu yang cukup lama.

### Smoke test

```bash
python ids.py --smoke
```

Mode ini hanya menjalankan data sintetis untuk memverifikasi pipeline dan bukan evaluasi IDS pada dataset asli. Hasilnya disimpan ke `results/smoke/`; hasil data asli ke `results/full/`.

## Alur

- Membaca data train/test asli; validasi skema 41 fitur dan target xAttack (normal, dos, probe, r2l, u2r).
- Encoding ordinal fitur teks dan label berdasarkan data latih; gunakan transform pada data uji.
- Buang fitur konstan; latih baseline Linear Regression, AdaBoost, Random Forest, Extra Trees dan Gradient Boosting.
- Singkirkan sembilan fitur non-diskret dengan standar deviasi terendah sebagai eksperimen kedua.
- Ambil gabungan 12 fitur terpenting dari masing-masing model ensemble baseline; hitung korelasi Pearson; hapus tiga fitur redundan sesuai notebook jika ada, lalu latih semua model dan MLP.
- Simpan accuracy dan macro-F1 untuk classifier, R² untuk Linear Regression, waktu fit/prediksi, feature importance, korelasi, confusion matrix, dan classification report.

### Konfigurasi eksperimen ringan (data asli)

`python ids.py --quick` menggunakan kedua CSV asli dengan 10 estimator AdaBoost, 30 estimator Gradient Boosting, Random Forest dan Extra Trees masing-masing 10 pohon, serta MLP (128,64) maksimum 35 iterasi. Ini mempertahankan metode dan tahapan asli, tetapi bukan konfigurasi identik. `python ids.py` menjalankan parameter ensemble dan arsitektur MLP notebook asli dengan penyesuaian API dan seed.

### Alternatif jika test_data.csv tidak tersedia

`python ids.py --holdout` menjalankan stratified split 80:20, seed 42, pada Train_data.csv. Ini berbeda dari split resmi notebook (125.973/10.000). Gunakan `--quick-mlp` untuk MLP lebih kecil (128,64; 35 iterasi), dan laporkan perbedaan konfigurasi.

## Hasil data asli

Eksperimen laporan menggunakan `--quick` pada 125.973 baris latih dan 10.000 baris uji. Akurasi terbaik seluruh skenario: AdaBoost setelah penghapusan fitur berstandar deviasi rendah (77,66%). Skenario final: Extra Trees (77,08%; macro-F1 49,91%). MLP mencapai maksimal 35 iterasi sebelum konvergen. Lihat `results/full/metrics.csv` dan `results/full/run_log.txt`.

## Perbedaan yang disengaja dari notebook acuan

Notebook aslinya menyebut one-hot encoding, tetapi sebenarnya menggunakan LabelEncoder pada protocol_type (fit train dan test secara terpisah). Implementasi ini menggunakan OrdinalEncoder yang di-fit pada data latih saja dan menangani kategori tak dikenal. Target menggunakan LabelEncoder yang sama untuk train dan test. `base_estimator`, `max_features='auto'` dan `loss='deviance'` telah diperbarui untuk sklearn modern. Seed 42 meningkatkan reproduksibilitas; StandardScaler hanya dipakai pada MLP. Nilai R² tidak dianggap akurasi klasifikasi. Mode penuh mempertahankan arsitektur MLP (1000,300,300), sedangkan mode smoke sengaja menggunakan model kecil.

## Lisensi dan sumber

Kode ditulis ulang sebagai karya adaptasi untuk tujuan pembelajaran. Sumber: Anirudh Thatipelli, *Understanding Intrusion detection*, Kaggle, 2021 (Apache-2.0); Nidhi Rastogi, *Intrusion Detection* (https://www.kaggle.com/code/nidhirastogi/intrusion-detection). Lihat LICENSE. Dataset tidak disertakan.
