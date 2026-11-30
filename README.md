# UTS Pembelajaran Mesin - Klasifikasi Persetujuan Kredit (Random Forest)
Daegal Fauzan Kadafi - Teknik Informatika, Universitas Bale Bandung

## Isi
- colab/    : notebook Colab; ubah sel Konfigurasi sesuai dataset Kaggle, lalu Run all.
- webapp/   : aplikasi Flask (app.py, requirements.txt, Procfile).

## Langkah
1. Jalankan notebook di Google Colab, unggah CSV dataset.
2. Unduh model.joblib, model_meta.json, dan 3 gambar (fig_*.png) dari Colab.
3. Taruh model.joblib dan model_meta.json di folder webapp/.
4. Uji lokal: pip install -r requirements.txt && python app.py
5. Push ke GitHub, deploy ke Render (Start command: gunicorn app:app).
6. Isi angka/gambar/tautan di artikel (file terpisah), cek referensi di Mendeley, cek Turnitin.
