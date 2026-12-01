ChurnGuard - Sistem Prediksi Churn Pelanggan (Kelompok 5)
=========================================================

Aplikasi web untuk memprediksi pelanggan yang berisiko berhenti berlangganan (churn), lengkap dengan
penjelasan faktor penyebab per pelanggan (SHAP linear). Model: Logistic Regression pada dataset Telco Customer Churn.


ISI
---
churnguard.html              Aplikasi web (jalan langsung di peramban, tanpa server)
train_model.py               Pelatihan dan evaluasi model
analisis_tambahan.py         Sensitivitas ambang, kalibrasi, disparitas kelompok, pembanding, uji statistik
requirements.txt             Versi pustaka Python
MODEL_CARD.md                Tujuan, kinerja, batasan, dan rencana pemantauan model
data/
  Telco-Customer-Churn.csv   Dataset
model/
  model.json                 Bobot model yang dipakai aplikasi
  model.joblib               Pipeline scikit-learn
  hasil_eksperimen.json      Hasil eksperimen (CV, data uji, fairness, ambang)
  analisis_tambahan.json     Hasil analisis tambahan
  sensitivitas_ambang.png    Grafik ambang terhadap rasio biaya dan kapasitas kampanye
  kalibrasi.png              Kurva kalibrasi probabilitas
  disparitas_senior.png      Perbandingan kelompok senior dan non-senior


MENJALANKAN APLIKASI
--------------------
Klik dua kali churnguard.html (Chrome, Firefox, atau Edge).
Akun demo: analis / analis123 atau admin / admin123.


MELATIH ULANG MODEL
-------------------
    pip install -r requirements.txt
    python train_model.py data/Telco-Customer-Churn.csv

Keluaran: model.json, hasil_eksperimen.json, model.joblib.
Agar aplikasi memakai model baru, tempel isi model.json ke konstanta M di churnguard.html.

Latih ulang dari aplikasi (akun admin), dengan dataset apa pun:
Menu Model (Admin) > "Latih ulang model dari data Anda" > pilih file CSV (pemisah koma, titik koma, atau tab).
Setelah file terbaca, muncul panel pengaturan kolom:
  - Kolom target (churn) dan nilai yang berarti churn. Target harus berisi tepat dua nilai (mis. Churn: Yes/No, Exited: 1/0).
  - Kolom ID pelanggan (opsional), dipakai sebagai label pada hasil prediksi batch.
  - Daftar kolom beserta tipenya (angka atau kategori) dan kotak "Pakai". Kolom ID, kolom dengan terlalu banyak
    kategori (lebih dari 30), kolom kosong, dan kolom satu nilai dinonaktifkan otomatis. Pengaturan bisa diubah.
Lalu klik LATIH MODEL (sekitar 1-2 detik) > periksa hasil > "Pasang model baru".
Setelah dipasang, form Prediksi Individu, template CSV Prediksi Batch, penjelasan SHAP, dan Dashboard EDA
mengikuti kolom dataset baru. Hasil dibandingkan dengan model aktif hanya jika fitur keduanya sama.
Sel angka yang kosong diisi nilai rata-rata data latih. Model kustom tersimpan di peramban;
"Kembalikan model bawaan" membatalkannya dan mengembalikan model Telco. Pelatihan di aplikasi memakai
Logistic Regression (C = 1) tanpa pencarian parameter dan pembagian data acak sendiri, sehingga tidak identik
dengan train_model.py.


PREDIKSI INDIVIDU: MANUAL ATAU DARI CSV
---------------------------------------
Menu Prediksi Individu punya dua sumber data:
  - Isi manual: semua fitur (dan Nama / ID pelanggan, opsional) diisi sendiri pada formulir. Nama tampil di hasil dan riwayat.
  - Pilih dari CSV batch: pakai CSV yang sudah diunggah di menu Prediksi Batch (cukup pilih file dan cocokkan kolom; tidak
    perlu menjalankan prediksi). Cari pelanggan berdasarkan nama, ID, atau isi kolom apa pun, klik Pilih, dan formulir terisi
    otomatis sesuai pemetaan kolom dan penyesuaian nilai di Prediksi Batch. Nilai masih bisa diubah sebelum PREDIKSI.
    Fitur yang tidak ada di CSV memakai isian bawaan formulir, dan aplikasi memberi tahu fitur mana.
  - Di panel Prediksi Batch ada pilihan "Kolom nama pelanggan" (terdeteksi otomatis bila ada kolom nama/name).
  - Data CSV hanya disimpan di memori peramban selama sesi dan hilang bila halaman dimuat ulang atau model diganti.
  - Tombol "Kosongkan formulir" mengembalikan semua isian ke nilai bawaan.
  - Untuk model Telco, layanan tambahan (Online Security, Online Backup, Device Protection, Tech Support, Streaming TV,
    Streaming Movies) otomatis terkunci "No" bila Layanan Internet = No, dan Multiple Lines terkunci "No" bila Phone Service = No,
    sesuai data Telco. Bila Total Tagihan menyimpang jauh dari Tenure x Tagihan Bulanan (di luar 0,8 sampai 1,25 kali), muncul
    peringatan di hasil. Pilihan Senior Citizen ditampilkan sebagai Ya/Tidak. Hasil lama dihapus bila isian tidak valid.
Catatan: pada pencarian, ID dan nama ditampilkan utuh (tidak ditutupi seperti pada hasil batch).


PREDIKSI BATCH (OTOMATIS)
-------------------------
Cukup unggah CSV; tidak perlu mengatur apa pun. Begitu file dibaca, aplikasi otomatis:
  - mencocokkan kolom file dengan fitur model (nama sama, tidak peka huruf besar/kecil, spasi, garis bawah;
    nama Indonesia seperti Lama Langganan, Tagihan Bulanan, Kontrak; atau dari isi kolom),
  - mencocokkan ID pelanggan dan kolom nama,
  - menyesuaikan nilai kategori yang mirip (mis. Ya/Tidak menjadi Yes/No),
  - menjalankan prediksi dan menampilkan hasilnya.
Hal yang tidak bisa dicocokkan ditangani sendiri dan dilaporkan di bawah tombol:
  - Fitur yang tidak ada di file: fitur angka diisi rata-rata data latih, fitur kategori diabaikan (akurasi bisa menurun).
  - Kolom yang isinya jelas tidak cocok (kurang dari 50% sesuai): tidak dipakai, dan fiturnya dianggap tidak ada.
  - Nilai kategori yang tidak dikenali: barisnya dilewati.
Panel "Pengaturan lanjutan (opsional)" (tertutup secara bawaan) tetap tersedia untuk mengubah pencocokan kolom atau nilai
secara manual; setelah mengubah, klik JALANKAN PREDIKSI lagi. Kolom lain di file (mis. kolom Churn) diabaikan.
Berlaku untuk model bawaan maupun model kustom hasil latih ulang.


DASHBOARD
---------
Komponen dashboard sama seperti sebelumnya; isinya mengikuti CSV yang diunggah di menu Prediksi Batch dan terisi
otomatis setelah JALANKAN PREDIKSI:
  - KPI: total pelanggan, churn rate, rerata dua fitur numerik pertama (mis. tenure dan tagihan bulanan).
  - Churn rate per kategori, histogram fitur numerik per kelas (tenure bila ada), kekuatan asosiasi Cramer's V
    dengan churn, dan heatmap korelasi Pearson.
  - "Churn" pada dashboard ini adalah hasil prediksi model (probabilitas >= ambang), bukan churn aktual.
    Kolom Churn pada file (bila ada) diabaikan.
  - Data hanya ada di memori peramban selama sesi; hilang saat halaman dimuat ulang, model diganti, atau pengguna keluar.
  - Sebelum ada prediksi, dashboard menampilkan petunjuk dan tombol menuju Prediksi Batch.
Tab "Data latih (referensi)" menampilkan EDA dataset yang dipakai membangun model (seluruh dataset Telco, 7.043 pelanggan:
data latih + uji), sebagai pembanding.


ANALISIS TAMBAHAN
-----------------
Jalankan setelah train_model.py:

    python analisis_tambahan.py data/Telco-Customer-Churn.csv

Keluaran: model/analisis_tambahan.json dan tiga grafik PNG di folder model/.


HASIL (data uji, 1.409 pelanggan)
---------------------------------
ROC-AUC 0,842 | PR-AUC 0,635 | Brier 0,138 | ECE 0,017
Ambang 0,17 (biaya FN:FP = 5:1): recall 0,898, presisi 0,449, 53% pelanggan ditandai.


CATATAN
-------
- XGBoost diganti HistGradientBoosting, SMOTE dilewati (memakai class weight), dan SHAP linear dihitung
  secara analitik, karena XGBoost, SHAP, dan imbalanced-learn tidak tersedia saat pelatihan.
- Sebagian target NFR-02 belum tercapai.
- Ambang bergantung pada asumsi rasio biaya; lihat model/sensitivitas_ambang.png.
- Pelanggan senior lebih sering ditandai berisiko; rinciannya ada di MODEL_CARD.md.
- Dataset Telco adalah sampel IBM untuk perusahaan fiktif, bukan data operasional nyata.
- Login aplikasi adalah demo sisi klien, bukan kontrol keamanan.
- Model bawaan, model.json, dan train_model.py khusus dataset Telco. Model hasil latih ulang dari aplikasi untuk dataset lain
  hanya tersimpan di peramban dan tidak mengubah file model/.


EVALUASI DENGAN LABEL (BARU, MENU PREDIKSI BATCH)
Bila file CSV yang diunggah memuat kolom label churn (Churn untuk model Telco bawaan, atau kolom target
yang dipilih saat melatih model kustom), aplikasi menampilkan panel "Evaluasi terhadap label" di bawah hasil:
PR-AUC, ROC-AUC, Brier, ECE, rerata prediksi vs aktual, recall/presisi/F1/biaya pada ambang aktif dan 0,50,
tabel kapasitas kampanye (10-50% pelanggan teratas), dan ambang berbiaya terendah pada data tersebut.
- Rasio biaya FN:FP dapat diubah (bawaan 5).
- Baris duplikat identik dapat diabaikan dengan kotak centang.
- Label hanya dipakai untuk evaluasi dan tidak memengaruhi prediksi. Tanpa kolom label, panel tidak muncul.
- Hasil pada data yang dipakai melatih model terlalu optimis; pakai data terpisah.
- Angka telah dicocokkan dengan skrip analisis_eksternal.py pada data-prediksi_customer_churn.csv
  (PR-AUC 0,582; ROC-AUC 0,790; recall 0,896 pada ambang 0,17).
