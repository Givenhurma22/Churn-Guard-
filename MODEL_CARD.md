# Kartu Model - ChurnGuard

## Tujuan dan batas pemakaian
Memberi skor risiko churn per pelanggan agar tim retensi dapat memprioritaskan penawaran.
Skor adalah **alat bantu prioritas**, bukan keputusan otomatis dan bukan dasar untuk menolak layanan
atau menaikkan harga pelanggan.

## Data
Telco Customer Churn (7.043 pelanggan, 20 kolom setelah ID dibuang). Ini sampel IBM untuk perusahaan **fiktif**,
bukan data operasional nyata. Churn 26,5%. Tidak ada kolom waktu, sehingga tidak bisa diuji secara temporal.

## Model
Logistic Regression (C = 1), 19 fitur (tanpa `gender`), dipilih karena berjalan di peramban dan SHAP linear-nya eksak.
Data latih/uji 80/20 stratified (SEED 42). Model yang dipasang di aplikasi dilatih ulang pada seluruh data.
Ambang keputusan 0,17 berasal dari biaya FN:FP = 5:1 (asumsi, bukan data) pada prediksi out-of-fold data latih.

## Kinerja (data uji, 1.409 pelanggan)
| Ukuran | Nilai |
|---|---|
| ROC-AUC | 0,842 (IK 95%: 0,822-0,864) |
| PR-AUC | 0,635 (IK 95%: 0,585-0,687); acuan prevalensi 0,265 |
| Pada ambang 0,17 | recall 0,898, presisi 0,449, akurasi 0,681, 53% pelanggan ditandai |
| Pada ambang 0,50 | recall 0,551, presisi 0,652, akurasi 0,803 |
| Brier / ECE | 0,138 / 0,017 (kalibrasi baik; prediksi rata-rata 0,268 vs aktual 0,265) |

Pembanding: aturan "kontrak bulanan = churn" PR-AUC 0,406; model 3 fitur (kontrak, tenure, tagihan) PR-AUC 0,597.
Random Forest dan HistGradientBoosting tidak berbeda nyata dari model ini (uji berpasangan terkoreksi,
p = 0,66 dan 0,35).

## Batasan dan risiko yang diketahui
1. **Ambang bergantung pada asumsi biaya.** Pada 1:1 recall hanya 0,47; pada 10:1 recall 0,98 tetapi 68% pelanggan ditandai.
   Lihat `model/sensitivitas_ambang.png`. Pilih ambang berdasarkan biaya nyata atau kapasitas kampanye.
2. **Disparitas pelanggan senior.** Pada ambang 0,17, 80% senior ditandai (non-senior 48%) dan 65% senior yang
   tidak churn ikut ditandai (non-senior 36%). Sebagian karena churn senior memang lebih tinggi (44% vs 23%),
   tetapi beban penawaran dan salah tandai jatuh lebih berat pada mereka. Membuang `gender` tidak menghilangkan
   masalah ini. Lihat `model/disparitas_senior.png`.
3. Data fiktif dan statis: kinerja pada pelanggan nyata dapat berbeda, dan belum ada validasi temporal.
4. Fitur kontrak, tenure, dan tagihan mendominasi; perubahan harga atau paket baru dapat menggeser distribusi.
5. Login aplikasi adalah demo sisi klien, bukan kontrol keamanan.

## Pemantauan yang disarankan
- Tiap bulan: bandingkan distribusi fitur utama dengan data latih (PSI > 0,2 = perlu ditinjau).
- Tiap bulan: persentase pelanggan ditandai (acuan 53% pada ambang 0,17), recall dan presisi setelah label churn tersedia.
- Tiap kuartal: kalibrasi ulang, serta recall dan tingkat penandaan per kelompok (senior, dan gender hanya untuk pemantauan).
- Latih ulang jika PR-AUC turun lebih dari 0,05 dari 0,635.

## Berkas pendukung
`train_model.py` (pelatihan), `analisis_tambahan.py` (sensitivitas, kalibrasi, disparitas, pembanding, uji statistik),
`model/hasil_eksperimen.json`, `model/analisis_tambahan.json`, `requirements.txt`.
