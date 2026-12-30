# StayGuard AI — Prediksi Pembatalan Reservasi & Proteksi Pendapatan Hotel

Aplikasi web berbasis Streamlit untuk memprediksi probabilitas pembatalan reservasi hotel (`is_canceled`) menggunakan pendekatan *deep learning* pada data tabular, dilengkapi evaluasi satu reservasi, pemrosesan *batch* CSV (maksimal 5.000 baris), katalog referensi properti, dan ringkasan metrik evaluasi.

---

## a. Deskripsi Proyek

### Latar Belakang
Pembatalan reservasi hotel berdampak langsung pada tingkat okupansi, perencanaan staf operasional, manajemen inventori kamar, serta stabilitas arus kas properti. Pada data historis pemesanan hotel (`hotel_bookings.csv`), pola pembatalan dipengaruhi oleh kombinasi fitur waktu pemesanan (*lead time*), tarif rata-rata harian (*ADR*), riwayat pembatalan sebelumnya, permintaan khusus, serta skema deposit (`No Deposit`, `Refundable`, dan `Non Refund`).

### Tujuan Pengembangan
1. Membangun *pipeline* klasifikasi pembatalan reservasi berbasis data tabular yang memenuhi kriteria Modul Ujian Akhir Pembelajaran Mesin (Laboratorium Informatika UMM).
2. Membandingkan dua arsitektur model *deep learning* yang berbeda (**MLP** dan **TabNet**) pada *test set* yang sama.
3. Menyediakan antarmuka web interaktif (**StayGuard AI**) dengan validasi input, deteksi *out-of-distribution* (OOD), pemrosesan *batch* CSV, serta tampilan hasil evaluasi yang dapat diakses secara publik.
4. Mendokumentasikan perilaku sensitivitas fitur—khususnya pengaruh `deposit_type` (`Non Refund`)—agar interpretasi prediksi tetap transparan dan tidak disalahartikan sebagai valuasi finansial resmi.

### Sumber Dataset & Batasan
- **Dataset:** `hotel_bookings.csv` (data tabular historis & anonim, target `is_canceled`; sumber rujukan: Kaggle / publikasi *Hotel Booking Demand* https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand ).
- **Batasan:** Hasil prediksi bersifat probabilistik berdasarkan pola historis dan **bukan** penilaian resmi terhadap kualitas layanan, reputasi hotel, maupun valuasi investasi.

---

## b. Langkah-langkah Instalasi

### Prasyarat
- Python **3.10–3.12** (disarankan agar kompatibel dengan `tensorflow`/`tensorflow-cpu` dan artefak model; hindari Python 3.14 untuk *deployment* model ini).
- `scikit-learn==1.6.1` (diselaraskan dengan `models/preprocessor.pkl`).
- Git dan koneksi internet untuk mengunduh dependensi.

### Instalasi & Menjalankan Lokal
1. *Clone* repositori:
   ```bash
   git clone [https://github.com/calvinsaas/StayGuard-AI.git](https://github.com/calvinsaas/StayGuard-AI.git)
   cd StayGuard-AI
<<<<<<< HEAD
# StayGuard AI
Hotel Booking Cancellation Prediction Using MLP and TabNet.

## Deskripsi Proyek
Aplikasi prediksi pembatalan reservasi hotel berbasis data historis (`hotel_bookings.csv` dari Kaggle: `jessemostipak/hotel-booking-demand`). Kolom `reservation_status` dan `reservation_status_date` dihapus untuk mencegah data leakage.

## Instalasi & Menjalankan Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
=======
# StayGuard-AI
>>>>>>> 0edb166e3056386d3208f14d29dfd7ed9a48bbbc
