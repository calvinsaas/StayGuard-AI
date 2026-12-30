# StayGuard AI
Hotel Booking Cancellation Prediction Using MLP and TabNet.

## Deskripsi Proyek
Aplikasi prediksi pembatalan reservasi hotel berbasis data historis (`hotel_bookings.csv` dari Kaggle: `jessemostipak/hotel-booking-demand`). Kolom `reservation_status` dan `reservation_status_date` dihapus untuk mencegah data leakage.

## Instalasi & Menjalankan Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
