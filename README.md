# StayGuard AI — Prediksi Pembatalan Reservasi & Proteksi Pendapatan Hotel

Aplikasi web berbasis Streamlit untuk memprediksi probabilitas pembatalan reservasi hotel (`is_canceled`) menggunakan pendekatan *deep learning* pada data tabular, dilengkapi evaluasi satu reservasi, pemrosesan *batch* CSV (maksimal 5.000 baris), katalog referensi properti, dan ringkasan metrik evaluasi.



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



## b. Langkah-langkah Instalasi

### Prasyarat
- Python **3.10–3.12** (disarankan agar kompatibel dengan `tensorflow`/`tensorflow-cpu` dan artefak model; hindari Python 3.14 untuk *deployment* model ini).
- `scikit-learn==1.6.1` (diselaraskan dengan `models/preprocessor.pkl`).
- Git dan koneksi internet untuk mengunduh dependensi.

### Instalasi & Menjalankan Lokal
1. *Clone* repositori:

   git clone [https://github.com/calvinsaas/StayGuard-AI.git](https://github.com/calvinsaas/StayGuard-AI.git)
   cd StayGuard-AI

# StayGuard AI
Hotel Booking Cancellation Prediction Using MLP and TabNet.

## Deskripsi Proyek
Aplikasi prediksi pembatalan reservasi hotel berbasis data historis (`hotel_bookings.csv` dari Kaggle: `jessemostipak/hotel-booking-demand`). Kolom `reservation_status` dan `reservation_status_date` dihapus untuk mencegah data leakage.

## Instalasi & Menjalankan Lokal
pip install -r requirements.txt
streamlit run app.py

# StayGuard-AI
Buat dan aktifkan virtual environment (opsional, disarankan):
python -m venv .venv
Windows (CMD / PowerShell):
.venv\Scripts\activate
Linux / macOS:
source .venv/bin/activate
Instal dependensi:
pip install --upgrade pip
pip install -r requirements.txt
Jalankan aplikasi Streamlit:
streamlit run app.py
Buka alamat lokal yang tampil di terminal (umumnya http://localhost:8501).
Struktur Berkas Utama
StayGuard-AI/
Copy path
app.py
Copy path
requirements.txt
Copy path
runtime.txt
Copy path
README.md
Copy path
LICENSE
Copy path
.gitignore
Copy path
models/
Copy path
mlp_model.keras
Copy path
preprocessor.pkl
Copy path
tabnet_model.zip
Copy path
notebooks/
Copy path
uap.ipynb
Copy path
results/
Copy path
confusion_matrix.png
Copy path
model_comparison.csv
Copy path
c. Deskripsi Model
Prapemrosesan Data (models/preprocessor.pkl)
Menyelaraskan kolom input sesuai feature_names_in_ yang dipakai saat training.
Melakukan validasi tipe data dan penanganan nilai kosong / baris tidak valid pada mode batch CSV (batas 5.000 baris untuk menjaga batas RAM dan latensi).
Menyediakan pemeriksaan rentang wajar (OOD) untuk fitur numerik utama seperti lead_time, adr, jumlah tamu, dan riwayat pembatalan.
Arsitektur & Analisis Kinerja Model
MLP (models/mlp_model.keras — Feedforward Neural Network)
Model utama/rekomendasi di aplikasi.
Memberikan keseimbangan terbaik antara deteksi kasus pembatalan (recall 85,73%), diskriminasi kelas (ROC-AUC 0,9477), dan efisiensi waktu proses (~63,21 detik pada log evaluasi).
TabNet (models/tabnet_model.zip — Attention-Based Tabular Network)
Model pembanding berbasis mekanisme atensi sekuensial untuk fitur tabular.
Mencapai precision sedikit lebih tinggi (82,98%), namun recall lebih rendah (79,86%) dan waktu proses lebih panjang (~175,68 detik).
Catatan Sensitivitas Fitur (deposit_type)

Pada hotel_bookings.csv, deposit_type—terutama Non Refund—memiliki korelasi historis yang kuat terhadap is_canceled. Oleh karena itu, perubahan skema deposit (Non Refund, No Deposit, Refundable) dapat menggeser probabilitas prediksi secara drastis meskipun lead_time pendek atau adr berada di kisaran wajar.

d. Hasil dan Analisis

Metrik evaluasi berikut dirangkum dari results/model_comparison.csv dan alur eksperimen pada notebooks/uap.ipynb:

Model	Accuracy	Precision	Recall	F1-Score	ROC-AUC	Durasi (detik)
MLP	0.8691	0.8028	0.8573	0.8291	0.9477	63.21
TabNet	0.8647	0.8298	0.7986	0.8139	0.9399	175.68
Grafik & Artefak Evaluasi
Confusion Matrix: results/confusion_matrix.png (juga ditampilkan di dalam expander evaluasi pada aplikasi).
Tabel Metrik Mentah: results/model_comparison.csv.
Notebook Eksperimen: notebooks/uap.ipynb.
Ringkasan Analisis
Pemilihan model aktif: MLP dipilih sebagai rekomendasi utama karena unggul pada accuracy (+0,44 poin persentase), recall (+5,87 poin persentase), F1-score (+0,0152), dan ROC-AUC (+0,0078) dengan durasi lebih singkat.
Implikasi operasional: Jika prioritas utama adalah meminimalkan false negative (reservasi batal yang terlewat terdeteksi), MLP lebih sesuai; bila fokus audit lebih ketat pada ketepatan alarm (false positive rendah), TabNet dapat dijadikan pembanding.

e. Tautan Demo Langsung
Aplikasi Web (Streamlit Community Cloud): https://stayguard-ai-ummclvn128.streamlit.app
Repositori Sumber (GitHub): https://github.com/calvinsaas/StayGuard-AI
