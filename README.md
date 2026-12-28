# 📸 Sistem Pencatatan Kehadiran Otomatis (LBPH & CLAHE)

**Rancang Bangun Sistem Absensi Otomatis Berbasis Pengenalan Wajah Real-Time Menggunakan Metode LBPH dan Perbaikan Kontras CLAHE.**

Proyek ini mengotomatisasi proses pencatatan kehadiran melalui kamera (*webcam*) secara *real-time* tanpa kontak fisik, dengan peningkatan ketahanan terhadap variasi pencahayaan ruangan.

---

## 📌 Deskripsi Sistem
Pengenalan wajah konvensional sering mengalami penurunan akurasi saat kondisi cahaya terlalu redup atau berbayang. Sistem ini menggabungkan dua tahapan utama:
1. **CLAHE (*Contrast Limited Adaptive Histogram Equalization*):** Melakukan pemerataan kontras secara lokal pada area wajah yang terdeteksi agar fitur tekstur wajah tetap jelas di berbagai kondisi pencahayaan.
2. **LBPH (*Local Binary Patterns Histogram*):** Mengekstraksi pola tekstur lokal wajah menjadi histogram untuk proses klasifikasi dan identifikasi identitas secara cepat dan ringan secara *real-time*.

---

## 📂 Struktur Repository

```text
Pencatatan-Kehadiran-Otomatis/
├── datast wajah/
│   └── nama/            # Dataset citra wajah pengguna yang terdaftar
├── absensi.csv          # Log otomatis pencatatan kehadiran (ID, Nama, Waktu)
├── app.py               # Kode program utama deteksi, pengenalan wajah & absensi
├── requirements.txt     # Daftar pustaka Python yang dibutuhkan
├── runing.txt           # Catatan perintah untuk menjalankan aplikasi
└── README.md            # Dokumentasi proyek
```

---

## 🛠️ Teknologi yang Digunakan
* **Python 3.x**
* **OpenCV (`opencv-contrib-python`)** – Deteksi wajah (*Haar Cascade*), pra-pemrosesan CLAHE, dan pengenalan wajah LBPH.
* **NumPy & Pandas** – Pengolahan matriks citra dan pencatatan data absensi ke format CSV.

---

## 🚀 Cara Instalasi & Menjalankan Program

1. **Clone repository ini:**
   ```bash
   git clone https://github.com
   cd Pencatatan-Kehadiran-Otomatis
   ```

2. **Instal seluruh dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Jalankan aplikasi:**
   ```bash
   python app.py
   ```
   *(Catatan: Jika menggunakan antarmuka web seperti Streamlit atau perintah khusus lainnya, sesuaikan dengan catatan pada file `runing.txt`).*

---

## ⚙️ Alur Kerja Program
1. **Registrasi Wajah:** Kamera mengambil sampel citra wajah pengguna dan menyimpannya ke folder dataset.
2. **Pra-pemrosesan & Pelatihan:** Citra wajah diubah ke *grayscale*, diperbaiki kontrasnya menggunakan **CLAHE**, lalu dilatih menggunakan algoritma **LBPH**.
3. **Absensi Real-Time:** Saat wajah terdeteksi di depan kamera dan cocok dengan ambang batas (*threshold*) kemiripan, identitas beserta waktu kehadiran otomatis tercatat ke dalam file `absensi.csv`.
