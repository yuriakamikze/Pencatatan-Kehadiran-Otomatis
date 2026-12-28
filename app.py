import cv2
import os
import csv
import time
import shutil
import numpy as np
from datetime import datetime

DATASET_DIR = "dataset_wajah"
ATTENDANCE_FILE = "absensi.csv"

# Pengaturan tingkat keketatan & durasi (10 detik untuk daftar & 10 detik untuk absen)
MAKS_JARAK_LBPH = 52          # Semakin kecil = semakin ketat (default seimbang: 52)
MIN_KORELASI_HIST = 0.50      # Semakin besar = semakin ketat (default seimbang: 0.50)
DURASI_DAFTAR = 10.0          # Durasi proses pendaftaran wajah (10 detik)
DURASI_VERIFIKASI = 10.0      # Durasi verifikasi absensi wajah (10 detik)

os.makedirs(DATASET_DIR, exist_ok=True)
if not os.path.exists(ATTENDANCE_FILE):
    with open(ATTENDANCE_FILE, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Nama", "Waktu", "Tanggal", "Status"])

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))

label_map = {}
ref_histograms = {}
is_trained = False

# Pelacakan sesi aktif (selalu verifikasi ulang setiap kali program dijalankan)
waktu_mulai_verifikasi = {}
terakhir_terlihat = {}
sudah_absen_sesi_ini = set()

# Variabel untuk proses pendaftaran 10 detik
sedang_daftar = False
nama_pendaftar = ""
waktu_mulai_daftar = 0.0
kandidat_foto_daftar = None

def hitung_histogram(img_gray):
    """Menghitung histogram ternormalisasi untuk perbandingan kemiripan wajah"""
    hist = cv2.calcHist([img_gray], [0], None, [64], [0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist

def latih_model():
    """Melatih model LBPH dan menyimpan histogram referensi dari dataset_wajah"""
    global label_map, ref_histograms, is_trained
    faces_data = []
    labels = []
    label_map = {}
    ref_histograms = {}
    current_id = 0

    for nama_orang in os.listdir(DATASET_DIR):
        person_dir = os.path.join(DATASET_DIR, nama_orang)
        if not os.path.isdir(person_dir):
            continue
        
        for file_img in os.listdir(person_dir):
            img_path = os.path.join(person_dir, file_img)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                label_map[current_id] = nama_orang
                faces_data.append(img)
                labels.append(current_id)
                ref_histograms[current_id] = hitung_histogram(img)
                current_id += 1
                break

    if len(faces_data) > 0:
        recognizer.train(faces_data, np.array(labels))
        is_trained = True
        daftar_nama = ", ".join(label_map.values())
        print(f"[INFO] Database dimuat ({len(label_map)} wajah terdaftar: {daftar_nama}).", flush=True)
    else:
        is_trained = False
        print("[INFO] Database wajah masih kosong. Tekan 's' untuk mendaftar.", flush=True)

def simpan_absensi_csv(nama):
    """Menyimpan catatan absensi ke file CSV dan menampilkan info di terminal"""
    now = datetime.now()
    tanggal_hari_ini = now.strftime("%Y-%m-%d")
    waktu_sekarang = now.strftime("%H:%M:%S")

    try:
        with open(ATTENDANCE_FILE, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([nama, waktu_sekarang, tanggal_hari_ini, "Hadir"])
        print(f"\n[TERABSEN] {nama} | Tanggal: {tanggal_hari_ini} | Jam: {waktu_sekarang} -> Tersimpan ke {ATTENDANCE_FILE}", flush=True)
        return True
    except PermissionError:
        print(f"\n[PERINGATAN] Gagal menyimpan! Tutup file '{ATTENDANCE_FILE}' di Excel terlebih dahulu!", flush=True)
        return False

# Muat & latih wajah yang sudah terdaftar sebelumnya saat terminal dijalankan
latih_model()
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

print("[INFO] Kamera aktif. Siap melakukan verifikasi wajah.", flush=True)
print(" - Tekan 's' untuk mendaftarkan wajah baru (proses 10 detik).", flush=True)
print(" - Hadapkan wajah terdaftar ke kamera selama 10 detik untuk verifikasi absen.", flush=True)
print(" - Tekan 'q' untuk keluar.", flush=True)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Balik frame secara horizontal agar orientasi kamera sesuai (tidak terbalik/mirror)
    frame = cv2.flip(frame, 1)

    tinggi_layar, lebar_layar, _ = frame.shape
    sekarang = time.time()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_enhanced = clahe.apply(gray)

    faces = face_cascade.detectMultiScale(gray_enhanced, scaleFactor=1.2, minNeighbors=5, minSize=(70, 70))

    # Default tampilan pojok kiri atas (HANYA STATUS) dan bawah layar (DETIK BERJALAN)
    teks_status_pojok = "Status: Menunggu Wajah"
    warna_status_pojok = (255, 255, 255)  # Putih

    teks_timer_bawah = "Waktu: 0.0 / 10.0 detik"
    warna_timer_bawah = (200, 200, 200)   # Abu-abu terang

    # =========================================================================
    # MODE 1: PROSES PENDAFTARAN WAJAH (10 DETIK)
    # =========================================================================
    if sedang_daftar:
        durasi_daftar_berjalan = sekarang - waktu_mulai_daftar
        teks_status_pojok = f"Status: Mendaftarkan ({nama_pendaftar})"
        warna_status_pojok = (255, 165, 0)  # Oranye

        teks_timer_bawah = f"Daftar Wajah: {min(durasi_daftar_berjalan, DURASI_DAFTAR):.1f} / {DURASI_DAFTAR:.1f} detik"
        warna_timer_bawah = (255, 165, 0)

        for (x, y, w, h) in faces:
            margin_x = int(w * 0.12)
            margin_y = int(h * 0.12)
            wajah_fokus = gray_enhanced[y+margin_y : y+h-margin_y, x+margin_x : x+w-margin_x]
            if wajah_fokus.size > 0:
                kandidat_foto_daftar = cv2.resize(wajah_fokus, (150, 150))

            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 165, 0), 2)
            cv2.putText(frame, f"Merekam: {nama_pendaftar}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 165, 0), 2)

        # Jika sudah 10 detik, simpan 1 foto wajah & latih ulang model
        if durasi_daftar_berjalan >= DURASI_DAFTAR:
            sedang_daftar = False
            if kandidat_foto_daftar is not None:
                person_dir = os.path.join(DATASET_DIR, nama_pendaftar)
                if os.path.exists(person_dir):
                    shutil.rmtree(person_dir)
                os.makedirs(person_dir, exist_ok=True)

                file_path = os.path.join(person_dir, f"{nama_pendaftar}.jpg")
                cv2.imwrite(file_path, kandidat_foto_daftar)
                print(f"\n[SELESAI DAFTAR] Wajah '{nama_pendaftar}' berhasil disimpan setelah 10 detik.", flush=True)
                
                # Reset sesi agar langsung bisa diuji verifikasi absen 10 detik
                sudah_absen_sesi_ini.discard(nama_pendaftar)
                waktu_mulai_verifikasi.pop(nama_pendaftar, None)
                latih_model()
            else:
                print("\n[GAGAL DAFTAR] Wajah tidak terdeteksi selama 10 detik. Silakan ulangi tekan 's'.", flush=True)

    # =========================================================================
    # MODE 2: VERIFIKASI WAJAH & ABSENSI OTOMATIS (10 DETIK)
    # =========================================================================
    else:
        for (x, y, w, h) in faces:
            margin_x = int(w * 0.12)
            margin_y = int(h * 0.12)
            wajah_fokus = gray_enhanced[y+margin_y : y+h-margin_y, x+margin_x : x+w-margin_x]
            
            if wajah_fokus.size == 0:
                continue
                
            face_roi = cv2.resize(wajah_fokus, (150, 150))

            if is_trained:
                label_id, jarak_lbph = recognizer.predict(face_roi)
                hist_sekarang = hitung_histogram(face_roi)
                skor_hist = cv2.compareHist(ref_histograms[label_id], hist_sekarang, cv2.HISTCMP_CORREL)

                if jarak_lbph < MAKS_JARAK_LBPH and skor_hist > MIN_KORELASI_HIST:
                    nama_terdeteksi = label_map[label_id]

                    # Jika sudah selesai verifikasi 10 detik pada sesi ini -> HIJAU (TERABSEN)
                    if nama_terdeteksi in sudah_absen_sesi_ini:
                        teks_atas_kotak = f"{nama_terdeteksi} - TERABSEN"
                        warna = (0, 255, 0)  # Hijau

                        teks_status_pojok = "Status: TERABSEN"
                        warna_status_pojok = (0, 255, 0)

                        teks_timer_bawah = f"Waktu: {DURASI_VERIFIKASI:.1f} / {DURASI_VERIFIKASI:.1f} detik (Selesai)"
                        warna_timer_bawah = (0, 255, 0)
                    else:
                      # Reset timer jika wajah sempat hilang dari kamera lebih dari 1.5 detik
                        if nama_terdeteksi not in terakhir_terlihat or (sekarang - terakhir_terlihat[nama_terdeteksi]) > 1.5:
                            waktu_mulai_verifikasi[nama_terdeteksi] = sekarang
                            print(f"[VERIFIKASI] Mengenali {nama_terdeteksi}... tahan posisi selama 10 detik.", flush=True)

                        terakhir_terlihat[nama_terdeteksi] = sekarang
                        durasi_berjalan = sekarang - waktu_mulai_verifikasi[nama_terdeteksi]

                        # Jika durasi verifikasi mencapai 10 detik -> TERABSEN (Hijau)
                        if durasi_berjalan >= DURASI_VERIFIKASI:
                            berhasil = simpan_absensi_csv(nama_terdeteksi)
                            if berhasil:
                                sudah_absen_sesi_ini.add(nama_terdeteksi)
                                teks_atas_kotak = f"{nama_terdeteksi} - TERABSEN"
                                warna = (0, 255, 0)

                                teks_status_pojok = "Status: TERABSEN"
                                warna_status_pojok = (0, 255, 0)

                                teks_timer_bawah = f"Waktu: {DURASI_VERIFIKASI:.1f} / {DURASI_VERIFIKASI:.1f} detik (Selesai)"
                                warna_timer_bawah = (0, 255, 0)
                            else:
                                teks_atas_kotak = "Tutup Excel!"
                                warna = (0, 0, 255)
                        else:
                            # Sedang proses verifikasi (Kuning)
                            teks_atas_kotak = f"{nama_terdeteksi} - Verifikasi..."
                            warna = (0, 255, 255)  # Kuning

                            teks_status_pojok = "Status: Verifikasi Wajah"
                            warna_status_pojok = (0, 255, 255)

                            teks_timer_bawah = f"Waktu: {durasi_berjalan:.1f} / {DURASI_VERIFIKASI:.1f} detik"
                            warna_timer_bawah = (0, 255, 255)
                else:
                    teks_atas_kotak = "Wajah Tidak Dikenal"
                    warna = (0, 0, 255)  # Merah

                    teks_status_pojok = "Status: Wajah Tidak Dikenal"
                    warna_status_pojok = (0, 0, 255)

                    teks_timer_bawah = f"Waktu: 0.0 / {DURASI_VERIFIKASI:.1f} detik"
                    warna_timer_bawah = (0, 0, 255)
            else:
                teks_atas_kotak = "Wajah Tidak Dikenal"
                warna = (0, 0, 255)  # Merah

                teks_status_pojok = "Status: Database Kosong"
                warna_status_pojok = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x+w, y+h), warna, 2)
            cv2.putText(frame, teks_atas_kotak, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, warna, 2)

    # 1. POJOK KIRI ATAS: Khusus STATUS saja
    cv2.rectangle(frame, (10, 10), (380, 48), (0, 0, 0), -1)
    cv2.putText(frame, teks_status_pojok, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, warna_status_pojok, 2)

    # 2. POJOK KIRI BAWAH (DIAM/STATIS): Detik terus berjalan (0.0 -> 10.0 detik)
    cv2.rectangle(frame, (10, tinggi_layar - 48), (390, tinggi_layar - 10), (0, 0, 0), -1)
    cv2.putText(frame, teks_timer_bawah, (18, tinggi_layar - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, warna_timer_bawah, 2)

    cv2.imshow("Sistem Absensi Wajah Otomatis", frame)
    key = cv2.waitKey(1) & 0xFF

    # Tekan 's' untuk mulai pendaftaran wajah selama 10 detik
    if key == ord('s') and not sedang_daftar:
        nama_input = input("\nMasukkan Nama untuk Registrasi (Proses 10 Detik): ").strip()
        if nama_input:
            nama_pendaftar = nama_input
            waktu_mulai_daftar = time.time()
            kandidat_foto_daftar = None
            sedang_daftar = True
            print(f"[DAFTAR] Hadapkan wajah '{nama_pendaftar}' ke kamera selama 10 detik...", flush=True)

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()