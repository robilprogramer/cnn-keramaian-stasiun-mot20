# Menjalankan eksperimen CNN di CPU atau GPU

**Pembagian kerja.** Laptop CPU cukup untuk menyiapkan data, membaca contoh, dan menguji kedua arsitektur. Gunakan PC teman untuk pelatihan lengkap jika tersedia. Untuk GPU, panduan ini memakai NVIDIA dengan CUDA. Perintah berikut dijalankan di PowerShell dari folder proyek.

## 1. Persiapan PC baru

Pasang Git dan Python 3.12. Di laptop yang sudah memiliki folder proyek dan `.venv`, langsung ke langkah 2.

```powershell
git clone https://github.com/robilprogramer/cnn-keramaian-stasiun-mot20.git
Set-Location cnn-keramaian-stasiun-mot20
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Pasang **satu** varian PyTorch. Lingkungan terpisah membuat pustaka proyek lain tetap sama.

- **CPU** dapat menggunakan perintah di bawah ini.
- **GPU NVIDIA** bisa diperiksa dengan `nvidia-smi`. Di [pemilih resmi PyTorch](https://pytorch.org/get-started/locally/), pilih Windows, Pip, Python, dan CUDA yang sesuai dengan driver. Jalankan perintah pemasangan yang ditampilkan dengan mengganti bagian `pip3` atau `pip` di awal menjadi `.\.venv\Scripts\python.exe -m pip`. Gunakan PyTorch 2.6 atau lebih baru. Jika GPU tidak mendukung CUDA, pilih opsi CPU untuk proyek ini.

```powershell
# Hanya untuk CPU
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 2. Siapkan data satu kali

```powershell
.\.venv\Scripts\python.exe siapkan.py --unduh
```

Program mencari `MOT20-01-raw.mp4` dan `MOT20-02-raw.mp4` di folder induk proyek dan di `data/`. Opsi `--unduh` mengambil video yang belum ada dari [MOTChallenge](https://motchallenge.net/data/MOT20/) sekitar 89 MB total. Jika unduhan gagal, salin dua MP4 dari laptop ke folder induk proyek di PC teman lalu jalankan ulang. Program memeriksa SHA-256 agar versi video cocok dengan indeks frame. ZIP anotasi tidak dibutuhkan karena label sudah ada di CSV.

Hasil lokal berupa `data/indeks.csv` dan 643 PNG. Pastikan jumlah sampel latih, validasi, uji, dan jeda berturut-turut 447, 70, 86, dan 40. Saat persiapan diulang, PNG dan indeks tersebut dibuat ulang.

## 3. Periksa instalasi

```powershell
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe latih.py --cek --device cpu --batch 2
```

Uji teknis menjalankan satu pembaruan bobot per model menggunakan gambar latih, memeriksa keluaran tiga kelas, lalu membuang bobot sementara. Untuk mengecek PC GPU gunakan perintah berikut. Nama perangkat harus tampil dan kedua model harus memberi status OK.

```powershell
.\.venv\Scripts\python.exe latih.py --cek --device cuda --batch 4
```

## 4. Pelatihan penuh di PC teman

```powershell
.\.venv\Scripts\python.exe latih.py --device cuda --batch 16 --epoch 20 --seed 42
```

Jika CUDA tidak tersedia, perintah ini berhenti dengan pesan yang jelas. Periksa driver dan paket PyTorch yang dipasang. Untuk pelatihan penuh di CPU pakai `--device cpu --batch 4`. Pilihan `--device auto` mendeteksi CUDA lalu memakai CPU jika CUDA tidak tersedia. Kurangi batch jika memori habis. Untuk percobaan baru tambahkan `--output hasil/ulangan-2` agar hasil sebelumnya tetap tersimpan.

**Cara membaca hasil.** Kedua CNN memakai Adam dengan laju belajar 0,001 dan cross-entropy. Setiap arsitektur menyimpan bobot dari epoch dengan macro-F1 validasi tertinggi. Jika kedua model seri, model dua blok dipilih. Hanya model pilihan yang dievaluasi pada data uji. Hindari memilih pengaturan baru dari skor uji.

| Berkas lokal di `hasil/` | Kegunaan saat diskusi |
|---|---|
| `riwayat2.csv` dan `riwayat3.csv` | Bandingkan loss latih dan macro-F1 validasi per epoch. |
| `cnn2.pt` dan `cnn3.pt` | Bobot terbaik masing-masing arsitektur menurut validasi. |
| `evaluasi.json` | Lihat model terpilih, akurasi, macro-F1, precision, recall, F1 tiap kelas, dan matriks kebingungan. |
| `prediksi_uji.csv` | Telusuri gambar yang salah dikenali dan skor tiga kelas. |

Pada matriks kebingungan, baris menunjukkan label acuan dan kolom menunjukkan prediksi. Urutannya lengang, sedang, padat. Sel kiri bawah menjawab berapa gambar padat yang keliru disebut lengang.

**Yang dikirim kembali ke kelompok** cukup berkas CSV dan JSON hasil eksperimen, informasi GPU, versi PyTorch, perintah pelatihan, serta ID commit dari `git rev-parse --short HEAD`. Bobot dapat dibagikan terpisah untuk demo. Jangan mengganti hasil eksperimen dengan angka dari uji teknis.
