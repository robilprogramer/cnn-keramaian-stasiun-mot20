# Klasifikasi keramaian stasiun dengan CNN

**Computer Vision · Tugas 3 · 4 anggota**<br>
Batas pengumpulan Sabtu, 26 Desember 2026 pukul 00.00. Target kelompok Jumat sore.

[Proposal satu halaman (PDF)](Proposal-CNN-Stasiun.pdf) · [Dataset lengkap proyek](data/README.md) · [Label 3.211 frame](label_usulan.csv) · [Panduan CPU dan GPU](PANDUAN.md)

## Presentasi kelompok

[PowerPoint dengan catatan pembicara](docs/presentasi/Presentasi-CNN-MOT20.pptx) · [Naskah PDF](docs/presentasi/Naskah-CNN-MOT20.pdf) · [Naskah Word](docs/presentasi/Naskah-CNN-MOT20.docx)

Setiap pembicara mendapat tiga slide dan satu halaman naskah. Buka *Presenter View* di PowerPoint untuk melihat narasi dan petunjuk saat menjelaskan diagram.

| Slide | Pembicara | Materi |
| --- | --- | --- |
| 1–3 | Riza Noor Ferdiyan | Hubungan dengan proyek KRL, MOT20 dan contoh tiga kelas |
| 4–6 | Robil | Penyiapan gambar, pembagian data dan perbedaan kedua CNN |
| 7–9 | Figo Briadi Dinis Machado | Konvolusi, pooling, dense dan langkah pelatihan dengan Adam |
| 10–12 | Hendrik J Mendrofa | Pemilihan model, uji teknis CPU dan rencana evaluasi |

Enam uji otomatis lulus dan kedua CNN berhasil memproses satu batch berisi dua gambar di CPU. **Hasil pelatihan GPU menyusul.** Setelah pelatihan, gunakan `hasil/evaluasi.json` untuk membandingkan macro-F1 validasi dan melaporkan skor uji model terpilih. Telusuri kesalahan lewat `hasil/prediksi_uji.csv` sebelum memperbarui slide 11–12 beserta narasinya.

## Satu kamera, tiga tingkat keramaian

| Lengang · 33 orang | Sedang · 54 orang | Padat · 101 orang |
|:---:|:---:|:---:|
| [![Lengang, jalur tengah masih terbuka](contoh/lengang.jpg)](contoh/lengang.jpg) | [![Sedang, pejalan kaki mulai mengisi bagian tengah](contoh/sedang.jpg)](contoh/sedang.jpg) | [![Padat, kelompok besar memenuhi jalur tengah](contoh/padat.jpg)](contoh/padat.jpg) |
| Frame 2.767 · ≤ 48 orang | Frame 867 · 49–58 orang | Frame 1.927 · ≥ 59 orang |

Klik gambar untuk memperbesar. Ketiganya diambil langsung dari video **MOT20-02**. Coba lihat ruang kosong di lantai bagian tengah. Apa yang berubah dari kiri ke kanan? Jumlah orang di atas berasal dari anotasi MOT20. Saat memprediksi, CNN hanya menerima piksel gambar.

> **Pertanyaan penelitian**<br>
> Apakah menambah blok konvolusi ketiga membantu CNN mengenali kondisi padat dari satu foto?

**Penjelasan singkat untuk presentasi**<br>
“Kami memakai dua rekaman stasiun. Setiap gambar mendapat satu label berdasarkan jumlah orang yang berjalan dan menunggu. CNN belajar mengenali pola keramaian dari gambar. Kami membandingkan dua rancangan, memilihnya lewat validasi, lalu menguji model terpilih pada rekaman lain. Kesalahan yang terutama kami perhatikan adalah gambar padat yang terlihat lengang bagi model.”

## Ide dan tujuan

Proyek [Data Science KRL Jabodetabek](https://github.com/robilprogramer/krl-jabodetabek-kepadatan) memperkirakan volume penumpang bulanan. Studi Computer Vision ini melengkapi tema tersebut dengan pengamatan sesaat di area stasiun. Rekaman MOT20 berasal dari sumber terpisah. Penerapan pada KRL Jabodetabek masih memerlukan pengujian dengan citra lokal.

Kami mengusulkan tiga tujuan yang dapat diperiksa saat presentasi.

1. Menyusun dataset klasifikasi tiga kelas dari video dan anotasi pelacakan orang, lengkap dengan aturan pelabelan yang dapat ditelusuri.
2. Merancang CNN sendiri dan menjelaskan bagaimana lapisan konvolusi, pooling, dan dense mengubah piksel menjadi keputusan kelas.
3. Membandingkan CNN dua blok dengan CNN tiga blok pada pembagian data yang sama. Periksa terutama seberapa sering gambar padat keliru dianggap lengang.

## Dataset yang disusun kelompok

[MOT20](https://motchallenge.net/data/MOT20/) menyediakan rekaman dan anotasi per objek. Kelompok menyusun **dataset turunan** dengan satu label keramaian per gambar. Video bersumber dari MOTChallenge. Kontribusi kelompok meliputi pemilihan adegan, definisi kelas, penyusunan tabel label, pemeriksaan manual, dan pemisahan sampel untuk eksperimen.

| Kelas usulan | Orang per frame | MOT20-01 | MOT20-02 | Total frame |
|---|---:|---:|---:|---:|
| Lengang | ≤ 48 | 144 | 924 | 1.068 |
| Sedang | 49–58 | 248 | 830 | 1.078 |
| Padat | ≥ 59 | 37 | 1.028 | 1.065 |
| **Total** | **33–101 teramati** | **429** | **2.782** | **3.211** |

**Cara membaca tabel.** Kedua video merekam area dalam stasiun pada 25 frame per detik. Ambang sementara membagi jumlah frame menjadi tiga kelompok yang hampir sama besar. “Lengang” berarti relatif lebih sepi di antara dua rekaman ini. Angka tersebut tidak mengukur orang per meter persegi maupun batas kapasitas resmi stasiun.

### Dari anotasi ke satu label

1. Kelompokkan baris berkas `gt.txt` berdasarkan video dan nomor frame. Hitung pejalan kaki (kode 1) dan orang diam (kode 7) pada kolom kedelapan. Orang yang menunggu juga menempati ruang. Abaikan benda penghalang dan kendaraan.
2. Terapkan ambang pada tabel. Di MOT20-01, frame 1 berisi 42 orang (lengang), frame 145 berisi 49 orang (sedang), dan frame 232 berisi 59 orang (padat). Ketiganya dapat diperiksa di [CSV](label_usulan.csv).
3. Saat menyiapkan citra, cocokkan pasangan `video` dan `frame` dengan MP4. Nomor frame dimulai dari 1. Gunakan `jumlah_orang` untuk audit dan `label_usulan` sebagai target. Hanya piksel gambar yang masuk ke CNN.
4. Dua anggota memeriksa sampel secara terpisah, terutama pada batas 48/49 dan 58/59. Catat perbedaan penilaian dan sepakati aturan sebelum pelatihan.

## Pembagian data eksperimen

[Program penyiapan](siapkan.py) mengambil frame 1, 6, 11, dan seterusnya dari setiap video. Hasilnya 643 gambar pada laju lima sampel per detik. Gambar yang berdekatan masih mirip sehingga kami memisahkan rekaman dan blok waktu.

| Bagian | Video | Lengang | Sedang | Padat | Total |
|---|---|---:|---:|---:|---:|
| Latih | MOT20-02 | 164 | 126 | 157 | 447 |
| Validasi | MOT20-02 | 18 | 27 | 25 | 70 |
| Uji | MOT20-01 | 29 | 50 | 7 | 86 |
| Jeda, dikeluarkan dari eksperimen | MOT20-02 | 2 | 15 | 23 | 40 |

Validasi menggunakan frame 1.126–1.350 dan 1.876–2.000. Ada jeda dua detik di setiap sisi kedua blok. Seluruh sampel MOT20-01 disimpan untuk pengujian akhir.

**Batas kesimpulan.** Ambang dibuat dari distribusi dua rekaman pada tahap eksplorasi. Ini studi awal dengan dua sudut pengambilan gambar. Sebanyak 1.028 dari 1.065 frame padat berasal dari MOT20-02. Pada data uji, satu kesalahan dari tujuh gambar padat mengubah recall kelas itu sekitar 14,3 poin persentase. Karena itu, laporkan pula jumlah gambar yang benar dan salah.

## Rancangan CNN kelompok

```mermaid
flowchart LR
    A["Gambar RGB<br/>144 × 256"] --> B["Blok 1<br/>16 filter"]
    B --> C["Blok 2<br/>32 filter"]
    C --> D["Blok 3<br/>64 filter"]
    D --> E["Rata-rata<br/>per kanal"]
    E --> F["Dense 32<br/>Dropout 30%"]
    F --> G["Softmax<br/>3 kelas"]
```

Setiap blok memakai **Conv2D 3 × 3** dengan padding *same*, Batch Normalization untuk menstabilkan aktivasi, ReLU, lalu **MaxPooling 2 × 2** dengan langkah 2. Ukuran ditulis sebagai tinggi × lebar × kanal.

| Komponen | Keluaran | Peran dalam studi kasus |
|---|---|---|
| Masukan RGB | 144 × 256 × 3 | Pertahankan rasio gambar 16∶9 dan normalkan nilai piksel. Tutup nomor frame dan nama video agar model tidak mengandalkan tulisan. |
| Blok 1 | 72 × 128 × 16 | Konvolusi mempelajari pola lokal seperti tepi. Max pooling mempertahankan respons terkuat dari tiap area 2 × 2. |
| Blok 2 | 36 × 64 × 32 | Gabungkan pola lokal menjadi bentuk dan tekstur yang lebih kompleks. |
| Blok 3 | 18 × 32 × 64 | Uji apakah pola yang mencakup area lebih luas membantu membedakan kerumunan. |
| Global Average Pooling | 64 nilai | Ringkas setiap kanal dengan nilai rata-rata untuk membatasi jumlah parameter. |
| Dense 32, ReLU, Dropout 30% | 32 nilai | Gabungkan ciri untuk klasifikasi. Dropout menonaktifkan sebagian unit secara acak saat pelatihan untuk mengurangi risiko hafalan. |
| Dense 3, Softmax | 3 skor | Pilih kelas dengan skor tertinggi dari lengang, sedang, dan padat. |

**Eksperimen pembanding.** Model A langsung menerapkan Global Average Pooling setelah blok 2. Model B menambahkan blok 3 seperti diagram. Latih keduanya dari awal dengan data, optimizer, dan aturan penghentian yang sama.

## Modifikasi dari contoh GitHub

Kami mengadaptasi alur [notebook klasifikasi gambar milik anggota](https://github.com/robilprogramer/proyek-klasifikasi-gambar/blob/0baed01e78a40127b72922c35048f962d0944b4f/Template_Submission_Akhir.ipynb) ke [implementasi PyTorch](latih.py). Bagian peringkasan fitur, dense dengan ReLU, dropout 30%, dan pemilihan kelas dipertahankan secara konseptual. Implementasinya ditulis ulang.

| Komponen | Notebook awal | Eksperimen stasiun |
|---|---|---|
| Kasus | Klasifikasi gambar sampah | Tiga tingkat keramaian stasiun |
| Masukan | Gambar 224 × 224 | Frame RGB 144 × 256 dengan nomor dan judul ditutup |
| Ekstraksi ciri | MobileNetV2 pralatih, Keras | CNN dua atau tiga blok, PyTorch, bobot awal acak |
| Klasifikasi | Global Average Pooling, Dense 256, Dropout 30% | Global Average Pooling, Dense 32, Dropout 30%, tiga keluaran |
| Evaluasi | Klasifikasi gambar individual | Pemisahan per video dan blok waktu, macro-F1, kesalahan per kelas |

**Rujukan tugas.** [Dataset di Waskita](https://waskita.amikom.ac.id/mod/resource/view.php?id=16562) dan [contoh program dari dosen](https://waskita.amikom.ac.id/mod/url/view.php?id=16568) memerlukan login. Kelompok perlu memastikan apakah adaptasi notebook anggota dan dataset turunan ini diterima. Jika ada contoh wajib, cocokkan sumber dan dokumentasikan perubahan sebelum pengumpulan.

## Cara menguji

**Data siap pakai setelah kloning.** [Folder data](data/) memuat dua video asli, arsip anotasi, serta 643 gambar PNG yang sudah terhubung dengan [indeks pembagian](data/indeks.csv). Langkah pengunduhan dan ekstraksi ulang bisa dilewati.

Ikuti [panduan instalasi dan pelatihan](PANDUAN.md). Setelah lingkungan siap, jalankan dari PowerShell di folder ini.

```powershell
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe latih.py --cek --device cpu --batch 2
```

**Verifikasi lokal** · Python 3.12 dan PyTorch 2.16 CPU di Windows. Kedua arsitektur berhasil memproses satu batch berisi dua citra latih. Model dua blok memiliki 6.291 parameter dan model tiga blok 25.875 parameter. [Pengujian otomatis](test_cnn.py) juga memeriksa ekspor hasil dengan gambar simulasi.

Mode `--cek` memeriksa satu pembaruan bobot per arsitektur. Pelatihan penuh dijalankan terpisah. Pilih model dengan macro-F1 validasi tertinggi agar semua kelas berbobot sama. Lalu ukur akurasi, macro-F1, precision, recall, dan F1 tiap kelas pada data uji. Baca baris padat pada matriks kebingungan untuk memeriksa berapa gambar yang diprediksi lengang. **Belum ada skor pelatihan penuh yang dilaporkan.**

## Keputusan kelompok

1. **Kesesuaian data.** Apakah dosen menerima dataset turunan yang kami susun sendiri dari sumber publik? Jika tugas mensyaratkan pengambilan gambar mandiri, siapkan rekaman kelompok dengan izin dan gunakan MOT20 sebagai pembanding. Sesuaikan ambang dengan area rekaman baru.
2. **Definisi kelas.** Apakah contoh di sekitar batas 48/49 dan 58/59 cukup mewakili perbedaan yang ingin dipelajari?
3. **Ruang lingkup.** Apakah kelompok sepakat membandingkan dua dan tiga blok CNN, lalu mendemonstrasikan prediksi satu gambar?

### Usulan pembagian kerja

| Anggota | Tanggung jawab | Bahan presentasi |
|---|---|---|
| 1 | Kurasi video dan audit label bersama anggota 2 | Sumber, contoh citra per kelas, dan alasan pemilihan ambang |
| 2 | Pemeriksaan label kedua, praproses, dan pembagian waktu | Distribusi akhir dan bukti pemisahan data |
| 3 | Penelusuran contoh GitHub, modifikasi arsitektur, dan pelatihan | Perbandingan kode, diagram lapisan, dan kurva pelatihan |
| 4 | Evaluasi kedua model dan koordinasi demo | Matriks kebingungan, contoh kesalahan, dan kesimpulan |

## Sumber dan atribusi data

Patrick Dendorfer dkk. (2020), [*MOT20: A benchmark for multi object tracking in crowded scenes*](https://arxiv.org/abs/2003.09003). Aturan perhitungan mengacu pada [tabel 2, 4, dan 5](https://arxiv.org/pdf/2003.09003#page=4).

[Data asli MOTChallenge](https://motchallenge.net/data/MOT20/) mencakup sekuens MOT20-01 dan MOT20-02. Berkas `label_usulan.csv` merupakan hasil agregasi anotasi orang per frame dan penambahan tiga kelas oleh kelompok. Tiga gambar contoh merupakan cuplikan video MOT20-02 yang diekspor ke JPEG. Tabel turunan dan ketiga cuplikan ini dibagikan dengan lisensi [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Video dan anotasi asli disertakan di [folder data beserta ketentuan lisensinya](data/README.md).

[Pratinjau proposal](docs/pratinjau-proposal.png) dan [skrip pembuatan PDF](docs/buat_proposal.py) juga tersedia. Untuk membuat ulang PDF, jalankan skrip dari direktori utama di Windows dengan ReportLab dan font Segoe UI terpasang.
