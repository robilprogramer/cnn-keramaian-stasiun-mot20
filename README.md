# Klasifikasi tingkat keramaian di area stasiun dengan CNN

**Usulan Tugas 3 · Computer Vision · Kelompok 4 orang**<br>
Batas pengumpulan di LMS **Sabtu, 26 Desember 2026 pukul 00.00**. Target internal Jumat, 25 Desember sore.

> **Pertanyaan kajian**<br>
> Seberapa baik CNN yang dirancang kelompok bisa membedakan kondisi *lengang*, *sedang*, dan *padat* dari satu gambar stasiun? Apakah penambahan satu blok konvolusi membantu mengenali kondisi padat?

**Bahan diskusi** · [Lihat 3.211 label usulan](label_usulan.csv) · [Lihat sumber video MOT20](https://motchallenge.net/data/MOT20/) · [Keputusan kelompok](#keputusan-kelompok)

## Ide dan tujuan

Bayangkan petugas membuka satu gambar dari kamera di aula stasiun. Aplikasi menampilkan satu dari tiga tingkat keramaian beserta skor tiap kelas. Contohnya, frame 1.927 dari MOT20-02 memuat 101 orang menurut anotasi. Label acuannya **padat**. Saat diuji, CNN hanya menerima gambar dan harus menentukan kelasnya sendiri.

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

**Status saat ini.** Tabel label awal sudah tersedia. Pemilihan gambar akhir, validasi manual, modifikasi program, dan pelatihan masih berupa rencana.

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

Setiap blok memakai **Conv2D 3 × 3** dengan padding *same*, aktivasi ReLU, lalu **MaxPooling 2 × 2** dengan langkah 2. Ukuran ditulis sebagai tinggi × lebar × kanal.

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

## Rencana pengujian

- **Kurangi gambar berulang.** Ambil satu dari setiap lima frame, mulai dari frame pertama setiap video. Hitungan awal menghasilkan 643 calon gambar, terdiri dari 213 lengang, 218 sedang, dan 212 padat. Jumlah akhir dapat berkurang setelah pemeriksaan.
- **Pisahkan berdasarkan waktu.** Tempatkan setiap potongan waktu utuh ke data latih, validasi, atau uji. Sisakan jeda di batas potongan dan periksa keterwakilan kelas. Hindari mengacak frame berdekatan ke bagian berbeda. Terapkan augmentasi hanya pada data latih.
- **Periksa ambang.** Ambang awal berasal dari peninjauan seluruh data. Jika kelompok ingin menaksir ulang batas kelas untuk eksperimen, gunakan data latih saja lalu tetapkan batas yang sama untuk validasi dan uji. Laporkan perubahan jumlah per kelas.
- **Bandingkan secara adil.** Pilih model menggunakan macro-F1 validasi agar ketiga kelas berbobot sama. Pada data uji, laporkan akurasi, macro-F1, recall kelas padat, dan matriks kebingungan. Tampilkan contoh salah prediksi di sekitar ambang.
- **Periksa pengaruh kamera.** Sebanyak 1.028 dari 1.065 frame padat berasal dari MOT20-02. Laporkan hasil per video beserta jumlah sampel. Sebagai uji tambahan, latih pada satu video dan uji pada video lain. Kedua video pendek ini membatasi kesimpulan tentang stasiun lain.

## Modifikasi contoh GitHub dari dosen

[Tautan dataset di Waskita](https://waskita.amikom.ac.id/mod/resource/view.php?id=16562) dan [tautan program contoh](https://waskita.amikom.ac.id/mod/url/view.php?id=16568) memerlukan login. Isi contoh belum diverifikasi. Saat kelompok membuka materi, catat URL GitHub asli, versi, penulis, dan lisensi. Pertahankan atribusi lalu dokumentasikan perubahan berikut dengan cuplikan sebelum dan sesudah.

| Bagian yang diperiksa | Usulan perubahan |
|---|---|
| Pembacaan dataset | Pasangkan gambar MOT20 dengan label CSV dan pisahkan sampel menurut waktu. |
| Arsitektur | Terapkan dua variasi jumlah blok serta keluaran Softmax tiga kelas. |
| Evaluasi | Tambahkan metrik per kelas dan analisis kesalahan berdasarkan video. |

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

[Data asli MOTChallenge](https://motchallenge.net/data/MOT20/) mencakup sekuens MOT20-01 dan MOT20-02. Berkas `label_usulan.csv` merupakan hasil agregasi anotasi orang per frame dan penambahan tiga kelas oleh kelompok. Tabel turunan ini dibagikan dengan lisensi [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Video dan anotasi mentah tersedia melalui sumber aslinya.
