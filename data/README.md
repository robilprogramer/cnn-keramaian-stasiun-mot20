# Dataset keramaian stasiun

Setelah mengunduh atau mengkloning repositori ini, Anda bisa langsung memakai [indeks gambar](indeks.csv) untuk [menjalankan CNN](../PANDUAN.md). Seluruh data yang dipakai dalam eksperimen sudah ada di sini.

| Isi | Kegunaan |
|---|---|
| [MOT20-01](MOT20-01/) dan [MOT20-02](MOT20-02/) | 86 dan 557 gambar PNG berukuran 256 × 144 piksel. |
| [Indeks 643 gambar](indeks.csv) | Kolom `gambar` merujuk ke jalur relatif dari folder ini. Bagian latih berisi 447, validasi 70, uji 86, dan jeda 40 gambar. |
| [Label 3.211 frame](../label_usulan.csv) | Hasil perhitungan orang dan kelas sebelum memilih satu dari lima frame. |
| [Video 01](MOT20-01-raw.mp4) dan [video 02](MOT20-02-raw.mp4) | MP4 asli versi 960 × 540 piksel, 25 frame per detik. |
| [Anotasi 01](MOT20Labels/train/MOT20-01/) dan [anotasi 02](MOT20Labels/train/MOT20-02/) | Setiap folder berisi `gt/gt.txt` dan `seqinfo.ini`. Koordinat kotak pada anotasi mengacu ke 1920 × 1080 piksel. |
| [Arsip MOT20Labels](MOT20Labels.zip) | ZIP anotasi resmi yang diunduh, termasuk sekuens lain di luar eksperimen. Proyek hanya memakai dua video di atas. |

## Bagaimana gambar dan label dibuat

Kelompok menghitung jumlah anotasi kategori 1 (pejalan kaki) dan 7 (orang diam) pada setiap frame. Sampai 48 orang diberi label lengang, 49–58 sedang, dan mulai 59 padat. Batas ini bersifat relatif terhadap kedua video.

[Program penyiapan](../siapkan.py) membaca video dan label, mengambil frame 1, 6, 11 dan seterusnya, menutup teks nomor frame dan nama video, lalu memperkecil gambar. Nama PNG menyimpan nomor frame asli. Misalnya, [000001.png](MOT20-01/000001.png) adalah frame pertama MOT20-01. Gambar jeda disimpan untuk audit dan dikecualikan dari pelatihan, validasi, serta pengujian.

## Sumber dan lisensi

Patrick Dendorfer dkk. (2020), [MOT20: A benchmark for multi object tracking in crowded scenes](https://arxiv.org/abs/2003.09003), [MOTChallenge](https://motchallenge.net/data/MOT20/). Sumber asli tersedia untuk [MP4 01](https://motchallenge.net/sequenceVideos/MOT20-01-raw.mp4) dan [MP4 02](https://motchallenge.net/sequenceVideos/MOT20-02-raw.mp4) serta melalui bagian *Downloads* pada halaman MOT20.

Video, anotasi, cuplikan, dan data turunan dibagikan dengan [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Cantumkan atribusi, gunakan untuk tujuan nonkomersial, dan bagikan adaptasi data dengan lisensi yang sama. MP4, ZIP, dan anotasi hasil ekstraksi dipertahankan tanpa perubahan. Transformasi gambar dan label dijelaskan di atas.
