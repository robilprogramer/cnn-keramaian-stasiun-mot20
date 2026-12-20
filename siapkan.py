"""Siapkan citra dari dua video resmi MOT20. Tidak membutuhkan PyTorch."""
import argparse
import csv
import hashlib
import subprocess
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CLASSES = ("lengang", "sedang", "padat")
VIDEOS = {
    "MOT20-01": (429, "0105c42857c50f73c6ec50d3456f9bb8a04cbe45944bf7bbc3c77dc755feeae8"),
    "MOT20-02": (2782, "84b7a7d240522c82b24078de1c3084561b604f0360cec8a0e48d1b2ac06276de"),
}


def split(video, frame):
    """Frame mulai dari 1. Jeda 50 frame (2 detik) di sisi blok validasi."""
    if video == "MOT20-01":
        return "uji"
    for start, end in [(1126, 1350), (1876, 2000)]:
        if start <= frame <= end:
            return "validasi"
        if start - 50 <= frame <= end + 50:
            return "jeda"
    return "latih"


def samples():
    with (ROOT / "label_usulan.csv").open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    counts = Counter()
    for row in records:
        video, n = row["video"], int(row["frame"])
        counts[video] += 1
        amount = int(row["jumlah_orang"])
        expected = CLASSES[int(amount > 48) + int(amount > 58)]
        if video not in VIDEOS or n != counts[video] or expected != row["label_usulan"]:
            raise ValueError(f"Periksa label {video} frame {n}")
        if (n - 1) % 5 == 0:
            yield dict(row, bagian=split(video, n), gambar=f"{video}/{n:06d}.png")
    if counts != {v: info[0] for v, info in VIDEOS.items()}:
        raise ValueError("Jumlah frame tidak sesuai dengan sumber MOT20.")


def check_file(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Isi {path.name} berbeda dari video acuan. Periksa versi MP4.")


def source(video, folder, download):
    filename = video + "-raw.mp4"
    expected = VIDEOS[video][1]
    for path in (folder / filename, DATA / filename):
        if path.exists():
            check_file(path, expected)
            return path
    if not download:
        raise FileNotFoundError(f"Letakkan {filename} di {folder} atau gunakan --unduh.")
    print("Mengunduh", filename, flush=True)
    with tempfile.TemporaryDirectory(dir=DATA) as temp:
        path = Path(temp) / filename
        urllib.request.urlretrieve("https://motchallenge.net/sequenceVideos/" + filename, path)
        check_file(path, expected)
        return path.rename(DATA / filename)


def prepare(folder, download):
    rows = list(samples())
    DATA.mkdir(exist_ok=True)
    for video in VIDEOS:
        path = source(video, folder, download)
        out = DATA / video
        out.mkdir(exist_ok=True)
        # Tutup nomor dan judul pada video 960 x 540 sebelum pengecilan.
        filters = (r"select=not(mod(n\,5)),drawbox=0:0:155:62:black:t=fill,"
                   "drawbox=0:480:350:60:black:t=fill,scale=256:144:flags=area")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-xerror",
                        "-threads", "2", "-i", str(path), "-vf", filters, "-fps_mode", "vfr",
                        "-threads", "2", "-start_number", "1", "-y",
                        str(out / "s%04d.png")], check=True)
        for row in rows:
            if row["video"] == video:
                index = (int(row["frame"]) - 1) // 5 + 1
                (out / f"s{index:04d}.png").replace(DATA / row["gambar"])
    with (DATA / "indeks.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for group in ("latih", "validasi", "uji", "jeda"):
        counts = Counter(row["label_usulan"] for row in rows if row["bagian"] == group)
        print(group, sum(counts.values()), dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT.parent, help="Lokasi video MP4")
    parser.add_argument("--unduh", action="store_true", help="Unduh video yang belum ada")
    args = parser.parse_args()
    prepare(args.folder, args.unduh)
