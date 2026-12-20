"""Uji struktur data dan CNN. Jalankan dengan python -m unittest -v."""
import unittest
from collections import Counter
from PIL import Image
import numpy as np
import torch

from latih import cnn, metrics
from siapkan import CLASSES, ROOT, samples, split


class TestCNN(unittest.TestCase):
    def test_galeri(self):
        import csv
        with (ROOT / "label_usulan.csv").open(encoding="utf-8-sig") as f:
            rows = {int(r["frame"]): r for r in csv.DictReader(f) if r["video"] == "MOT20-02"}
        for label, n, count in zip(CLASSES, [2767, 867, 1927], [33, 54, 101]):
            self.assertEqual(rows[n]["label_usulan"], label)
            self.assertEqual(int(rows[n]["jumlah_orang"]), count)
            with Image.open(ROOT / "contoh" / f"{label}.jpg") as image:
                self.assertEqual(image.size, (960, 540))
                image.verify()

    def test_indeks(self):
        rows = list(samples())
        self.assertEqual(len({r["gambar"] for r in rows}), 643)
        for group, expected in [("latih", [164, 126, 157]), ("validasi", [18, 27, 25]),
                                ("uji", [29, 50, 7]), ("jeda", [2, 15, 23])]:
            counts = Counter(r["label_usulan"] for r in rows if r["bagian"] == group)
            self.assertEqual([counts[k] for k in CLASSES], expected)

    def test_pemisahan_waktu(self):
        rows = list(samples())
        for row in rows:
            self.assertEqual(row["video"] == "MOT20-01", row["bagian"] == "uji")
            if row["bagian"] == "validasi":
                frame = int(row["frame"])
                for n in range(frame - 50, frame + 51):
                    self.assertNotEqual(split(row["video"], n), "latih")

    def test_dua_arsitektur(self):
        torch.set_num_threads(2)
        with torch.inference_mode():
            for blocks in [2, 3]:
                model = cnn(blocks).eval()
                self.assertEqual(model(torch.zeros(1, 3, 144, 256)).shape, (1, 3))
                self.assertEqual(sum(isinstance(m, torch.nn.Conv2d) for m in model), blocks)

    def test_metrik(self):
        result = metrics(np.array([[2, 0, 0], [0, 1, 0], [1, 0, 1]]))
        self.assertAlmostEqual(result["akurasi"], 0.8)
        self.assertAlmostEqual(result["per_kelas"]["padat"]["recall"], 0.5)
        self.assertAlmostEqual(result["macro_f1"], (0.8 + 1 + 2/3) / 3)

    def test_alur_simulasi(self):
        """Verifikasi ekspor lengkap tanpa membuka gambar uji asli."""
        import csv
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import latih

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            rows = []
            for group in ("latih", "validasi", "uji"):
                for i, label in enumerate(CLASSES):
                    name = f"{group}-{i}.png"
                    Image.new("RGB", (32, 32), (40 * i, 70, 50)).save(folder / name)
                    rows.append(dict(gambar=name, bagian=group, label_usulan=label))
            latih.write_csv(folder / "indeks.csv", rows)
            output = folder / "hasil"
            args = ["latih.py", "--epoch", "1", "--batch", "3", "--device", "cpu",
                    "--output", str(output)]
            with patch.object(latih, "DATA", folder), patch.object(latih, "samples", return_value=rows), \
                    patch("sys.argv", args), patch("builtins.print"):
                latih.main()
            report = json.loads((output / "evaluasi.json").read_text(encoding="utf-8"))
            self.assertEqual(len(report["validasi"]), 2)
            self.assertEqual(np.sum(report["uji"]["matriks"]), 3)
            with (output / "prediksi_uji.csv").open(encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 3)
