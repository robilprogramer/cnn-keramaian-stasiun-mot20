"""Bandingkan dua CNN dan uji satu model pilihan. Jalankan siapkan.py lebih dulu."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from siapkan import CLASSES, ROOT, DATA, samples

# Adaptasi klasifikasi milik robilprogramer. Sumber dan perubahan ada di README.
def cnn(blocks):
    layers = []
    channels = 3
    for filters in (16, 32, 64)[:blocks]:
        layers.extend([
            nn.Conv2d(channels, filters, 3, padding=1, bias=False),
            nn.BatchNorm2d(filters), nn.ReLU(), nn.MaxPool2d(2),
        ])
        channels = filters
    # CrossEntropyLoss menerima logits. Softmax diterapkan saat membuat prediksi.
    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Linear(channels, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 3),
    )


class Frames(Dataset):
    def __init__(self, rows, group):
        self.rows = [r for r in rows if r["bagian"] == group]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(DATA / row["gambar"]) as image:
            rgb = np.array(image.convert("RGB"))
        pixels = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
        return pixels, CLASSES.index(row["label_usulan"])


def metrics(matrix):
    # Baris = label acuan, kolom = prediksi.
    tp = matrix.diagonal()
    support = matrix.sum(1)
    predicted = matrix.sum(0)
    precision = tp / predicted.clip(min=1)
    recall = tp / support.clip(min=1)
    f1 = 2 * tp / (support + predicted).clip(min=1)
    return {
        "akurasi": float(tp.sum() / matrix.sum()), "macro_f1": float(f1.mean()),
        "matriks": matrix.tolist(),
        "per_kelas": {k: dict(n=int(support[i]), precision=float(precision[i]),
                              recall=float(recall[i]), f1=float(f1[i]))
                      for i, k in enumerate(CLASSES)},
    }


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    scores, targets = [], []
    for x, y in loader:
        scores.append(model(x.to(device)).softmax(1).cpu().numpy())
        targets.append(y.numpy())
    scores = np.concatenate(scores)
    matrix = np.zeros((3, 3), dtype=int)
    np.add.at(matrix, (np.concatenate(targets), scores.argmax(1)), 1)
    return metrics(matrix), scores


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def train(blocks, args, rows, device, output):
    torch.manual_seed(args.seed)
    loader = DataLoader(Frames(rows, "latih"), batch_size=args.batch, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    valid = DataLoader(Frames(rows, "validasi"), batch_size=args.batch)
    model = cnn(blocks).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    best, history = None, []
    for epoch in range(1, args.epoch + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x.to(device))
            loss = loss_fn(logits, y.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Loss tidak valid.")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
            if args.cek:
                model.eval()
                with torch.inference_mode():
                    probs = model(x.to(device)).softmax(1)
                    torch.testing.assert_close(probs.sum(1), torch.ones(len(x), device=device))
                print(f"OK | {blocks} blok | {len(x)} citra | keluaran {tuple(probs.shape)} "
                      f"| {sum(p.numel() for p in model.parameters())} parameter")
                return
        report, _ = evaluate(model, valid, device)
        score = report["macro_f1"]
        history.append(dict(epoch=epoch, loss=total / len(loader.dataset),
                            f1_validasi=score, akurasi_validasi=report["akurasi"]))
        print(f"{blocks} blok | epoch {epoch} | macro-F1 validasi {score:.3f}", flush=True)
        if best is None or score > best["macro_f1"]:
            best = dict(blok=blocks, epoch=epoch, **report)
            torch.save(model.state_dict(), output / f"cnn{blocks}.pt")
    write_csv(output / f"riwayat{blocks}.csv", history)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--cek", action="store_true", help="Satu batch per model tanpa data uji")
    parser.add_argument("--epoch", type=int, default=20)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "hasil")
    args = parser.parse_args()
    if min(args.batch, args.epoch) < 1:
        parser.error("Batch dan epoch minimal 1.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA tidak tersedia. Periksa driver NVIDIA dan paket PyTorch CUDA.")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.set_num_threads(2)
    print("Perangkat", device, torch.cuda.get_device_name() if device == "cuda" else "")
    if not (DATA / "indeks.csv").is_file():
        parser.error("Jalankan siapkan.py terlebih dahulu.")
    with (DATA / "indeks.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if rows != list(samples()):
        parser.error("Indeks berubah. Jalankan ulang siapkan.py.")
    if not args.cek:
        args.output.mkdir(exist_ok=False, parents=True)
    choices = [train(b, args, rows, device, args.output) for b in [2, 3]]
    if args.cek:
        print("Uji teknis selesai. Tidak ada bobot atau nilai uji yang disimpan.")
        return
    # Jika seri, pilih model yang lebih kecil. Uji hanya pemenang.
    blocks = max(choices, key=lambda r: r["macro_f1"])["blok"]
    model = cnn(blocks)
    model.load_state_dict(torch.load(args.output / f"cnn{blocks}.pt",
                                     map_location="cpu", weights_only=True))
    test = DataLoader(Frames(rows, "uji"), batch_size=args.batch)
    report, scores = evaluate(model.to(device), test, device)
    predictions = []
    for row, probabilities in zip(test.dataset.rows, scores, strict=True):
        predictions.append(dict(**row, prediksi=CLASSES[probabilities.argmax()],
                                **dict(zip(CLASSES, probabilities.tolist()))))
    write_csv(args.output / "prediksi_uji.csv", predictions)
    summary = dict(kelas=CLASSES, perangkat=device, torch=torch.__version__, seed=args.seed,
                   batch=args.batch, epoch=args.epoch, validasi=choices, blok_terpilih=blocks,
                   uji=report)
    (args.output / "evaluasi.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Pilihan {blocks} blok. Macro-F1 uji {report['macro_f1']:.3f}. Lihat {args.output}")


if __name__ == "__main__":
    main()
