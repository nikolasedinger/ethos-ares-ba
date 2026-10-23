"""Validierungsverlust ohne Dropout fuer fertige Checkpoints (FF2, Vergleich mit den Verifikationslaeufen).

Der ARES-Trainingscode misst den Validierungsverlust mit aktivem Dropout (kein model.eval()). Die HPO und die
Verifikationslaeufe loggen zusaetzlich den Verlust ohne Dropout (Patch eval_mode_loss). Fuer Laeufe ohne diesen
Patch (Baseline, Seed-Laeufe) rechnet dieses Skript den Wert nachtraeglich auf genau denselben Validierungsfenstern:

  - Validierungsteil wie im Training: TimelineDataset(...).train_test_split(val_size), letzte 6 Mio. Positionen,
  - Fenster wie im Training: je Rang ein DistributedSampler (Startwert 0, Epoche 0, gemischt), je Rang
    ceil(eval_iters / GPUs) Batches (--world-size = GPU-Zahl des Trainingslaufs). Die gemischte Reihenfolge haengt
    nicht von der GPU-Zahl ab; ist eval_iters durch die GPU-Zahl teilbar (voll: 92, also 1, 2 und 4 GPUs), sind es
    dieselben Fenster.
  - Verlust = Mittel der Batch-Verluste (wie ethos.train.metrics.estimate_loss), bf16-Autocast.

Pruefung: Fuer HPO-Checkpoints mit geloggtem Verlust ohne Dropout (z. B. t025 bei B) muss derselbe Wert bis auf
Rundung/Kernel-Rauschen (~1e-4) herauskommen. Ausgabe nur Aggregate (ein Wert je Checkpoint).

Aufruf (im Container, 1 GPU):
  python -m auswertung.val_ohne_dropout --data /tok/tokenized_datasets/mimic_ed/train \
      --ckpt baseline_best=/models/baseline_code/best_model.pt --ckpt ...
"""

import argparse
import glob
import time

import torch as th
from torch.utils.data import DataLoader, DistributedSampler

from ethos.datasets import TimelineDataset
from ethos.utils import load_model_checkpoint, setup_torch


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@th.inference_mode()
def mean_loss(model, batches, ctx, device) -> float:
    losses = []
    for x, y in batches:
        with ctx:
            out = model(input_ids=x.to(device, non_blocking=True), labels=y.to(device, non_blocking=True))
        losses.append(out.loss.item())
    return sum(losses) / len(losses)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", action="append", default=[], help="NAME=PFAD (Glob erlaubt, muss genau 1 Datei treffen)")
    ap.add_argument("--val-size", type=float, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-positions", type=int, default=2048)
    ap.add_argument("--dropout-samples", type=int, default=1,
                    help="zusaetzlich so viele Messungen MIT Dropout (zum Vergleich mit dem Trainingslog)")
    ap.add_argument("--world-size", type=int, default=4,
                    help="GPU-Zahl des Trainingslaufs (Baseline, Seeds, Verifikation: 4; HPO-Versuche: 1)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", help="wie im Training (ARES: bfloat16)")
    a = ap.parse_args(argv)

    device = a.device
    ctx = setup_torch(device, a.dtype, 42)
    th.set_float32_matmul_precision("high")

    ds = TimelineDataset(a.data, n_positions=a.n_positions, is_encoder_decoder=False)
    _, val = ds.train_test_split(a.val_size)
    eval_iters = len(val) // (a.batch_size * a.n_positions) + 1
    # Wie im Training: je Rang ein DistributedSampler (Startwert 0, Epoche 0), je Rang ceil(eval_iters / GPUs)
    # Batches; der Trainingslog mittelt die Rang-Mittel, bei gleicher Batchzahl je Rang = Mittel aller Batches.
    t0 = time.time()
    per_rank = -(-eval_iters // a.world_size)
    batches = []
    for r in range(a.world_size):
        sampler = DistributedSampler(val, num_replicas=a.world_size, rank=r)
        loader = DataLoader(val, batch_size=a.batch_size, sampler=sampler)
        batches += [b for _, b in zip(range(per_rank), loader)]
    log(f"Validierung: {len(val):,} Fenster, eval_iters {eval_iters}, {a.world_size} GPU(s) im Training, "
        f"{len(batches)} Batches geladen ({time.time() - t0:.0f} s)")

    print("name\titer\tval_log_mit_dropout\tval_ohne_dropout\tval_mit_dropout_neu")
    for item in a.ckpt:
        name, pattern = item.split("=", 1)
        hits = sorted(glob.glob(pattern))
        if len(hits) != 1:
            print(f"{name}\t-\t-\t-\t-\t({len(hits)} Treffer fuer {pattern})", flush=True)
            continue
        model, ck = load_model_checkpoint(hits[0], map_location=device)
        model.to(device)
        model.eval()
        no_do = mean_loss(model, batches, ctx, device)
        model.train()
        with_do = [mean_loss(model, batches, ctx, device) for _ in range(a.dropout_samples)]
        logged = ck.get("best_val_loss")
        print(f"{name}\t{ck.get('iter_num')}\t{float(logged):.4f}\t{no_do:.4f}\t"
              + ",".join(f"{v:.4f}" for v in with_do), flush=True)
        del model
        th.cuda.empty_cache()


if __name__ == "__main__":
    main()
