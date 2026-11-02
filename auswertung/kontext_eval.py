"""Vergleich verschiedener Kontextlaengen auf denselben Zielpositionen (FF2 a, Kontextlaenge).

Festlegung: docs/festlegungen_ff1_ff2.md, Ergaenzung vom 02.11.2026 (Kontextlaenge).

Warum ein eigenes Skript: Der im Training geloggte Validierungsverlust mittelt ueber alle Positionen eines Fensters
der Laenge n_positions. Positionen am Fensteranfang haben wenig Kontext; der mittlere verfuegbare Kontext je Position
haengt also von n_positions ab, und die Validierungsfenster sind je Kontextlaenge andere. Die geloggten Werte sind
zwischen Kontextlaengen daher nicht vergleichbar.

Hier bekommt jedes Modell exakt dieselben Zieltokens:
  - Zielbereich: alle Tokens im Validierungsteil, die fuer KEINES der Modelle Trainingsziel waren. Die Grenze
    zwischen Training und Validierung haengt von der Fensterlaenge ab (TimelineDataset.train_test_split): das letzte
    Trainingsfenster sagt Tokens bis Index b_L = N - ts_L - R voraus (N Tokens gesamt, ts_L = Timeline-Laenge des
    Fensters, R = val_size * 1e6). Gemeinsamer Zielbereich: ab max_L(b_L) + 1 bis N - 1.
  - Der Zielbereich wird in Bloecke zu --block Tokens geteilt. Fuer jeden Block und jedes Modell gibt es genau ein
    Fenster, das mit dem Block endet und die volle Fensterlaenge des Modells nutzt. Das Fenster wird mit dem
    Datensatz des Trainings gebaut (TimelineDataset.__getitem__, also Patientenkontext am Fensteranfang wie im
    Training); gewertet werden nur die letzten --block Positionen. Jedes Ziel sieht damit zwischen ts_L - block + 1
    und ts_L vorangehende Tokens.
  - Verlust ohne Dropout (model.eval()), Mittel der Kreuzentropie ueber alle Zieltokens, bf16-Autocast wie im Training.
  - Zusaetzlich nach Laenge der eigenen Patientenhistorie des Ziels (Tokens seit Beginn der Timeline des Patienten),
    weil laengerer Kontext fuer Ziele mit kurzer Historie vor allem Tokens anderer Patienten bringt.

Ausgabe nur Aggregate (Mittelwerte und Anzahlen je Modell und Gruppe), keine Werte je Token oder Patient.

Aufruf (im Container, 1 GPU):
  python -m auswertung.kontext_eval --data /tok/tokenized_datasets/mimic_ed/train \
      --ckpt ctx2048=/scratch/runs/voll_t081/best_model.pt --ckpt ctx1024=... --ckpt ctx4096=... --out ergebnis.json
"""

import argparse
import json
import math
import time

import torch as th
import torch.nn.functional as F

from ethos.datasets import TimelineDataset
from ethos.utils import load_model_checkpoint, setup_torch

HIST_EDGES = [0, 512, 1024, 2048, 4096]  # Gruppen der eigenen Patientenhistorie: [0,512), ..., [4096, inf)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def hist_group(h: th.Tensor) -> th.Tensor:
    edges = th.tensor(HIST_EDGES[1:], dtype=h.dtype)
    return th.bucketize(h, edges, right=True)


def per_token_loss(model, x: th.Tensor, n_last: int) -> th.Tensor:
    """Kreuzentropie je Position fuer die letzten n_last Positionen (Logits von Position i sagen Token i+1 voraus).

    Gleiche Rechnung wie GPT2LMNoBiasModel.forward, nur ohne Mittelung; geprueft gegen forward() im ersten Batch.
    """
    tr = model.transformer
    t = x.size(1)
    h = tr.drop(tr.wte(x) + tr.wpe(model.pos[:t]))
    for block in tr.h:
        h = block(h)
    h = tr.ln_f(h[:, -n_last:, :])
    return model.lm_head(h)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", action="append", default=[], help="NAME=PFAD")
    ap.add_argument("--val-size", type=float, default=6)
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-blocks", type=int, default=0, help="nur zum Testen: Zahl der Bloecke begrenzen")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)

    ctx = setup_torch(a.device, a.dtype, 42)
    th.set_float32_matmul_precision("high")
    R = int(a.val_size * 1e6) if a.val_size >= 1 else None

    # Modelle und Datensaetze je Kontextlaenge
    runs = []
    for item in a.ckpt:
        name, path = item.split("=", 1)
        model, ck = load_model_checkpoint(path, map_location="cpu")
        L = model.config.n_positions
        ds = TimelineDataset(a.data, n_positions=L, is_encoder_decoder=False)
        N = len(ds.tokens)
        r = R if R is not None else int(a.val_size * len(ds))
        b = N - ds.timeline_size - r  # letzter Index, der Trainingsziel war
        n_params = sum(p.numel() for p in model.parameters())
        runs.append(dict(name=name, model=model, L=L, ds=ds, N=N, b=b, iter=ck.get("iter_num"),
                         n_params=n_params))
        log(f"{name}: n_positions {L}, Timeline je Fenster {ds.timeline_size}, Patientenkontext "
            f"{ds.context_size}, Checkpoint Iteration {ck.get('iter_num')}, Parameter {n_params:,}, "
            f"Trainingsziele bis Index {b:,}")
    if not runs:
        raise SystemExit("keine Checkpoints angegeben")
    if len({r["N"] for r in runs}) != 1:
        raise SystemExit("Datensaetze unterschiedlich lang")
    N = runs[0]["N"]
    first = max(r["b"] for r in runs) + 1
    K = (N - first) // a.block
    if a.max_blocks:
        K = min(K, a.max_blocks)
    ends = first + a.block * th.arange(1, K + 1)  # exklusives Ende je Block
    log(f"Zielbereich ab Index {first:,}, {K:,} Bloecke zu {a.block} = {K * a.block:,} Zieltokens "
        f"(gemeinsamer Validierungsteil {N - first:,} Tokens)")

    # eigene Patientenhistorie je Ziel und Gruppe (fuer alle Modelle gleich)
    offsets = runs[0]["ds"].patient_offsets
    targets = (ends[:, None] - a.block + th.arange(a.block)[None, :]).reshape(-1)
    pt_start = offsets[th.searchsorted(offsets, targets, right=True) - 1]
    groups = hist_group(targets - pt_start).reshape(K, a.block)
    n_groups = len(HIST_EDGES)
    group_counts = th.bincount(groups.reshape(-1), minlength=n_groups)
    log("Zieltokens je Gruppe der eigenen Historie: "
        + ", ".join(f"{lab} {int(c):,}" for lab, c in zip(group_labels(), group_counts)))

    results = []
    for r in runs:
        model, ds, ts = r["model"].to(a.device), r["ds"], r["ds"].timeline_size
        model.eval()
        loss_sum = th.zeros(n_groups, dtype=th.float64)
        t0 = time.time()
        checked = False
        with th.inference_mode():
            for i0 in range(0, K, a.batch_size):
                xs, ys = [], []
                for k in range(i0, min(i0 + a.batch_size, K)):
                    e = int(ends[k])
                    s = e - 1 - ts  # Fenster: timeline = tokens[s : s + ts + 1], Ziele tokens[s+1 .. e-1]
                    x, y = ds[s]
                    if not th.equal(y[-a.block:], ds.tokens[e - a.block:e].to(y.dtype)):
                        raise SystemExit(f"Fensterkonstruktion falsch bei Block {k}")
                    xs.append(x)
                    ys.append(y[-a.block:])
                x = th.stack(xs).to(a.device)
                y = th.stack(ys).to(a.device)
                with ctx:
                    logits = per_token_loss(model, x, a.block)
                ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1),
                                     reduction="none").reshape(y.shape)
                if not checked:
                    # Gegenprobe gegen das Original-forward (Mittel ueber dieselben Ziele)
                    lab = th.full_like(x, -100)
                    lab[:, -a.block:] = y
                    with ctx:
                        ref = model(input_ids=x, labels=lab).loss.item()
                    diff = abs(ref - ce.mean().item())
                    log(f"{r['name']}: Gegenprobe forward() {ref:.5f} gegen eigene Rechnung {ce.mean().item():.5f}")
                    if diff > 2e-3:
                        raise SystemExit("Gegenprobe gegen forward() fehlgeschlagen")
                    checked = True
                g = groups[i0:i0 + len(xs)].to(a.device).reshape(-1)
                loss_sum += th.bincount(g, weights=ce.reshape(-1).double(), minlength=n_groups).cpu()
        model.to("cpu")
        total = loss_sum.sum().item() / (K * a.block)
        per_group = [(loss_sum[j].item() / group_counts[j].item()) if group_counts[j] else math.nan
                     for j in range(n_groups)]
        log(f"{r['name']}: fertig in {time.time() - t0:.0f} s")
        results.append(dict(name=r["name"], n_positions=r["L"], timeline_je_fenster=ts, iter=r["iter"],
                            parameter=r["n_params"], verlust=total,
                            verlust_je_historie=dict(zip(group_labels(), per_group))))

    print("\nVerlust ohne Dropout auf denselben Zieltokens")
    print("name\tn_positions\titer\tgesamt\t" + "\t".join(group_labels()))
    for res in results:
        print(f"{res['name']}\t{res['n_positions']}\t{res['iter']}\t{res['verlust']:.4f}\t"
              + "\t".join(f"{v:.4f}" for v in res["verlust_je_historie"].values()))
    print("Zieltokens\t\t\t" + f"{K * a.block}\t" + "\t".join(str(int(c)) for c in group_counts))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(dict(zielbereich_ab=first, bloecke=K, block=a.block,
                           zieltokens_je_historie=dict(zip(group_labels(), [int(c) for c in group_counts])),
                           ergebnisse=results), fh, indent=1)


def group_labels():
    labs = [f"[{lo},{hi})" for lo, hi in zip(HIST_EDGES[:-1], HIST_EDGES[1:])]
    return labs + [f">={HIST_EDGES[-1]}"]


if __name__ == "__main__":
    main()
