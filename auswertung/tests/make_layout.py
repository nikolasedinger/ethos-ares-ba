"""Legt eine Ordnerstruktur wie in vault_res / vault_res_seed an (infer.pbs-Layout), synthetische Daten."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from auswertung.tests.fake_results import population, ares_subset_indices, run, write

root = Path(sys.argv[1]); variant = sys.argv[2] if len(sys.argv) > 2 else "normal"
pop = population()
N = len(pop["z"])
def put(base, task, name, subset, job, model_seed, drop=0):
    idx = ares_subset_indices(N, subset)
    df = run(pop, idx, task, model_seed)
    if drop: df = df[:-drop]
    write(df, base / "inference" / task / f"{name}_subset{subset:g}" / job)
    (base / "logs").mkdir(parents=True, exist_ok=True)
    n = len(idx)
    (base / "logs" / f"infer_{task}_{name}_subset{subset:g}_{job}.log").write_text(
        f"2026-10-22 - INFO - Number of samples: {n:,} ({n/N:.2%}). Full dataset size: {N:,}. Number of repetitions: 100\n")
for task in ("hospital_mortality", "icu_admission"):
    put(root / "res", task, "recent", 0.25, "23703914_hpc_batch", 2)
    put(root / "res", task, "best", 0.25, "23800001_hpc_batch", 1, drop=(250 if variant == "incomplete" and task == "icu_admission" else 0))
    put(root / "res", task, "recent", 0.002, "23574946_hpc_batch", 2)  # Kostenmessung, darf nicht stoeren
    if variant == "twojobs" and task == "hospital_mortality":
        put(root / "res", task, "best", 0.25, "23799999_hpc_batch", 1)
    if variant == "ff2c":
        put(root / "res", task, "verif_t025_best", 0.25, "23900001_hpc_batch", 25)
    for s in (43, 44):
        put(root / "res_seed", task, f"seed_{s}_best", 0.0625, f"2381000{s}_hpc_batch", s)
print("ok", root)
