import pickle, random, sys
from pathlib import Path
import torch as th
from safetensors.torch import save_file
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
rng = random.Random(0)
vocab = ["MEDS_BIRTH", "GENDER//F", "GENDER//M", "RACE//A", "RACE//B", "TIMELINE_END", "MEDS_DEATH"] + [f"Q{i}" for i in range(1, 11)] + [f"LAB//{i}" for i in range(40)]
(out / ("vocab_t%d.csv" % len(vocab))).write_text("\n".join(vocab) + "\n")
stoi = {w: i for i, w in enumerate(vocab)}
static = {}
pid = 1000
for shard in range(2):
    toks, times, pids, offs = [], [], [], []
    for p in range(30):
        n = rng.randint(80, 300)
        offs.append(len(toks)); pids.append(pid)
        t0 = 1_500_000_000_000_000 + rng.randint(0, 10**14)
        for j in range(n):
            toks.append(stoi[rng.choice(vocab[7:])]); times.append(t0 + j * 3_600_000_000)
        static[pid] = {"MEDS_BIRTH": {"code": ["MEDS_BIRTH"], "time": [t0 - rng.randint(20, 80) * 365 * 86400 * 10**6]},
                       "GENDER": {"code": [rng.choice(["GENDER//F", "GENDER//M"])], "time": [None]},
                       "RACE": {"code": [rng.choice(["RACE//A", "RACE//B"])], "time": [None]}}
        pid += 1
    save_file({"tokens": th.tensor(toks, dtype=th.int64), "times": th.tensor(times, dtype=th.int64),
               "patient_ids": th.tensor(pids, dtype=th.int64), "patient_offsets": th.tensor(offs, dtype=th.int64)},
              str(out / f"{shard}.safetensors"))
pickle.dump(static, (out / "static_data.pickle").open("wb"))
print("tokens", sum(1 for _ in range(1)), "patients", len(static))
