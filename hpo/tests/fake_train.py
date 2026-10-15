"""Stand-in for `torchrun ... ethos_train` in sandbox tests: same arguments, same log lines."""
import json
import math
import os
import random
import sys
import time
from pathlib import Path

a = dict(x.split("=", 1) for x in sys.argv[1:])
out = Path(a["out_dir"])
it0 = 0
if a["resume"] == "true":
    fp = out / "recent_model.pt"
    if not fp.exists():
        print("FileNotFoundError: recent_model.pt", file=sys.stderr)
        sys.exit(1)
    it0 = json.loads(fp.read_text())["iter_num"]
E, M = int(a["eval_interval"]), int(a["max_iters"])
tps = int(a["gradient_accumulation_steps"]) * 32 * 2048
lr, wd, do = float(a["lr"]), float(a["weight_decay"]), float(a["dropout"])
unit_s = float(os.environ.get("FAKE_UNIT_SECONDS", "0.001"))
time.sleep(float(os.environ.get("FAKE_STARTUP", "0.2")))
crash = os.environ.get("FAKE_CRASH", "")  # "<trial dir name>:<iter>"
for it in range(it0, M + 1, E):
    T = it * tps
    base = 0.86 + 7.7 * (T / 1e8 + 1) ** -0.6
    pen = 0.02 * (math.log10(lr) - math.log10(7e-4)) ** 2 + 0.05 * (do - 0.2) ** 2 * min(1, T / 3e10)
    pen += 0.003 * (math.log10(wd) + 1.5) ** 2
    rnd = random.Random(f"{a['seed']}-{a['data_seed']}-{it}-{lr}")
    val = base + pen + rnd.gauss(0, 3e-4)
    if lr > 2.5e-3 and tps == 2**18 and T > 2e9:
        val = float("nan")
    print(f"2026-10-14 12:00:00.000 | INFO | ethos.train.run_training:main:233 - step {it}: "
          f"train loss {val - 0.03:.4f}, val loss {val:.4f}", file=sys.stderr, flush=True)
    if a.get("eval_mode_loss") == "true":
        print(f"2026-10-14 12:00:00.000 | INFO | ethos.train.run_training:main:250 - step {it}: "
              f"val loss without dropout {val - 0.02 * do:.4f}", file=sys.stderr, flush=True)
    if crash and crash == f"{out.parent.name}:{it}":
        print("RuntimeError: simulated crash", file=sys.stderr, flush=True)
        sys.exit(1)
    if it > 0:
        tmp = out / "recent_model.pt.tmp"
        tmp.write_text(json.dumps({"iter_num": it}))
        os.replace(tmp, out / "recent_model.pt")
        print("2026-10-14 12:00:00.000 | INFO | ethos.train.run_training:main:253 - Saved the most "
              "recent model.", file=sys.stderr, flush=True)
    if it < M:
        time.sleep(E / (2**21 / tps) * unit_s)
