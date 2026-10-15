"""Asynchronous successive halving (ASHA, Li et al. 2020, Algorithm 2) over a shared state file.

Several worker jobs on different nodes share one study directory on GPFS. All changes to the
state happen under a directory lock (mkdir is atomic on GPFS) and are written atomically
(temporary file + os.replace). Workers hold a lease per trial and refresh a heartbeat file; a
trial whose heartbeat is older than STALE_SECONDS is handed out again from its last checkpoint.

Trial status:
  queued   not started yet (ASHA configurations are released one at a time, fixed runs on demand)
  ready    has work left towards its current goal and is not leased
  running  leased by a worker
  idle     reached its goal (an ASHA rung) and waits for a possible promotion
  finished reached B (top rung)
  failed   failed repeatedly; kept for the record
"""

import csv
import json
import math
import os
import socket
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from . import study as S

STALE_SECONDS = float(os.environ.get("HPO_STALE", 900))
LOCK_STALE_SECONDS = 120
MAX_FAILURES = 3
TOP = S.RUNGS[-1]


class LockTimeout(RuntimeError):
    pass


@contextmanager
def dir_lock(path: Path, timeout: float = 300.0):
    lock = path / ".lock"
    t0 = time.time()
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            try:
                age = time.time() - lock.stat().st_mtime
            except FileNotFoundError:
                continue
            if age > LOCK_STALE_SECONDS:
                # owner died while holding the lock; operations under the lock take < 1 s
                try:
                    os.rename(lock, path / f".lock.stale.{os.getpid()}.{time.time():.0f}")
                except OSError:
                    pass
                continue
            if time.time() - t0 > timeout:
                raise LockTimeout(f"lock {lock} held for more than {timeout} s")
            time.sleep(0.2)
    try:
        (lock / "owner").write_text(f"{socket.gethostname()} {os.getpid()}\n")
        yield
    finally:
        for p in lock.glob("*"):
            p.unlink(missing_ok=True)
        lock.rmdir()


def _write_atomic(fp: Path, text: str):
    tmp = fp.with_name(f".{fp.name}.{socket.gethostname()}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, fp)


class Study:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.state_fp = self.path / "state.json"
        self.hb_dir = self.path / "heartbeats"

    # ---------------------------------------------------------------- state handling
    def ensure_initialized(self):
        self.path.mkdir(parents=True, exist_ok=True)
        self.hb_dir.mkdir(exist_ok=True)
        with dir_lock(self.path):
            if self.state_fp.exists():
                return False
            trials = []
            for t in S.initial_trials():
                t.update(status="queued", goal=None, ckpt=0, ckpt_dir=None, rungs={}, history={},
                         failures=0, lease=None, segments=[])
                trials.append(t)
            state = {
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                "definition": {
                    "U": S.U, "eta": S.ETA, "n_configs": S.N_CONFIGS, "rungs": S.RUNGS,
                    "eval_every": S.EVAL_EVERY, "warmup": S.WARMUP, "decay_end": S.DECAY_END,
                    "min_lr_factor": S.MIN_LR_FACTOR, "sampling_seed": S.SAMPLING_SEED,
                    "paper_warmup": S.PAPER_WARMUP, "objective": S.OBJECTIVE,
                },
                "trials": trials,
            }
            self._save(state)
            return True

    def _load(self) -> dict:
        return json.loads(self.state_fp.read_text())

    def _save(self, state: dict):
        _write_atomic(self.state_fp, json.dumps(state, indent=1))
        self._export(state)

    @contextmanager
    def transaction(self):
        with dir_lock(self.path):
            state = self._load()
            yield state
            self._save(state)

    # ---------------------------------------------------------------- heartbeats
    def heartbeat(self, trial_id: str, lease_id: str):
        (self.hb_dir / f"{trial_id}.{lease_id}").touch()

    def _hb_age(self, trial_id: str, lease_id: str) -> float:
        try:
            return time.time() - (self.hb_dir / f"{trial_id}.{lease_id}").stat().st_mtime
        except FileNotFoundError:
            return math.inf

    def _reclaim_stale(self, state: dict):
        for t in state["trials"]:
            if t["status"] == "running" and self._hb_age(t["id"], t["lease"]["id"]) > STALE_SECONDS:
                t["segments"].append({**t["lease"], "end": _now(), "result": "stale"})
                (self.hb_dir / f"{t['id']}.{t['lease']['id']}").unlink(missing_ok=True)
                t["lease"] = None
                t["status"] = "ready"

    # ---------------------------------------------------------------- scheduling
    @staticmethod
    def rung_index(units: int) -> int | None:
        return S.RUNGS.index(units) if units in S.RUNGS else None

    def _promotion(self, state: dict) -> dict | None:
        pool = [t for t in state["trials"] if t["kind"] == "asha" and t["status"] != "failed"]
        for k in range(len(S.RUNGS) - 2, -1, -1):
            done = [t for t in pool if str(k) in t["rungs"]]
            n_top = len(done) // S.ETA
            if n_top == 0:
                continue
            ranked = sorted(done, key=lambda t: (t["rungs"][str(k)], t["id"]))[:n_top]
            for t in ranked:
                if t["goal"] == S.RUNGS[k] and t["status"] == "idle" and math.isfinite(
                    t["rungs"][str(k)]
                ):
                    return {"trial": t, "goal": S.RUNGS[k + 1], "why": f"promotion rung {k}->{k + 1}"}
        return None

    def _candidates(self, state: dict):
        trials = state["trials"]
        running = [t for t in trials if t["status"] == "running"]
        # 1) unfinished segments (partial work, reclaimed leases), higher goals first
        for t in sorted((t for t in trials if t["status"] == "ready"), key=lambda t: (-t["goal"], t["id"])):
            yield {"trial": t, "goal": t["goal"], "why": "continue"}
        # 2) ASHA promotions, top rung first
        p = self._promotion(state)
        if p:
            yield p
        queued_asha = [t for t in trials if t["status"] == "queued" and t["kind"] == "asha"]
        queued_fixed = [t for t in trials if t["status"] == "queued" and t["kind"] != "asha"]
        running_fixed = sum(t["kind"] != "asha" for t in running)
        # 3) fixed runs take at most half of the running slots while ASHA work exists
        if queued_fixed and running_fixed < math.ceil(len(running) / 2):
            yield {"trial": queued_fixed[0], "goal": TOP, "why": "fixed run"}
        # 4) new ASHA configuration
        if queued_asha:
            yield {"trial": queued_asha[0], "goal": S.RUNGS[0], "why": "new configuration"}
        # 5) remaining fixed runs
        if queued_fixed:
            yield {"trial": queued_fixed[0], "goal": TOP, "why": "fixed run"}

    def acquire(self, worker: str, max_units: int, min_units: int) -> tuple[dict | None, str]:
        """Lease the next piece of work. max_units: what fits into the remaining walltime.
        Returns (trial, "ok") or (None, "no work" | "too short")."""
        reason = "no work"
        with self.transaction() as state:
            self._reclaim_stale(state)
            for c in self._candidates(state):
                t, goal = c["trial"], c["goal"]
                remaining = goal - t["ckpt"]
                seg = min(remaining, (max_units // S.EVAL_EVERY) * S.EVAL_EVERY)
                if seg <= 0 or (seg < remaining and seg < min_units):
                    reason = "too short"
                    continue
                lease_id = uuid.uuid4().hex[:10]
                t["goal"] = goal
                t["status"] = "running"
                t["lease"] = {"id": lease_id, "worker": worker, "start": _now(),
                              "from": t["ckpt"], "to": t["ckpt"] + seg, "why": c["why"]}
                self.heartbeat(t["id"], lease_id)
                return json.loads(json.dumps(t)), "ok"
            return None, reason

    def progress(self, trial_id: str, lease_id: str, units: int, train: float | None = None,
                 val: float | None = None, val_no_dropout: float | None = None,
                 saved: bool = False):
        """Called for every evaluation and again once its checkpoint is on disk. The objective
        is the validation loss without dropout when available, otherwise ARES' validation loss."""
        with self.transaction() as state:
            t = _find(state, trial_id)
            if t["lease"] is None or t["lease"]["id"] != lease_id:
                return False  # lease was reclaimed; the caller must stop
            if val is not None:
                t["history"][str(units)] = [train, val, val_no_dropout]
                obj = val_no_dropout if val_no_dropout is not None else val
                k = self.rung_index(units)
                if k is not None:
                    t["rungs"][str(k)] = obj if math.isfinite(obj) else math.inf
            if saved and units >= t["ckpt"]:
                t["ckpt"] = units
                t["ckpt_dir"] = lease_id  # checkpoints live in runs/<trial>/<lease id>/
            self.heartbeat(trial_id, lease_id)
            return True

    def release(self, trial_id: str, lease_id: str, result: str, diverged: bool = False):
        """End of a segment. result: 'ok' (training process ended normally), 'error', 'stopped'.
        Returns the lease id whose directory holds the trial's current checkpoint."""
        with self.transaction() as state:
            t = _find(state, trial_id)
            if t["lease"] is None or t["lease"]["id"] != lease_id:
                return t["ckpt_dir"]
            self._release(t, lease_id, result, diverged)
            return t["ckpt_dir"]

    def _release(self, t: dict, lease_id: str, result: str, diverged: bool):
        trial_id = t["id"]
        t["segments"].append({**t["lease"], "end": _now(), "result": result,
                              "reached": t["ckpt"]})
        (self.hb_dir / f"{trial_id}.{lease_id}").unlink(missing_ok=True)
        t["lease"] = None
        if diverged:
            # non-finite loss: the configuration ends at its current goal with an infinite loss
            k = self.rung_index(t["goal"])
            if k is not None:
                t["rungs"][str(k)] = math.inf
            t["status"] = "finished" if t["kind"] != "asha" else "idle"
            t["diverged"] = True
            return
        if result == "error":
            t["failures"] += 1
        if t["failures"] >= MAX_FAILURES:
            t["status"] = "failed"
        elif t["ckpt"] >= t["goal"] and str(self.rung_index(t["goal"])) in t["rungs"]:
            t["status"] = "finished" if t["goal"] == TOP else "idle"
        else:
            t["status"] = "ready"

    def summary(self) -> dict:
        state = self._load()
        counts = {}
        for t in state["trials"]:
            counts[t["status"]] = counts.get(t["status"], 0) + 1
        return counts

    def has_running(self) -> bool:
        return any(t["status"] == "running" for t in self._load()["trials"])

    # ---------------------------------------------------------------- exports
    def _export(self, state: dict):
        rows = []
        for t in state["trials"]:
            p = t["params"]
            rows.append({
                "id": t["id"], "kind": t["kind"], "status": t["status"],
                "lr": p["lr"], "weight_decay": p["weight_decay"], "dropout": p["dropout"],
                "tokens_per_step": p["grad_accum"] * S.TOKENS_PER_MICROBATCH,
                "beta2": p["beta2"], "constant_lr": p["constant_lr"],
                "seed": t["seed"], "data_seed": t["data_seed"],
                "ckpt_tokens": t["ckpt"] * S.U,
                **{f"val_rung{k}": t["rungs"].get(str(k), "") for k in range(len(S.RUNGS))},
                "failures": t["failures"], "diverged": t.get("diverged", False),
            })
        tmp = self.path / f".results.csv.{os.getpid()}.tmp"
        with tmp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, self.path / "results.csv")
        # learning curves: one row per evaluation
        tmp = self.path / f".curves.csv.{os.getpid()}.tmp"
        with tmp.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "tokens", "train_loss", "val_loss", "val_loss_no_dropout"])
            for t in state["trials"]:
                for u, h in sorted(t["history"].items(), key=lambda kv: int(kv[0])):
                    w.writerow([t["id"], int(u) * S.U, *h, *[""] * (3 - len(h))])
        os.replace(tmp, self.path / "curves.csv")
        _write_atomic(self.path / "status.txt", _status_text(state))


def _find(state: dict, trial_id: str) -> dict:
    for t in state["trials"]:
        if t["id"] == trial_id:
            return t
    raise KeyError(trial_id)


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _status_text(state: dict) -> str:
    trials = state["trials"]
    lines = [f"Stand {_now()}  (Studie angelegt {state['created']}), Zielgroesse: {S.OBJECTIVE}", ""]
    by = {}
    for t in trials:
        by.setdefault(t["status"], []).append(t["id"])
    lines.append("Status: " + ", ".join(f"{k} {len(v)}" for k, v in sorted(by.items())))
    asha = [t for t in trials if t["kind"] == "asha"]
    for k, r in enumerate(S.RUNGS):
        done = sorted((t for t in asha if str(k) in t["rungs"]), key=lambda t: t["rungs"][str(k)])
        best = ", ".join(f"{t['id']} {t['rungs'][str(k)]:.4f}" for t in done[:3])
        lines.append(f"Stufe {k} ({r * S.U:.2e} Tokens): {len(done)} fertig; beste: {best}")
    lines.append("")
    lines.append("Feste Laeufe:")
    for t in trials:
        if t["kind"] != "asha":
            rv = " ".join(f"{t['rungs'][str(k)]:.4f}" if str(k) in t["rungs"] else "-"
                          for k in range(len(S.RUNGS)))
            lines.append(f"  {t['id']} {t['kind']:9s} seed {t['seed']} {t['status']:8s} "
                         f"{t['ckpt'] * S.U:.2e} Tokens  Stufen: {rv}")
    lines.append("")
    lines.append("Laufend:")
    for t in trials:
        if t["status"] == "running":
            le = t["lease"]
            lines.append(f"  {t['id']} {le['why']}: {le['from']}->{le['to']} U, seit {le['start']}, "
                         f"{le['worker']}, Checkpoint {t['ckpt']} U")
    used = sum(
        (s.get("reached", s["from"]) - s["from"]) for t in trials for s in t["segments"]
    )
    lines.append("")
    lines.append(f"Trainierte Tokens gesamt (abgeschlossene Segmente): {used * S.U:.3e}")
    return "\n".join(lines) + "\n"
