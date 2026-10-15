"""HPO worker: runs inside the Apptainer container of a GPU job, one slot (thread) per GPU.

Each slot repeatedly leases a piece of work from the study (hpo/asha.py), trains it with
`torchrun ... ethos_train` on its own GPU until the segment target, reports every evaluation and
releases the lease. Segments are sized so that they end before the job's walltime; a trial that
does not fit is continued later from its checkpoint by any worker.

Usage (see hpc/pbs/hpo_worker.pbs):
  python -m hpo.worker --study DIR --runs DIR --data DIR --walltime-end EPOCH [--gpus UUID,...]
"""

import argparse
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import study as S
from .asha import Study

STEP_RE = re.compile(r"step (\d+): train loss (\S+), val loss (\S+)")
NODROP_RE = re.compile(r"step (\d+): val loss without dropout (\S+)")
SAVED_RE = re.compile(r"Saved the most recent model")
_env = os.environ.get
MARGIN = float(_env("HPO_MARGIN", 900))  # seconds kept free before the walltime ends
DEFAULT_TPS = float(_env("HPO_TPS", 3.5e5))  # tokens/s per A100 before the first measurement
DEFAULT_STARTUP = float(_env("HPO_STARTUP", 360))  # s from launch to the first training step
MIN_SEGMENT = 3 * S.EVAL_EVERY  # do not start pieces shorter than ~25 min unless that finishes
IDLE_POLL = float(_env("HPO_IDLE_POLL", 120))
IDLE_MAX = float(_env("HPO_IDLE_MAX", 1800))
HEARTBEAT = float(_env("HPO_HEARTBEAT", 60))

STOP = threading.Event()


def log(msg: str):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _float(x: str) -> float:
    try:
        return float(x.rstrip(","))
    except ValueError:
        return math.nan


class Slot(threading.Thread):
    def __init__(self, idx: int, gpu: str, args, study: Study):
        super().__init__(name=f"slot{idx}", daemon=True)
        self.idx, self.gpu, self.args, self.study = idx, gpu, args, study
        self.tps = DEFAULT_TPS
        self.startup = DEFAULT_STARTUP
        self.worker = f"{socket.gethostname()}/{os.environ.get('PBS_JOBID', 'manuell')}/gpu{idx}"
        self.done_units = 0
        self.segments = 0
        self.consecutive_errors = 0
        self.proc = None

    # ------------------------------------------------------------------ main loop
    def run(self):
        idle_since = None
        while not STOP.is_set():
            left = self.args.walltime_end - time.time() - MARGIN - self.startup
            max_units = int(left * self.tps / S.U)
            if max_units < S.EVAL_EVERY:
                log(f"{self.name}: Walltime reicht fuer kein weiteres Segment, Ende")
                return
            job, reason = self.study.acquire(self.worker, max_units, MIN_SEGMENT)
            if job is None and reason == "too short":
                log(f"{self.name}: Restlaufzeit reicht fuer kein verfuegbares Segment, Ende")
                return
            if job is None:
                if not self.study.has_running() and not self._queued_or_ready():
                    log(f"{self.name}: keine Arbeit mehr in der Studie, Ende")
                    return
                idle_since = idle_since or time.time()
                if time.time() - idle_since > IDLE_MAX:
                    log(f"{self.name}: seit {IDLE_MAX // 60} min keine Arbeit verfuegbar, Ende")
                    return
                STOP.wait(IDLE_POLL)
                continue
            idle_since = None
            self.run_segment(job)
            if self.consecutive_errors >= 2:
                log(f"{self.name}: zwei Fehler in Folge, Slot beendet (GPU oder Knoten pruefen)")
                return

    def _queued_or_ready(self) -> bool:
        s = self.study.summary()
        return any(s.get(k, 0) for k in ("queued", "ready"))

    # ------------------------------------------------------------------ one segment
    def run_segment(self, job: dict):
        tid, lease = job["id"], job["lease"]
        lid, start_u, target_u = lease["id"], lease["from"], lease["to"]
        # Each lease trains in its own directory, starting from a copy of the last checkpoint.
        # A process that lost its lease (e.g. after a long hang) can then never overwrite the
        # checkpoint another worker continues from.
        tdir = Path(self.args.runs) / tid / lid
        tdir.mkdir(parents=True, exist_ok=True)
        if start_u > 0:
            src = Path(self.args.runs) / tid / str(job["ckpt_dir"]) / "recent_model.pt"
            if not src.exists():
                log(f"{self.name}: {tid} soll ab {start_u} U fortsetzen, aber {src} fehlt")
                self.study.release(tid, lid, "error")
                self.consecutive_errors += 1
                return
            shutil.copy2(src, tdir / "recent_model.pt")
        cmd = self._command(job, tdir, target_u, resume=start_u > 0, lease_id=lid)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=self.gpu,
                   OMP_NUM_THREADS=str(self.args.threads))
        logdir = Path(self.args.runs) / tid / "logs"
        logdir.mkdir(exist_ok=True)
        seglog = logdir / f"segment_{start_u:05d}-{target_u:05d}_{lid}.log"
        log(f"{self.name}: {tid} ({job['kind']}, {lease['why']}) {start_u} -> {target_u} U "
            f"auf GPU {self.gpu[-8:]}, Log {seglog.name}")

        t_launch = time.time()
        first = last = None  # (time, units) of the first and last evaluation in this segment
        pending = None
        diverged = lost = False
        hb_stop = threading.Event()

        def beat():
            while not hb_stop.wait(HEARTBEAT):
                self.study.heartbeat(tid, lid)

        hb = threading.Thread(target=beat, daemon=True)
        hb.start()
        f_iter = S.iters_per_unit(job["params"]["grad_accum"])
        with seglog.open("w") as out:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, bufsize=1, env=env, process_group=0)
            ev = None  # evaluation waiting for its "without dropout" line: [units, train, val]

            def flush(nodrop=None):
                nonlocal ev, lost, diverged
                if ev is None:
                    return
                units, tr, va = ev
                ev = None
                if not self.study.progress(tid, lid, units, tr, va, nodrop):
                    lost = True
                elif not all(math.isfinite(x) for x in (tr, va, nodrop if nodrop is not None else 0)):
                    diverged = True
                if lost or diverged:
                    self._terminate()

            for line in self.proc.stdout:
                out.write(line)
                m, n = STEP_RE.search(line), NODROP_RE.search(line)
                if m:
                    flush()
                    it, tr, va = int(m.group(1)), _float(m.group(2)), _float(m.group(3))
                    units = it // f_iter
                    now = time.time()
                    first = first or (now, units)
                    last = (now, units)
                    pending = units
                    ev = [units, tr, va]
                elif n and ev is not None and int(n.group(1)) // f_iter == ev[0]:
                    flush(_float(n.group(2)))
                elif SAVED_RE.search(line) and pending is not None:
                    flush()
                    if not lost and not self.study.progress(tid, lid, pending, saved=True):
                        lost = True
                        self._terminate()
                if STOP.is_set() and self.proc.poll() is None:
                    self._terminate()
            flush()
            rc = self.proc.wait()
        hb_stop.set()
        if rc != 0 and not (lost or diverged):
            STOP.wait(5)  # at job end PBS signals all processes; let the worker's handler run first
        self.proc = None

        if first and last and last[1] > first[1]:
            tps = (last[1] - first[1]) * S.U / (last[0] - first[0])
            self.tps = tps if self.segments == 0 else 0.7 * self.tps + 0.3 * tps
            self.startup = max(DEFAULT_STARTUP / 3, min(1200, first[0] - t_launch))
        self.segments += 1
        if lost:
            log(f"{self.name}: {tid} Lease verloren (Herzschlag zu alt), Segment abgebrochen")
            return
        if diverged:
            log(f"{self.name}: {tid} Verlust nicht endlich bei {pending} U, Konfiguration beendet")
            self._cleanup(tid, self.study.release(tid, lid, "ok", diverged=True))
            self.consecutive_errors = 0
            return
        if STOP.is_set():
            self._cleanup(tid, self.study.release(tid, lid, "stopped"))
            log(f"{self.name}: {tid} wegen Jobende angehalten, Checkpoint bleibt")
            return
        reached = pending if pending is not None else start_u
        ok = rc == 0 and reached >= target_u
        keep = self.study.release(tid, lid, "ok" if ok else "error")
        self._cleanup(tid, keep)
        self.consecutive_errors = 0 if ok else self.consecutive_errors + 1
        if ok:
            self.done_units += target_u - start_u
        log(f"{self.name}: {tid} Ende rc={rc}, erreicht {reached} U, "
            f"{self.tps:,.0f} Tokens/s, Start {self.startup:.0f} s")

    def _cleanup(self, tid: str, keep: str | None):
        """Remove checkpoint directories of earlier leases (only the current one is needed)."""
        for d in (Path(self.args.runs) / tid).iterdir():
            if d.is_dir() and d.name not in (keep, "logs"):
                shutil.rmtree(d, ignore_errors=True)

    def _command(self, job, tdir: Path, target_u: int, resume: bool, lease_id: str) -> list[str]:
        base = self.args.train_cmd.split() if self.args.train_cmd else [
            "torchrun", "--no_python", "--standalone", "--nproc_per_node=1", "ethos_train"]
        return base + S.train_args(job, self.args.data, str(tdir), target_u, resume) + [
            f"hydra.run.dir={tdir}/hydra"]

    def _terminate(self):
        p = self.proc
        if p is None or p.poll() is not None:
            return
        try:
            os.killpg(p.pid, signal.SIGTERM)
            for _ in range(60):
                if p.poll() is not None:
                    return
                time.sleep(1)
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--walltime-end", type=float, required=True)
    ap.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--train-cmd", default=os.environ.get("HPO_TRAIN_CMD", ""))
    args = ap.parse_args(argv)

    gpus = [g for g in args.gpus.split(",") if g]
    if not gpus:
        sys.exit("keine GPUs (CUDA_VISIBLE_DEVICES leer)")
    study = Study(args.study)
    if study.ensure_initialized():
        log(f"Studie neu angelegt: {args.study}")
    Path(args.runs).mkdir(parents=True, exist_ok=True)

    def on_signal(signum, frame):
        log(f"Signal {signum}: laufende Segmente werden angehalten")
        STOP.set()
        for s in slots:
            threading.Thread(target=s._terminate, daemon=True).start()

    slots = [Slot(i, g, args, study) for i, g in enumerate(gpus)]
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    left = (args.walltime_end - time.time()) / 3600
    log(f"Worker mit {len(slots)} GPU(s), Restlaufzeit {left:.1f} h, Studie {args.study}")
    for s in slots:
        s.start()
        time.sleep(5)  # stagger the starts (lock, data loading)
    while any(s.is_alive() for s in slots):
        for s in slots:
            s.join(timeout=5)
    total = sum(s.done_units for s in slots)
    log(f"Worker fertig: {sum(s.segments for s in slots)} Segmente, {total * S.U:.3e} Tokens; "
        f"Studie: {study.summary()}")


if __name__ == "__main__":
    main()
