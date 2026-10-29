"""Auswertung FF1 (Reproduktion) nach docs/festlegungen_ff1_ff2.md (Ergaenzungen vom 15.10. und 21.10.2026).

Laeuft im Job hpc/pbs/auswertung.pbs auf den entschluesselten Ergebniscontainern (nur lesend) und schreibt nur
Aggregate (AUROC, Varianzen, Zaehlungen) nach --out. Keine Werte je Patient oder Fall verlassen den Container.

Auswertung wie im Paper (notebooks/figures.ipynb, Zellen 16/18/20/22/34; ethos.metrics.preprocess_inference_results):
  - Rollouts verwerfen, die nicht mit token_of_interest enden oder deren Token TIMELINE_END ist,
  - Risiko je Fall (data_idx) = Anteil der uebrigen Rollouts mit Ereignis, Label je Fall aus expected/true_token_time,
  - AUROC wie sklearn.metrics.roc_auc_score (hier als Mann-Whitney-Statistik mit halben Bindungen, gegen sklearn
    geprueft), PS aus dem HM-Lauf, Composite aus dem IA-Lauf, Grenze 10 Tage.
Kriterium A (Vorhersageintervall) und C (untere KI-Grenze ueber MEDS-Tab) wie festgelegt, siehe bewerte().

Aufruf (im Container):
  python -m auswertung.ff1 --res /res --res-seed /res_seed --out /out
"""

import argparse
import json
import math
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import polars as pl

# Tokens und Abbruchgrund wie in ethos.constants.SpecialToken und ethos.inference.constants.Reason
DEATH = "MEDS_DEATH"
ICU = "ICU_ADMISSION"
TIMELINE_END = "TIMELINE_END"
GOT_TOKEN = "token_of_interest"
PS_CUTOFF_US = 10 * 24 * 3600 * 10**6  # figures.ipynb: prolonged_stay_cutoff = timedelta(days=10)

REP = 100  # Rollouts je Fall (N = 100)
B_PATIENT = 2000  # Festlegung 15.10.: 2.000 Wiederholungen
B_MC = 200  # Festlegung 15.10.: 200 Ziehungen der Rollouts
B_CASE = 1000  # wie im Paper (figures.ipynb: n_bootstraps = 1000), nur zum Vergleich
SEED = 20261021  # fester Startwert aller Bootstraps

# ARES Tab. S1 ("Overall", arXiv v4): AUROC [95-%-KI] und MEDS-Tab
PAPER = {
    "HM": {"name": "Hospital Mortality", "theta": 0.940, "lo": 0.932, "hi": 0.947, "meds_tab": 0.887},
    "IA": {"name": "ICU Admission", "theta": 0.932, "lo": 0.928, "hi": 0.935, "meds_tab": 0.918},
    "PS": {"name": "Prolonged Stay", "theta": 0.853, "lo": 0.848, "hi": 0.858, "meds_tab": 0.815},
    "CO": {"name": "Composite (HM+IA+PS)", "theta": 0.906, "lo": 0.902, "hi": 0.909, "meds_tab": 0.879},
}
ENDPOINTS = {"hospital_mortality": ["HM", "PS"], "icu_admission": ["IA", "CO"]}
PRIMARY_ENDPOINTS = ["HM", "IA"]  # FF1 gilt als reproduziert, wenn beide "reproduziert" sind
COLS = ["data_idx", "patient_id", "expected", "actual", "stop_reason", "token_time", "true_token_time"]


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rng_for(*keys: str) -> np.random.Generator:
    """Fester, von Laufreihenfolge unabhaengiger Zufallsstrom je Zweck."""
    return np.random.default_rng([SEED, *(zlib.crc32(k.encode()) for k in keys)])


# ---------------------------------------------------------------------------------------------- Laden

def find_job_dir(run_dir: Path, job: str | None) -> Path:
    """Ein Ergebnisordner enthaelt je Inferenzjob einen Unterordner <JOBTAG> mit samples_*.parquet."""
    if job:
        d = run_dir / job
        if not any(d.glob("*.parquet")):
            raise SystemExit(f"Keine Ergebnisdateien in {d}")
        return d
    jobs = sorted(d for d in run_dir.iterdir() if d.is_dir() and any(d.glob("*.parquet")))
    if len(jobs) != 1:
        names = ", ".join(d.name for d in jobs) or "keine"
        raise SystemExit(f"{run_dir}: {len(jobs)} Jobordner mit Ergebnissen ({names}). "
                         f"Mit --job {run_dir.name}=<JOBTAG> waehlen (nie mischen).")
    return jobs[0]


def read_log_sizes(res_root: Path, task: str, label: str, jobtag: str) -> tuple[int | None, int | None]:
    """Fallzahl und Testsetgroesse aus dem Inferenzlog (infer.pbs: logs/infer_<T>_<O>_<LABEL>_<JOB>.log)."""
    hits = list((res_root / "logs").glob(f"infer_{task}_*_{jobtag}.log")) if (res_root / "logs").is_dir() else []
    for fp in hits:
        if f"_{label}_" not in fp.name:
            continue
        txt = fp.read_text(errors="replace")
        m = re.search(r"Number of samples: ([0-9,]+)", txt)
        f = re.search(r"Full dataset size: ([0-9,]+)", txt)
        n = int(m.group(1).replace(",", "")) if m else None
        full = int(f.group(1).replace(",", "")) if f else None
        return n, full
    return None, None


def load_run(res_root: Path, task: str, out_name: str, subset: float, job: str | None, n_test_default: int):
    run_dir = res_root / "inference" / task / f"{out_name}_subset{subset:g}"
    if not run_dir.is_dir():
        return None
    jd = find_job_dir(run_dir, job)
    fps = sorted(jd.glob("*.parquet"))
    # Dateinamen wie samples_[0-10000).parquet: als Dateiobjekt lesen, sonst deutet polars "[" als Glob
    df = pl.concat([pl.read_parquet(open(f, "rb"), columns=COLS) for f in fps], how="vertical_relaxed")
    n_log, full_log = read_log_sizes(res_root, task, f"{out_name}_subset{subset:g}", jd.name)
    n_test = full_log or n_test_default
    n_exp = n_log or round(subset * n_test)
    meta = {
        "aufgabe": task,
        "lauf": out_name,
        "ordner": str(run_dir.relative_to(res_root)) + "/" + jd.name,
        "dateien": len(fps),
        "testset_groesse": n_test,
        "testset_groesse_quelle": "Log" if full_log else "Vorgabe",
        "faelle_soll": n_exp,
        "rollouts_soll": n_exp * REP,
        "rollouts": df.height,
        "faelle": df["data_idx"].n_unique(),
        "abbruchgruende": dict(sorted((k, int(v)) for k, v in df["stop_reason"].value_counts().iter_rows())),
        "timeline_end_unter_token_of_interest": int(
            df.filter((pl.col("stop_reason") == GOT_TOKEN) & (pl.col("actual") == TIMELINE_END)).height),
    }
    per_case = df.group_by("data_idx").len()
    meta["faelle_ohne_100_rollouts"] = int(per_case.filter(pl.col("len") != REP).height)
    meta["vollstaendig"] = bool(meta["faelle"] == n_exp and df.height == n_exp * REP
                                and meta["faelle_ohne_100_rollouts"] == 0)
    return df, meta


def case_table(df: pl.DataFrame, ep: str) -> dict:
    """Je Fall: Label, Patient, Rollouts gesamt / gueltig / mit Ereignis (sortiert nach data_idx)."""
    valid = (pl.col("stop_reason") == GOT_TOKEN) & (pl.col("actual") != TIMELINE_END)
    long_pred = (pl.col("token_time").cast(pl.Int64) >= PS_CUTOFF_US).fill_null(False)
    long_true = (pl.col("true_token_time").cast(pl.Int64) >= PS_CUTOFF_US).fill_null(False)
    if ep == "HM":
        event, label = pl.col("actual") == DEATH, pl.col("expected") == DEATH
    elif ep == "IA":
        event, label = pl.col("actual") == ICU, pl.col("expected") == ICU
    elif ep == "PS":
        event, label = long_pred, long_true
    elif ep == "CO":
        event = pl.col("actual").is_in([ICU, DEATH]) | long_pred
        label = pl.col("expected").is_in([ICU, DEATH]) | long_true
    else:
        raise ValueError(ep)
    t = (
        df.with_columns(v=valid, e=valid & event, y=label)
        .group_by("data_idx")
        .agg(
            pl.len().alias("n_all"),
            pl.col("v").sum().alias("n_valid"),
            pl.col("e").sum().alias("n_event"),
            pl.col("y").first().alias("y"),
            pl.col("y").n_unique().alias("y_n"),
            pl.col("patient_id").first().alias("patient_id"),
        )
        .sort("data_idx")
    )
    if t["y_n"].max() > 1:
        raise SystemExit(f"{ep}: Label innerhalb eines Falls nicht eindeutig")
    return {k: t[k].to_numpy() for k in ("data_idx", "patient_id", "n_all", "n_valid", "n_event", "y")}


def subset_table(tab: dict, keep_idx: np.ndarray) -> dict:
    m = np.isin(tab["data_idx"], keep_idx)
    return {k: v[m] for k, v in tab.items()}


# ---------------------------------------------------------------------------------------------- AUROC

def _auc_levels(inv: np.ndarray, n_levels: int, y: np.ndarray, w: np.ndarray | None) -> float:
    """AUROC = P(Score positiv > Score negativ) + 0,5 P(gleich), gewichtet; identisch mit roc_auc_score."""
    yf = y.astype(np.float64)
    wp = np.bincount(inv, weights=yf if w is None else w * yf, minlength=n_levels)
    wn = np.bincount(inv, weights=(1 - yf) if w is None else w * (1 - yf), minlength=n_levels)
    p, n = wp.sum(), wn.sum()
    if p == 0 or n == 0:
        return math.nan
    below = np.cumsum(wn) - wn
    return float((wp * (below + 0.5 * wn)).sum() / (p * n))


def auroc(y: np.ndarray, score: np.ndarray, w: np.ndarray | None = None) -> float:
    levels, inv = np.unique(score, return_inverse=True)
    return _auc_levels(inv, len(levels), y, w)


def risk(tab: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Faelle mit mindestens einem gueltigen Rollout (die anderen verwirft auch ARES): Maske, Label, Risiko."""
    keep = tab["n_valid"] > 0
    r = tab["n_event"][keep] / tab["n_valid"][keep]
    return keep, tab["y"][keep].astype(bool), r


def pct(x: np.ndarray, q: float) -> float:
    return float(np.percentile(x, q))


# ---------------------------------------------------------------------------------------------- Bootstraps

def boot_patients(tabs: list[dict], B: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap ueber Patienten (patient_id), gemeinsame Gewichte fuer alle Tabellen (gepaart).
    Alle Tabellen muessen dieselben Faelle in derselben Reihenfolge haben. Ergebnis: B x len(tabs)."""
    pid = tabs[0]["patient_id"]
    for t in tabs[1:]:
        assert np.array_equal(t["data_idx"], tabs[0]["data_idx"])
    uniq, pid_idx = np.unique(pid, return_inverse=True)
    n_p = len(uniq)
    prepared = []
    for t in tabs:
        keep, y, r = risk(t)
        levels, inv = np.unique(r, return_inverse=True)
        prepared.append((keep, y, inv, len(levels)))
    out = np.empty((B, len(tabs)))
    for b in range(B):
        cnt = np.bincount(rng.integers(0, n_p, n_p), minlength=n_p).astype(np.float64)
        w_all = cnt[pid_idx]
        for j, (keep, y, inv, L) in enumerate(prepared):
            out[b, j] = _auc_levels(inv, L, y, w_all[keep])
    return out


def boot_cases(tab: dict, B: int, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap ueber Faelle wie im Paper (figures.ipynb: df.sample(fraction=1, with_replacement=True))."""
    _, y, r = risk(tab)
    levels, inv = np.unique(r, return_inverse=True)
    n = len(y)
    return np.array([_auc_levels(inv, len(levels), y, np.bincount(rng.integers(0, n, n), minlength=n)
                                 .astype(np.float64)) for _ in range(B)])


def boot_rollouts(tab: dict, B: int, rng: np.random.Generator) -> np.ndarray:
    """Rollouts innerhalb jedes Falls mit Zuruecklegen neu ziehen (Faelle fest), dann wie oben verwerfen und
    mitteln. Fuer eine Statistik aus Zaehlungen ist das gleichbedeutend mit: gueltige ~ Bin(n_all, n_valid/n_all),
    davon mit Ereignis ~ Bin(gueltige, n_event/n_valid)."""
    n_all, n_valid, n_event = tab["n_all"], tab["n_valid"], tab["n_event"]
    y = tab["y"].astype(bool)
    p_valid = n_valid / n_all
    p_event = np.divide(n_event, n_valid, out=np.zeros(len(n_all)), where=n_valid > 0)
    out = np.empty(B)
    for b in range(B):
        v = rng.binomial(n_all, p_valid)
        e = rng.binomial(v, p_event)
        k = v > 0
        out[b] = auroc(y[k], e[k] / v[k])
    return out


# ---------------------------------------------------------------------------------------------- Kennzahlen

def describe(tab: dict, key: str, b_patient=B_PATIENT, b_case=B_CASE, b_mc=B_MC) -> dict:
    keep, y, r = risk(tab)
    theta = auroc(y, r)
    bp = boot_patients([tab], b_patient, rng_for(key, "patient"))[:, 0]
    bc = boot_cases(tab, b_case, rng_for(key, "case"))
    bm = boot_rollouts(tab, b_mc, rng_for(key, "mc"))
    return {
        "auroc": theta,
        "faelle": int(keep.sum()),
        "faelle_verworfen_ohne_gueltigen_rollout": int((~keep).sum()),
        "patienten": int(len(np.unique(tab["patient_id"][keep]))),
        "positive": int(y.sum()),
        "praevalenz": float(y.mean()),
        "rollouts_verworfen_anteil": float(1 - tab["n_valid"].sum() / tab["n_all"].sum()),
        "patienten_bootstrap": {"B": b_patient, "se": float(bp.std(ddof=1)),
                                "ki95": [pct(bp, 2.5), pct(bp, 97.5)]},
        "fall_bootstrap_wie_paper": {"B": b_case, "ki95": [pct(bc, 2.5), pct(bc, 97.5)]},
        "rollout_bootstrap": {"B": b_mc, "v_mc": float(bm.var(ddof=1)), "sd_mc": float(bm.std(ddof=1))},
    }


def seed_variance(thetas: list[float], v_mcs: list[float]) -> dict:
    """V_seed = Stichprobenvarianz der AUROC ueber die Trainingslaeufe minus mittlerer Rollout-Anteil, >= 0.
    Obere Grenze: einseitige 95-%-Grenze der Varianz, (k-1) s^2 / chi2_{0,05; k-1}."""
    k = len(thetas)
    s2 = float(np.var(thetas, ddof=1))
    vmc = float(np.mean(v_mcs))
    df = k - 1
    if df == 2:  # chi2 mit 2 Freiheitsgraden: Quantil exakt -2 ln(1 - p)
        q05 = -2 * math.log(0.95)
    else:
        raise SystemExit("obere chi2-Grenze nur fuer 3 Laeufe implementiert")
    s2_hi = df * s2 / q05
    return {"laeufe": k, "auroc": thetas, "s2": s2, "v_mc_mittel": vmc,
            "v_seed": max(0.0, s2 - vmc), "v_seed_obere_grenze": max(0.0, s2_hi - vmc),
            "chi2_quantil_0_05_df2": q05}


def bewerte(ep: str, d: dict, f: float, v_seed: float | None, v_seed_hi: float | None) -> dict:
    """Kriterium A und C (Festlegung 15.10.2026)."""
    p = PAPER[ep]
    theta = d["auroc"]
    se_q = d["patienten_bootstrap"]["se"]
    v_sub = se_q**2 * (1 - f)
    v_mc = d["rollout_bootstrap"]["v_mc"]
    se_a = (p["hi"] - p["lo"]) / 2 / 1.96
    lo_c = d["patienten_bootstrap"]["ki95"][0]
    res = {
        "theta_A": p["theta"], "meds_tab": p["meds_tab"], "f": f,
        "differenz": theta - p["theta"],
        "differenz_ki95": [d["patienten_bootstrap"]["ki95"][0] - p["theta"],
                           d["patienten_bootstrap"]["ki95"][1] - p["theta"]],
        "v_sub": v_sub, "v_mc": v_mc, "v_seed": v_seed, "se_A": se_a,
        "C_untere_ki_grenze": lo_c, "C": bool(lo_c > p["meds_tab"]),
        "betrag_differenz_hoechstens_0_02": bool(abs(theta - p["theta"]) <= 0.02),
    }

    def interval(vs, extra=0.0):
        half = 1.96 * math.sqrt(v_sub + 2 * (vs + v_mc) + extra)
        return {"halbbreite": half, "intervall": [p["theta"] - half, p["theta"] + half],
                "erfuellt": bool(abs(theta - p["theta"]) <= half)}

    if v_seed is None:
        res["A"] = None
        res["A_vorlaeufig_ohne_v_seed"] = interval(0.0)
        res["urteil"] = "offen (V_seed fehlt)"
        return res
    res["A_detail"] = interval(v_seed)
    res["A"] = res["A_detail"]["erfuellt"]
    res["sensitivitaet_testset_unabhaengig"] = interval(v_seed, se_a**2)
    res["sensitivitaet_v_seed_obere_grenze"] = interval(v_seed_hi)
    res["urteil"] = {(True, True): "reproduziert",
                     (False, True): "Schlussfolgerung bestaetigt, Zahlenwert weicht ab",
                     (True, False): "Zahlenwert vereinbar, Ueberlegenheit gegenueber MEDS-Tab nicht gesichert",
                     (False, False): "nicht reproduziert"}[(res["A"], res["C"])]
    return res


# ---------------------------------------------------------------------------------------------- Hauptteil

def paired(tab_a: dict, tab_b: dict, d_a: dict, d_b: dict, key: str, b_patient: int) -> dict:
    """Differenz AUROC(a) - AUROC(b) auf den gemeinsamen Faellen, gepaarter Patienten-Bootstrap (gleiche Gewichte
    fuer beide), zusaetzlich ein KI mit der Rollout-Streuung beider Laeufe (Normalapproximation)."""
    common = np.intersect1d(tab_a["data_idx"], tab_b["data_idx"])
    t1, t2 = subset_table(tab_a, common), subset_table(tab_b, common)
    bp = boot_patients([t1, t2], b_patient, rng_for(key, "paired"))
    d = bp[:, 0] - bp[:, 1]
    th1, th2 = auroc(*risk(t1)[1:]), auroc(*risk(t2)[1:])
    v_mc = d_a["rollout_bootstrap"]["v_mc"] + d_b["rollout_bootstrap"]["v_mc"]
    se_tot = math.sqrt(d.var(ddof=1) + v_mc)
    return {
        "differenz": th1 - th2, "faelle": int(len(common)),
        "patienten_bootstrap_ki95": [pct(d, 2.5), pct(d, 97.5)],
        "se_patienten": float(d.std(ddof=1)), "v_mc_beide": v_mc,
        "ki95_mit_rollout_streuung": [th1 - th2 - 1.96 * se_tot, th1 - th2 + 1.96 * se_tot],
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=Path, required=True, help="vault_res (eingehaengt)")
    ap.add_argument("--res-seed", type=Path, default=None, help="vault_res_seed (eingehaengt), optional")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks", default="hospital_mortality:icu_admission")
    ap.add_argument("--primary", default="best")
    ap.add_argument("--secondary", default="recent")
    ap.add_argument("--seeds", default="seed_43:seed_44")
    ap.add_argument("--subset", type=float, default=0.25)
    ap.add_argument("--seed-subset", type=float, default=0.0625)
    ap.add_argument("--n-test", type=int, default=42977, help="nur falls im Log nicht lesbar")
    ap.add_argument("--job", action="append", default=[],
                    help="[Aufgabe/]Ordner=JOBTAG, z. B. hospital_mortality/best_subset0.25=23800001_hpc_batch")
    ap.add_argument("--allow-incomplete", action="store_true", help="unvollstaendige Laeufe trotzdem auswerten")
    ap.add_argument("--compare", default=None,
                    help="FF2 (c): weiteres Modell (z. B. verif_t025), gepaart gegen die Baseline (primaerer Checkpoint)")
    ap.add_argument("--b-patient", type=int, default=B_PATIENT)
    ap.add_argument("--b-case", type=int, default=B_CASE)
    ap.add_argument("--b-mc", type=int, default=B_MC)
    a = ap.parse_args(argv)
    jobs = dict(j.split("=", 1) for j in a.job)
    a.out.mkdir(parents=True, exist_ok=True)
    B = {"b_patient": a.b_patient, "b_case": a.b_case, "b_mc": a.b_mc}

    report = {"festlegung": "docs/festlegungen_ff1_ff2.md (15.10. und 21.10.2026)", "startwert": SEED,
              "laeufe": [], "endpunkte": {}, "hinweise": []}
    hinweise = report["hinweise"]

    def get(root, task, name, subset):
        d = f"{name}_subset{subset:g}"
        r = load_run(root, task, name, subset, jobs.get(f"{task}/{d}", jobs.get(d)), a.n_test)
        if r is None:
            hinweise.append(f"fehlt: {task}/{name}_subset{subset:g}")
            return None
        df, meta = r
        report["laeufe"].append(meta)
        log(f"{task}/{name}: {meta['rollouts']:,} Rollouts, {meta['faelle']:,} Faelle, "
            f"vollstaendig={meta['vollstaendig']}")
        if not meta["vollstaendig"]:
            hinweise.append(f"UNVOLLSTAENDIG: {meta['ordner']} ({meta['rollouts']:,} von {meta['rollouts_soll']:,})")
            if not a.allow_incomplete:
                return None
        return df, meta

    for task in a.tasks.split(":"):
        prim = get(a.res, task, a.primary, a.subset)
        sec = get(a.res, task, a.secondary, a.subset)
        cmp_run = get(a.res, task, f"{a.compare}_{a.primary}", a.subset) if a.compare else None
        seeds = []
        if a.res_seed is not None:
            for s in a.seeds.split(":"):
                r = get(a.res_seed, task, f"{s}_{a.primary}", a.seed_subset)
                if r is not None:
                    seeds.append((s, r))
        for ep in ENDPOINTS[task]:
            log(f"{ep}: Kennzahlen")
            E = {"name": PAPER[ep]["name"], "aufgabe": task}
            tabs = {}
            for label, run in ((a.primary, prim), (a.secondary, sec)):
                if run is None:
                    continue
                tabs[label] = case_table(run[0], ep)
                E[label] = describe(tabs[label], f"{ep}/{label}", **B)
                E[label]["f"] = run[1]["faelle_soll"] / run[1]["testset_groesse"]

            # Seed-Studie: Baseline (primaerer Checkpoint, auf die Faelle der Seed-Laeufe eingeschraenkt) + Seeds
            v_seed = v_seed_hi = None
            if a.primary in tabs and len(seeds) == len(a.seeds.split(":")):
                seed_tabs = {s: case_table(r[0], ep) for s, r in seeds}
                common = tabs[a.primary]["data_idx"]
                for t in seed_tabs.values():
                    common = np.intersect1d(common, t["data_idx"])
                sizes = {s: len(t["data_idx"]) for s, t in seed_tabs.items()}
                if any(n != len(common) for n in sizes.values()):
                    hinweise.append(f"{ep}: Seed-Faelle nicht vollstaendig im Viertel enthalten ({sizes}, "
                                    f"gemeinsam {len(common)})")
                runs16 = {"baseline": subset_table(tabs[a.primary], common)}
                runs16.update({s: subset_table(t, common) for s, t in seed_tabs.items()})
                th, vm = [], []
                detail = {}
                for name, t in runs16.items():
                    _, y, r = risk(t)
                    th.append(auroc(y, r))
                    vm.append(float(boot_rollouts(t, a.b_mc, rng_for(ep, name, "mc16")).var(ddof=1)))
                    detail[name] = {"auroc": th[-1], "v_mc": vm[-1], "faelle": int(len(y))}
                sv = seed_variance(th, vm)
                sv["faelle_gemeinsam"] = int(len(common))
                sv["je_lauf"] = detail
                E["seed_studie"] = sv
                v_seed, v_seed_hi = sv["v_seed"], sv["v_seed_obere_grenze"]
            elif a.primary not in tabs:
                hinweise.append(f"{ep}: primaerer Lauf ({a.primary}) fehlt oder unvollstaendig, kein Urteil")
            elif a.res_seed is not None:
                hinweise.append(f"{ep}: Seed-Studie unvollstaendig, V_seed fehlt")

            if a.primary in tabs:
                E["kriterium"] = bewerte(ep, E[a.primary], E[a.primary]["f"], v_seed, v_seed_hi)

            # Zweitauswertung: Unterschied primaer - sekundaer, gepaart auf denselben Faellen
            if a.primary in tabs and a.secondary in tabs:
                E["vergleich"] = paired(tabs[a.primary], tabs[a.secondary], E[a.primary], E[a.secondary],
                                        ep, a.b_patient)

            # FF2 (c): weiteres Modell gegen die Baseline, gepaart auf denselben Faellen (Festlegung 27.10.2026)
            if cmp_run is not None and a.primary in tabs:
                tc = case_table(cmp_run[0], ep)
                dc = describe(tc, f"{ep}/{a.compare}", **B)
                v = paired(tc, tabs[a.primary], dc, E[a.primary], f"{ep}/{a.compare}", a.b_patient)
                lo, hi = v["patienten_bootstrap_ki95"]
                v["urteil"] = ("klinisch besser" if lo > 0 else "klinisch schlechter" if hi < 0
                               else "kein Unterschied nachweisbar")
                E["ff2c"] = {"modell": a.compare, "kennzahlen": dc, "gegen_baseline": v}
            report["endpunkte"][ep] = E

    urteile = [report["endpunkte"].get(ep, {}).get("kriterium", {}).get("urteil") or "nicht ausgewertet"
               for ep in PRIMARY_ENDPOINTS]
    report["ff1"] = ("reproduziert" if all(u == "reproduziert" for u in urteile)
                     else "je Endpunkt: " + ", ".join(f"{ep} {u}" for ep, u in zip(PRIMARY_ENDPOINTS, urteile)))

    (a.out / "ergebnis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    text = bericht(report, a.primary, a.secondary)
    (a.out / "bericht.txt").write_text(text)
    print(text)


def bericht(r: dict, prim: str, sec: str) -> str:
    L = ["FF1-Auswertung (nur Aggregate)", ""]
    for m in r["laeufe"]:
        L.append(f"Lauf {m['ordner']}: {m['rollouts']:,}/{m['rollouts_soll']:,} Rollouts, {m['faelle']:,} Faelle, "
                 f"vollstaendig {m['vollstaendig']}, Abbruchgruende {m['abbruchgruende']}, "
                 f"TIMELINE_END {m['timeline_end_unter_token_of_interest']}")
    for ep, E in r["endpunkte"].items():
        L += ["", f"== {ep} {E['name']}"]
        for lab in (prim, sec):
            if lab in E:
                d = E[lab]
                L.append(f"  {lab}: AUROC {d['auroc']:.4f}, Patienten-KI [{d['patienten_bootstrap']['ki95'][0]:.4f}; "
                         f"{d['patienten_bootstrap']['ki95'][1]:.4f}], Fall-KI wie Paper "
                         f"[{d['fall_bootstrap_wie_paper']['ki95'][0]:.4f}; {d['fall_bootstrap_wie_paper']['ki95'][1]:.4f}], "
                         f"SE_Patienten {d['patienten_bootstrap']['se']:.4f}, SD_MC {d['rollout_bootstrap']['sd_mc']:.4f}, "
                         f"Faelle {d['faelle']:,}, Praevalenz {d['praevalenz']:.2%}, "
                         f"verworfene Rollouts {d['rollouts_verworfen_anteil']:.2%}")
        if "seed_studie" in E:
            s = E["seed_studie"]
            L.append(f"  Seed-Studie ({s['faelle_gemeinsam']:,} Faelle): AUROC "
                     + ", ".join(f"{k} {v['auroc']:.4f}" for k, v in s["je_lauf"].items())
                     + f"; s2 {s['s2']:.2e}, V_MC {s['v_mc_mittel']:.2e}, V_seed {s['v_seed']:.2e} "
                     f"(obere Grenze {s['v_seed_obere_grenze']:.2e})")
        if "kriterium" in E:
            k = E["kriterium"]
            L.append(f"  Differenz zu ARES {k['differenz']:+.4f} (KI {k['differenz_ki95'][0]:+.4f}; "
                     f"{k['differenz_ki95'][1]:+.4f}), |Diff| <= 0,02: {k['betrag_differenz_hoechstens_0_02']}")
            L.append(f"  V_sub {k['v_sub']:.2e}, V_MC {k['v_mc']:.2e}, V_seed "
                     f"{'-' if k['v_seed'] is None else format(k['v_seed'], '.2e')}")
            if k["A"] is None:
                v = k["A_vorlaeufig_ohne_v_seed"]
                L.append(f"  A offen (ohne V_seed waere das Intervall [{v['intervall'][0]:.4f}; {v['intervall'][1]:.4f}])")
            else:
                v = k["A_detail"]
                L.append(f"  A: Intervall [{v['intervall'][0]:.4f}; {v['intervall'][1]:.4f}] -> {k['A']}; "
                         f"Sensitivitaet Testset unabhaengig {k['sensitivitaet_testset_unabhaengig']['erfuellt']}, "
                         f"V_seed obere Grenze {k['sensitivitaet_v_seed_obere_grenze']['erfuellt']}")
            L.append(f"  C: untere KI-Grenze {k['C_untere_ki_grenze']:.4f} gegen MEDS-Tab {k['meds_tab']:.3f} -> {k['C']}")
            L.append(f"  Urteil: {k['urteil']}")
        if "vergleich" in E:
            v = E["vergleich"]
            L.append(f"  {prim} - {sec}: {v['differenz']:+.4f}, Patienten-KI [{v['patienten_bootstrap_ki95'][0]:+.4f}; "
                     f"{v['patienten_bootstrap_ki95'][1]:+.4f}], mit Rollout-Streuung "
                     f"[{v['ki95_mit_rollout_streuung'][0]:+.4f}; {v['ki95_mit_rollout_streuung'][1]:+.4f}]")
        if "ff2c" in E:
            c, v = E["ff2c"], E["ff2c"]["gegen_baseline"]
            d = c["kennzahlen"]
            L.append(f"  FF2 (c) {c['modell']}: AUROC {d['auroc']:.4f}, Patienten-KI [{d['patienten_bootstrap']['ki95'][0]:.4f}; "
                     f"{d['patienten_bootstrap']['ki95'][1]:.4f}], SD_MC {d['rollout_bootstrap']['sd_mc']:.4f}")
            L.append(f"  FF2 (c) {c['modell']} - Baseline ({prim}): {v['differenz']:+.4f}, Patienten-KI "
                     f"[{v['patienten_bootstrap_ki95'][0]:+.4f}; {v['patienten_bootstrap_ki95'][1]:+.4f}], mit Rollout-"
                     f"Streuung [{v['ki95_mit_rollout_streuung'][0]:+.4f}; {v['ki95_mit_rollout_streuung'][1]:+.4f}] "
                     f"-> {v['urteil']}")
    L += ["", f"FF1: {r['ff1']}"]
    if r["hinweise"]:
        L += ["", "Hinweise:"] + [f"  {h}" for h in r["hinweise"]]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
