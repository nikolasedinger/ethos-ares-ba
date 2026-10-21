"""Synthetische Inferenzergebnisse im Format von ethos_infer (nur fuer Tests, keine echten Daten).

Generatives Modell: Fall i gehoert zu Patient p(i) (manche Patienten mit mehreren Faellen, Patienteneffekt u_p),
Merkmal z_i = u_p + e_i; Label y_i ~ Bern(sigmoid(a + b z_i)); Modellrisiko q_i = sigmoid(c + d z_i + Modellrauschen);
Rollout mit Ereignis ~ Bern(q_i). Dazu seltene TIMELINE_END, time_limit, key_error wie in echten Laeufen.
"""

import numpy as np
import polars as pl

DEATH, DC, ICU, TL = "MEDS_DEATH", "HOSPITAL_DISCHARGE", "ICU_ADMISSION", "TIMELINE_END"
DAY_US = 24 * 3600 * 10**6
N_TEST = 42977


def population(seed=7, n_test=N_TEST):
    """Feste 'Testmenge': data_idx, Patient, Merkmal, Labels fuer beide Aufgaben."""
    rng = np.random.default_rng(seed)
    n_pat = int(n_test * 0.62)
    pat = np.sort(rng.integers(0, n_pat, n_test))
    u = rng.normal(0, 1.0, n_pat)
    z = u[pat] + rng.normal(0, 0.7, n_test)
    data_idx = np.cumsum(rng.integers(50, 5000, n_test))
    sig = lambda x: 1 / (1 + np.exp(-x))
    y_hm = rng.random(n_test) < sig(-5.2 + 1.6 * z)
    y_ia = rng.random(n_test) < sig(-2.2 + 1.3 * z)
    los = rng.exponential(np.exp(1.2 + 0.4 * z)) * DAY_US
    return {"data_idx": data_idx, "patient_id": 10_000_000 + pat, "z": z, "y_hm": y_hm, "y_ia": y_ia,
            "los": los.astype(np.int64)}


def ares_subset_indices(n_total, subset, seed=42):
    """Wie run_inference.py: np.random.seed(42); choice(arange(n), round(subset*n), replace=False)."""
    n = round(subset * n_total)
    np.random.seed(seed)
    return np.random.choice(np.arange(n_total), n, replace=False)


def run(pop, idx, task, model_seed, rep=100, model_noise=0.25, quality=1.0, rollout_seed=None):
    sig = lambda x: 1 / (1 + np.exp(-x))
    z = pop["z"][idx]
    n = len(idx)
    # Modellrauschen haengt am Fall (data_idx), nicht an der Position in idx
    mrng = np.random.default_rng(model_seed)
    noise_all = mrng.normal(0, model_noise, len(pop["z"]))
    noise_case = noise_all[idx]
    rng = np.random.default_rng(model_seed if rollout_seed is None else [model_seed, rollout_seed])
    if task == "hospital_mortality":
        q = sig(-5.0 + 1.5 * quality * z + noise_case)
        y_true = pop["y_hm"][idx]
    else:
        q = sig(-2.0 + 1.2 * quality * z + noise_case)
        y_true = pop["y_ia"][idx]
    R = n * rep
    case = np.repeat(np.arange(n), rep)
    ev = rng.random(R) < q[case]
    stop = np.full(R, "token_of_interest", dtype=object)
    u = rng.random(R)
    stop[u < 0.0004] = "time_limit"
    stop[(u >= 0.0004) & (u < 0.00041)] = "key_error"
    if task == "hospital_mortality":
        actual = np.where(ev, DEATH, DC).astype(object)
        expected = np.where(y_true, DEATH, DC)[case]
    else:
        death_out = rng.random(R) < 0.05
        actual = np.where(ev, np.where(death_out, DEATH, ICU), DC).astype(object)
        expected = np.where(y_true, ICU, DC)[case]
    actual[rng.random(R) < 0.001] = TL
    tt = (rng.exponential(np.exp(1.2 + 0.4 * z[case])) * DAY_US).astype(np.int64)
    tt_obj = tt.astype(object)
    tt_obj[stop == "key_error"] = None
    actual[stop == "key_error"] = "12345"
    true_tt = pop["los"][idx][case]
    df = pl.DataFrame({
        "expected": expected.astype(str),
        "actual": actual.astype(str),
        "stop_reason": stop.astype(str),
        "actual_prob": rng.random(R),
        "true_token_time": true_tt,
        "token_time": pl.Series(list(tt_obj), dtype=pl.Int64),
        "true_token_dist": rng.integers(1, 500, R),
        "token_dist": rng.integers(1, 2000, R),
        "patient_id": pop["patient_id"][idx][case],
        "prediction_time": rng.integers(0, 10**15, R),
        "data_idx": pop["data_idx"][idx][case],
    }).with_columns(pl.col("^.*token_time$").cast(pl.Duration("us")))
    perm = rng.permutation(R)  # Reihenfolge wie bei mehreren Workern durcheinander
    return df[perm]


def write(df, out_dir, chunk=10000):
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in range(0, df.height, chunk):
        part = df[s:s + chunk]
        part.write_parquet(out_dir / f"samples_[{s}-{s + part.height}).parquet", use_pyarrow=True)
