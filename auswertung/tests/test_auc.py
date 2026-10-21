import numpy as np, polars as pl, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from sklearn.metrics import roc_auc_score
from auswertung.ff1 import auroc, case_table, risk
from auswertung.tests.fake_results import population, ares_subset_indices, run

rng = np.random.default_rng(1)
mx = 0
for t in range(300):
    n = rng.integers(5, 3000)
    y = rng.random(n) < rng.uniform(0.01, 0.5)
    if y.all() or not y.any(): continue
    k = rng.integers(1, 101, n); s = rng.integers(0, 101, n) / 100  # viele Bindungen
    s = np.minimum(1, rng.integers(0, 30, n) / k)
    w = rng.integers(0, 4, n).astype(float)
    if (w*y).sum()==0 or (w*(~y)).sum()==0: continue
    mx = max(mx, abs(auroc(y, s) - roc_auc_score(y, s)), abs(auroc(y, s, w) - roc_auc_score(y, s, sample_weight=w)))
print("max Abweichung zu sklearn (ungewichtet/gewichtet):", mx)

# Aggregation gegen ARES preprocess_inference_results (Logik abgeschrieben aus src/ethos/metrics.py + figures.ipynb)
pop = population()
idx = ares_subset_indices(len(pop["data_idx"]), 0.0625)
cut = pl.duration(days=10)
def ares(df, actual_expr, expected_expr):
    df = df.filter(pl.col("stop_reason").is_in(["token_of_interest", "time_limit"]))
    df = df.filter(~pl.col("actual").is_in(["TIMELINE_END"]) & pl.col("stop_reason").is_in(["token_of_interest"]))
    return (df.lazy().with_columns(actual=actual_expr, expected=expected_expr).group_by("data_idx")
            .agg(pl.col("expected").first(), pl.col("actual").mean()).collect().sort("data_idx"))
for task, eps in (("hospital_mortality", ("HM", "PS")), ("icu_admission", ("IA", "CO"))):
    df = run(pop, idx, task, model_seed=3)
    for ep in eps:
        if ep == "HM": a, e = pl.col("actual").is_in(["MEDS_DEATH"]), pl.col("expected").is_in(["MEDS_DEATH"])
        if ep == "IA": a, e = pl.col("actual").is_in(["ICU_ADMISSION"]), pl.col("expected").is_in(["ICU_ADMISSION"])
        if ep == "PS": a, e = pl.col("token_time") >= cut, pl.col("true_token_time") >= cut
        if ep == "CO":
            a = pl.col("actual").is_in(["ICU_ADMISSION", "MEDS_DEATH"]) | (pl.col("token_time") >= cut)
            e = pl.col("expected").is_in(["ICU_ADMISSION", "MEDS_DEATH"]) | (pl.col("true_token_time") >= cut)
        ref = ares(df, a, e)
        tab = case_table(df, ep)
        keep, y, r = risk(tab)
        same_idx = np.array_equal(ref["data_idx"].to_numpy(), tab["data_idx"][keep])
        same_r = np.array_equal(ref["actual"].to_numpy(), r)
        same_y = np.array_equal(ref["expected"].to_numpy(), y)
        print(ep, "Faelle", len(y), "gleich idx/risiko/label:", same_idx, same_r, same_y,
              "AUROC", round(auroc(y, r), 6), "sklearn auf ARES-Aggregation", round(roc_auc_score(ref["expected"], ref["actual"]), 6),
              "Praevalenz", round(y.mean(), 4))
