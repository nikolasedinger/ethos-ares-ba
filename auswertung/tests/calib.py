"""Kalibrierung der Bootstraps auf Zaehlebene (synthetisch): Stimmen V_MC, V_sub und SE mit der echten Streuung?"""
import numpy as np, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from auswertung.ff1 import boot_patients, boot_cases, boot_rollouts, auroc, risk
from auswertung.tests.fake_results import population, ares_subset_indices

sig = lambda x: 1 / (1 + np.exp(-x))
def tab_for(pop, idx, rng, noise):
    z = pop["z"][idx]
    q = sig(-5.0 + 1.5 * z + noise[idx])
    n_all = np.full(len(idx), 100)
    n_valid = rng.binomial(n_all, 0.9985)
    n_event = rng.binomial(n_valid, q)
    return {"data_idx": pop["data_idx"][idx], "patient_id": pop["patient_id"][idx], "n_all": n_all,
            "n_valid": n_valid, "n_event": n_event, "y": pop["y_hm"][idx]}
def theta(t):
    _, y, r = risk(t); return auroc(y, r)

pop = population(seed=11)
N = len(pop["z"]); noise = np.random.default_rng(5).normal(0, .25, N)
q_idx = ares_subset_indices(N, 0.25)

# 1) V_MC: Faelle fest, Rollouts neu
rng = np.random.default_rng(1)
th = [theta(tab_for(pop, q_idx, rng, noise)) for _ in range(300)]
est = [boot_rollouts(tab_for(pop, q_idx, rng, noise), 200, np.random.default_rng(10 + i)).var(ddof=1) for i in range(5)]
print(f"V_MC echt {np.var(th, ddof=1):.3e}  Schaetzung (5 Laeufe) {np.mean(est):.3e} [{min(est):.3e}; {max(est):.3e}]")

# 2) V_sub: feste Population (volles Testset), zufaellige Viertel; Streuung von theta_Viertel - theta_voll
full = tab_for(pop, np.arange(N), np.random.default_rng(2), noise)  # Rollouts fest
th_full = theta(full)
f = len(q_idx) / N
d = []
for s in range(300):
    np.random.seed(1000 + s); idx = np.random.choice(np.arange(N), len(q_idx), replace=False)
    sub = {k: v[idx] for k, v in full.items()}
    d.append(theta(sub) - th_full)
sub0 = {k: v[q_idx] for k, v in full.items()}
o = np.argsort(sub0["data_idx"]); sub0 = {k: v[o] for k, v in sub0.items()}
se_p = boot_patients([sub0], 1000, np.random.default_rng(3))[:, 0].std(ddof=1)
se_c = boot_cases(sub0, 1000, np.random.default_rng(4)).std(ddof=1)
print(f"V_sub echt {np.var(d, ddof=1):.3e}  SE_Patient^2(1-f) {se_p**2*(1-f):.3e}  SE_Fall^2(1-f) {se_c**2*(1-f):.3e}")

# 3) SE gegen neue Testmengen (neue Population, gleiches Modell): echte Streuung vs. Patienten-Bootstrap
th2, se2 = [], []
for s in range(60):
    p2 = population(seed=100 + s); n2 = np.random.default_rng(200 + s).normal(0, .25, N)
    t = tab_for(p2, q_idx, np.random.default_rng(300 + s), n2)
    o = np.argsort(t["data_idx"]); t = {k: v[o] for k, v in t.items()}
    th2.append(theta(t))
    if s < 8: se2.append(boot_patients([t], 500, np.random.default_rng(400 + s))[:, 0].std(ddof=1))
print(f"SE ueber neue Testmengen {np.std(th2, ddof=1):.4f}  Patienten-Bootstrap {np.mean(se2):.4f}")
