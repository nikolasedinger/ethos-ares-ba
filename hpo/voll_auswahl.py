"""Laeufe in voller Laenge zur Uebertragung der Proxy-Rangfolge (FF2 b; docs/festlegungen_ff1_ff2.md,
Ergaenzung vom 28.10.2026).

Zieht mit festem Startwert 10 der 79 Konfigurationen der Proxy-Suche, die noch nicht in voller Laenge trainiert
wurden (alle ausser t025 und t027), gleichverteilt ohne Zuruecklegen. Die Ziehung haengt nicht von Ergebnissen ab:
Die Konfigurationen kommen aus hpo.study.sample_configs() (fester Startwert 20261013), die Auswahl aus
numpy.random.default_rng(20261028). Schreibt die Konfigurationstabelle fuer hpc/pbs/train_voll.pbs.

Aufruf:  python -m hpo.voll_auswahl > hpc/voll_konfigurationen.tsv
"""

import numpy as np

from . import study as S

AUSWAHL_SEED = 20261028
N_STUFE1 = 10
SCHON_VOLL = ("t025", "t027")  # Verifikationslaeufe vom 23.10.


def main():
    trials = {t["id"]: t for t in S.initial_trials()}
    pool = [f"t{i:03d}" for i in range(S.N_CONFIGS) if f"t{i:03d}" not in SCHON_VOLL]
    rng = np.random.default_rng(AUSWAHL_SEED)
    auswahl = sorted(rng.choice(pool, N_STUFE1, replace=False).tolist())
    print("# name\tlr\tweight_decay\tdropout\ttokens_per_step\tbeta2\tconstant_lr\tart")
    rows = ([(i, "verifikation") for i in SCHON_VOLL] + [("t081", "anker_code"), ("t084", "anker_paper")]
            + [(i, "zufall") for i in auswahl])
    for tid, art in rows:
        p = trials[tid]["params"]
        print(f"{tid}\t{p['lr']}\t{p['weight_decay']}\t{p['dropout']}\t{p['grad_accum'] * S.TOKENS_PER_MICROBATCH}"
              f"\t{p['beta2']}\t{int(p['constant_lr'])}\t{art}")


if __name__ == "__main__":
    main()
