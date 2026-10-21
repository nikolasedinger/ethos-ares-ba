# Tests der FF1-Auswertung (nur synthetische Daten)

Alle Daten hier sind erfunden (`fake_results.py`), keine MIMIC-Daten. Ausfuehren auf dem Laptop oder in der
Sandbox, nicht auf dem Login-Knoten.

- `test_auc.py`: AUROC aus `ff1.py` gegen `sklearn.metrics.roc_auc_score` (mit Bindungen und Gewichten) und die
  Aggregation je Fall gegen die Logik von `ethos.metrics.preprocess_inference_results` mit den Filtern aus
  `notebooks/figures.ipynb` (HM, IA, PS, Composite). Braucht scikit-learn.
- `calib.py`: Kalibrierung der Bootstraps auf Zaehlebene: V_MC gegen die echte Streuung bei neu gezogenen Rollouts,
  V_sub = SE^2 (1 - f) gegen die echte Streuung zufaelliger Viertel einer festen Testmenge, Patienten-SE gegen neue
  Testmengen.
- `make_layout.py ZIEL [normal|incomplete|twojobs]`: legt Ordner wie in `vault_res`/`vault_res_seed` an
  (`inference/<Aufgabe>/<Lauf>_subset<f>/<Job>/samples_*.parquet`, `logs/`), danach
  `python -m auswertung.ff1 --res ZIEL/res --res-seed ZIEL/res_seed --out ZIEL/out`.

Stand 21.10.2026 (Sandbox, numpy 2.2.2 / polars 1.21.0 wie im Container): AUROC weicht von sklearn hoechstens
um 1e-16 ab; Risiko, Label und Fallmenge stimmen exakt mit der ARES-Aggregation ueberein. V_MC geschaetzt 3,0e-5
gegen echt 3,2e-5; V_sub ueber Patienten-Bootstrap 1,25e-4, ueber Fall-Bootstrap 1,13e-4, echt 1,01e-4 (der
Patienten-Bootstrap ist hier also etwa 20 % konservativ, weil die Teilmenge ueber Faelle gezogen wird).
