# Tests der HPO-Pipeline (Sandbox, ohne GPU, ohne MIMIC)

Laufen auf einem Rechner mit Python 3.12 und den Paketen aus `docker/requirements.txt` (torch CPU genügt).
Keine Patientendaten: `make_synthetic_data.py` erzeugt einen künstlichen tokenisierten Datensatz.

1. **Patch an `run_training.py`** (bitweiser Vergleich auf CPU, `cpu_wrapper.py` bildet cuda auf cpu ab und
   ersetzt DDP durch einen Durchreicher):
   - Original-Code (Tag `ares-2d54383`) gegen gepatchten Code mit Voreinstellungen: Gewichte und
     Optimiererzustand nach 20 Iterationen identisch.
   - Lauf 0→20 gegen 0→10 plus Fortsetzung 10→20 mit `resume_skip_data=true` (Dropout 0): identisch.
     Ohne `resume_skip_data` (ARES-Verhalten) nicht identisch, der Test erkennt also den Unterschied.
   - `eval_mode_loss=true` ändert das Training nicht (Gewichte identisch).
   Aufruf je Lauf: `torchrun --standalone --nproc_per_node=1 cpu_wrapper.py data_fp=<synth> val_size=0.1
   batch_size=4 n_positions=64 n_layer=1 n_head=2 n_embd=32 dropout=0.0 ... backend=gloo device=cuda`.
2. **Ablauf der Studie** mit `fake_train.py` statt `ethos_train` (`HPO_TRAIN_CMD="python3 hpo/tests/fake_train.py"`):
   mehrere Worker-Prozesse gleichzeitig, ein Worker mit SIGKILL an die ganze Session (Lease wird nach
   `HPO_STALE` neu vergeben), einer mit SIGTERM (Segment wird sauber angehalten), einer mit kurzer Walltime,
   ein simulierter Absturz (`FAKE_CRASH=t005:2120`, Versuch nach 3 Fehlern `failed`). `sim_check.py <studie>`
   prüft Vollständigkeit, lückenlose Lernkurven, Stufenwerte und ASHA-Promotionen.
3. **Worker mit echtem `ethos_train` auf CPU** (`HPO_TEST_ARGS` setzt ein Mini-Modell): ein Versuch einmal in
   einem Segment, einmal in zwei Segmenten (Abbruch nach 424 U, Fortsetzung durch Checkpoint-Kopie). Bis zum
   Abbruchpunkt identische Werte; danach kleine Unterschiede, weil der Dropout-Zufallszustand beim Fortsetzen
   nicht wiederhergestellt wird (statistisch gleichwertig, Datenreihenfolge identisch).
