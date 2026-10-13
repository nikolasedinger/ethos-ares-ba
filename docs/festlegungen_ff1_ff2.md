# Vorab-Festlegungen für FF1 und FF2

Festgelegt am 12.10.2026 (Budget und Verifikationslänge nach Auswertung der Baseline-Kurve am selben Tag ergänzt), **vor** jeder Inferenz auf dem Testset. Der Commit-Zeitstempel dieser Datei dient als Beleg.
Stand der Daten: MEDS-Extraktion und Tokenisierung abgeschlossen (Kontrollzahlen stimmen mit ARES Tab. S6/S11 überein),
Baseline-Training (Code-Konfiguration, 200k Iterationen) abgeschlossen, noch keine AUROC berechnet.

## FF1: Reproduktionskriterium

**Referenzwerte:** ARES (GigaScience 2025, arXiv 2502.06124v4), Tabelle S1 Zeile „Overall“ und Tabellen S3–S5.

| Aufgabe | ARES AUROC [95-%-KI] | Rolle |
| --- | --- | --- |
| Krankenhausmortalität (HM) | 0,940 [0,932; 0,947] | primär |
| ICU-Aufnahme (IA) | 0,932 [0,928; 0,935] | primär |
| Verlängerter Aufenthalt (PS) | 0,853 [0,848; 0,858] | ergänzend |
| Kombinierter Endpunkt | 0,906 [0,902; 0,909] | ergänzend |
| Hospitalisierung bei Triage | 0,946 [0,944; 0,947] | ergänzend, falls Inferenzkosten es zulassen |
| Kritischer Verlauf in 12 h | 0,945 [0,941; 0,950] | ergänzend, falls Inferenzkosten es zulassen |
| Wiedervorstellung Notaufnahme 72 h | 0,745 [0,728; 0,762] | ergänzend, falls Inferenzkosten es zulassen |

Vergleichswert MEDS-Tab (Tab. S1): HM 0,887, IA 0,918.

**Reproduziert**, wenn für HM **und** IA gilt:
1. |AUROC_eigen − AUROC_ARES| ≤ 0,02, und
2. die eigene AUROC liegt über dem MEDS-Tab-Wert aus Tab. S1.

**Teilweise reproduziert**, wenn bei einem der beiden Endpunkte eine Bedingung verfehlt wird.
**Nicht reproduziert**, wenn bei beiden Endpunkten mindestens eine Bedingung verfehlt wird.

Ergänzende Aufgaben werden mit derselben Toleranz berichtet, entscheiden aber nicht über das Ergebnis.
Für jede Aufgabe wird zusätzlich das 95-%-KI der Differenz berichtet (eigenes Bootstrap-KI, Standardfehler
von ARES aus dessen KI zurückgerechnet).

**Voraussetzungen:** Code-Konfiguration aus `scripts/run_training.sh`, N = 100 Rollouts je Patient,
volles Testset (am 13.10. geändert auf ein festes Viertel, siehe „Änderung vom 13.10.2026“ unten). Jede
Abweichung davon wird angegeben, und das Ergebnis wird entsprechend gekennzeichnet.

**Checkpoint:** Primär `recent_model.pt` (wie in `scripts/run_inference.sh`, letzter Checkpoint bei
Iteration 199.500). Zweitauswertung mit `best_model.pt` (wie in den README-Beispielen), falls die
Inferenzkosten es zulassen. Welcher Checkpoint die Paper-Zahlen geliefert hat, ist nicht dokumentiert.

## FF2: Suche

**Verfahren:** Random Search mit ASHA (η = 3, 81 Konfigurationen, 4 Stufen B/27, B/9, B/3, B),
Zielgröße Validierungsverlust (`val_size=6`). **Budget B = 3 × 10¹⁰ Tokens je Versuch** (≈ 28.600 Iterationen
bei 2^20 Tokens je Schritt), festgelegt nach der Validierungskurve der Baseline: Minimum 0,8598 bei Iteration
105.000 (≈ 1,1 × 10¹¹ Tokens), danach flach (Streuung ±0,0002); B entspricht knapp einem Drittel dieses Horizonts.

**Suchparameter:**

| Parameter | Bereich | ARES-Code | ARES-Paper |
| --- | --- | --- | --- |
| Spitzen-Lernrate | 1e-4 bis 3e-3, log-uniform | 6e-4 | 4e-4 |
| Weight Decay | 1e-3 bis 0,3, log-uniform | 0,1 | 0,01 |
| Dropout | 0 bis 0,5, Schrittweite 0,05 | 0,3 | 0,3 |
| Tokens pro Optimierungsschritt | 2^18, 2^19, 2^20, 2^21 (über `gradient_accumulation_steps` 4/8/16/32) | 2^20 | – |

**Fest:** 6 Schichten, 12 Köpfe, Breite 768; β1 0,9; β2 0,95; Gradient Clipping 1,0; GELU; bf16;
Mikro-Batch 32; Kontext 2048. Aufwärmen, Abklingen und minimale Lernrate relativ zum Budget in der
Form der ARES-Konfiguration (2,5 % Aufwärmen, Cosinus bis 50 %, danach `min_lr` = lr/60).

**Feste Anker-Versuche** mit demselben Budget: Code-Konfiguration und Paper-Konfiguration
(konstante Lernrate 4e-4, Weight Decay 0,01, β2 0,999).

**Getrennt:** Kontextlänge 1024/2048/4096 mit der besten Konfiguration, Auswertung bei gleichen
Zielpositionen oder klinisch.

**Auswertung:** Unterschiede im Validierungsverlust werden nur oberhalb der aus den Seed-Wiederholungen
geschätzten Streuung interpretiert (Evaluationsrauschen allein ≈ ±0,0002).

**Rauschgrenze:** 3 Wiederholungen der Code-Konfiguration bei Budget B mit verschiedenen Seeds.
Dafür ein kleiner Patch (Seed-Parameter für Torch und Sampler, Voreinstellung wie bisher); die
Reproduktion (FF1) läuft auf unverändertem Code.

**Verifikation:** 2 Konfigurationen mit 100.000 Iterationen bei 2^20 Tokens je Schritt (≈ 1,05 × 10¹¹ Tokens),
Aufwärmen und Abklingen wie bei ARES, aber mit Abklingen bis 100.000. Begründung: Die Baseline konvergiert mit
dem Ende ihres Abklingens bei 100.000 Iterationen, die zweite Hälfte verbessert den Validierungsverlust nicht.
Die Baseline für FF1 bleibt der unveränderte Lauf mit 200.000 Iterationen.

**FF2 (c), „klinisch besser“:** Vergleich mit der Baseline auf denselben Testpatienten per gepaartem
Bootstrap; besser, wenn das 95-%-KI der AUROC-Differenz 0 ausschließt.

## Änderung vom 13.10.2026: Umfang der Inferenz

Beschlossen nach der Kostenmessung und **vor** jeder AUROC-Berechnung. Grund sind allein die gemessenen Kosten,
kein Ergebnis.

**Kostenmessung** (Job 23574946, 12.10., 1 × A100-80GB, `recent_model.pt`, N = 100, `subset=0.002` = 86 Fälle je
Aufgabe): HM 57,0 s je Fall, IA 32,6 s je Fall. Hochgerechnet auf das volle Testset (je 42.977 Fälle) ≈ 680 GPU-h
für HM und ≈ 390 GPU-h für IA, zusammen ≈ 1.070 GPU-h je Checkpoint, etwa das Achtfache des Baseline-Trainings.
Die Hochrechnung ist wegen stark rechtsschiefer Rollout-Längen unsicher (grob ±30 %).

**Neuer Umfang:** HM und IA werden auf einem festen Viertel des Testsets ausgewertet, über die Option `subset=0.25`
von `ethos_infer` mit dem Standard-Seed 42 (≈ 10.744 Fälle je Aufgabe, ≈ 270 GPU-h). Der ARES-Code zieht die
Teilmenge mit `np.random.seed(42)` und `np.random.choice(…, replace=False)`; das ergibt den Anfang einer festen
Zufallsreihenfolge des Testsets. Kleinere Teilmengen sind deshalb im Viertel enthalten, und das Viertel ließe sich
ohne Neuberechnung auf das volle Testset erweitern.

**Begründung, dass das Kriterium trägt** (eigene Rechnung): Gegenüber dem vollen Testset kommt die Streuung der
Teilmenge hinzu, ungefähr SE_voll · √3, also ≈ 0,0066 für HM und ≈ 0,0031 für IA (SE aus den ARES-KI). Eine
perfekte Reproduktion besteht |Δ| ≤ 0,02 damit bei HM mit etwa 98–99,8 % (je nachdem, ob das Testset mit dem von
ARES identisch ist), bei IA praktisch immer. Das eigene 95-%-KI wird bei HM etwa doppelt so breit (≈ ±0,015
statt ±0,0075).

**Kriterium unverändert.** Das Ergebnis wird als „auf einem Viertel des Testsets“ gekennzeichnet. Eine Erweiterung
auf das volle Testset ist nur zulässig, wenn sie vor der ersten AUROC-Berechnung beschlossen wird.

**Folgeänderungen:** Die Zweitauswertung mit `best_model.pt` entfällt als Plan und wird nur bei verbleibendem
Budget auf demselben Viertel gemacht (Validierungsverlust nur 0,0007 vom primären Checkpoint entfernt). FF2 (c)
nutzt dasselbe Viertel, damit der Vergleich mit der Baseline gepaart ist. Die Notaufnahme-Aufgaben bleiben
„falls die Inferenzkosten es zulassen“.
