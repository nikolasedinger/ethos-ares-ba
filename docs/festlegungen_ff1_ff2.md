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

*Hinweis: Das folgende Kriterium mit der Toleranz 0,02 ist durch die „Ergänzung vom 15.10.2026“ (unten)
ersetzt und entscheidet nicht mehr über das Ergebnis. Es bleibt hier als ursprüngliche Fassung stehen.*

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

## Ergänzung vom 14.10.2026: Umsetzung der Suche

Festgelegt vor dem Start der Suche (Code in `hpo/`, Worker-Job `hpc/pbs/hpo_worker.pbs`).

**Zielgröße: Validierungsverlust ohne Dropout.** Der ARES-Code ruft nirgends `model.eval()` auf. Der
Validierungsverlust im Trainingslog (und damit 0,8598 der Baseline) wird deshalb mit aktivem Dropout
berechnet, und auch die Inferenz-Rollouts laufen mit aktivem Dropout (geprüft am 14.10.: ein Modell aus
`load_model_checkpoint` steht auf `training=True`, zwei Vorwärtsläufe derselben Eingabe unter
`inference_mode` liefern verschiedene Logits). Als Zielgröße würde der Verlust mit Dropout Konfigurationen mit
viel Dropout systematisch benachteiligen. Die Suche misst deshalb bei jeder Evaluation zusätzlich den
Validierungsverlust ohne Dropout auf denselben festen Validierungsfenstern (Patch `eval_mode_loss`) und nutzt
diesen als Zielgröße. Der Wert mit Dropout wird mitgeschrieben. FF1 bleibt unverändert (ARES-Code wie
veröffentlicht, also Inferenz mit Dropout); der Befund wird in der Arbeit berichtet.

**Budget in Einheiten von 2^21 Tokens:** B = 14.310 Einheiten = 3,0010 · 10¹⁰ Tokens, Stufen 530 / 1.590 /
4.770 / 14.310 Einheiten (B/27, B/9, B/3, B), Evaluation alle 106 Einheiten (≈ 2,2 · 10⁸ Tokens). So liegen
Stufen, Evaluationen und Lernraten-Schedule für alle vier Schrittgrößen auf ganzen Iterationen. Aufwärmen 358
Einheiten (2,5 %), Cosinus bis 7.155 Einheiten (50 %), danach `min_lr` = lr/60.

**ASHA** nach Li et al. (2020, Algorithmus 2), selbst implementiert (Zustand in einer Datei auf Project,
mehrere Worker-Jobs gleichzeitig). Eine Konfiguration rückt auf, sobald sie unter den bis dahin fertigen ihrer
Stufe im besten Drittel liegt. Asynchron rücken dadurch etwas mehr Konfigurationen auf als bei synchronem
Successive Halving (in Simulationen 29–31 / 11–14 / 4–8 statt 27 / 9 / 3); das gehört zum Verfahren und wird
mit den tatsächlichen Zahlen berichtet. Die 81 Konfigurationen werden vorab mit festem Startwert (20261013)
gezogen; Lernrate und Weight Decay auf 4 signifikante Stellen gerundet.

**Feste Läufe bis B (nicht Teil von ASHA):** Code-Konfiguration mit drei Seeds (Torch-Seed 42/43/44,
Datenreihenfolge 0/1/2; Seed 42/0 ist identisch mit der Einstellung aller ASHA-Konfigurationen) und
Paper-Konfiguration (Lernrate 4e-4 konstant nach demselben Aufwärmen von 2,5 %, Weight Decay 0,01,
β2 0,999, Schrittgröße und Dropout wie im Code; das Paper nennt kein Aufwärmen).

**Fortsetzen aus Checkpoints:** ASHA setzt aufgerückte Konfigurationen am Checkpoint fort, ebenso Segmente,
die wegen der Walltime aufgeteilt werden. Der Patch `resume_skip_data` setzt dabei die Datenreihenfolge an
der Stelle fort, an der der unterbrochene Lauf stand (sonst beginnt sie nach jedem Fortsetzen von vorn).
Getestet: Ein Lauf mit Unterbrechung und Fortsetzung ist ohne Dropout bitweise identisch mit einem
ununterbrochenen. Der Zufallszustand für Dropout wird nicht wiederhergestellt (statistisch gleichwertig).
Mit den Voreinstellungen der Patches (`seed=42`, `data_seed=0`, `resume_skip_data=false`,
`eval_mode_loss=false`) ist das Training bitweise identisch mit dem unveränderten ARES-Code.

## Ergänzung vom 15.10.2026: Reproduktionskriterium FF1 (ersetzt die Toleranz 0,02)

Festgelegt vor jeder AUROC-Berechnung (bis heute wurde keine AUROC berechnet, die Inferenzergebnisse wurden
nicht ausgewertet). Anlass: Die Toleranz 0,02 war gewählt, nicht abgeleitet; Rückfrage von Prof. Stegmaier am
15.10. Das neue Kriterium trennt zwei Fragen und kommt ohne frei gewählte Toleranz aus.

**Notation.** θ̂ = eigene AUROC auf dem festen Viertel des Testsets (`recent_model.pt`, N = 100; am 21.10. geändert auf `best_model.pt`, siehe unten), θ_A = ARES-Wert
aus Tab. S1 („Overall“): HM 0,940 [0,932; 0,947], IA 0,932 [0,928; 0,935]. MEDS-Tab (Tab. S1): HM 0,887,
IA 0,918. Alle Bootstrap-Verfahren mit festem Startwert, 2.000 Wiederholungen, falls nicht anders angegeben.

**A. Konsistenz (Vorhersageintervall).** Übertragung des Prinzips von Patil, Peng & Leek (2016) und
Spence & Stanley (2016): Bei einer perfekten Reproduktion ist θ̂ − θ_A näherungsweise normalverteilt mit
Mittelwert 0 und der Summe der Varianzen aller Zufallsquellen. A ist erfüllt, wenn
θ̂ ∈ θ_A ± 1,96 · √(V_sub + 2 · (V_seed + V_MC)).
- V_sub (Teilmenge statt volles Testset): SE²_Viertel · (1 − f) mit f = 10.744 / 42.977; SE_Viertel aus einem
  Bootstrap über Patienten (patient_id) auf dem Viertel.
- V_MC (100 Rollouts je Fall): Varianz der AUROC über 200 Bootstrap-Ziehungen der Rollouts innerhalb jedes
  Falls, Patienten fest.
- V_seed (Training): Stichprobenvarianz der AUROC über drei Trainingsläufe (Baseline und zwei Seed-Läufe, siehe
  unten) auf dem ersten Sechzehntel des Testsets, abzüglich des Rollout-Anteils dieser Läufe (V_MC auf dem
  Sechzehntel), nach unten bei 0 begrenzt. Weil auf dem Sechzehntel gemessen, eher zu groß (konservativ).
- Faktor 2: Seed- und Rollout-Streuung treten bei ARES und bei mir auf; für ARES wird dieselbe Streuung
  angenommen (nicht prüfbar).
- Primäres Szenario: Testset identisch mit ARES (Timeline- und Patientenzahlen stimmen exakt überein), daher kein
  Term für die Stichprobe des Testsets. Sensitivitätsanalysen: (i) Testset unabhängig, zusätzlich + SE²_A mit
  SE_A = halbe KI-Breite / 1,96 aus Tab. S1; (ii) V_seed an der oberen 95-%-Grenze (χ², 2 Freiheitsgrade).
- Rechnung auf der AUROC-Skala.

**C. Schlussfolgerung des Papers.** C ist erfüllt, wenn die untere Grenze des eigenen 95-%-KI (Bootstrap über
Patienten auf dem Viertel) über dem MEDS-Tab-Wert liegt, ETHOS also weiterhin besser ist als das beste
Vergleichsverfahren in Tab. S1.

**Urteil je Endpunkt (HM, IA):**
- A und C erfüllt: reproduziert.
- C erfüllt, A nicht: Schlussfolgerung bestätigt, Zahlenwert weicht mehr ab, als der Zufall erklärt (Ursache
  untersuchen).
- A erfüllt, C nicht: Zahlenwert mit ARES vereinbar, Überlegenheit gegenüber MEDS-Tab auf dem Viertel nicht
  gesichert.
- Weder A noch C: nicht reproduziert.

FF1 gilt als reproduziert, wenn beide Endpunkte „reproduziert“ sind; sonst wird das Urteil je Endpunkt berichtet.

**Immer berichtet:** θ̂ − θ_A mit 95-%-KI, alle Varianzterme einzeln, beide Sensitivitätsanalysen. Die frühere
Toleranz 0,02 wird nur noch beschreibend genannt (|θ̂ − θ_A| ≤ 0,02 ja/nein).

**Ergänzende Aufgaben:** PS und Composite stammen aus denselben Inferenzläufen und werden genauso geprüft (A mit
denselben Varianztermen, C gegen MEDS-Tab in Tab. S1). Notaufnahme-Aufgaben, falls gerechnet, nur beschreibend.

**Grenzen der Interpretation (vorab benannt):** (1) Hat ARES den besten von mehreren Läufen oder Checkpoints
berichtet, ist θ_A nach oben verzerrt und A schlägt bei einer korrekten Reproduktion eher fehl. (2) Gleiche
Streuung bei ARES ist angenommen. (3) Welcher Checkpoint die Paper-Zahlen lieferte, ist unbekannt (primär
`recent_model.pt`). (4) Inferenz mit aktivem Dropout wie im ARES-Code.

**Seed-Studie (Datengrundlage für V_seed).** Zwei zusätzliche Trainingsläufe nach dem Baseline-Protokoll
(`hpc/pbs/train_baseline.pbs`: Code-Konfiguration, 200.000 Iterationen, 4 GPUs), einzige Änderung Torch-Seed /
Datenreihenfolge 43 / 1 und 44 / 2 (Patch `seed`, `data_seed`, sonst Voreinstellungen). Inferenz HM und IA mit
`recent_model.pt`, N = 100, `subset=0.0625` (erstes Sechzehntel, 2.686 Fälle). Diese Fälle sind wegen der
festen Zufallsreihenfolge im Viertel enthalten; die Baseline-Werte dafür stammen aus deren Viertel-Lauf. Kosten
etwa 260 GPU-h Training und 134 GPU-h Inferenz. Drei Läufe liefern nur die Größenordnung der Seed-Streuung; so
wird es berichtet.

## Ergänzung vom 21.10.2026: Primärer Checkpoint ist `best_model.pt`

Festgelegt vor jeder AUROC-Berechnung (die bisherigen Inferenzergebnisse wurden nicht ausgewertet).

**Neuer Beleg:** Das Notebook `notebooks/figures.ipynb`, das die Tabellen und Abbildungen des Papers erzeugt, liest
die Ergebnisse aus dem Ordner `mimic_ed_layer_6_do_0.3_best_l5gzyv8t`. `scripts/run_inference.sh` benennt den
Ergebnisordner `<dataset>_<model>_${model_variant%_*}`, aus `best_model.pt` wird also `…_best`, aus
`recent_model.pt` würde `…_recent`; `l5gzyv8t` ist die von `run_inference.py` angehängte wandb-Run-ID. Die
Paper-Zahlen stammen damit sehr wahrscheinlich von `best_model.pt`, obwohl das Skript `recent_model.pt` voreinstellt.

**Änderung:** Primärer Checkpoint für FF1 (θ̂ in Kriterium A und C) ist `best_model.pt` der Baseline, ausgewertet auf
demselben festen Viertel (HM und IA, N = 100). `recent_model.pt` wird Zweitauswertung auf denselben Fällen; der
Unterschied zwischen beiden wird gepaart berichtet. In der Seed-Studie wird entsprechend `best_model.pt` der beiden
Seed-Läufe ausgewertet (erstes Sechzehntel), damit V_seed zum primären Checkpoint passt.

**Auswertung wie im Paper (aus `figures.ipynb`, Zelle 16/18/20/22/34):** Risiko je Fall = Anteil der Rollouts mit
Ereignis nach Verwerfen der Rollouts, die nicht mit `token_of_interest` enden oder deren Token `TIMELINE_END` ist;
AUROC mit `roc_auc_score` (nicht die geglättete Gauß-Kurve); PS und Composite wie in den Festlegungen. Das Paper
berechnet KIs mit 1.000 Bootstraps über Fälle; diese werden zum Vergleich mit berichtet, für A und C gelten die
Verfahren aus der Ergänzung vom 15.10.

## Ergänzung vom 21.10.2026 (2): Rechendetails der Auswertung

Festgelegt vor jeder AUROC-Berechnung. Die Ergänzung vom 15.10. lässt einige Rechenschritte offen; sie werden hier
so festgelegt, wie sie in `auswertung/ff1.py` umgesetzt sind (Job `hpc/pbs/auswertung.pbs`).

**Risiko, Label, AUROC.** Verwerfen der Rollouts, Risiko je Fall und Label wie in der Ergänzung vom 21.10. (in der
Sandbox auf synthetischen Daten geprüft: identisch mit `preprocess_inference_results` und den Filtern aus
`figures.ipynb`). AUROC als Mann-Whitney-Statistik mit halber Wertung bei Gleichstand, gleich `roc_auc_score`.

**Zufall.** Alle Bootstraps mit festem Startwert 20261021, je Zweck ein eigener Zufallsstrom.

**Patienten-Bootstrap (SE, KI, Kriterium C).** 2.000 Ziehungen von Patienten mit Zurücklegen; jede Aufnahme eines
gezogenen Patienten zählt so oft, wie der Patient gezogen wurde. SE = Standardabweichung der 2.000 AUROCs,
95-%-KI = 2,5- und 97,5-%-Perzentil. KI der Differenz zu ARES = dieses KI minus θ_A.

**V_sub** = SE² · (1 − f) mit f = Fallzahl / Testsetgröße laut Inferenzlog (10.744 / 42.977). Weil die Teilmenge
über Fälle und nicht über Patienten gezogen wurde, ist der Patienten-Bootstrap hier leicht konservativ (in einer
Simulation mit synthetischen Daten etwa 20 % zu große Varianz); das festgelegte Verfahren bleibt.

**V_MC.** 200 Ziehungen. Je Fall werden alle Rollouts, auch die später verworfenen, mit Zurücklegen neu gezogen,
dann wie im Paper verworfen und gemittelt; ein Fall ohne gültigen Rollout fällt in dieser Ziehung weg.
V_MC = Varianz der 200 AUROCs.

**V_seed.** Fälle = gemeinsame Fälle der drei Läufe (Baseline-Viertel auf die Fälle der Seed-Läufe eingeschränkt).
s² = Stichprobenvarianz (n − 1) der drei AUROCs, V_MC je Lauf auf diesen Fällen wie oben.
V_seed = max(0, s² − Mittelwert der drei V_MC). Obere Grenze für die Sensitivitätsanalyse: einseitige
95-%-Grenze 2 · s² / χ²₀,₀₅(2) = 2 · s² / 0,1026, davon ebenso der mittlere V_MC abgezogen, nach unten bei 0
begrenzt.

**Vollständigkeit.** Ein Lauf wird nur bewertet, wenn die Fallzahl dem Soll entspricht und jeder Fall 100 Rollouts
hat. Sonst gibt es kein Urteil; die Abweichung wird berichtet.

**Nur zum Vergleich berichtet.** Fall-Bootstrap wie im Paper (1.000 Ziehungen, Perzentil; die Ziehungen des Papers
selbst sind nicht reproduzierbar). Unterschied `best_model.pt` − `recent_model.pt`: gepaarter Patienten-Bootstrap
(gleiche Gewichte für beide), zusätzlich ein KI mit der Rollout-Streuung beider Läufe
(Differenz ± 1,96 · √(SE² + V_MC,best + V_MC,recent)).

**Referenzwerte für PS und Composite** (Tab. S1, arXiv v4, wie für HM und IA): PS 0,853 [0,848; 0,858],
MEDS-Tab 0,815; Composite 0,906 [0,902; 0,909], MEDS-Tab 0,879.

## Ergänzung vom 23.10.2026: Umsetzung der Verifikation (FF2 b)

Festgelegt nach Abschluss der Suche und **vor** dem Start der Verifikationsläufe. Der Abschnitt „Verifikation“ oben
legt Anzahl, Länge und Schedule fest, aber nicht die Auswahl und den Vergleich; das wird hier ergänzt.

**Auswahl:** die zwei Konfigurationen mit dem kleinsten Validierungsverlust ohne Dropout bei B (Zielgröße der
Suche): t025 (lr 1,599e-3, Weight Decay 0,003464, Dropout 0,15; 0,8490) und t027 (lr 1,225e-3, Weight Decay
0,02232, Dropout 0,10; 0,8534). Beide nutzen 2^20 Tokens je Schritt, passen also zur Vorgabe oben. Nicht
ausgewählt wird t010, obwohl sie in den Stufen 0 und 1 vorne lag: Ihr Verlust stieg von B/3 (0,8601) nach B
(0,8675); das wird als Befund zur Stabilität der Rangfolge berichtet.

**Lauf:** 100.000 Iterationen, Aufwärmen 5.000, Cosinus-Abklingen bis 100.000, `min_lr` = lr/60 (Verhältnis der
ARES-Konfiguration 1e-5 / 6e-4, wie in der Suche), β2 0,95, Seed 42 / Datenreihenfolge 0 wie in der Suche, sonst
wie die Baseline (4 GPUs, Evaluation alle 1.500 Iterationen, `val_size=6`). Zusätzlich `eval_mode_loss=true`.
Job `hpc/pbs/train_verif.pbs`.

**Checkpoint:** `best_model.pt` nach der ARES-Regel (kleinster Validierungsverlust mit Dropout), wie bei Baseline und
Seed-Läufen. Muss ein Lauf fortgesetzt werden, gilt wie bei seed44 das Minimum über den ganzen Lauf.

**Vergleich mit der Baseline (Validierungsverlust ohne Dropout, dieselben Validierungsfenster):** Für Baseline,
seed43 und seed44 wird der Verlust ohne Dropout von `best_model.pt` nachträglich berechnet
(`auswertung/val_ohne_dropout.py`, Job `hpc/pbs/val_ohne_dropout.pbs`; geprüft an zwei Versuchen der Suche, deren
Wert im Training geloggt wurde). Verglichen wird der Wert von `best_model.pt` des Verifikationslaufs mit dem der
Baseline. Ein Unterschied gilt als echt, wenn er größer ist als die Spannweite der drei Code-Läufe (Baseline,
seed43, seed44) bei voller Länge. Berichtet werden außerdem die ganzen Lernkurven ohne Dropout und der Wert am Ende
(Iteration 99.000), damit eine spätere Überanpassung sichtbar bleibt.

**Klinischer Vergleich (FF2 c)** wird erst nach dem Ergebnis dieses Vergleichs entschieden (Kosten ≈ 270 GPU-h je
Checkpoint auf dem Viertel).

## Ergänzung vom 27.10.2026: FF2 (c), klinischer Vergleich

Festgelegt nach dem Ergebnis der Verifikation (die Ergänzung vom 23.10. sieht diese Entscheidung danach vor) und
**vor** jeder Inferenz mit einem Modell aus der Suche.

**Ergebnis, auf dem die Entscheidung beruht:** Beide Verifikationsläufe sind im Validierungsverlust ohne Dropout
schlechter als die Baseline (t025 0,8551, t027 ≈ 0,859, Baseline 0,8478; Spannweite der drei Code-Läufe 0,0001).
Der klinische Vergleich wird trotzdem gerechnet, weil er zeigt, ob sich ein Unterschied im Validierungsverlust
auch in der AUROC niederschlägt.

**Modell:** t025 (der bessere der beiden Verifikationsläufe), `best_model.pt` nach der ARES-Regel.

**Umfang:** dasselbe feste Viertel wie FF1 (`subset=0.25`, Startwert 42), HM und IA, N = 100; PS und Composite aus
denselben Läufen. Jobs mit `hpc/pbs/infer.pbs` (`MODEL=verif_t025`, `CKPTS=best`), Ergebniscontainer `vault_res`.

**Vergleich:** AUROC(t025) − AUROC(Baseline, `best_model.pt`) auf denselben Fällen, gepaarter Patienten-Bootstrap
(2.000 Ziehungen, gleiche Gewichte für beide Modelle, Perzentil-KI). „Klinisch besser“, wenn das 95-%-KI ganz über
0 liegt, „klinisch schlechter“, wenn es ganz unter 0 liegt, sonst „kein Unterschied nachweisbar“. Primär HM und IA,
PS und Composite ergänzend. Zusätzlich berichtet: KI mit der Rollout-Streuung beider Läufe (Normalapproximation).
Umgesetzt als Option `--compare` in `auswertung/ff1.py`.

**Teststärke (vorab, grob):** Beim gepaarten Vergleich `best` gegen `recent` der Baseline lag die halbe Breite des
Patienten-KI bei etwa 0,013 (HM) und 0,0024 (IA). Kleinere Unterschiede sind auf dem Viertel also nicht sicher
erkennbar; „kein Unterschied nachweisbar“ heißt deshalb nicht „gleich gut“.

## Ergänzung vom 28.10.2026: Übertragung der Proxy-Rangfolge auf die volle Länge (FF2 b)

Festgelegt nach dem Ergebnis der Verifikation und **vor** jedem Lauf dieser Ergänzung. Anlass: In voller Länge hat
sich die Rangfolge der Proxy-Suche umgekehrt (Code 0,8478, t025 0,8551, t027 ≈ 0,859; bei B umgekehrt), belegt aber
nur an drei Konfigurationen. Diese Ergänzung prüft den Befund an mehr Konfigurationen; sie wurde also durch ein
Ergebnis angeregt, und das wird in der Arbeit so berichtet. Sie ist **keine** weitere Suche nach einer besseren
Konfiguration: Das Ergebnis der geplanten Suche (keine Konfiguration besser als ARES in voller Länge) bleibt das
Ergebnis zu FF2.

**Volle Länge** heißt für alle Konfigurationen: 100.000 · 2^20 ≈ 1,05 · 10¹¹ Tokens wie in der Verifikation.
Iterationen, Aufwärmen (5 %), Cosinus-Abklingen bis zum Ende und Evaluationsabstand (alle 1,57 · 10⁹ Tokens)
werden über die Tokens je Schritt umgerechnet (2^18: 400.000 Iterationen, 2^19: 200.000, 2^20: 100.000,
2^21: 50.000). `min_lr` = lr/60, bei konstanter Lernrate `min_lr` = lr. Seed 42 / Datenreihenfolge 0 wie in der
Suche, `eval_mode_loss=true`, sonst wie die Baseline. Job `hpc/pbs/train_voll.pbs`, Konfigurationen in
`hpc/voll_konfigurationen.tsv`.

**Läufe:**
- 10 der 79 Konfigurationen der Proxy-Suche, die noch nicht in voller Länge trainiert wurden, gleichverteilt ohne
  Zurücklegen mit `numpy.random.default_rng(20261028)` (`hpo/voll_auswahl.py`; die Ziehung nutzt keine Ergebnisse).
  Gezogen: t001, t005, t008, t011, t012, t040, t046, t051, t057, t078.
- Die Code-Konfiguration (t081) nach genau diesem Protokoll. Der Baseline-Lauf eignet sich dafür nicht: Er lief bis
  200.000 Iterationen, sein `best_model.pt` liegt bei 105.000, also nach 5.000 zusätzlichen Iterationen mit
  minimaler Lernrate. Die Baseline bleibt der Referenzlauf für FF1.
- Der Paper-Anker (t084: konstante Lernrate 4e-4 nach Aufwärmen, Weight Decay 0,01, β2 0,999).
- t025 und t027 aus der Verifikation (gleiches Protokoll).

**Zielgröße** je Lauf: Validierungsverlust ohne Dropout von `best_model.pt` nach der ARES-Regel (aus dem Log). Weil
`best_model.pt` nach dem Verlust auf denselben Validierungsdaten gewählt wird, enthält die Zielgröße ein frühes
Stoppen; bei Konfigurationen, die überanpassen, misst sie den besten Zwischenstand. Zusätzlich berichtet: der Wert
am Ende und die ganze Kurve.

**FF2 (b), Hauptauswertung:** Spearman-Korrelation zwischen dem Proxy-Wert in Stufe 0 (für alle vorhanden) und dem
Wert in voller Länge über alle 14 Konfigurationen mit beiden Werten (t081, t084, t025, t027 und die 10 gezogenen).
**Ergänzend** dieselbe Korrelation nur über die 10 zufällig gezogenen, weil t025 und t027 wegen ihres Proxy-Werts
ausgewählt wurden und t081/t084 feste Anker sind. Weitere Stufen der Proxy-Suche nur beschreibend.
Teststärke vorab: Bei n = 10 ist ρ erst ab etwa 0,65 signifikant (α = 0,05), bei n = 14 ab etwa 0,54.

**FF2 (a) in voller Länge:** nur beschreibend (Verlust gegen jeden Parameter) auf den 13 Konfigurationen im
Suchraum (ohne Paper-Anker).

**Bessere Konfiguration als ARES:** Liegt eine Konfiguration in voller Länge unter t081, wird das nur beschreibend
berichtet (Unterschied, Rundung der Werte auf 4 Stellen, nur ein Seed); eine Verbesserung von ARES wird daraus nicht
abgeleitet, und es folgen weder weitere Suche noch klinischer Vergleich.

## Ergänzung vom 02.11.2026: Kontextlänge (FF2 a)

Festgelegt **vor** jedem Lauf dieser Ergänzung, aber nach den Ergebnissen von FF2 (b) und FF2 (c). Anlass: Die
Festlegung des Suchraums (12.10.) sieht die Kontextlänge als getrennte Studie vor („Kontextlänge 1024/2048/4096 mit
der besten Konfiguration, Auswertung bei gleichen Zielpositionen oder klinisch“), und FF2 (a) nennt sie ausdrücklich.
Die Studie ist bisher nicht gelaufen und wird hiermit nachgeholt; das wird in der Arbeit so berichtet.

**Konfiguration:** t081 (Code-Konfiguration), die beste Konfiguration in voller Länge (0,8482; t040 0,8483). Damit
prüft die Studie, ob die ARES-Wahl 2048 bei sonst unveränderter Konfiguration robust ist.

**Läufe:** Kontextlänge 1024 und 4096 nach dem Protokoll vom 28.10. (1,05 · 10¹¹ Tokens, 2^20 Tokens je Schritt,
100.000 Iterationen, Aufwärmen 5.000, Cosinus bis 100.000, `min_lr` = lr/60, Seed 42 / Datenreihenfolge 0,
Evaluation alle 1.500 Iterationen, `eval_mode_loss=true`). Mikro-Batch 32 bei 1024 (grad_accum 32), 16 bei 4096
(grad_accum 16), damit die Tokens je Schritt gleich bleiben und der Speicher auf 40-GB-Karten reicht; der Mikro-Batch
ändert nur die Aufteilung der Gradientenakkumulation. Kontext 2048 ist der vorhandene Lauf `voll_t081`. Die
Positionseinbettungen ändern die Parameterzahl (1024 × 768 ≈ 0,79 Mio., 2048: 1,57 Mio., 4096: 3,15 Mio.; übrige
Parameter 45,97 Mio.); das wird berichtet, nicht ausgeglichen. Job `hpc/pbs/train_voll.pbs` mit `CTX` und `MB`.

**Checkpoint:** `best_model.pt` nach der ARES-Regel (eigener Validierungsverlust mit Dropout).

**Zielgröße:** Verlust ohne Dropout auf denselben Zieltokens (`auswertung/kontext_eval.py`): alle Tokens des
Validierungsteils, die für keines der drei Modelle Trainingsziel waren, in Blöcken zu 256 Tokens; je Block und Modell
ein Fenster, das mit dem Block endet und die volle Fensterlänge des Modells nutzt (Patientenkontext am Fensteranfang
wie im Training); gewertet werden nur die 256 Zielpositionen. Jedes Ziel sieht damit fast die volle Kontextlänge des
Modells. Der im Training geloggte Validierungsverlust ist zwischen Kontextlängen nicht vergleichbar (anderer mittlerer
Kontext je Position, andere Fenster) und wird nur beschreibend berichtet.

**Zusätzlich beschreibend:** derselbe Verlust nach Länge der eigenen Patientenhistorie des Ziels (Tokens seit Beginn
der Timeline des Patienten: unter 512, 512–1.024, 1.024–2.048, 2.048–4.096, ab 4.096). Begründung: Eine Timeline hat
im Mittel ≈ 1.260 Tokens (Tab. S6: 360.992.947 Tokens / 285.620 Timelines); für viele Ziele bringt längerer Kontext
vor allem Tokens anderer Patienten.

**Urteil:** nur beschreibend, ein Seed je Kontextlänge. Unterschiede in der Größenordnung der Seed-Streuung der
Code-Konfiguration (Spannweite 0,0001 bei drei Läufen) und des Evaluationsrauschens werden nicht interpretiert. Keine
klinische Auswertung (≈ 270 GPU-h je Modell); die Wirkung der Kontextlänge auf die Inferenz (gleitendes Fenster
während der Rollouts) bleibt offen und wird als Grenze genannt. Keine weiteren Kontextlängen, keine Kombination mit
anderen Hyperparametern, keine weitere Suche.

**Kosten:** grob 2 × 55–85 GPU-h (eigene Schätzung: 1024 etwas schneller, 4096 etwa 1,3-mal langsamer als 2048)
plus unter 1 GPU-h für die Auswertung.
