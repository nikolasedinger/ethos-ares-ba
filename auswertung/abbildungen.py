"""Abbildungen und Tabellen für die Bachelorarbeit aus den Aggregaten (nur Aggregate, keine Patientendaten).

Erzeugt einheitlich gesetzte Vektorgrafiken (PDF) für paper-staging/fig/ und LaTeX-Tabellen für
paper-staging/tabellen/. Alle Zahlen kommen aus den unten genannten Dateien; nichts ist von Hand eingetragen
außer den als KONSTANTE markierten Angaben (mit Quelle).

Eingaben (unter --ergebnisse, Standard ~/Documents/uni/bachelor-arbeit/ergebnisse):
  hpo/results.csv, hpo/curves.csv                         Proxy-Suche (Stand 23.10.2026)
  voll/v_t*.o*, voll/verif_t02*.o*                        Läufe in voller Länge (Trainingslogs)
  cluster/ethos-ares/*.o*, cluster/ethos-hpo/*.o*         Baseline, Seeds, Inferenz, Worker (Logs)
  cluster/auswertung/ff1_23994426_hpc_batch/ergebnis.json FF1 und FF2 (c)
  cluster/auswertung/kontext_23995026_hpc_batch/ergebnis.json  Kontextlänge

Aufruf:  python auswertung/abbildungen.py --ergebnisse <ordner> --fig <paper-staging/fig> --tab <paper-staging/tabellen>
Benötigt numpy, scipy, matplotlib (Schrift STIX, Times-ähnlich wie newtx im Dokument).
"""

import argparse
import csv
import glob
import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, FuncFormatter, NullLocator  # noqa: E402
from scipy import stats  # noqa: E402

# ---------------------------------------------------------------- Stil
W = 6.5  # Textbreite in Zoll (\textwidth = 469,47 pt laut master.log)
BLAU, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRAU, GRID = "#1a1a1a", "#52514e", "#b5b4ae", "#e4e3df"


def stil():
    # STIX (bei matplotlib dabei) ist Times-ähnlich wie newtx im Dokument; TeX Gyre Termes als OTF wird von
    # matplotlib fehlerhaft als TrueType eingebettet, deshalb nicht verwendet.
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 10.5, "axes.titlesize": 10.5, "axes.labelsize": 10.5,
        "legend.fontsize": 9.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "axes.titlelocation": "left",
    })


def de(x, n=4, vz=False):
    """Zahl mit Dezimalkomma; vz=True mit Vorzeichen (echtes Minus)."""
    s = f"{x:+.{n}f}" if vz else f"{x:.{n}f}"
    return s.replace("-", "−").replace(".", ",")


def tex(s):
    """Vorzeichen für pdflatex: echtes Minus als Mathe-Minus."""
    return s.replace("\u2212", "$-$").replace("+", "$+$")


def komma(ax, achse="both"):
    """Dezimalkomma mit einheitlicher Stellenzahl je Achse (aus dem Tickabstand)."""
    def fmt(ticks):
        t = [v for v in ticks if np.isfinite(v)]
        n = max(next(d for d in range(6) if abs(round(v, d) - v) < 1e-9) for v in t) if t else 0
        return FuncFormatter(lambda v, p: f"{v:.{n}f}".replace(".", ",").replace("-", "\u2212"))
    if achse in ("x", "both") and ax.get_xscale() == "linear":
        ax.xaxis.set_major_formatter(fmt(ax.get_xticks()))
    if achse in ("y", "both") and ax.get_yscale() == "linear":
        ax.yaxis.set_major_formatter(fmt(ax.get_yticks()))


def gitter(ax):
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def speichern(fig, d, name):
    fig.savefig(Path(d) / f"{name}.pdf")
    fig.savefig(Path(d) / f"{name}.png", dpi=200)
    plt.close(fig)
    print("Abbildung", name)


# ---------------------------------------------------------------- Daten
def lies_log(dateien):
    """Validierungskurven aus Trainingslogs: {step: (mit Dropout, ohne Dropout)}, best_model-Schritte, Tokens/Schritt."""
    mit, ohne, best, tps, last = {}, {}, [], None, None
    for f in dateien:
        for line in open(f, errors="replace"):
            m = re.search(r"Tokens/Schritt (\d+)", line)
            if m and tps is None:
                tps = int(m.group(1))
            m = re.search(r"step (\d+): train loss [\d.]+, val loss ([\d.]+)", line)
            if m:
                last = int(m.group(1))
                mit[last] = float(m.group(2))
            m = re.search(r"step (\d+): val loss without dropout ([\d.]+)", line)
            if m:
                ohne[int(m.group(1))] = float(m.group(2))
            if "Saved the best model" in line:
                best.append(last)
    return dict(mit=mit, ohne=ohne, best=best[-1] if best else None, tps=tps or 2 ** 20)


def lies_results(e):
    return {r["id"]: r for r in csv.DictReader(open(e / "hpo" / "results.csv"))}


def lies_curves(e):
    c = {}
    for r in csv.DictReader(open(e / "hpo" / "curves.csv")):
        c.setdefault(r["id"], []).append((int(r["tokens"]), float(r["val_loss_no_dropout"])))
    return {k: sorted(v) for k, v in c.items()}


ZUFALL = ["t001", "t005", "t008", "t011", "t012", "t040", "t046", "t051", "t057", "t078"]
ANKER = ["t081", "t084"]
VERIF = ["t025", "t027"]
ALLE = ZUFALL + ANKER + VERIF
GRUPPE = {**{k: "z" for k in ZUFALL}, **{k: "a" for k in ANKER}, **{k: "v" for k in VERIF}}
FARBE = {"z": BLAU, "v": ORANGE, "a": AQUA}
MARKER = {"z": "o", "v": "s", "a": "D"}
LABEL = {"z": "zufällig gezogen (10)", "v": "Verifikation (t025, t027)", "a": "Anker Code (t081), Paper (t084)"}


def lies_voll(e):
    v = {}
    for k in ALLE:
        f = glob.glob(str(e / "voll" / f"v_{k}.o*")) + glob.glob(str(e / "voll" / f"verif_{k}.o*"))
        f = [x for x in f if "c1k" not in x and "c4k" not in x]
        assert len(f) == 1, (k, f)
        d = lies_log(f)
        d["ziel"] = d["ohne"][d["best"]]  # Zielgröße: Verlust ohne Dropout von best_model.pt (ARES-Regel)
        v[k] = d
    return v


# ---------------------------------------------------------------- Abbildungen
def abb_baseline(e, out):
    c = e / "cluster"
    laeufe = [("Baseline (Seed 42)", [c / "ethos-ares/baseline_code.o23530071"], BLAU),
              ("Seed 43", [c / "ethos-hpo/seed43.o23704868"], ORANGE),
              ("Seed 44", [c / "ethos-hpo/seed44.o23704871", c / "ethos-hpo/seed44r.o23763379"], AQUA)]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.7), gridspec_kw={"width_ratios": [1, 1.7]})
    for name, fs, col in laeufe:
        d = lies_log(fs)["mit"]
        x = sorted(d)
        y = [d[i] for i in x]
        mi = min(d.items(), key=lambda t: (t[1], t[0]))  # verwendeter Checkpoint = globales Minimum
        axs[0].plot([i / 1000 for i in x], y, color=col, lw=1.2, label=name)
        axs[1].plot([i / 1000 for i in x], y, color=col, lw=1.2)
        axs[1].scatter([mi[0] / 1000], [mi[1]], color=col, s=20, edgecolor="white", linewidth=1, zorder=3)
    a = axs[0]
    a.set_yscale("log")
    a.set_xlim(0, 30)
    a.yaxis.set_major_locator(FixedLocator([1, 2, 4, 8]))
    a.yaxis.set_major_formatter(FixedFormatter(["1", "2", "4", "8"]))
    a.yaxis.set_minor_locator(NullLocator())
    a.set_title("Anfang (logarithmisch)")
    a.legend(frameon=False)
    b = axs[1]
    b.set_ylim(0.855, 0.885)
    b.set_xlim(30, 200)
    b.axvline(100, color=INK2, lw=0.7, ls="--")
    b.text(102, 0.8842, "Ende des Abklingens", fontsize=8, color=INK2, va="top")
    b.set_title("ab Iteration 30.000")
    for a in axs:
        gitter(a)
        komma(a)
        a.set_xlabel("Iteration (Tausend)")
    axs[0].set_ylabel("Validierungsverlust (mit Dropout)")
    fig.tight_layout()
    speichern(fig, out, "baseline_val_kurven")


def abb_hpo_kurven(e, out):
    R, C = lies_results(e), lies_curves(e)
    stufen = [1.11e9, 3.33e9, 1.0e10, 3.0e10]
    fig, ax = plt.subplots(figsize=(W, 3.3))
    for k, pts in C.items():
        if R[k]["kind"] == "asha" and k not in ("t025", "t027", "t030"):
            ax.plot([p[0] for p in pts[1:]], [p[1] for p in pts[1:]], color=GRAU, lw=0.55, alpha=0.8, zorder=1)
    hervor = [("t081", BLAU, "-", "Code (t081)"), ("t082", BLAU, ":", None), ("t083", BLAU, ":", None),
              ("t084", AQUA, "-", "Paper (t084)"), ("t025", ORANGE, "-", "t025 (beste bei $B$)"),
              ("t027", ORANGE, "--", "t027 (zweitbeste bei $B$)"), ("t030", INK2, "-.", "t030 (beste in Stufe 1)")]
    for k, col, ls, lab in hervor:
        pts = C[k][1:]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, ls=ls, lw=1.3 if lab else 0.9, label=lab, zorder=3)
    ax.plot([], [], color=GRAU, lw=0.8, label="übrige Konfigurationen")
    for s, lab in zip(stufen, ["$B/27$", "$B/9$", "$B/3$", "$B$"]):
        ax.axvline(s, color=INK2, lw=0.5, ls=":", zorder=0)
        ax.text(s, 1.01, lab, ha="center", va="bottom", fontsize=8, color=INK2, transform=ax.get_xaxis_transform())
    ax.set_xscale("log")
    ax.set_xlim(2e8, 3.3e10)
    ax.set_ylim(0.84, 1.15)
    ax.xaxis.set_major_locator(FixedLocator([3e8, 1e9, 3e9, 1e10, 3e10]))
    ax.xaxis.set_major_formatter(FixedFormatter(["$3\\cdot10^{8}$", "$10^{9}$", "$3\\cdot10^{9}$", "$10^{10}$", "$3\\cdot10^{10}$"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("trainierte Tokens")
    ax.set_ylabel("Validierungsverlust ohne Dropout")
    gitter(ax)
    komma(ax, "y")
    ax.legend(frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(1, 0.97))
    fig.tight_layout()
    speichern(fig, out, "hpo_lernkurven")


def abb_hpo_stufe0(e, out):
    R = lies_results(e)
    asha = [r for r in R.values() if r["kind"] == "asha"]
    y = np.array([float(r["val_rung0"]) for r in asha])
    pars = [("Spitzen-Lernrate", "lr", True, 10), ("Weight Decay", "weight_decay", True, 10),
            ("Dropout", "dropout", False, None), ("Tokens je Schritt", "tokens_per_step", True, 2)]
    fig, axs = plt.subplots(1, 4, figsize=(W, 2.2), sharey=True)
    for ax, (lab, key, lg, base) in zip(axs, pars):
        x = np.array([float(r[key]) for r in asha])
        rho = stats.spearmanr(np.log(x) if lg else x, y).statistic
        jit = x * (1 + np.random.default_rng(1).uniform(-0.12, 0.12, len(x))) if key == "tokens_per_step" else x
        ax.scatter(jit, y, s=9, color=BLAU, alpha=0.75, lw=0, zorder=2)
        for k, col in (("t081", INK), ("t084", AQUA)):
            ax.scatter([float(R[k][key])], [float(R[k]["val_rung0"])], s=26, marker="D", color=col,
                       edgecolor="white", linewidth=0.8, zorder=3)
        if lg:
            ax.set_xscale("log", base=base)
        if key == "tokens_per_step":
            ax.xaxis.set_major_locator(FixedLocator([2 ** 18, 2 ** 19, 2 ** 20, 2 ** 21]))
            ax.xaxis.set_major_formatter(FixedFormatter(["$2^{18}$", "$2^{19}$", "$2^{20}$", "$2^{21}$"]))
            ax.xaxis.set_minor_locator(NullLocator())
        if key == "lr":
            ax.xaxis.set_major_locator(FixedLocator([1e-4, 1e-3]))
            ax.xaxis.set_major_formatter(FixedFormatter(["$10^{-4}$", "$10^{-3}$"]))
        if key == "weight_decay":
            ax.xaxis.set_major_locator(FixedLocator([1e-3, 1e-2, 1e-1]))
            ax.xaxis.set_major_formatter(FixedFormatter(["$10^{-3}$", "$10^{-2}$", "$10^{-1}$"]))
        ax.set_xlabel(lab)
        ax.set_title(f"$\\rho$ = {de(rho, 2, vz=True)}", fontsize=8.5)
        gitter(ax)
        komma(ax)
    axs[0].set_ylabel("Verlust ohne Dropout, Stufe 0")
    from matplotlib.lines import Line2D
    axs[0].legend(handles=[Line2D([], [], ls="", marker="o", ms=4, color=BLAU, label="Suche (81)"),
                           Line2D([], [], ls="", marker="D", ms=5, color=INK, label="Code-Anker"),
                           Line2D([], [], ls="", marker="D", ms=5, color=AQUA, label="Paper-Anker")],
                  frameon=False, fontsize=7.5, loc="upper right", handletextpad=0.2, borderaxespad=0.1)
    fig.tight_layout(w_pad=0.6)
    speichern(fig, out, "hpo_stufe0_parameter")


def abb_umkehr(e, out, V):
    """Gleiche Konfigurationen im Proxy (bis B) und in voller Länge: Umkehr der Rangfolge."""
    C = lies_curves(e)
    laeufe = [("t081", BLAU, "-", "Code (t081)"), ("t084", AQUA, "-", "Paper (t084)"),
              ("t025", ORANGE, "-", "t025"), ("t027", ORANGE, "--", "t027")]
    fig, axs = plt.subplots(1, 2, figsize=(W, 3.0), sharey=True, gridspec_kw={"width_ratios": [1, 1.5]})
    for k, col, ls, lab in laeufe:
        pts = C[k][1:]
        axs[0].plot([p[0] / 1e9 for p in pts], [p[1] for p in pts], color=col, ls=ls, lw=1.4, label=lab)
        axs[0].annotate(de(pts[-1][1], 4), (pts[-1][0] / 1e9, pts[-1][1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=8.5, color=col, va="center")
        d = V[k]
        x = [st * d["tps"] / 1e9 for st in sorted(d["ohne"])]
        y = [d["ohne"][st] for st in sorted(d["ohne"])]
        axs[1].plot(x, y, color=col, ls=ls, lw=1.4)
        axs[1].scatter([d["best"] * d["tps"] / 1e9], [d["ziel"]], s=20, color=col, edgecolor="white", linewidth=1, zorder=3)
        off = {"t025": (-2, -12), "t027": (-6, 11), "t081": (7, -3), "t084": (7, 3)}[k]
        axs[1].annotate(de(d["ziel"], 4), (d["best"] * d["tps"] / 1e9, d["ziel"]), xytext=off,
                        textcoords="offset points", fontsize=8.5, color=col, va="center", zorder=5,
                        bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))
    axs[0].set_title("Proxy-Suche bis $B = 3\\cdot10^{10}$ Tokens")
    axs[1].set_title("volle Länge, $1{,}05\\cdot10^{11}$ Tokens (Punkt: best_model.pt)")
    axs[0].set_xlim(0, 37)
    axs[1].set_xlim(0, 125)
    for a in axs:
        a.set_ylim(0.84, 0.90)
        a.set_xlabel("trainierte Tokens ($10^9$)")
        gitter(a)
        komma(a)
    axs[0].set_ylabel("Validierungsverlust ohne Dropout")
    axs[0].legend(frameon=False, loc="upper right")
    fig.tight_layout(w_pad=1.0)
    speichern(fig, out, "ff2b_umkehr")


def abb_proxy_voll(e, out, R, V):
    fig, ax = plt.subplots(figsize=(W * 0.8, 3.2))
    for g in ("z", "v", "a"):
        ks = [k for k in ALLE if GRUPPE[k] == g]
        ax.scatter([float(R[k]["val_rung0"]) for k in ks], [V[k]["ziel"] for k in ks], s=30, marker=MARKER[g],
                   color=FARBE[g], edgecolor="white", linewidth=1.1, zorder=3, label=LABEL[g])
    off = {"t040": (7, -10), "t081": (-26, 4), "t008": (5, 3), "t046": (-25, 3), "t025": (5, -9), "t027": (6, 2),
           "t005": (-25, -9)}
    for k in ALLE:
        ax.annotate(k, (float(R[k]["val_rung0"]), V[k]["ziel"]), xytext=off.get(k, (5, 3)),
                    textcoords="offset points", fontsize=7.5, color=INK2)
    ref = V["t081"]["ziel"]
    ax.axhline(ref, color=INK2, lw=0.7, ls="--", zorder=1)
    ax.set_ylim(0.846, 0.873)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([0.9, 1.0, 1.1, 1.2, 1.4, 1.6]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0,9", "1,0", "1,1", "1,2", "1,4", "1,6"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Proxy (Stufe 0): Verlust ohne Dropout (logarithmisch)")
    ax.set_ylabel("volle Länge: Verlust ohne Dropout")
    gitter(ax)
    komma(ax, "y")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    fig.tight_layout()
    speichern(fig, out, "ff2b_proxy_vs_voll")


def abb_voll_kurven(e, out, V):
    order = sorted(ALLE, key=lambda k: V[k]["ziel"])
    fig, axs = plt.subplots(3, 5, figsize=(W, 4.4), sharex=True, sharey=True)
    ref = V["t081"]
    rx = [s * ref["tps"] / 1e9 for s in sorted(ref["ohne"])]
    ry = [ref["ohne"][s] for s in sorted(ref["ohne"])]
    for ax, k in zip(axs.flat, order):
        d = V[k]
        x = [s * d["tps"] / 1e9 for s in sorted(d["ohne"])]
        y = [d["ohne"][s] for s in sorted(d["ohne"])]
        if k != "t081":
            ax.plot(rx, ry, color=GRAU, lw=1.0)
        ax.plot(x, y, color=FARBE[GRUPPE[k]], lw=1.4)
        ax.scatter([d["best"] * d["tps"] / 1e9], [d["ziel"]], s=16, color=FARBE[GRUPPE[k]], edgecolor="white",
                   linewidth=0.9, zorder=3)
        ax.set_title(f"{k}: {de(d['ziel'], 4)}", fontsize=8.5)
        ax.set_ylim(0.84, 0.92)
        ax.set_yticks([0.85, 0.87, 0.89, 0.91])
        gitter(ax)
        komma(ax)
    last = axs.flat[len(order)]
    last.axis("off")
    for g, y0 in (("z", 0.80), ("v", 0.62), ("a", 0.44)):
        last.plot([0.02, 0.22], [y0, y0], color=FARBE[g], lw=1.6, transform=last.transAxes)
        last.text(0.27, y0, {"z": "zufällig", "v": "Verifikation", "a": "Anker"}[g], va="center", fontsize=8,
                  transform=last.transAxes)
    last.plot([0.02, 0.22], [0.26, 0.26], color=GRAU, lw=1.2, transform=last.transAxes)
    last.text(0.27, 0.26, "t081 (Referenz)", va="center", fontsize=8, transform=last.transAxes)
    for ax in axs[-1]:
        ax.set_xlabel("Tokens ($10^9$)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Verlust o. Dropout")
    axs[1, -1].tick_params(labelbottom=True)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    speichern(fig, out, "ff2b_kurven")


def abb_ff2a(e, out, R, V):
    ids = [k for k in ALLE if k != "t084"]
    pars = [("Spitzen-Lernrate", "lr", True), ("Weight Decay", "weight_decay", True), ("Dropout", "dropout", False),
            ("Tokens je Schritt", "tokens_per_step", True)]
    fig, axs = plt.subplots(1, 4, figsize=(W, 2.3), sharey=True)
    ref = V["t081"]["ziel"]
    for ax, (lab, key, lg) in zip(axs, pars):
        for g in ("z", "v", "a"):
            ks = [k for k in ids if GRUPPE[k] == g]
            ax.scatter([float(R[k][key]) for k in ks], [V[k]["ziel"] for k in ks], s=22, marker=MARKER[g],
                       color=FARBE[g], edgecolor="white", linewidth=0.9, zorder=3)
        ax.axhline(ref, color=INK2, lw=0.7, ls="--", zorder=1)
        if lg:
            ax.set_xscale("log", base=2 if key == "tokens_per_step" else 10)
        if key == "tokens_per_step":
            ax.xaxis.set_major_locator(FixedLocator([2 ** 18, 2 ** 19, 2 ** 20, 2 ** 21]))
            ax.xaxis.set_major_formatter(FixedFormatter(["$2^{18}$", "$2^{19}$", "$2^{20}$", "$2^{21}$"]))
            ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(lab)
        gitter(ax)
        komma(ax)
    axs[0].set_ylabel("Verlust ohne Dropout")
    fig.tight_layout(w_pad=0.6)
    speichern(fig, out, "ff2a_voll_parameter")


def abb_kontext(e, out):
    K = json.load(open(e / "cluster/auswertung/kontext_23995026_hpc_batch/ergebnis.json"))
    res = {r["n_positions"]: r for r in K["ergebnisse"]}
    gr = list(K["zieltokens_je_historie"])
    n = K["zieltokens_je_historie"]
    tot = sum(n.values())
    lab = ["gesamt"] + [g.replace(">=", "≥").replace(",", "–").replace("[", "").replace(")", "") for g in gr]
    cnt = [100] + [100 * n[g] / tot for g in gr]
    fig, ax = plt.subplots(figsize=(W, 2.8))
    x = np.arange(len(lab))
    w = 0.36
    for off, L, col in ((-w / 2, 1024, BLAU), (w / 2, 4096, ORANGE)):
        d = [res[L]["verlust"] - res[2048]["verlust"]] + [res[L]["verlust_je_historie"][g] - res[2048]["verlust_je_historie"][g] for g in gr]
        ax.bar(x + off, d, width=w - 0.05, color=col, label=f"Kontext {L}", zorder=3)
    ax.axhline(0, color=INK2, lw=0.7)
    ax.axvline(0.5, color=INK2, lw=0.6, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n{de(c, 0)} %" for l, c in zip(lab, cnt)])
    ax.set_xlabel("eigene Patientenhistorie des Ziels in Tokens (Anteil der Zieltokens)")
    ax.set_ylabel("Verlustdifferenz zu Kontext 2048")
    gitter(ax)
    ax.grid(False, axis="x")
    komma(ax, "y")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    speichern(fig, out, "kontext_differenzen")


# ---------------------------------------------------------------- Tabellen
KOPF = "% Erzeugt von auswertung/abbildungen.py, nicht von Hand ändern.\n\\providecommand{\\ph}[1]{\\textcolor{red}{[#1]}}\n"


def tab_suchraum(out):
    t = KOPF + r"""\begin{table}[htbp]
  \centering
  \caption[Suchraum der Hyperparameter-Suche]{Suchraum der Hyperparameter-Suche mit den Werten von ARES-Code und ARES-Paper. Fest bleiben Architektur (6 Schichten, 12 Köpfe, Breite 768), Kontextlänge 2048, Mini-Batch 32, $\beta_1 = 0{,}9$, $\beta_2 = 0{,}95$ und Gradient Clipping 1,0.}
  \label{tab:suchraum}
  \begin{tabular}{llll}
    \toprule
    Parameter & Bereich & ARES-Code & ARES-Paper \\
    \midrule
    Spitzen-Lernrate & $10^{-4}$ bis $3\cdot10^{-3}$, log-gleichverteilt & $6\cdot10^{-4}$ & $4\cdot10^{-4}$ (konstant) \\
    Weight Decay & $10^{-3}$ bis $0{,}3$, log-gleichverteilt & $0{,}1$ & $0{,}01$ \\
    Dropout & $0$ bis $0{,}5$ in Schritten von $0{,}05$ & $0{,}3$ & $0{,}3$ \\
    Tokens je Schritt & $2^{18}$, $2^{19}$, $2^{20}$, $2^{21}$ & $2^{20}$ & -- \\
    \bottomrule
  \end{tabular}
\end{table}
"""
    (Path(out) / "tab_suchraum.tex").write_text(t)
    print("Tabelle tab_suchraum")


def tab_ff2c(e, out):
    E = json.load(open(e / "cluster/auswertung/ff1_23994426_hpc_batch/ergebnis.json"))["endpunkte"]
    namen = {"HM": "Mortalität", "IA": "Intensivaufnahme", "PS": r"Verl.\ Aufenthalt", "CO": "Kombiniert"}
    zeilen = []
    for k in ("HM", "IA", "PS", "CO"):
        b, c = E[k]["best"], E[k]["ff2c"]
        g = c["gegen_baseline"]
        ki = lambda v: tex(f"[{de(v[0], 4, True)}; {de(v[1], 4, True)}]")  # noqa: E731
        zeilen.append(f"    {namen[k]} & {de(c['kennzahlen']['auroc'], 3)} & {de(b['auroc'], 3)} & "
                      f"{tex(de(g['differenz'], 4, True))} & {ki(g['patienten_bootstrap_ki95'])} & {ki(g['ki95_mit_rollout_streuung'])} \\\\")
    t = KOPF + r"""\begin{table}[htbp]
  \centering
  \small
  \caption[Klinischer Vergleich t025 gegen Baseline]{Klinischer Vergleich der besten Konfiguration der Suche (t025, \texttt{best\_model.pt}) mit der Baseline auf denselben 10\,744 Fällen. Differenz t025 minus Baseline mit 95-\%-KI aus dem gepaarten Patienten-Bootstrap (Urteilsregel) und zusätzlich mit der Rollout-Streuung beider Läufe.}
  \label{tab:ff2c}
  \begin{tabular}{lccccc}
    \toprule
    Endpunkt & t025 & Baseline & Differenz & KI Patienten & KI mit Rollouts \\
    \midrule
""" + "\n".join(zeilen) + r"""
    \bottomrule
  \end{tabular}
\end{table}
"""
    (Path(out) / "tab_ff2c.tex").write_text(t)
    print("Tabelle tab_ff2c")


def walltime(f):
    t = open(f, errors="replace").read()
    m = re.findall(r"resources_used.walltime = (\d+):(\d+):(\d+)", t)
    return int(m[-1][0]) + int(m[-1][1]) / 60 + int(m[-1][2]) / 3600 if m else None


def tab_aufwand(e, out):
    c = e / "cluster"

    def gh(muster, gpus=4):
        s = 0.0
        fs = sorted(glob.glob(str(c / muster)))
        assert fs, muster
        for f in fs:
            w = walltime(f)
            assert w is not None, f
            s += w * gpus
        return s, len(fs)

    # KONSTANTE: seed44 (Job 23704871) wurde per qdel abgebrochen, die .o enthält keine Walltime.
    # Start laut Log 19.10. 23:05:58, qdel am 21.10. um 16:39 (Projektkontext) -> 41,55 h auf 4 GPUs.
    seed44 = 41.55 * 4
    teile = [
        ("Baseline-Training", *gh("ethos-ares/baseline_code.o*")),
        ("Seed-Training (zwei Läufe)", gh("ethos-hpo/seed43.o*")[0] + gh("ethos-hpo/seed44r.o*")[0] + seed44, 3),
        ("Inferenz FF1 (beide Checkpoints, Seeds)", 0.0, 0),
        ("Hyperparameter-Suche", gh("ethos-hpo/hpo_worker.o23732*")[0] + gh("ethos-hpo/hpo_worker.o23704276", 1)[0], 3),
        ("Verifikation (t025, t027)", *gh("ethos-hpo/verif_t02*.o*")),
        ("Volle Länge (12 Läufe)", *gh("ethos-hpo/v_t0[0-9][0-9].o*")),
        ("Klinischer Vergleich (t025)", *gh("ethos-ares/infer_t25*.o*")),
        ("Kontextlänge (2 Läufe, Auswertung)", gh("ethos-hpo/v_t081c*.o*")[0] + gh("ethos-hpo/kontext_eval.o*", 1)[0], 3),
    ]
    # Inferenz FF1: infer_hm (recent), infer_ia (recent), infer_hmb, infer_iab, infer_s43, infer_s44
    ff1 = sum(gh(m)[0] for m in ("ethos-ares/infer_hm.o23703914", "ethos-ares/infer_ia.o23589779",
                                  "ethos-ares/infer_hmb.o*", "ethos-ares/infer_iab.o*", "ethos-ares/infer_s4*.o*"))
    teile[2] = ("Inferenz FF1 (beide Checkpoints, Seeds)", ff1, 6)
    summe = sum(t[1] for t in teile)
    zeilen = [f"    {n} & {k} & {de(v, 0)} & {de(100 * v / summe, 0)}\\,\\% \\\\" for n, v, k in teile]
    t = KOPF + r"""\begin{table}[htbp]
  \centering
  \caption[Rechenaufwand in GPU-Stunden]{Rechenaufwand auf A100-GPUs in GPU-Stunden (Laufzeit mal Zahl der zugeteilten GPUs, aus den Joblogs). Nicht enthalten sind Testläufe und Messungen (zusammen unter 10 GPU-Stunden) sowie CPU-Jobs (Extraktion, Tokenisierung, Auswertung). Das Seed-Training enthält rund 68 GPU-Stunden, die durch fremd belegte GPUs verloren gingen.}
  \label{tab:aufwand}
  \begin{tabular}{lrrr}
    \toprule
    Teil & Jobs & GPU-h & Anteil \\
    \midrule
""" + "\n".join(zeilen) + f"""
    \\midrule
    Summe & {sum(t[2] for t in teile)} & {de(summe, 0)} & 100\\,\\% \\\\
    \\bottomrule
  \\end{{tabular}}
\\end{{table}}
"""
    (Path(out) / "tab_aufwand.tex").write_text(t)
    print("Tabelle tab_aufwand, Summe", round(summe))
    for n, v, k in teile:
        print(f"   {n:42} {k:3} {v:8.1f}")


def tab_festlegungen(out):
    # Inhalt aus docs/festlegungen_ff1_ff2.md (Überschriften und erste Absätze). Commit-Hashes bitte aus
    # git log -- docs/festlegungen_ff1_ff2.md eintragen (Platzhalter rot).
    # Commits aus: git log --format="%h %ad %s" --date=short -- docs/festlegungen_ff1_ff2.md (19.11.2026)
    z = [
        ("12.10.", "Kriterium FF1 (Toleranz 0,02), Suchraum, Budget $B$, Verifikation", "Baseline-Kurve", "jeder Inferenz", "70cf30b, fba1058 (12.10.)"),
        ("13.10.", "Festes Viertel der Testmenge", "Kostenmessung", "jeder AUROC", "7b51cef (13.10.)"),
        ("14.10.", "Umsetzung der Suche, Zielgröße ohne Dropout", "fehlendes \\texttt{model.eval()}", "Start der Suche", "eb333f7 (15.10.)"),
        ("15.10.", "Kriterium A/B ersetzt die Toleranz", "Rückfrage des Betreuers", "jeder AUROC", "eb333f7 (15.10.)"),
        ("21.10.", "Primärer Checkpoint \\texttt{best\\_\\allowbreak model.pt}", "Beleg in \\texttt{figures.ipynb}", "jeder AUROC", "54d91dc (21.10.)"),
        ("21.10.", "Rechendetails der Auswertung", "offene Rechenschritte", "jeder AUROC", "ad1009e (21.10.)"),
        ("23.10.", "Auswahl und Vergleich der Verifikation", "Ende der Suche", "Verifikationsläufen", "f981853 (23.10.)"),
        ("27.10.", "FF2 (c): t025 klinisch gegen Baseline", "Ergebnis der Verifikation", "Inferenz mit t025", "3bbac76 (29.10.)"),
        ("28.10.", "Übertragung auf volle Länge (14 Konfigurationen)", "Ergebnis der Verifikation", "diesen Läufen", "3bbac76 (29.10.)"),
        ("02.11.", "Kontextlänge 1024/4096 (vorgesehen seit 12.10.)", "Studie noch nicht gelaufen", "diesen Läufen", "98b85a9 (02.11.)"),
    ]
    def commit(c):
        h, dat = c.rsplit(" ", 1)
        return ", ".join(f"\\texttt{{{x.strip()}}}" for x in h.split(",")) + f"\\newline {dat}"
    zeilen = [f"    {d} & {i} & {a} & {v} & {commit(c)} \\\\" for d, i, a, v, c in z]
    t = KOPF + r"""\begin{table}[htbp]
  \centering
  \footnotesize
  \caption[Vorabfestlegungen und Ergänzungen]{Vorabfestlegungen und Ergänzungen (\texttt{docs/festlegungen\_ff1\_ff2.md}), jeweils als Commit vor den betroffenen Läufen oder Auswertungen. Die Ergänzung vom 28.10.\ wurde durch ein Ergebnis angeregt; die vom 27.10.\ trifft die Wahl des Modells für FF2~(c), die laut Ergänzung vom 23.10.\ nach der Verifikation vorgesehen war. Maßgeblich ist das Datum des Commits; alle Commits liegen vor den betroffenen Läufen bzw.\ Auswertungen.}
  \label{tab:festlegungen}
  \setlength{\tabcolsep}{4pt}
  \begin{tabularx}{\textwidth}{@{}l>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}p{0.2\textwidth}>{\raggedright\arraybackslash}p{0.15\textwidth}>{\raggedright\arraybackslash}p{0.14\textwidth}@{}}
    \toprule
    Datum & Inhalt & Anlass & festgelegt vor & Commit, Datum \\
    \midrule
""" + "\n".join(zeilen) + r"""
    \bottomrule
  \end{tabularx}
\end{table}
"""
    (Path(out) / "tab_festlegungen.tex").write_text(t)
    print("Tabelle tab_festlegungen")


def tab_mimic(out):
    # Tabellen laut scripts/meds/mimic/configs/event_configs-ed.yaml (ethos-ares 2d54383), geprüft 01.10.2026
    t = KOPF + r"""\begin{table}[htbp]
  \centering
  \caption[Verwendete Tabellen aus MIMIC-IV und MIMIC-IV-ED]{Von der Extraktion gelesene Tabellen aus MIMIC-IV~2.2 und MIMIC-IV-ED~2.2 (Konfiguration \texttt{event\_configs-ed.yaml} des ARES-Repositorys); dazu die Wörterbücher \texttt{d\_icd\_diagnoses} und \texttt{d\_icd\_procedures}.}
  \label{tab:mimic-tabellen}
  \begin{tabular}{ll}
    \toprule
    Modul & Tabellen \\
    \midrule
    \texttt{hosp} & \texttt{admissions}, \texttt{diagnoses\_icd}, \texttt{drgcodes}, \texttt{emar}, \texttt{hcpcsevents}, \\
     & \texttt{labevents}, \texttt{omr}, \texttt{patients}, \texttt{procedures\_icd}, \texttt{transfers} \\
    \texttt{ed} & \texttt{diagnosis}, \texttt{edstays}, \texttt{pyxis}, \texttt{triage}, \texttt{vitalsign} \\
    \texttt{icu} & \texttt{icustays} \\
    \bottomrule
  \end{tabular}
\end{table}
"""
    (Path(out) / "tab_mimic_tabellen.tex").write_text(t)
    print("Tabelle tab_mimic_tabellen")


def tab_voll(out, R, V):
    """Anhang: die 14 Läufe in voller Länge mit Hyperparametern, Proxy-Werten und Zielgröße."""
    art = {"t081": "Code", "t084": "Paper", "t025": "Verif.", "t027": "Verif."}

    def hoch(x):
        m, ex = f"{float(x):.1e}".split("e")
        return f"${m.replace('.', '{,}')}\\cdot10^{{{int(ex)}}}$"

    zeilen = []
    for k in sorted(V, key=lambda k: V[k]["ziel"]):
        r, d = R[k], V[k]
        o = d["ohne"]
        ende = o[max(o)]
        b3 = de(float(r["val_rung3"]), 4) if r.get("val_rung3") else "--"
        tok = d["best"] * d["tps"] / 1e9
        zeilen.append(f"    {k} & {art.get(k, 'zufällig')} & {hoch(r['lr'])} & {hoch(r['weight_decay'])} & "
                      f"{de(float(r['dropout']), 2)} & $2^{{{int(np.log2(d['tps']))}}}$ & "
                      f"{de(float(r['val_rung0']), 4)} & {b3} & {de(tok, 1)} & {de(d['ziel'], 4)} & {de(ende, 4)} \\\\")
    t = KOPF + r"""\begin{table}[htbp]
  \centering
  \footnotesize
  \setlength{\tabcolsep}{3.5pt}
  \caption[Konfigurationen in voller Trainingslänge]{Die 14 Konfigurationen in voller Trainingslänge ($1{,}05\cdot10^{11}$ Tokens), sortiert nach der Zielgröße. Art: Code- und Paper-Konfiguration, die beiden Verifikationsläufe und die zehn zufällig gezogenen. Verlust ohne Dropout in Stufe~0 und bei $B$ der Suche, Lage von \texttt{best\_model.pt} in Mrd.\ Tokens, Zielgröße (Verlust ohne Dropout von \texttt{best\_model.pt}) und Verlust am Ende des Trainings. Bei der Paper-Konfiguration ist die Lernrate konstant.}
  \label{tab:voll}
  \begin{tabular}{llllllllrll}
    \toprule
    & Art & Lernrate & Weight Decay & Dropout & Tok./Schritt & Stufe~0 & $B$ & best & Ziel & Ende \\
    \midrule
""" + "\n".join(zeilen) + r"""
    \bottomrule
  \end{tabular}
\end{table}
"""
    (Path(out) / "tab_voll.tex").write_text(t)
    print("Tabelle tab_voll")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ergebnisse", default=os.path.expanduser("~/Documents/uni/bachelor-arbeit/ergebnisse"))
    ap.add_argument("--fig", default=os.path.expanduser("~/Documents/uni/bachelor-arbeit/paper-staging/fig"))
    ap.add_argument("--tab", default=os.path.expanduser("~/Documents/uni/bachelor-arbeit/paper-staging/tabellen"))
    a = ap.parse_args()
    e = Path(a.ergebnisse)
    Path(a.fig).mkdir(parents=True, exist_ok=True)
    Path(a.tab).mkdir(parents=True, exist_ok=True)
    stil()
    R, V = lies_results(e), lies_voll(e)
    x = [float(R[k]["val_rung0"]) for k in ALLE]
    y = [V[k]["ziel"] for k in ALLE]
    print("Kontrolle Spearman n=14:", round(stats.spearmanr(x, y).statistic, 3), "(Statistik: ff2b_statistik.txt)")
    abb_baseline(e, a.fig)
    abb_hpo_kurven(e, a.fig)
    abb_hpo_stufe0(e, a.fig)
    abb_umkehr(e, a.fig, V)
    abb_proxy_voll(e, a.fig, R, V)
    abb_voll_kurven(e, a.fig, V)
    abb_ff2a(e, a.fig, R, V)
    abb_kontext(e, a.fig)
    tab_suchraum(a.tab)
    tab_ff2c(e, a.tab)
    tab_aufwand(e, a.tab)
    tab_festlegungen(a.tab)
    tab_mimic(a.tab)
    tab_voll(a.tab, R, V)


if __name__ == "__main__":
    main()
