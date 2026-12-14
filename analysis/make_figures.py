"""
make_figures.py -- figures for the manuscript, drawn from the CSV tables that
riclpm_sim_analysis.py writes.

    python make_figures.py --results ../results --outdir ../figures

Plain matplotlib; every figure is drawn at a full page width (7.2 in).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_ORDER = ["CLPM", "RICLPM", "LCMSR"]
MODEL_NAME = {"CLPM": "CLPM", "RICLPM": "RI-CLPM", "LCMSR": "LCM-SR"}
MODEL_COLOR = {"CLPM": "#7A7A7A", "RICLPM": "#C2410C", "LCMSR": "#1D4E89"}
MODEL_MARK = {"CLPM": "s", "RICLPM": "o", "LCMSR": "^"}
N_COLOR = {250: "#F4A261", 500: "#D9622B", 1000: "#8C2D04"}
N_MARK = {250: "o", 500: "s", 1000: "D"}
SV_LABEL = {0.0: r"$\sigma^2_\beta$ = 0", 0.02: r"$\sigma^2_\beta$ = .02", 0.06: r"$\sigma^2_\beta$ = .06"}
WAVES = [4, 6, 8]
META = "#6B6B6B"


def base_style():
    """Used when the script runs on its own."""
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def _letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold",
            fontsize=plt.rcParams["font.size"] + 1, va="bottom", ha="left")


def fig_type1(perf: pd.DataFrame):
    """RI-CLPM Type I error for the null Y->X path."""
    d = perf[(perf.model == "RICLPM") & (perf.param == "yx")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True,
                             gridspec_kw={"wspace": 0.06})
    for ax, (sv, lab) in zip(axes, SV_LABEL.items()):
        ax.axhspan(0.025, 0.075, color="#E5E5E5", lw=0, zorder=0)
        for n in (250, 500, 1000):
            s = d[(d.slope_var == sv) & (d.N == n)].sort_values("T")
            ax.plot(s["T"], s.pct_sig, marker=N_MARK[n], color=N_COLOR[n],
                    lw=1.4, ms=4.5, label=f"N = {n:,}")
        ax.set_title(lab)
        ax.set_xticks(WAVES)
        ax.set_xlim(3.6, 8.4)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("Waves (T)")
    axes[0].set_ylabel("Type I error, Y → X\n(share p < .05)")
    axes[0].text(4.0, 0.085, "acceptable\n.025–.075", fontsize=7, color=META,
                 va="bottom")
    axes[1].legend(loc="upper left", handlelength=1.6)
    for ax, s in zip(axes, "abc"):
        _letter(ax, s, dx=-0.10 if s != "a" else -0.30)
    return fig


def fig_bias(perf: pd.DataFrame, N: int = 500):
    """Bias of the lagged estimates by model, waves and slope variance."""
    d = perf[perf.N == N]
    cols = [("xy", "rel_bias", "Relative bias, X → Y"),
            ("yx", "bias", "Bias, Y → X (true 0)"),
            ("arx", "bias", "Bias, autoregression X")]
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.2), sharex=True,
                             gridspec_kw={"hspace": 0.18, "wspace": 0.38})
    lims = {"xy": (-0.55, 0.15), "yx": (-0.01, 0.095), "arx": (-0.02, 0.43)}
    for r, sv in enumerate(SV_LABEL):
        for c, (par, col, lab) in enumerate(cols):
            ax = axes[r, c]
            if par == "xy":
                ax.axhspan(-0.10, 0.10, color="#E5E5E5", lw=0, zorder=0)
            ax.axhline(0, color="black", lw=0.6, zorder=1)
            for m in MODEL_ORDER:
                s = d[(d.model == m) & (d.param == par) & (d.slope_var == sv)].sort_values("T")
                ax.plot(s["T"], s[col], marker=MODEL_MARK[m], color=MODEL_COLOR[m],
                        lw=1.4, ms=4.5, label=MODEL_NAME[m])
            ax.set_ylim(*lims[par])
            ax.set_xticks(WAVES)
            ax.set_xlim(3.6, 8.4)
            if r == 0:
                ax.set_title(lab)
            if r == 2:
                ax.set_xlabel("Waves (T)")
            if c == 0:
                ax.set_ylabel(SV_LABEL[sv])
    axes[0, 1].legend(loc="upper left", handlelength=1.6)
    for k, ax in enumerate(axes.flat):
        _letter(ax, "abcdefghi"[k], dx=-0.30)
    return fig


def fig_fit(perf: pd.DataFrame, fit: pd.DataFrame):
    """RI-CLPM: Type I error against fit-index pass rate and chi-square rejection."""
    t1 = perf[(perf.model == "RICLPM") & (perf.param == "yx")][["cond", "T", "N", "slope_var", "pct_sig"]]
    f = fit[fit.model == "RICLPM"][["cond", "pass_all3", "chi_reject"]]
    d = t1.merge(f, on="cond")
    T_COLOR = {4: "#9ECAE1", 6: "#4292C6", 8: "#08306B"}
    SV_MARK = {0.0: "o", 0.02: "s", 0.06: "^"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharex=True,
                             gridspec_kw={"wspace": 0.30})
    for ax, col, lab in zip(axes, ["pass_all3", "chi_reject"],
                            ["Share meeting CFI, RMSEA\nand SRMR cutoffs",
                             "χ² rejection rate (α = .05)"]):
        ax.axvspan(0.025, 0.075, color="#E5E5E5", lw=0, zorder=0)
        for _, r in d.iterrows():
            ax.scatter(r.pct_sig, r[col], marker=SV_MARK[r.slope_var],
                       s=10 + r.N / 40, facecolor=T_COLOR[r["T"]],
                       edgecolor="black", lw=0.4, zorder=3)
        ax.set_ylabel(lab)
        ax.set_xlabel("Type I error, Y → X")
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.04, 1.04)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", mfc=T_COLOR[t], mec="black", mew=0.4,
                ms=6, label=f"T = {t}") for t in WAVES]
    h += [Line2D([], [], ls="", marker=SV_MARK[s], mfc="white", mec="black",
                 ms=6, label=SV_LABEL[s]) for s in SV_MARK]
    axes[0].legend(handles=h, loc="lower left", ncol=2, handletextpad=0.2,
                   columnspacing=0.8, bbox_to_anchor=(0.02, 0.22))
    for ax, s in zip(axes, "ab"):
        _letter(ax, s, dx=-0.24)
    return fig


def fig_selection(sel: pd.DataFrame, ic: str = "BIC"):
    """Share of replications in which each model had the lowest IC."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True,
                             gridspec_kw={"wspace": 0.06})
    HATCH = {"CLPM": "///", "RICLPM": "", "LCMSR": ""}
    for ax, sv in zip(axes, SV_LABEL):
        s = sel[sel.slope_var == sv].sort_values(["T", "N"])
        x = np.arange(len(s)) + np.repeat([0, 0.6, 1.2], 3)
        bottom = np.zeros(len(s))
        for m in MODEL_ORDER:
            v = s[f"{ic}_{m}"].to_numpy()
            ax.bar(x, v, bottom=bottom, width=0.85, color=MODEL_COLOR[m],
                   edgecolor="white", lw=0.4, hatch=HATCH[m], label=MODEL_NAME[m])
            bottom += v
        ax.set_xticks(x)
        ax.set_xticklabels([f"{n // 1000}k" if n >= 1000 else str(n) for n in s.N],
                           rotation=90)
        for k, t in enumerate(WAVES):
            ax.text(x[3 * k + 1], -0.30, f"T = {t}", ha="center", va="top",
                    transform=ax.get_xaxis_transform(), fontsize=8)
        ax.set_title(SV_LABEL[sv])
        ax.set_ylim(0, 1)
        ax.margins(x=0.02)
    axes[0].set_ylabel(f"Share with lowest {ic}")
    axes[2].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), handlelength=1.2)
    for ax, s in zip(axes, "abc"):
        _letter(ax, s, dx=-0.10 if s != "a" else -0.24)
    return fig


FIGURES = {
    "fig1_riclpm_type1.png": lambda p, f, s: fig_type1(p),
    "fig2_bias_by_model.png": lambda p, f, s: fig_bias(p),
    "fig3_fit_vs_type1.png": lambda p, f, s: fig_fit(p, f),
    "fig4_bic_selection.png": lambda p, f, s: fig_selection(s),
}


def make_all(perf, fit, sel, outdir: Path, style: bool = True):
    if style:
        base_style()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for name, fn in FIGURES.items():
        fig = fn(perf, fit, sel)
        fig.savefig(outdir / name)
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--outdir", required=True, type=Path)
    a = ap.parse_args()
    make_all(pd.read_csv(a.results / "performance_long.csv"),
             pd.read_csv(a.results / "fit_convergence.csv"),
             pd.read_csv(a.results / "model_selection.csv"), a.outdir)
