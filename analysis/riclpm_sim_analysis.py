#!/usr/bin/env python3
"""
riclpm_sim_analysis.py
======================

Summarise the Mplus Monte Carlo study "Unmodeled slope variance and spurious
effects in random intercept cross-lagged panel models".

Reads, for every condition x analysis model:
  * <MODEL>_N<n>_T<t>_S<s>.out      Mplus output (Monte Carlo summary)
  * res_<MODEL>_N<n>_T<t>_S<s>.dat  per-replication RESULTS file

and writes CSV tables of
  * bias, relative bias, RMSE, coverage, power and Type I error for the
    four lagged parameters (X->Y, Y->X, AR of X, AR of Y), with Monte Carlo SEs
  * convergence, chi-square rejection, mean fit and the share of replications
    meeting CFI >= .95, RMSEA <= .06, SRMR <= .08 (each and jointly)
  * model selection by AIC, BIC and sample-size-adjusted BIC, counted
    replication by replication over the replications on which all three
    models converged (models in a condition share one SEED, so replication r
    is the same data set for all three)

Usage
-----
    python riclpm_sim_analysis.py --indir ../mplus --outdir ../results

Requires Python >= 3.8, numpy and pandas (matplotlib for --figures).
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Design constants (must match the MODEL POPULATION blocks of the .inp files)
# ----------------------------------------------------------------------------
TRUE = {"xy": 0.20, "yx": 0.00, "arx": 0.40, "ary": 0.40}
NREPS = 500
MODELS = ["CLPM", "RICLPM", "LCMSR"]
SLOPE_VAR = {"S0": 0.0, "S02": 0.02, "S06": 0.06}

# Row labels of the four lagged parameters in each model's MODEL RESULTS.
# Lagged paths are held equal over waves, so the wave-2 rows are read.
FOCAL = {
    "CLPM":   {"xy": ("Y2", "ON", "X1"),   "yx": ("X2", "ON", "Y1"),
               "arx": ("X2", "ON", "X1"),  "ary": ("Y2", "ON", "Y1")},
    "RICLPM": {"xy": ("WY2", "ON", "WX1"), "yx": ("WX2", "ON", "WY1"),
               "arx": ("WX2", "ON", "WX1"), "ary": ("WY2", "ON", "WY1")},
    "LCMSR":  {"xy": ("EY2", "ON", "EX1"), "yx": ("EX2", "ON", "EY1"),
               "arx": ("EX2", "ON", "EX1"), "ary": ("EY2", "ON", "EY1")},
}
PARAM_LABEL = {"xy": "X->Y", "yx": "Y->X", "arx": "AR X", "ary": "AR Y"}

FILE_RE = re.compile(r"^(CLPM|RICLPM|LCMSR)_N(\d+)_T(\d+)_(S0|S02|S06)$", re.I)
NUM = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eEdD][-+]?\d+)?"
MC_ROW_RE = re.compile(
    r"^\s{2,}(\S+)\s+((?:(?:%s|\*+)\s+){6}(?:%s|\*+))\s*$" % (NUM, NUM))
BLOCK_RE = re.compile(r"^\s(\S+)\s+(BY|ON|WITH|\|)\s*$")
SPECIAL_BLOCK_RE = re.compile(
    r"^\s(Means|Intercepts|Thresholds|Variances|Residual Variances)\s*$")


def _f(tok: str) -> float:
    """Mplus number -> float; asterisks (overflow) -> nan."""
    if "*" in tok:
        return float("nan")
    return float(tok.replace("D", "E").replace("d", "e"))


# ----------------------------------------------------------------------------
# .out parsing
# ----------------------------------------------------------------------------
def parse_replications(text: str) -> tuple[int, int]:
    m = re.search(r"Number of replications\s+Requested\s+(\d+)\s+Completed\s+(\d+)",
                  text)
    if not m:
        raise ValueError("replication counts not found")
    return int(m.group(1)), int(m.group(2))


def parse_npar(text: str) -> int:
    m = re.search(r"Number of Free Parameters\s+(\d+)", text)
    if not m:
        raise ValueError("number of free parameters not found")
    return int(m.group(1))


def _section(text: str, start: str, stops: tuple[str, ...]) -> str:
    i = text.find(start)
    if i < 0:
        return ""
    j = len(text)
    for s in stops:
        k = text.find(s, i + len(start))
        if 0 <= k < j:
            j = k
    return text[i:j]


def parse_model_results(text: str) -> dict:
    """Return {(lhs, op, rhs): (pop, avg, sd, se_avg, mse, cover, sig)}."""
    sec = _section(text, "\nMODEL RESULTS",
                   ("\nQUALITY OF NUMERICAL RESULTS", "\nTECHNICAL ",
                    "\nRESULTS SAVING INFORMATION", "\nSAVEDATA INFORMATION",
                    "\nBeginning Time", "\n     Beginning Time"))
    if not sec:
        raise ValueError("MODEL RESULTS section not found")
    rows, lhs, op = {}, None, None
    for line in sec.splitlines():
        b = BLOCK_RE.match(line)
        if b:
            lhs, op = b.group(1).upper(), b.group(2).upper()
            continue
        s = SPECIAL_BLOCK_RE.match(line)
        if s:
            lhs, op = s.group(1).upper(), "VALUE"
            continue
        r = MC_ROW_RE.match(line)
        if r and lhs is not None:
            vals = tuple(_f(t) for t in r.group(2).split())
            rows[(lhs, op, r.group(1).upper())] = vals
    if not rows:
        raise ValueError("no MODEL RESULTS rows parsed")
    return rows


def _mean_after(block: str, label: str) -> float:
    i = block.find(label)
    if i < 0:
        return float("nan")
    m = re.search(r"Mean\s+(%s)" % NUM, block[i:])
    return float(m.group(1)) if m else float("nan")


def parse_fit_summary(text: str) -> dict:
    """Monte Carlo summary of fit: means and chi-square rejection at .05."""
    fit = _section(text, "MODEL FIT INFORMATION", ("\nMODEL RESULTS",))
    out = {}
    chi = _section(fit, "Chi-Square Test of Model Fit",
                   ("RMSEA", "CFI/TLI", "SRMR", "Information Criteria",
                    "Chi-Square Test of Model Fit for the Baseline"))
    m = re.search(r"Degrees of freedom\s+(\d+)", chi)
    out["chi_df"] = int(m.group(1)) if m else np.nan
    out["chi_mean"] = _mean_after(chi, "Degrees of freedom")
    rej = np.nan
    for line in chi.splitlines():
        t = line.split()
        if len(t) >= 2 and re.fullmatch(NUM, t[0]) and abs(float(t[0]) - 0.05) < 1e-9:
            rej = float(t[1])
            break
    out["chi_reject_out"] = rej
    out["rmsea_mean_out"] = _mean_after(_section(fit, "RMSEA", ("CFI/TLI", "SRMR")), "Mean")
    cfitli = _section(fit, "CFI/TLI", ("SRMR", "Information Criteria", "RMSEA"))
    out["cfi_mean_out"] = _mean_after(cfitli, "CFI")
    out["tli_mean_out"] = _mean_after(cfitli, "TLI")
    out["srmr_mean_out"] = _mean_after(_section(fit, "SRMR", ("\n\n\n",)), "Mean")
    out["aic_mean_out"] = _mean_after(fit, "Akaike (AIC)")
    out["bic_mean_out"] = _mean_after(fit, "Bayesian (BIC)")
    return out


def parse_save_order(text: str) -> list[str]:
    """Item list of the RESULTS file, from RESULTS SAVING INFORMATION."""
    sec = _section(text, "RESULTS SAVING INFORMATION", ("Save file\n", "Save file "))
    i = sec.find("Order of data")
    if i < 0:
        raise ValueError("RESULTS SAVING INFORMATION / Order of data not found")
    items = []
    for line in sec[i + len("Order of data"):].splitlines():
        s = line.strip()
        if not s or s.startswith("("):
            continue
        items.append(s)
    return items


FIT_NAMES = [
    (r"^replication", "rep"),
    (r"^h0 log", "H0"), (r"^h1 log", "H1"),
    (r"scaling correction", None),
    (r"number of free parameters", "npar"),
    (r"akaike", "AIC"), (r"sample.size adjusted bic", "aBIC"),
    (r"bayesian", "BIC"),
    (r"chi.square\s*:\s*value", "chi"),
    (r"chi.square\s*:\s*degrees", "df"),
    (r"chi.square\s*:\s*p.value", "p"),
    (r"^cfi", "CFI"), (r"^tli", "TLI"),
    (r"rmsea\s*:\s*estimate", "RMSEA"), (r"^rmsea$", "RMSEA"),
    (r"^srmr", "SRMR"),
    (r"condition number", "cond"),
]


def _short(label: str) -> str:
    low = label.lower()
    for pat, name in FIT_NAMES:
        if re.search(pat, low):
            return name or re.sub(r"\W+", "_", low).strip("_")
    return re.sub(r"\W+", "_", low).strip("_")


def read_results_file(path: Path, order: list[str], npar: int) -> pd.DataFrame:
    """One row per replication: rep number and the fit values (estimates and
    SEs are kept as est_1..est_npar, se_1..se_npar)."""
    cols = []
    for item in order:
        low = item.lower()
        if low.startswith("parameter estimates"):
            cols += [f"est_{k+1}" for k in range(npar)]
        elif low.startswith("standard errors"):
            cols += [f"se_{k+1}" for k in range(npar)]
        else:
            cols.append(_short(item))
    toks = path.read_text().split()
    vals = np.array([_f(t) for t in toks], dtype=float)
    L = len(cols)
    if vals.size % L:
        raise ValueError(f"{path.name}: {vals.size} values not divisible by "
                         f"record length {L}; check RESULTS SAVING order")
    df = pd.DataFrame(vals.reshape(-1, L), columns=cols)
    df["rep"] = df["rep"].astype(int)
    return df.set_index("rep")


# ----------------------------------------------------------------------------
# Measures
# ----------------------------------------------------------------------------
def performance_rows(model: str, rows: dict, done: int) -> list[dict]:
    out = []
    for key, lab in FOCAL[model].items():
        if lab not in rows:
            raise KeyError(f"{model}: row {lab} not in MODEL RESULTS")
        pop, avg, sd, se_avg, mse, cover, sig = rows[lab]
        true = TRUE[key]
        if not math.isclose(pop, true, abs_tol=1e-6):
            print(f"  warning: {model} {lab} Population column {pop} != true "
                  f"{true}; Mplus coverage/MSE refer to {pop}", file=sys.stderr)
        bias = avg - true
        out.append(dict(
            param=key, label=PARAM_LABEL[key], true=true, average=avg, sd=sd,
            se_avg=se_avg, bias=bias,
            rel_bias=(bias / true) if true else np.nan,
            se_ratio=(se_avg / sd) if sd else np.nan,
            rmse=math.sqrt(mse) if math.isclose(pop, true, abs_tol=1e-6)
            else math.sqrt(bias ** 2 + sd ** 2),
            coverage=cover, pct_sig=sig,
            mcse_bias=sd / math.sqrt(done),
            mcse_coverage=math.sqrt(cover * (1 - cover) / done),
            mcse_sig=math.sqrt(sig * (1 - sig) / done),
        ))
    return out


def fit_rates(res: pd.DataFrame) -> dict:
    d = {}
    for c in ("CFI", "TLI", "RMSEA", "SRMR", "chi", "AIC", "BIC"):
        if c in res:
            d[f"{c.lower()}_mean"] = res[c].mean()
    d["chi_reject"] = (res["p"] < .05).mean() if "p" in res else np.nan
    ok_cfi = res["CFI"] >= .95
    ok_rmsea = res["RMSEA"] <= .06
    ok_srmr = res["SRMR"] <= .08
    d.update(pass_cfi=ok_cfi.mean(), pass_rmsea=ok_rmsea.mean(),
             pass_srmr=ok_srmr.mean(),
             pass_all3=(ok_cfi & ok_rmsea & ok_srmr).mean())
    return d


def selection(res_by_model: dict[str, pd.DataFrame]) -> dict:
    common = None
    for m in MODELS:
        idx = set(res_by_model[m].index)
        common = idx if common is None else common & idx
    common = sorted(common)
    d = {"n_common": len(common)}
    for ic in ("AIC", "BIC", "aBIC"):
        if not all(ic in res_by_model[m] for m in MODELS):
            continue
        tab = pd.DataFrame({m: res_by_model[m].loc[common, ic] for m in MODELS})
        best = tab.idxmin(axis=1)
        for m in MODELS:
            d[f"{ic}_{m}"] = (best == m).mean()
    return d


def write_manuscript_tables(perf, fit, sel, outdir: Path) -> None:
    """Tables 3, 4, S1 and S2 of the manuscript, one row per condition."""
    for m in MODELS:
        rows = []
        for (sv, T, N), g in perf[perf.model == m].groupby(["slope_var", "T", "N"]):
            g = g.set_index("param")
            rows.append(dict(
                sv=sv, T=T, N=N, R=int(g.completed.iloc[0]),
                xy_rb=g.loc["xy", "rel_bias"], xy_cov=g.loc["xy", "coverage"],
                xy_pow=g.loc["xy", "pct_sig"], yx_b=g.loc["yx", "bias"],
                yx_cov=g.loc["yx", "coverage"], yx_t1=g.loc["yx", "pct_sig"],
                ar_b=(g.loc["arx", "bias"] + g.loc["ary", "bias"]) / 2,
                ar_cov=(g.loc["arx", "coverage"] + g.loc["ary", "coverage"]) / 2))
        pd.DataFrame(rows).sort_values(["sv", "T", "N"]).to_csv(
            outdir / f"table_{m}.csv", index=False)
    f = fit[fit.model == "RICLPM"].merge(
        sel[["cond", "BIC_CLPM", "BIC_RICLPM", "BIC_LCMSR", "AIC_RICLPM",
             "AIC_LCMSR", "n_common"]], on="cond")
    f[["slope_var", "T", "N", "chi_reject", "pass_cfi", "pass_rmsea", "pass_srmr",
       "pass_all3", "rmsea_mean", "AIC_RICLPM", "BIC_RICLPM", "BIC_LCMSR",
       "BIC_CLPM", "n_common"]].sort_values(["slope_var", "T", "N"]).to_csv(
        outdir / "table_fit_selection.csv", index=False)


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--indir", required=True, type=Path,
                    help="folder with the .out and res_*.dat files")
    ap.add_argument("--outdir", required=True, type=Path)
    ap.add_argument("--figures", action="store_true",
                    help="also draw the figures (needs matplotlib)")
    a = ap.parse_args(argv)
    a.outdir.mkdir(parents=True, exist_ok=True)

    perf, fitrows, selrows, problems = [], [], [], []
    res_cache: dict[tuple, dict] = {}
    outs = sorted(p for p in a.indir.glob("*.out")
                  if FILE_RE.match(p.stem))
    if not outs:
        print(f"no simulation .out files in {a.indir}", file=sys.stderr)
        return 1
    for p in outs:
        model, n, t, s = FILE_RE.match(p.stem).groups()
        model, s = model.upper(), s.upper()
        cond = dict(N=int(n), T=int(t), slope_var=SLOPE_VAR[s], cond=f"N{n}_T{t}_{s}")
        text = p.read_text(errors="replace")
        try:
            req, done = parse_replications(text)
            npar = parse_npar(text)
            rows = parse_model_results(text)
            summ = parse_fit_summary(text)
        except Exception as e:  # keep going, report at the end
            problems.append(f"{p.name}: {e}")
            continue
        for r in performance_rows(model, rows, done):
            perf.append({**cond, "model": model, "completed": done, **r})
        frow = {**cond, "model": model, "requested": req, "completed": done,
                "convergence": done / req, "npar": npar, **summ}
        resf = p.with_name(f"res_{p.stem}.dat")
        if not resf.exists():  # Mplus may lower-case file names
            cands = [q for q in p.parent.glob("res_*.dat")
                     if q.name.lower() == resf.name.lower()]
            resf = cands[0] if cands else resf
        if resf.exists():
            try:
                res = read_results_file(resf, parse_save_order(text), npar)
                frow.update(n_res_records=len(res), **fit_rates(res))
                res_cache.setdefault(cond["cond"], {})[model] = res
            except Exception as e:
                problems.append(f"{resf.name}: {e}")
        else:
            problems.append(f"{resf.name}: missing")
        fitrows.append(frow)

    for c, d in sorted(res_cache.items()):
        if all(m in d for m in MODELS):
            N, T, S = re.match(r"N(\d+)_T(\d+)_(S\d+)", c).groups()
            selrows.append(dict(cond=c, N=int(N), T=int(T),
                                slope_var=SLOPE_VAR[S], **selection(d)))

    keys = ["slope_var", "T", "N", "model"]
    perf = pd.DataFrame(perf).sort_values(keys + ["param"])
    fit = pd.DataFrame(fitrows).sort_values(keys)
    sel = pd.DataFrame(selrows).sort_values(["slope_var", "T", "N"]) if selrows else pd.DataFrame()

    perf.to_csv(a.outdir / "performance_long.csv", index=False)
    fit.to_csv(a.outdir / "fit_convergence.csv", index=False)
    if len(sel):
        sel.to_csv(a.outdir / "model_selection.csv", index=False)

    # Cross-check: chi-square rejection from RESULTS file vs .out summary
    if "chi_reject" in fit and "chi_reject_out" in fit:
        diff = (fit["chi_reject"] - fit["chi_reject_out"]).abs().max()
        print(f"max |chi-square rejection (RESULTS file) - (.out)| = {diff:.4f}")

    print(f"parsed {fit.shape[0]} outputs; {len(sel)} conditions with all three models")
    if problems:
        print("problems:", *problems, sep="\n  ", file=sys.stderr)
    if len(sel):
        write_manuscript_tables(perf, fit, sel, a.outdir)
    if a.figures:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from make_figures import make_all  # noqa: E402
        make_all(perf, fit, sel, a.outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
