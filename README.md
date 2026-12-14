# Unmodeled Slope Variance and Spurious Effects in Random Intercept Cross-Lagged Panel Models

Materials for a Monte Carlo study of what happens to the random intercept cross-lagged panel model (RI-CLPM) when people differ in how they change over time, not only in where they start.

Data are generated from a bivariate latent curve model with structured residuals (LCM-SR). Each data set is then analyzed with three models: the cross-lagged panel model (CLPM), the RI-CLPM and the LCM-SR. The design crosses:

| Factor | Levels |
|---|---|
| Sample size *N* | 250, 500, 1,000 |
| Number of waves *T* | 4, 6, 8 |
| Slope variance σ²β | 0, .02, .06 |

That gives 27 conditions × 3 analysis models × 500 replications, or 40,500 model estimations, all run in Mplus 9.1.1. X has a true lagged effect on Y (.20); Y has no effect on X.

## Main findings

- With slope variance, the RI-CLPM's autoregressions are inflated (by up to .31, or 77%). Its null Y → X path is biased upward, while the focal X → Y path stays within 10% of its true value.
- Type I error for the null path rises from .05 to as high as .99, and it gets **worse** with more waves and larger samples.
- Conventional CFI, RMSEA and SRMR cutoffs are met in at least 95% of replications in 9 of the 16 conditions with inflated Type I error.
- BIC-based selection between the RI-CLPM and the LCM-SR mostly reflects their mean structures, not slope variance.
- The LCM-SR is unbiased in every condition.

## Repository layout

```
mplus/                    83 Mplus input files + batch scripts
  00_CHECK_*.inp          N = 100,000 population checks (run first)
  <MODEL>_N<n>_T<t>_S<s>.inp   S0 / S02 / S06 = slope variance 0 / .02 / .06
  run_all_windows.bat, run_all_mac.command
  HOW_TO_RUN.txt          step-by-step instructions for Mplus
  output/mplus_output.zip all 83 .out files and 81 res_*.dat files from the runs
analysis/
  riclpm_sim_analysis.py  parses the Mplus output and computes every measure
  make_figures.py         draws the four figures from the CSV results
results/                  CSV output of the analysis script
  performance_long.csv    bias, relative bias, RMSE, coverage, power/Type I, MCSEs
  fit_convergence.csv     convergence, chi-square rejection, fit-index pass rates
  model_selection.csv     share of replications with the lowest AIC/BIC/aBIC
  table_*.csv             manuscript Tables 3, 4, S1, S2
figures/                  manuscript Figures 1-4
manuscript/               manuscript (.docx)
presentation/             final presentation slides (.pptx)
```

## Reproducing the results

**From the saved Mplus output** (no Mplus needed):

```bash
pip install -r requirements.txt
unzip mplus/output/mplus_output.zip -d mplus/output
python analysis/riclpm_sim_analysis.py --indir mplus/output --outdir results --figures
```

This rewrites every CSV in `results/` and draws the figures into `results/`. The manuscript's figures in `figures/` were drawn from the same CSVs with a slightly different plot style.

**From scratch** (needs Mplus; tested with version 9.1.1):

1. Run `mplus/00_CHECK_LCMSR_T4_S06.inp`. The LCM-SR should recover X → Y ≈ .20, Y → X ≈ 0 and autoregressions ≈ .40.
2. Run all simulation files (`run_all_windows.bat` or `run_all_mac.command`). Mplus writes each `.out` and `res_*.dat` file next to its input.
3. Run `python analysis/riclpm_sim_analysis.py --indir mplus --outdir results --figures`.

The three model files of each condition share one `SEED`, so all three models are fit to the same 500 data sets. The script uses this to compare AIC/BIC replication by replication. It also checks that the chi-square rejection rates computed from the `res_*.dat` files match the Mplus summaries; they agree to within .0005.

## Citation

If you use these materials, please cite the manuscript (see `CITATION.cff`):

> Fasanmi, S. (2026). *Unmodeled slope variance and spurious effects in random intercept cross-lagged panel models* [Manuscript submitted for publication]. Department of Psychology, Fordham University.

## License

Code: MIT (see `LICENSE`). Simulation inputs, outputs and results: CC BY 4.0.
