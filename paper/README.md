# paper.tex

LaTeX source for the paper

> **B. Shatto, "Apparent Phantom Crossing as Template Bias: A Bounded Test Case with Λcos" (2026).**

`paper.tex` is the single source of truth: edit directly.

## Corrections (2026-12-23)

The manuscript here is v2.1.0's, unchanged. The code and records in this repository now correct it on these points.

1. **The BA template (§IV.B, Fig. 1).** The code used w₀ + w_a a(1−a)/(a²−2a+2), and the table prints that function. Barboza and Alcaniz's form is w₀ + w_a (1−a)/(a²+(1−a)²). With it the row reads w₀ = −1.010, w_a = 0.455, χ² = 1.54, in place of w₀ = −1.223, w_a = 2.869, χ² = 12.82. It still crosses w = −1, at z = 0.02. The other rows stand. `../figures/fig1_template_bias_overlay.pdf` is redrawn; the copy in `figures/` here is the manuscript's.
2. **The crossings depend on the matter density.** Every fit in §IV holds Ω_m at the input's 0.315. With Ω_m fitted, none of CPL, BA and JBP crosses w = −1, at any s₀ tried between 0.01 and 0.40 (`results/standard_sample/template_conditions.csv`, `analysis/records/template_fits.csv`). The statement that the bias "operates at any s₀ > 0" holds for fits with the density held.
3. **The shift parameter (§V.E).** The fits built R from Ω_m. The (1+z)³ coefficient of this model is α = Ω_m/(1 − s₀²), and R built from it changes the four-parameter fit's Ω_Λ from 0.696 to 0.701 and lets s₀ reach 0.32 (95%) instead of 0.07. The minimum χ² values and their differences stand. The chains the section quotes are `results/lcos_cmb_bareR_*` and `results/lcos_cmb_freeOL_bareR_*`.
4. **The falsification table (§VI).** These fits came after the criteria were published (v1.2.0, 7 May 2026). The first criterion excludes a positive (1+z) coefficient. With Ω_Λ free, supernovae and BAO give a positive one at 2.09σ (z > 0.01) and 3.63σ (full file); with Ω_Λ = 0.685 held, at 1.55σ and 0.92σ. The second criterion has to name the density it subtracts when Ω_Λ is fitted. With 1 − Ω_Λ of the fit, it is the same test of sign and gives the same answer. With 0.315, w_eff < −1 means that what is left is positive and falls with redshift. Supernovae and BAO show the fall at up to 1.98σ (z > 0.01) and 1.80σ (full file) within the BAO range, and pass 2σ beyond it, at z = 2.4 and 2.8. The criteria themselves are unchanged.
5. **Growth (§VI.C).** The comparison holds σ_8 fixed today. With the amplitude set early, by the CMB, the result depends on whether all of α clusters or only Ω_m does (`analysis/growth_fits.py`).
6. **Two sources (§I, §VII).** The manuscript credits Linder and Huterer (2005) with demonstrating a CPL bias, and Shafieloo, Sahni and Starobinsky (2009) with showing spurious phantom crossings. Neither paper shows that.
7. **One reference.** Barboza and Alcaniz (2008) is Phys. Lett. B 666, 415–419.

## Build

```bash
cd paper
make
```

Runs `pdflatex` + `bibtex` + `pdflatex` × 2. `paper.pdf` lands in this directory. `make clean` removes `.aux`, `.log`, `.bbl`, etc.

## Class

REVTeX 4.2 (`\documentclass[aps,prd,reprint,nofootinbib,longbibliography]{revtex4-2}`), the official LaTeX class for Physical Review D. Ships with TeX Live; no class files are bundled.

To switch from two-column reprint to single-column draft format, change `reprint` to `onecolumn` in `paper.tex`. PRD accepts either during review.

## Files

```
paper.tex            Single-source LaTeX (preamble + body + bibliography)
references.bib       17 entries, ref1..ref17, APS apsrev4-2 style
figures/             Self-contained copies of ../figures/
paper.pdf            Compiled output (10 pages, two-column)
Makefile             Build pipeline
```

## Reproducibility

`paper.pdf` numbers are reproducible from the deposited code in `..`:
- §4 (template-bias mocks) → `../scripts/template_bias.py`, `../scripts/threshold_scan.py`
- §5.2 (primary SN+BAO fit) → `../scripts/fit_lcdm.py`, `../scripts/fit_lcos.py`
- §5.3 (prior sensitivity, Table V) → `../scripts/prior_sensitivity.py`
- §5.4 (Ω_Λ scan) → `../scripts/fit_lcos.py --omega_lambda <val>` aggregated by `../scripts/omega_lambda_scan.py`
- §5.5 (CMB priors) → `../scripts/fit_lcdm_cmb.py`, `../scripts/fit_lcos_cmb.py`
- §5.5 (Savage-Dickey Bayes factor) → `../scripts/bayes_factor.py`
- §5.7 (wCDM) → `../scripts/fit_wcdm.py`
- §6.C (linear-growth, fσ_8 vs DESI DR1 FS) → `../scripts/growth.py`, `../scripts/compute_rsd_chi2.py`, `../scripts/make_growth_figures.py`
- Appendix A (clock exponents) → `../scripts/fit_clock_exponents.py`
