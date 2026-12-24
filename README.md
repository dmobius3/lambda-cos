# Λcos: a sine-clock deformation of ΛCDM

Code, data and source for the paper:

**B. Shatto, "A Sine-Clock Deformation of ΛCDM and the Sign of Its (1+z) Term" (2026).** [SSRN 7859883](https://ssrn.com/abstract=7859883)

The [PDF](paper/paper.pdf) and its source are in [`paper/`](paper/), whose README lists the record behind each table.

The paper replaces an earlier manuscript, "Apparent Phantom Crossing as Template Bias: A Bounded-Clock Deformation of ΛCDM", which versions v1.2.0 to v2.2.0 of this repository hold ([source and PDF](https://github.com/dmobius3/lambda-cos/tree/v2.2.0/paper), [corrections to it](https://github.com/dmobius3/lambda-cos/blob/v2.2.0/paper/README.md)). Its scripts and results are still here. **Section numbers in this README and in the scripts (§V.B or §5.2), Appendix A and Figs. 1–6 are the earlier manuscript's**, unless the text says "of the paper".

---

## The model

Λcos is a one-parameter deformation of flat ΛCDM:

$$\frac{H^2(z)}{H_0^2} = \alpha\,(1+z)^3 \;-\; \beta\,(1+z) \;+\; \Omega_\Lambda, \qquad \alpha = \frac{1-\Omega_\Lambda}{1-s_0^2}, \quad \beta = \alpha\,s_0^2$$

With s₀ = 0 it is flat ΛCDM. The (1+z) term is never positive, so its sign is something the data can count against the model.

---

## The paper's results

The paper uses the sample in DESI's own Pantheon+ likelihood: the 1590 light curves at z > 0.01, with the heliocentric redshift in the distance prefactor, and the 13 DESI DR2 BAO distances. The full file, all 1701 light curves, is fitted beside it.

Λcos needs a (1+z) coefficient B = −β ≤ 0. Fitted with either sign:

| | z > 0.01 | Full file |
|---|---|---|
| B, supernovae + BAO, Ω_Λ free | +0.175 (2.09σ) | +0.306 (3.63σ) |
| B, supernovae + BAO, Ω_Λ = 0.685 held | +0.013 (1.55σ) | +0.008 (0.92σ) |
| B, with the CMB distance priors too, Ω_Λ free, R built from α | +0.012 (0.33σ) | +0.062 (1.62σ) |
| B, with the CMB distance priors too, Ω_Λ free, R built from Ω_m | +0.004 (1.98σ) | +0.003 (1.82σ) |
| 95% limit on s₀ for Λcos, Ω_Λ = 0.685 held | 0.153 | 0.171 |
| 95% limit on s₀ for Λcos, Ω_Λ free | 0.42 | 0.35 |

Every B here has the sign Λcos excludes. The lean is largest with Ω_Λ free and no CMB, where it grows when the supernovae below z = 0.01 are kept. With Ω_Λ free and z > 0.01, two other combinations have the allowed sign, neither past 1.2σ: BAO with the CMB priors when R is built from α = Ω_m/(1 − s₀²), −0.054 (1.11σ), and supernovae with the CMB priors when R is built from Ω_m, −0.003 (0.75σ). BAO with the CMB priors has the excluded sign when R is built from Ω_m, +0.004 (2.15σ). On the full file, supernovae with the CMB priors and no BAO give +0.121 (2.53σ) with R built from α and −0.010 (2.26σ) with R built from Ω_m. [`criteria_grid.json`](analysis/records/criteria_grid.json) has all 15 combinations. Each σ is the square root of the change in χ² against B = 0. The fits in both columns use the heliocentric prefactor, except for the limit 0.171, which is the earlier manuscript's and has zHD throughout.

**The published criteria.** The earlier manuscript said what would falsify the model, first in v1.2.0 (7 May 2026). [`criteria_grid.py`](analysis/criteria_grid.py) reads the sign and w_eff parts of those criteria on every combination of the data, which is Table 5 of the paper. The size of a negative coefficient is not tested, because these fits take s₀ from it. Read at 2σ, the criterion for B is met by supernovae and BAO on both samples when Ω_Λ is free and there are no CMB priors. With those priors, and R built from α, it is the reverse: neither sample meets it when Ω_Λ is free, and both do when Ω_Λ = 0.685 is held, at 3.28σ and 3.03σ, where flat ΛCDM with a fitted matter density gains nearly as much. No Λcos fit that combines supernovae with BAO improves on flat ΛCDM.

**Templates.** Fitted to the supernova and BAO distances of Λcos at s₀ = 0.153, CPL, BA and JBP all cross w = −1 when the matter density is held at the input's 0.315. With the density fitted none does, at any s₀ tried between 0.01 and 0.40. With the CMB distance priors of the same history added to those distances and the density still fitted, none crosses if R is built from α. If R is built from Ω_m, all three cross, at every s₀ tried up to 0.153 ([`template_cmb.json`](analysis/records/template_cmb.json)).

- [`analysis/`](analysis/): the fits that are not chains, each script with its record. [`analysis/README.md`](analysis/README.md) lists them.
- [`results/standard_sample/`](results/standard_sample/): the production records of `scripts/run_standard_sample.py`, 28 jobs with their seeds, inputs and SHA-256 hashes in `provenance.json`. [`results/README.md`](results/README.md) says what was left out for size.

```bash
cd analysis
python check_records.py      # the production records against their hashes and summaries (seconds)
python run_all.py            # reruns every fit in this folder and compares it with its record (about ten minutes)

cd ../scripts
python run_standard_sample.py --rerun all    # reruns the 28 production jobs (hours; the longest chain alone took over four); needs a git clone
```

---

## The earlier manuscript's results

These use the full Pantheon+ file, with zHD in the distance prefactor.

- **Joint Pantheon+ + DESI DR2 BAO fit** for ΛCDM, Λcos, and wCDM (§V.B, §V.G)
- **Template-bias mock fits** across CPL, BA, JBP, and a three-parameter polynomial, with the matter density held at the mock's value (§IV.B)
- **CPL threshold scan** across $s_0 \in [0.01, 0.40]$ (§IV.C)
- **Prior sensitivity** for Λcos under flat, $s_0^2$, and $\log_{10}(s_0)$ priors (§V.C)
- **Ω_Λ sensitivity scan** across 0.680–0.715 (§V.D)
- **CMB distance priors** for flat ΛCDM, non-flat ΛCDM, Λcos at fixed Ω_Λ, and Λcos with Ω_Λ free (§V.E)
- **Savage-Dickey Bayes factor** at the $s_0$ prior boundary (§V.E)
- **Clock exponent comparison** for Models A, B, C, D (Appendix A)
- **Linear growth comparison** against DESI DR1 ShapeFit+BAO $f\sigma_{s8}$ at six tracer effective redshifts (§VI.C)
- **Figure generation** for Figs. 1–6

---

## Follow-up note: the γ-CDM diagnostic check

[`paper2/gamma_cdm_note.tex`](paper2/gamma_cdm_note.tex) ([compiled PDF](paper2/gamma_cdm_note.pdf)) is a short, standalone two-page note, **"A Diagnostic Check on a One-Parameter Matter-Exponent Deformation of ΛCDM."** It is not a revision of either paper above and does not depend on them: it studies a separate one-parameter deformation,

$$\frac{H^2(z)}{H_0^2} = \Omega_m\,(1+z)^\gamma + \Omega_\Lambda, \qquad \gamma = 3 \text{ recovers } \Lambda\text{CDM},$$

used purely as a diagnostic for how much of the DESI-era preference for dynamical dark energy is driven by the very-low-redshift supernova sample.

On the full Pantheon+ + DESI DR2 BAO vector the deformation prefers $\gamma < 3$ at $\Delta\chi^2 \approx -8.75$. The standard $z > 0.01$ cosmology cut (removing 111 low-redshift SNe on the usual peculiar-velocity/calibration grounds) reduces this to $\Delta\chi^2 \approx -2.97$, and a $z > 0.1$ stress cut to $-1.89$; a Savage-Dickey comparison favors ΛCDM under both a narrow and a wide prior on $\gamma$. Conclusion: the large apparent preference is substantially a property of the very-low-redshift supernova sample, not evidence for this or any nonstandard late-time expansion history. The note is offered as a small independent data point for the low-redshift supernova-systematics discussion, not as a candidate cosmology.

**Note (2026-12-19).** The DESI DR2 BAO files used above were replaced by DESI's released DR2 Gaussian likelihood (`data/desi_dr2_bao_provenance.json`). The γ gate's instrument, rerun on the corrected files, gives Δχ² ≈ −9.36 on the full vector, −3.21 under the z > 0.01 cut and −2.04 under the z > 0.1 cut. The Savage-Dickey comparison still favors ΛCDM under both priors, and each gate's pass or fail is unchanged. The registered result above stands as registered; the corrected-input record is in [`results/corrected_input/gamma_gate/`](results/corrected_input/gamma_gate/).

Supporting analysis: [`scripts/gamma_gate.py`](scripts/gamma_gate.py), [`scripts/diagnose_clock_asymmetry.py`](scripts/diagnose_clock_asymmetry.py), [`scripts/fit_clock_asymmetry.py`](scripts/fit_clock_asymmetry.py), [`scripts/lcos_z001_robustness.py`](scripts/lcos_z001_robustness.py), with outputs under `results/gamma_gate_*` and `results/clock_asymmetry_*`. The note is not yet separately archived with its own DOI; its data-availability statement points to this repository and to the Zenodo deposit of the pipeline above (design commit `343c9d8`, results commit `69c4604`).

---

## Citation

If you use this code or data, please cite the paper and the Zenodo archive of this repository.

```bibtex
@article{Shatto2026Lambdacos,
  title   = {A Sine-Clock Deformation of ΛCDM and the Sign of Its (1+z) Term},
  author  = {Shatto, B.},
  journal = {SSRN},
  year    = {2026},
  url     = {https://ssrn.com/abstract=7859883}
}

@misc{ShattoLambdacosCode2026,
  author = {Shatto, B.},
  title  = {Λcos: Code and Data for "A Sine-Clock Deformation of ΛCDM and the Sign of Its (1+z) Term"},
  year   = {2026},
  doi    = {10.5281/zenodo.19798852}
}
```

---

## Repository contents

```
.
├── README.md                                  This file
├── LICENSE                                    MIT
├── requirements.txt                           Python dependencies
├── data/
│   ├── pantheon_plus.csv                      Pantheon+ SNe Ia magnitudes
│   ├── pantheon_plus_cov.npy                  1701 × 1701 statistical + systematic covariance
│   ├── pantheon_plus_zhel.csv                 zHD and zHEL of the same light curves (scripts/make_pantheon_zhel.py)
│   ├── pantheon_plus_source/                  The released Pantheon+SH0ES.dat that zHEL comes from
│   ├── pantheon_plus_provenance.json          Its source, commit and SHA-256
│   ├── desi_dr2_bao.csv                       DESI DR2 BAO observables, from DESI's released Gaussian likelihood at full precision
│   ├── desi_dr2_bao_cov.npy                   Their covariance, from the same likelihood (no correlation between redshift bins)
│   ├── desi_dr2_bao_provenance.json           Source repository, commit and SHA-256 of the two files above
│   ├── desi_dr2_bao_source/                   DESI's released DR2 likelihood files (CobayaSampler/bao_data), as fetched
│   └── desi_dr1_fs_fsigma8.csv                DESI DR1 ShapeFit+BAO compressed fσ_s8 amplitudes at 6 tracer effective redshifts (§VI.C)
├── scripts/
│   ├── make_desi_dr2_bao.py                   Writes the two DESI DR2 BAO data files from desi_dr2_bao_source/
│   ├── fit_lcdm.py                            Flat ΛCDM MCMC fit (§V.B)
│   ├── fit_lcos.py                            Λcos MCMC fit; --omega_lambda VALUE (default 0.685, §V.B)
│   ├── fit_wcdm.py                            wCDM MCMC fit (§V.G)
│   ├── fit_clock_exponents.py                 Clock exponent comparison (Appendix A)
│   ├── fit_lcdm_cmb.py                        ΛCDM + CMB distance priors; --non_flat (§V.E)
│   ├── fit_lcos_cmb.py                        Λcos + CMB distance priors; --free_omega_lambda, --bare_R (§V.E)
│   ├── cmb_prior_calibration.py               §V.E's comparison under each calibration of the distance priors
│   ├── omega_lambda_scan.py                   Aggregate §V.D Ω_Λ sensitivity table
│   ├── prior_sensitivity.py                   §V.C prior-reweighting of the baseline Λcos chain
│   ├── bayes_factor.py                        §V.E Savage-Dickey Bayes factor at the s₀ prior boundary
│   ├── template_bias.py                       Template-bias mocks + Fig. 1 (§IV.B)
│   ├── threshold_scan.py                      CPL threshold scan + Fig. 2 (§IV.C)
│   ├── make_plots.py                          Λcos corner (Fig. 3) and residuals (Fig. 4)
│   ├── growth.py                              Linear-growth ODE solver for arbitrary E(z); validates against textbook Ω_m(z)^0.55 (§VI.C)
│   ├── compute_rsd_chi2.py                    χ²_RSD comparison vs DESI DR1 FS at the Λcos posterior median and 95% upper limit (§VI.C)
│   ├── make_growth_figures.py                 Fig. 5 (fσ_8 trajectories + DR1 FS data) and Fig. 6 (Ω_m(z) diagnostic) (§VI.C)
│   ├── _summary.py                            Shared harmonized summary-JSON schema helper
│   ├── sample.py                              The sample options (LCOS_* environment variables); with none set, the full file
│   ├── run_standard_sample.py                 The 28 production jobs on the z > 0.01 sample, with seeds and provenance
│   ├── chain_diagnostics.py                   Convergence and Monte Carlo error of every chain
│   ├── fit_cpl.py                             CPL MCMC fit
│   ├── model_comparison.py                    Optimizer minima of flat ΛCDM, Λcos, wCDM and CPL on four samples
│   ├── template_conditions.py                 CPL fitted to Λcos with the matter density and H₀r_d each held or free
│   ├── forecast_1z.py                         Fisher forecast for the (1+z) term
│   ├── make_pantheon_zhel.py                  Writes data/pantheon_plus_zhel.csv from the released file
│   ├── lcos_z001_robustness.py                The earlier manuscript's fit under the z>0.01 cut (apples-to-apples s0 UL)
│   ├── fit_clock_asymmetry.py                 Continuous clock-asymmetry (ε) fit, two tiers (paper2 precursor)
│   ├── diagnose_clock_asymmetry.py            Post-run diagnostics for the ε fit (audit, Ω_Λ-free scan, SN/BAO split)
│   └── gamma_gate.py                          γ-CDM gate: fits, evidence, and threshold scan for paper2
├── analysis/                                  Fits that are not chains: the sign of the (1+z) term, the published criteria, limits, growth, templates
│   ├── run_all.py, check_records.py           Rerun and compare; check the production records
│   ├── records/                               What each script wrote
│   ├── make_figure_sign.py, figures/          Figure 1 of the paper
│   └── standard_library/                      The main fits again, in separate code that needs no packages
├── results/                                   MCMC chains, post-burn samples, summaries, generated figures
│   ├── README.md                              What each part of this folder is
│   ├── standard_sample/                       Records of run_standard_sample.py
│   ├── standard_sample_thinned/               Its eight long chains, thinned to 5000 steps
│   ├── lcdm_chain.npy, lcdm_post.csv, lcdm_summary.json, lcdm_corner.png
│   ├── lcos_chain.npy, lcos_post.csv, lcos_summary.json, lcos_corner.{png,pdf}
│   ├── lcos_omegaL_<v>_*.{npy,csv,json,png}   Λcos at alternative Ω_Λ ∈ {0.680, 0.690, 0.700, 0.715} (§V.D)
│   ├── wcdm_chain.npy, wcdm_post.csv, wcdm_summary.json, wcdm_corner.png
│   ├── lcdm_cmb_*.{npy,csv,json,png}          Flat ΛCDM + CMB priors (§V.E)
│   ├── lcdm_cmb_nonflat_*.{npy,csv,json,png}  Non-flat ΛCDM + CMB priors (§V.E)
│   ├── lcos_cmb_*.{npy,json,png}              Λcos at Ω_Λ = 0.685 + CMB priors, R built from α
│   ├── lcos_cmb_freeOL_*.{npy,json,png}       Λcos with Ω_Λ free + CMB priors, R built from α
│   ├── lcos_cmb_{,freeOL_}bareR_*             The same two fits with R built from Ω_m, which §V.E quotes ({npy,csv,json,png})
│   ├── cmb_prior_calibration.json             §V.E's comparison under each calibration of the distance priors
│   ├── clock_exponent_{A,B,C,D}_chain.npy
│   ├── clock_exponent_{A,B,C,D}_postburn.csv
│   ├── clock_exponent_results.csv             Appendix A summary across all four models
│   ├── prior_sensitivity.csv                  §V.C reweighted-prior medians and 95% upper limits
│   ├── bayes_factor.csv                       §V.E B_01 across bandwidths for stability
│   ├── bayes_factor_seeds.csv                 §V.E five seeds of the baseline fit: s₀ median, 95% UL, B_01 (bandwidth mean)
│   ├── template_bias.csv, template_bias.{png,pdf}     §IV.B fits and Fig. 1
│   ├── threshold_scan.csv, threshold_scan.{png,pdf}   §IV.C scan and Fig. 2
│   ├── residuals.{png,pdf}                    Fig. 4
│   ├── growth_LCDM_Om0p315.csv                §VI.C growth trajectory at Ω_m = 0.315
│   ├── growth_Lcos_s00p067.csv                §VI.C growth trajectory at the Λcos posterior median
│   ├── growth_Lcos_s00p171.csv                §VI.C growth trajectory at the 95% upper limit
│   ├── rsd_chi2.csv, rsd_residuals.csv        §VI.C χ²_RSD summary and per-tracer pulls
│   ├── fig5_fsigma8.{png,pdf}                 Fig. 5 (fσ_8 + DR1 FS data)
│   ├── fig6_omegam_z.{png,pdf}                Fig. 6 (Ω_m(z) diagnostic)
│   ├── lcos_z001_robustness.{json,log}, lcos_z001_s0_profile.csv, lcos_all_s0_profile.csv   The earlier manuscript's fit under the z>0.01 cut
│   ├── clock_asymmetry_*.{json,csv,log,npy}   ε-fit tiers, gates, and post-run diagnostics (audit, Ω_Λ-free scan, SN/BAO split)
│   ├── gamma_gate_*.{json,csv,log}            γ-CDM gate: fits, evidence (primary/robust priors), threshold-scan splits
│   └── corrected_input/<test>/                The four registered tests rerun on the corrected DESI DR2 BAO files, beside their registered records; not re-grades
├── tables/
│   ├── clock_exponent_appendix_A_fits.csv     Curated Appendix A reference values
│   └── omega_lambda_scan.csv                  Aggregated §V.D Ω_Λ sensitivity table
├── figures/
│   ├── fig1_template_bias_overlay.pdf         §IV.B: w(z) overlays for CPL/BA/JBP/Polynomial
│   ├── fig2_threshold_scan.pdf                §IV.C: recovered (w₀, w_a) vs s₀
│   ├── fig3_lcos_corner.pdf                   §V.B: Λcos posterior in (s₀, H₀r_d, M_B)
│   ├── fig4_hubble_residuals.pdf              §V.B: Pantheon+ binned residuals for ΛCDM and Λcos
│   ├── fig5_fsigma8.pdf                       §VI.C: fσ_8(z) trajectories + DESI DR1 FS data
│   └── fig6_omegam_z.pdf                      §VI.C: Ω_m(z) diagnostic out to z = 3
├── paper/                                     The paper
│   ├── paper.tex, paper.pdf                   amsart source, with the bibliography inside, and the compiled PDF
│   ├── figures/fig_sign.pdf                   Copy of analysis/figures/fig_sign.pdf
│   ├── Makefile                               Build pipeline (pdflatex × 3)
│   └── README.md                              The record behind each table; where the earlier manuscript is
└── paper2/                                    LaTeX source for the follow-up diagnostic note
    ├── gamma_cdm_note.tex                     REVTeX 4.2 two-page note (see "Follow-up note" above)
    └── gamma_cdm_note.pdf                     Compiled output
```

`figures/` holds the earlier manuscript's figures at their published filenames, with Fig. 1 redrawn for the published BA form. They are stable copies of the corresponding script outputs in `results/`.

---

## Installation

Python 3.10 or later recommended.

```bash
git clone https://github.com/dmobius3/lambda-cos.git
cd lambda-cos
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Dependencies (`requirements.txt`):

```
numpy>=2.0
scipy>=1.10
emcee>=3.1
corner>=2.2
matplotlib>=3.7
h5py>=3.8
pandas>=2.0
```

Total install footprint about 200 MB. The primary SN+BAO MCMC fit takes roughly 5 minutes on a recent laptop (32 walkers, 5000 steps).

---

## Quickstart: reproducing the earlier manuscript's main fit

The paper's chains are the jobs of `run_standard_sample.py`, and its other fits are in `analysis/`, both above. The earlier manuscript's main fit is the joint Pantheon+ + DESI DR2 BAO Λcos fit (§V.B). All scripts are written to be run from the `scripts/` directory and resolve paths via `../data/` and `../results/`.

```bash
cd scripts
python fit_lcos.py
```

Outputs to `results/`: `lcos_chain.npy`, `lcos_post.csv`, `lcos_summary.json`, `lcos_corner.png`.

For the ΛCDM baseline:

```bash
python fit_lcdm.py
```

For wCDM (§V.G):

```bash
python fit_wcdm.py
```

Reference summary values from the deposited posteriors:

```
Λcos:    s0 median ≈ 0.067  (68% CI: 0.021, 0.130)
         s0 95% UL ≈ 0.171  (flat prior)
         H0 r_d    ≈ 10005  km/s
         M_B       ≈ -19.353
         tau_max   ≈ 47.1
ΛCDM:    Ω_m       ≈ 0.311  (68% CI: 0.303, 0.319)
         H0 r_d    ≈ 10050  km/s
         M_B       ≈ -19.355
         tau_max   ≈ 39.5
wCDM:    Ω_m       ≈ 0.297
         w         ≈ -0.854  (68% CI: -0.89, -0.82)
         Δχ²       ≈ -13.62 vs flat ΛCDM
         ΔAIC      ≈ -11.62
         ΔBIC      ≈  -6.17
         tau_max   ≈ 52.3
```

---

## Reproducing the earlier manuscript's figures

```bash
cd scripts

# Figure 1 — w(z) recoveries from CPL, BA, JBP, Polynomial
python template_bias.py
# -> results/template_bias.{png,pdf}

# Figure 2 — CPL threshold scan
python threshold_scan.py
# -> results/threshold_scan.{png,pdf}

# Figures 3 and 4 — Λcos corner plot and Pantheon+ residuals
# Requires lcdm_post.csv and lcos_post.csv (run fit_lcdm.py and fit_lcos.py first)
python make_plots.py
# -> results/lcos_corner.{png,pdf}   (Fig. 3)
# -> results/residuals.{png,pdf}     (Fig. 4)

# Figures 5 and 6 — fσ_8(z) with DESI DR1 FS overlay and Ω_m(z) diagnostic
# Requires growth_LCDM_*.csv and growth_Lcos_*.csv (see §VI.C reproduction below)
python make_growth_figures.py
# -> results/fig5_fsigma8.{png,pdf}  (Fig. 5)
# -> results/fig6_omegam_z.{png,pdf} (Fig. 6)
```

The PDFs in `figures/` (`fig1_template_bias_overlay.pdf`, `fig2_threshold_scan.pdf`, `fig3_lcos_corner.pdf`, `fig4_hubble_residuals.pdf`, `fig5_fsigma8.pdf`, `fig6_omegam_z.pdf`) are stable copies of the corresponding `results/` outputs renamed to match that manuscript's figure numbers.

---

## Reproducing the template-bias scan (§IV.C)

```bash
cd scripts
python threshold_scan.py
```

Iterates CPL fits across $s_0 \in [0.01, 0.40]$ in steps of $0.01$, recording $(w_0, w_a, \chi^2)$ at each value to `results/threshold_scan.csv` and producing Fig. 2.

The mock comparison at a single s₀, across all four parameterizations (Table in §IV.B), is produced separately by `template_bias.py`, which writes `results/template_bias.csv` and Fig. 1. BA is Barboza and Alcaniz's published form, w₀ + w_a z(1+z)/(1+z²); up to v2.1.0 the script coded a different function under that name, and the earlier manuscript's BA row has that function's numbers.

---

## Reproducing Appendix A (clock exponent selection)

```bash
cd scripts
python fit_clock_exponents.py
```

Models A (n = 0), B (n = −1), C (n = +1), D (n = −1/2) are fit with the same MCMC setup as the primary Λcos run. Outputs to `results/`:

- `clock_exponent_{A,B,C,D}_chain.npy` — full chains
- `clock_exponent_{A,B,C,D}_postburn.csv` — post-burn samples
- `clock_exponent_results.csv` — summary with one row per model: best-fit parameters, χ² split (SN, BAO, total), Δχ² vs ΛCDM, acceptance fraction

The curated paper-facing values are also deposited at `tables/clock_exponent_appendix_A_fits.csv`. Its Δχ² column keeps the header `Delta_chi2_vs_LCDM_1772p456`, which the registered ε fit reads; the column is measured against the flat ΛCDM minimum on the current BAO input, 1772.865.

---

## Reproducing the Ω_Λ sensitivity scan (§V.D)

```bash
cd scripts
python fit_lcos.py --omega_lambda 0.680
python fit_lcos.py --omega_lambda 0.685   # canonical
python fit_lcos.py --omega_lambda 0.690
python fit_lcos.py --omega_lambda 0.700
python fit_lcos.py --omega_lambda 0.715
python omega_lambda_scan.py
```

Outputs to `results/lcos_omegaL_<v>_*.{npy,csv,json,png}` for each non-canonical value (the canonical Ω_Λ = 0.685 writes to `lcos_*` without a suffix). The aggregator reads each summary JSON and produces `tables/omega_lambda_scan.csv` with one row per Ω_Λ (s₀ median, s₀ 95% UL, χ²_min, χ²_SN, χ²_BAO, Δχ² vs ΛCDM baseline, τ_max, acceptance).

---

## Reproducing §V.E (CMB distance priors)

§V.E adds compressed Planck 2018 distance priors (R = 1.7502 ± 0.0046, ℓ_A = 301.47 ± 0.09; Chen, Huang & Wang 2019, derived in base ΛCDM from Planck 2018 TT,TE,EE+lowE) to the SN+BAO likelihood. Four fits in total:

```bash
cd scripts
python fit_lcdm_cmb.py                       # Flat ΛCDM + CMB priors  (3 params)
python fit_lcdm_cmb.py --non_flat            # Non-flat ΛCDM + CMB     (4 params, Ω_k = 1 - Ω_m - Ω_Λ - Ω_r)
python fit_lcos_cmb.py                       # Λcos at Ω_Λ = 0.685 + CMB priors (3 params)
python fit_lcos_cmb.py --free_omega_lambda   # Λcos with Ω_Λ free + CMB priors  (4 params)
python fit_lcos_cmb.py --bare_R              # either Λcos fit with R built from Ω_m, as the earlier manuscript has it
python cmb_prior_calibration.py              # the two 4-parameter fits under each calibration of the priors (after both)
```

Outputs:

- `results/lcdm_cmb_*` and `results/lcdm_cmb_nonflat_*` for the two ΛCDM cases
- `results/lcos_cmb_*` and `results/lcos_cmb_freeOL_*` for the two Λcos cases; `results/lcos_cmb_bareR_*` and `results/lcos_cmb_freeOL_bareR_*` with `--bare_R`, the chains §V.E quotes
- `results/cmb_prior_calibration.json`: non-flat ΛCDM and Λcos with Ω_Λ free, minimized with the priors Chen, Huang & Wang derive in base ΛCDM (the fits' own) and in ΛCDM+Ω_k (R = 1.7429 ± 0.0051, ℓ_A = 301.409 ± 0.091, correlation 0.54); their χ² difference is +5.08 and +1.02

Each summary JSON reports the χ² split (SN, BAO, CMB), the best-fit point from a post-MCMC optimizer pass, the integrated autocorrelation time per parameter, the acceptance fraction, and (for the 4-parameter fits) the Ω_Λ posterior quantiles.

The CMB priors are implemented with the standard compressed-prior forms

```
R   = sqrt(Ω_m) * S_k(∫₀^z* dz/E(z)),  with α = Ω_m/(1 - s₀²) in place of Ω_m for Λcos
ℓ_A = π c / (H0 r_s(z*)) * S_k(∫₀^z* dz/E(z)),  r_s(z*) = r_d / (r_drag / r*)
```

with z* = 1090 and Ω_r = 9.15 × 10⁻⁵ included in E(z) for the high-z integral. r_drag / r* = 147.05 / 144.39 is Planck 2018's base-ΛCDM ratio (TT,TE,EE+lowE), so the test assumes base-ΛCDM physics before recombination. S_k is the transverse comoving distance (sinh or sin of √|Ω_k| times the integral, over √|Ω_k|; the integral itself when flat), which non-flat ΛCDM also uses for its SN and BAO distances. R and ℓ_A enter as correlated Gaussians (correlation 0.46, Chen, Huang & Wang Table 1), and the z* integral runs on 6000 points uniform in ln(1+z).

In R's definition one density is both the prefactor and the (1+z)³ coefficient inside the integral, and in Λcos that coefficient is α. The earlier manuscript and the code up to v2.1.0 used Ω_m in the prefactor. The best fits do not move, because they sit at the floor of s₀. The limits can. On the full file, with Ω_Λ = 0.685 held, s₀ < 0.080 (Ω_m in R: 0.072). With Ω_Λ free, s₀ < 0.32 (Ω_m in R: 0.07) and Ω_Λ = 0.701 (Ω_m in R: 0.696). With Ω_Λ free, R and ℓ_A fix α and leave s₀ and Ω_Λ to trade against each other, so the choice matters most there. Building R from α takes α to be the matter density that the CMB measures. That is an assumption: the priors come from ΛCDM fits and do not test it for Λcos. `--bare_R` keeps the other reading, Ω_m.

---

## Reproducing §VI.C (linear-growth consistency check)

§VI.C compares the linear-growth prediction f σ_8(z) of ΛCDM and Λcos against the DESI DR1 ShapeFit+BAO compressed growth amplitudes (DESI 2024 Paper V, Appendix A, Eqs. A.13–A.24) at six tracer effective redshifts. The Λcos correction enters only through H(z); no perturbation-level parameter is introduced.

```bash
cd scripts

# Step 1: validate the growth ODE solver against textbook ΛCDM
python growth.py --validate
# -> max |Δf/f| ≲ 0.5% vs Ω_m(z)^0.55 over z ∈ [0, 2.4]

# Step 2: compute fσ_8(z) trajectories for ΛCDM and Λcos at two s₀ values
python growth.py --model LCDM --Om 0.315
python growth.py --model Lcos --s0 0.067 --OL 0.685
python growth.py --model Lcos --s0 0.171 --OL 0.685
# -> results/growth_LCDM_Om0p315.csv
# -> results/growth_Lcos_s00p067.csv  (posterior median)
# -> results/growth_Lcos_s00p171.csv  (95% upper limit)

# Step 3: χ²_RSD against DESI DR1 FS at the posterior median and the 95% upper limit
python compute_rsd_chi2.py
# -> results/rsd_chi2.csv          (per-model χ²_RSD and Δχ²)
# -> results/rsd_residuals.csv     (per-tracer pulls)

# Step 4: figures
python make_growth_figures.py
# -> results/fig5_fsigma8.{png,pdf}   (Fig. 5)
# -> results/fig6_omegam_z.{png,pdf}  (Fig. 6)
```

Reference values:

```
χ²_RSD (6 tracer bins, diagonal-error consistency check):
  ΛCDM (Ω_m = 0.315)                4.64
  Λcos (s₀ = 0.067, median)         4.67    Δχ² = +0.03
  Λcos (s₀ = 0.171, 95% UL)         4.85    Δχ² = +0.21

Ω_m(z) split at z = 2.3:
  Λcos – ΛCDM at s₀ = 0.171         −2.5%
```

Note on the amplitude: `compute_rsd_chi2.py` holds σ_8 fixed today for every model. That hides the difference between all of α clustering and only Ω_m clustering. `analysis/growth_fits.py` sets the amplitude at high redshift, from the CMB, and compares the two.

Note on data provenance: DESI DR2 (March 2025) released BAO distances only, not a DR2 full-shape product. The growth comparison therefore uses DR1 FS; the combination of DR2 BAO with DR1 FS follows the collaboration's own precedent (Elbers et al., arXiv:2503.14744; Forero-Sánchez et al., arXiv:2602.18761 for the rigorous joint treatment).

---

## Data sources and provenance

| Dataset | Source | Reference |
|---|---|---|
| Pantheon+ SNe Ia | [pantheonplussh0es.github.io](https://pantheonplussh0es.github.io/) | Brout et al., *Astrophys. J.* **938**, 110 (2022) |
| DESI DR2 BAO | [data.desi.lbl.gov](https://data.desi.lbl.gov/) | DESI Collaboration, arXiv:2503.14738 (2025) |
| DESI DR1 ShapeFit+BAO fσ_s8 | DESI 2024 Paper V, Appendix A | DESI Collaboration, *J. Cosmol. Astropart. Phys.* **2025**, 008, arXiv:2411.12021 |
| Planck 2018 distance priors | Compressed (R, ℓ_A) from Planck 2018 TT,TE,EE+lowE | Chen, Huang & Wang, *J. Cosmol. Astropart. Phys.* **2019**(02), 028, arXiv:1808.05724; r_drag/r* from Planck Collaboration VI, *Astron. Astrophys.* **641**, A6 (2020) |

The files under `data/` are formatted derivatives of the public sources above, repackaged for direct loading by the fit scripts. No proprietary data is included.

---

## Reproducibility notes

- **Random seeding**: `fit_clock_exponents.py` sets `RNG_SEED = 12345`, which pins the walker initialization only; the `emcee` chain evolution itself is not seeded. The other MCMC scripts (`fit_lcdm.py`, `fit_lcos.py`, `fit_wcdm.py`) initialize walkers from `np.random.randn` without an explicit seed. In all cases run-to-run variations are within the posterior thickness, but they reach the quoted precision: five seeds of the canonical Λcos fit give an s₀ median of 0.066 ± 0.001, a 95% upper limit of 0.170 ± 0.001 and B₀₁ of 7.9 ± 0.2 (mean ± sample sd; `results/bayes_factor_seeds.csv`, each seed set with `np.random.seed` before its script ran), and the reported values are the first run's. For boundary-saturated fits (e.g. clock-exponent models B and D) the best-fit s₀ in the flat-likelihood region near the prior floor can vary between runs, while χ² and Δχ² reproduce to ~0.001.
- **MCMC configuration**: 32 walkers, 5000 steps, 1000 burn-in by default across all fit scripts.
- **Numerical accuracy**: distance integrals use SciPy's `cumulative_trapezoid` on a 4000-point grid in z ∈ [0, 2.5] (or up to z\_max ≈ 2.4 from the BAO range). For the clock-exponent run the grid extends to 1.002 × max(z\_data).
- **Working directory**: scripts are run from the `scripts/` subdirectory; paths resolve via `../data/` and `../results/`.
- **Platform**: tested on macOS 14.x and Ubuntu 22.04 with Python 3.11. No GPU required.

---

## License

This repository is released under the MIT License. See `LICENSE` for the full text.

The Pantheon+ and DESI DR2 BAO data products are redistributed under the terms of their original publications; refer to the linked sources above for their license terms.

---

## Contact

- Author: B. Shatto, bshatto.pe@gmail.com
- Issues and questions: please open a [GitHub issue](https://github.com/dmobius3/lambda-cos/issues).
