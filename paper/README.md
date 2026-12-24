# paper/

Source and PDF of

> **B. Shatto, "A Sine-Clock Deformation of ΛCDM and the Sign of Its (1+z) Term" (2026).** [SSRN 7859883](https://ssrn.com/abstract=7859883)

`make` builds `paper.pdf` with pdflatex, run three times. The class is `amsart`, and the bibliography is inside `paper.tex`.

## Where the numbers come from

Paths are from the top of the repository. The scripts are in `analysis/` under the same names as their records, except for the files in `results/`, which `scripts/run_standard_sample.py` writes.

| In the paper | Record |
|---|---|
| §2, Appendix A | `analysis/records/clock.json`; the fits of other clocks are in `analysis/records/sign_fits.json` and `results/standard_sample/clock_exponent_results.csv` |
| §3.2 | `results/standard_sample/cpl_summary.json` |
| Table 1 | `results/standard_sample/lcdm_summary.json`, `lcos_summary.json` |
| §3.3 | `results/standard_sample/prior_sensitivity.csv` for the other priors; `analysis/records/sign_by_data.json`, `template_fits.json` for flat ΛCDM |
| Table 2 | `results/standard_sample/omega_lambda_scan.csv` |
| §3.4 | `analysis/records/growth_fits.json`, `limits.json` with Ω_Λ free; `amplitude_and_profile.json` without a prior; `cmb_grid.json` with the CMB priors |
| Table 3, §3.5 | `results/standard_sample/model_comparison.json`, `wcdm_summary.json` |
| Table 4 | `analysis/records/sign_fits.json`, `sign_by_data.json`; with C held, `template_density.json` |
| Figure 1 | `analysis/records/sign_by_data.json`, drawn by `analysis/make_figure_sign.py` |
| §4.1, w fitted beside B | `analysis/records/template_density.json` |
| §4.3, the fits with DESI's CMB summary | `analysis/records/cmb_summary.json` |
| Table 5, §4.2, §4.4 | `analysis/records/criteria_grid.json`, `criterion_matter.json` |
| §4.5 | `analysis/records/template_density.json` |
| §5 | `analysis/records/growth_fits.json`, `growth_variants.json`, `amplitude_and_profile.json` |
| Table 6, Appendix B | `analysis/records/cmb_grid.json`, `results/standard_sample/cmb_prior_calibration.json`, `*_cmb*_summary.json`; for the radiation correction to Table 5, `analysis/records/criteria_grid.json` |
| Table 7, Appendix C | `analysis/records/template_density.json`, `template_fits.json`, `template_fits.csv`, `template_cmb.json` |
| Appendix D | `results/standard_sample/diagnostics.json` |

A limit on s₀ is printed rounded up: 0.1522 in `lcos_summary.json` is 0.153 in Table 1. `analysis/check_records.py` checks the records of the chains in seconds, and `analysis/run_all.py` reruns every script in `analysis/` and compares the results.

## The earlier manuscript

This paper replaces an earlier one, "Apparent Phantom Crossing as Template Bias: A Bounded-Clock Deformation of ΛCDM", which versions v1.2.0 to v2.2.0 of this repository hold.

- [Its source and PDF](https://github.com/dmobius3/lambda-cos/tree/v2.2.0/paper), at v2.2.0.
- [The points on which the code and records correct it](https://github.com/dmobius3/lambda-cos/blob/v2.2.0/paper/README.md), in the README there.
- Its criteria for falsifying the model, in §VI.B, are the ones §4.4 of this paper reads. They were published with v1.2.0 on 7 May 2026.

The scripts and results behind it are still in this repository. The [top README](../README.md) lists them.
