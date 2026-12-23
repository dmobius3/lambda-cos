# analysis/

Fits that are not chains. The history is E² = A(1+z)³ + B(1+z) + C with A + B + C = 1; Λcos is −A < B ≤ 0, flat ΛCDM is B = 0. Unless a script says otherwise, the data are Pantheon+ at z > 0.01 and DESI DR2 BAO, with the likelihoods of the fit scripts in `../scripts/`.

| Script | What it computes |
|---|---|
| [`sign_fits.py`](sign_fits.py) | The (1+z) coefficient with either sign, on four sets of data; the integer clocks with Ω_Λ free |
| [`sign_by_data.py`](sign_by_data.py) | The same coefficient on each combination of supernovae, BAO and CMB, and as the lowest supernova redshift rises |
| [`criterion_matter.py`](criterion_matter.py) | The two parts of w_eff < −1 when 0.315 (1+z)³ is removed as matter and Ω_Λ is free: how significantly what is left falls with redshift, and how significantly it is positive |
| [`criteria_grid.py`](criteria_grid.py) | The sign and w_eff parts of the published falsification criteria, on all 15 combinations of the data: Table 5 of the paper |
| [`limits.py`](limits.py) | The 95% limit on s₀ with Ω_Λ free; the first of those two parts with the CMB priors |
| [`cmb_grid.py`](cmb_grid.py) | Limits with the CMB distance priors by direct integration, for α and for Ω_m in the shift parameter |
| [`cmb_summary.py`](cmb_summary.py) | The sign fit with DESI's (θ*, ω_b, ω_bc) summary of the CMB in place of (R, ℓ_A) |
| [`template_density.py`](template_density.py) | CPL, BA and JBP fitted to Λcos as the held matter density changes; the (1+z) coefficient with Ω_Λ = 0.685 held, or with w fitted too; the reach of future BAO |
| [`template_fits.py`](template_fits.py) | BA and JBP with every parameter fitted, at 42 values of s₀ |
| [`template_cmb.py`](template_cmb.py) | CPL, BA and JBP on supernovae and BAO with the CMB distance priors added, for α and for Ω_m in the shift parameter; and on Λcos with Ω_Λ fitted |
| [`growth_fits.py`](growth_fits.py) | Growth with all of α clustering or only Ω_m, and what it adds to the limits and the sign fit |
| [`growth_variants.py`](growth_variants.py) | Growth between those two; the same part without supernovae |
| [`amplitude_and_profile.py`](amplitude_and_profile.py) | The growth results when the CMB amplitude has an error; a limit on β from the profile, with no prior |
| [`clock.py`](clock.py) | The clock's squared rate, and how close other slowing clocks come |

Each writes `records/<name>.json`, and `template_fits.py` also a CSV. `core.py` holds the shared pieces, and `make_figure_sign.py` draws χ² against B from `records/sign_by_data.json`.

**A second code.** [`standard_library/`](standard_library/) repeats the sign fits, the template fits and the limits in plain Python, with its own integrator and minimizer and the supernovae compressed to 40 knots. It needs no packages: `python3 fits.py`, about two minutes. Its record is `fits.json`.

**To check the folder**

```bash
python check_records.py      # the production records in ../results/, seconds
python run_all.py            # reruns every script into rerun/ and compares it with records/, about ten minutes
```

The records were made with Python 3.9.6, numpy 2.0.2 and scipy 1.13.1 (`records/stack.json`). On another stack the minimizers stop at slightly different points, and `run_all.py` reports the largest difference. It was also run on Python 3.13, numpy 2.5.0 and scipy 1.18.0, where every record agrees within its tolerances. The few numbers that the data or the chains do not pin down are named in the script; they may move without counting as a failure.
