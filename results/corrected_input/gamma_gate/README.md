# The γ gate on the corrected BAO input

This folder is a corrected-input record: the registered instrument, run on the corrected DESI DR2 BAO files. It is not a re-grade. The registered record (`results/gamma_gate_*`) and its verdict stand as registered, and the registered instrument in `scripts/` is unchanged.

## The registered run

- `scripts/gamma_gate.py`; results commit `69c4604` (2026-07-05), “Single results commit: the gamma gate, executed from 343c9d8”.
- Its note is `paper2/gamma_cdm_note.tex`.

## This run

- **Input.** `data/desi_dr2_bao.csv` and `data/desi_dr2_bao_cov.npy`, from DESI's released DR2 Gaussian likelihood (`data/desi_dr2_bao_provenance.json`).
- **Where.** A local working copy of this repository; its commits are not published. Generated 2026-12-18.
- **Constants.** The reproduction gates' two reference values, each set to its value on the corrected input:
  - `scripts/gamma_gate.py` L76: `LCDM_REF_ALL = 1772.456` → `LCDM_REF_ALL = 1772.865`, the flat ΛCDM minimum on the corrected input, 1772.8649 (`results/lcdm_summary.json`)
  - `scripts/gamma_gate.py` L77: `GAMMA_FINDING_CHI2 = 1763.8` → `GAMMA_FINDING_CHI2 = 1763.6`, the free-Ω_Λ minimum on the corrected input, 1763.59 at ε = −0.08 (`../clock_asymmetry/clock_asymmetry_diag_omegaL_curve.csv`)
- **Seed.** The job seeded numpy's global random state first: 20261246.
- `logs/gamma_gate.log` holds the job's console output.

## Result

**Note (2026-12-19).** The DESI DR2 BAO files used above were replaced by DESI's released DR2 Gaussian likelihood (`data/desi_dr2_bao_provenance.json`). The γ gate's instrument, rerun on the corrected files, gives Δχ² ≈ −9.36 on the full vector, −3.21 under the z > 0.01 cut and −2.04 under the z > 0.1 cut. The Savage-Dickey comparison still favors ΛCDM under both priors, and each gate's pass or fail is unchanged. The registered result above stands as registered; the corrected-input record is in this folder.

## Files

| file | SHA-256 |
|---|---|
| `gamma_gate_evidence.json` | `ea7d5518616bd6b2effdaadd7d2ace74ece38dde5abe285a3278f960da4d9dae` |
| `gamma_gate_fits.csv` | `bb4a0b777b68b8ff0fe952a458965334a528a8c0e4d8e73368493db9a1b83367` |
| `gamma_gate_manifest.json` | `2badae427952190d5d9eb818558eddf78a666174a0398d9d104738194699a4bf` |
| `gamma_gate_mcmc_primary.csv` | `ca6849bd9a58af24b7cf92596d61bdc7a838bd48abc7330ea7ccf8dfdd2f8cec` |
| `gamma_gate_mcmc_robust.csv` | `ca6849bd9a58af24b7cf92596d61bdc7a838bd48abc7330ea7ccf8dfdd2f8cec` |
| `gamma_gate_profile_z001.csv` | `1a0ae13a77504653ca80e2b2d1d4eafffd712617e65b5f9b192e4007e8c1afd7` |
| `gamma_gate_profile_z010.csv` | `af84bc86215f756e76ac69b6ff4d275c32d7e4bfa8b286bad46ea14cc84966d3` |
| `gamma_gate_repro.json` | `1cd5f19800af517ab7d5e00d12e32dc6f4418356e4d78e88369764e615f68f64` |
| `gamma_gate_split.csv` | `57f09a538dee587f7e15e41ef11b782a58136e4f96849fca98a54cd3d6307817` |
| `gamma_gate_template.json` | `43a2f5a120264724dcd158206818baac13ef2068d9c2b02fd908eb40e72bcee2` |
| `gamma_gate_verdict.json` | `99fcf4a6acfdefbb585e5b234d25520d55f9302830e4d393cb704218b95cc89f` |
| `logs/gamma_gate.log` | `5d83e3b1a8880346133a69b610be765bc5e8cbb997eadce252cc4979333e8e28` |

In `gamma_gate_manifest.json` the `spec` field's local path is replaced by `<local planning file>`.
