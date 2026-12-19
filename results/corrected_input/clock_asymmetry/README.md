# The ε fit on the corrected BAO input

This folder is a corrected-input record: the registered instrument, run on the corrected DESI DR2 BAO files. It is not a re-grade. The registered record (`results/clock_asymmetry_*`) and its verdict stand as registered, and the registered instrument in `scripts/` is unchanged.

## The registered run

- `scripts/fit_clock_asymmetry.py` and `scripts/diagnose_clock_asymmetry.py`; results commit `6e95fed` (2026-07-05), “Single results commit: the epsilon run, executed from eps-family-v1.0”.
- Registered in `dmobius3/mode-identity-theory`, `files/framework/files/working/files/clock-asymmetry-fit.md` (commits `dc8f9f6`, `ff875be`).

## This run

- **Input.** `data/desi_dr2_bao.csv` and `data/desi_dr2_bao_cov.npy`, from DESI's released DR2 Gaussian likelihood (`data/desi_dr2_bao_provenance.json`).
- **Where.** A local working copy of this repository; its commits are not published. Generated 2026-12-18.
- **Constants.** Two lines name the flat ΛCDM minimum on the input; each was set to the minimum on the corrected input (`results/lcdm_summary.json`):
  - `scripts/fit_clock_asymmetry.py` L107: `LCDM_CHI2_MIN = 1772.456` → `LCDM_CHI2_MIN = 1772.865`
  - `scripts/diagnose_clock_asymmetry.py` L60: `LCDM_CHI2_MIN = 1772.456` → `LCDM_CHI2_MIN = 1772.865`
- **Gate anchors.** The gates read `tables/clock_exponent_appendix_A_fits.csv`. Its Δχ² column held A 239.24, B 2118.79, C 7938.14, D 0.32, the values this repository's table carries.
- **Seeds.** Each job seeded numpy's global random state first: gates 20261248, tier 1 20261249, tier 2 20261250, audit 20261251, Ω_Λ scan 20261242, split 20261244.
- **Tier 2.** One walker (25) starts at ε = −1.159 and is beyond the cut (the tier-1 profile's Δχ² above 100) for 672 post-burn samples, the last at step 1678, then joins the rest. `clock_asymmetry_tier2_summary.json`'s 95% interval, [−0.1634, −0.0211], includes it; without it the interval is [−0.1590, −0.0209]. The upper bound, which the registered reading uses, moves by 0.0002 and stays below zero. The registered record's tier-2 chain carries a flagged walker too (walker 24), beyond the cut for all 4000 post-burn samples.
- `logs/` holds each job's console output.

## Files

| file | SHA-256 |
|---|---|
| `clock_asymmetry_audit.json` | `89882ef4bd35d89d3af68caeae1611f00a691e1549bed0026548aeba150d20bf` |
| `clock_asymmetry_diag_baoonly_curve.csv` | `f7968be64e72775ed2712ad6555759b6202690b87733f98195a702bee3592b58` |
| `clock_asymmetry_diag_omegaL_curve.csv` | `e73f0b3d33ae28dd42dc0da32165512c807126b911df3a1014b28c50866279dd` |
| `clock_asymmetry_diag_omegaL_summary.json` | `1f9d8d8d1b3e8af8223c6f2984d1b3c3313955caffbe2710827feb0dea0136b4` |
| `clock_asymmetry_diag_snonly_curve.csv` | `91ab2438a46775e2774590c6649f8c8656ef16785d0bf3ac70cf4301415306fb` |
| `clock_asymmetry_diag_split_summary.json` | `c3a62a5f6c8339de6f21a4e9d5366fc13757d09fed6075e7c1bcb19da9f52e32` |
| `clock_asymmetry_gates.csv` | `70aef9e2e20982e9171696a558c7583df5ee9f382b36099cbe72a70bf2fe72c5` |
| `clock_asymmetry_gates_provenance.json` | `ffc2ef53b3e4a893307df194ff18302006fde27b2e79e09c47e41684b17bf433` |
| `clock_asymmetry_manifest.json` | `a44e82ec7677e21cac9fba7f9cf4a7c274f2299c8082679ef80dcaab226b1a1b` |
| `clock_asymmetry_tier1_curve.csv` | `626ff487cf648c4635418342562d75e0c53affd4b99076f26253c684508e06ad` |
| `clock_asymmetry_tier1_summary.json` | `985c71e1599596989e76ba9a90d50e3768969c096d3e45b3485e2e97ba882680` |
| `clock_asymmetry_tier2_chain.npy` | `afe9c5fb1581c57afce8afaa77063f111b2581b0331a0601126d549d8a0fb436` |
| `clock_asymmetry_tier2_postburn.csv` | `c39cfb3ff16d606141fb27771a61158ff53afbc88a92c6b0742aafd9b27b08af` |
| `clock_asymmetry_tier2_summary.json` | `06bfe5ded853af289cf51607047723748ff47ac8d0deb796fa760293fdab5068` |
| `logs/asym_gates.log` | `43412d919dce3a26a64466ea62465459480452a9f72dd85bb06f17e5d52ca963` |
| `logs/asym_tier1.log` | `81ab9a49a5afb3d1486099c724f174375bfadba8668ba0c912218651e92a93af` |
| `logs/asym_tier2.log` | `1dc8ca781808997699bdb8c155bac30a658d6f92a38d893d86f0f5175b17e6e5` |
| `logs/diag_audit.log` | `8f1f1adc2e4536ca103423b4b50954093306da039973b1481cb48ba7353d6bf7` |
| `logs/diag_omegaL.log` | `478803c2d15718b5dedcfea5da7f5c645304e20410a05fe930228bf15e440104` |
| `logs/diag_split.log` | `923ed13da1657576fd41d24a2b78ca96c56000b8a9e4aa46980f4a328084818e` |

In `logs/asym_gates.log` the working copy's absolute path is replaced by `<working copy>/`.
