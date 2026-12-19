# The nonflat distance comparison on the corrected BAO input

This folder is a corrected-input record: the registered instrument, run on the corrected DESI DR2 BAO files. It is not a re-grade. The registered record (`results/closed_distance/run.json`) and its verdict stand as registered, and the registered instrument in `scripts/` is unchanged.

## The registered run

- `scripts/fit_lcos_closed.py`; results commit `51f7144` (2026-10-11), “Single results commit: the closed-distance run, executed from closed-distance-v1.0”.
- Registered in MIT's `files/framework/files/working/files/nonflat-distance-comparison.md` at `a9a97c92`.

## This run

- **Input.** `data/desi_dr2_bao.csv` and `data/desi_dr2_bao_cov.npy`, from DESI's released DR2 Gaussian likelihood (`data/desi_dr2_bao_provenance.json`).
- **Where.** A local working copy of this repository; its commits are not published.
- **Pins.** The instrument's `PINS` table, with these values replaced (the others unchanged):

| pinned file | registered SHA-256 | this run's SHA-256 | where |
|---|---|---|---|
| `data/desi_dr2_bao.csv` | `c746badffdef…` | `35b4e621ccc2f42f863168981620a51df599dcd416a12249316592fa891d5307` | `data/desi_dr2_bao.csv` in this repository |
| `data/desi_dr2_bao_cov.npy` | `4d6ce177d7e9…` | `8e19d10465fbfeac8fddd93c747bddfe08933a1d54905d87b398a0ffc53d590c` | `data/desi_dr2_bao_cov.npy` in this repository |
| `results/lcos_summary.json` | `b234fd104fed…` | `d64d294c5647f3e8ff033816d0f1be9aecc0ad25eea65fdfd28f228cbdb6ba21` | `results/lcos_summary.json` in this repository |
| `data/closed_distance_synthetic.json` | `80c4f32c43ac…` | `40f1e7dbbf4657f892256924606def8c3a7ac50fc5e34020b30a2ccf91e531b0` | `data/closed_distance_synthetic.json` here |
| `data/closed_distance_forecast.json` | `2e16bd4f9a92…` | `dba18187a5f9b372483c66cdcf07e95f806d7597f1947fa9e9b65ecfb31eb3a3` | `data/closed_distance_forecast.json` here |

- `results/lcos_summary.json` is the corrected flat fit, the file this repository carries. The two forecast files were regenerated on the corrected input by MIT's `files/framework/files/working/files/scripts/nonflat-distance-comparison/forecast_registered.py`, its input path the only line changed; they are in `data/` here.
- **Registration gate.** The run's G6b gate was bound to a local copy of the registration page, naming the local candidate commit and a local tag. The record's G6b fields name those local objects, not MIT's.

## Files

| file | SHA-256 |
|---|---|
| `data/closed_distance_forecast.json` | `dba18187a5f9b372483c66cdcf07e95f806d7597f1947fa9e9b65ecfb31eb3a3` |
| `data/closed_distance_synthetic.json` | `40f1e7dbbf4657f892256924606def8c3a7ac50fc5e34020b30a2ccf91e531b0` |
| `run.json` | `b565e4b3ff1fabf8227efb9f3dd41afafc1cdbac1a7f22a5b0515a9cac9e0871` |

In `run.json`, `G6b.registration.repo` (a local path) is replaced by `<local registration repository>`.
