# The SN-BAO consistency test on the corrected BAO input

This folder is a corrected-input record: the registered instrument, run on the corrected DESI DR2 BAO files. It is not a re-grade. The registered record (`results/sn_bao_consistency/`) and its verdict stand as registered, and the registered instrument in `scripts/` is unchanged.

## The registered run

- `scripts/sn_bao_consistency.py` with `scripts/sn_bao_generator.py`; results commit `00fcf21` (2026-11-18), “Single results commit: the SN-BAO consistency run, executed from e3ef4e5”.
- Registered in MIT's `files/framework/files/working/files/sn-bao-consistency.md` at `b6f15db4`.

## This run

- **Input.** `data/desi_dr2_bao.csv` and `data/desi_dr2_bao_cov.npy`, from DESI's released DR2 Gaussian likelihood (`data/desi_dr2_bao_provenance.json`).
- **Where.** A local working copy of this repository; its commits are not published.
- **Pins.** The instrument's `PINS` table, with these values replaced (the others unchanged):

| pinned file | registered SHA-256 | this run's SHA-256 | where |
|---|---|---|---|
| `data/desi_dr2_bao.csv` | `c746badffdef…` | `35b4e621ccc2f42f863168981620a51df599dcd416a12249316592fa891d5307` | `data/desi_dr2_bao.csv` in this repository |
| `data/desi_dr2_bao_cov.npy` | `4d6ce177d7e9…` | `8e19d10465fbfeac8fddd93c747bddfe08933a1d54905d87b398a0ffc53d590c` | `data/desi_dr2_bao_cov.npy` in this repository |
| `results/lcos_summary.json` | `b234fd104fed…` | `d64d294c5647f3e8ff033816d0f1be9aecc0ad25eea65fdfd28f228cbdb6ba21` | `results/lcos_summary.json` in this repository |
| `data/sn_bao_synthetic.json` | `95b65237bf0f…` | `bae0ee15b52354c86f336af96b2a704ef97d30df32cd5658c29bdba33757c200` | `data/sn_bao_synthetic.json` here |
| `data/sn_bao_forecast.json` | `3638aa06b790…` | `b1b62a6b48761b6e1ca38b27eda586eb43b83df3f38c94f8d06ba788e9ee47d8` | `data/sn_bao_forecast.json` here |

- `results/lcos_summary.json` is the corrected flat fit, the file this repository carries. The generator's two outputs were regenerated on the corrected input by the registered generator; they are in `data/` here. The generator and its coverage record are the registered ones.
- **Design commit.** The run's design gate was bound to a local design commit holding these pins.

## Files

| file | SHA-256 |
|---|---|
| `data/sn_bao_forecast.json` | `b1b62a6b48761b6e1ca38b27eda586eb43b83df3f38c94f8d06ba788e9ee47d8` |
| `data/sn_bao_synthetic.json` | `bae0ee15b52354c86f336af96b2a704ef97d30df32cd5658c29bdba33757c200` |
| `g6_counts.json` | `2ca7dca8253857b9aeb7f3843e8b524fd60185a4e80b705b9ff277f04ee0613f` |
| `run.json` | `c16d58c223845cda6cae08d58c0cb87b966c5685eb414a22a20a49577cc44feb` |
