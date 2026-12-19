#!/usr/bin/env python3
"""
Writes data/desi_dr2_bao.csv and data/desi_dr2_bao_cov.npy from DESI DR2's released Gaussian BAO likelihood.

The source is the pair desi_gaussian_bao_ALL_GCcomb_{mean,cov}.txt from CobayaSampler/bao_data (path
desi_bao_dr2/, its only commit b7b8a36e9bccb063081f811f323cada21ab5fbdd, 2025-03-20), committed here under
data/desi_dr2_bao_source/ with its SHA-256 below. DESI's DR2 papers name that repository as the likelihood's home
(arXiv:2503.14744, Sec. VIII). It replaces files that took their values and errors from the DR2 paper's Table 4
(arXiv:2503.14738v3) and their within-tracer correlations from no DESI source.

What the script asserts before it writes:
  - the source files are the pinned bytes;
  - every row is mapped by (redshift, quantity), never by position (the source lists Lya's D_H/r_d before its
    D_M/r_d; this repository's order lists D_M first), and the same permutation is applied to both axes;
  - the covariance is symmetric and positive definite, with no cross-tracer terms, as in the source;
  - the written means are the source's, at full precision, and the written errors are the new covariance's diagonal;
  - the values agree with Table 4 v3 at its three printed places, Lya's D_M/r_d excepted (the likelihood's
    38.98897 against the table's 38.988). Table 4 gives posterior means and standard deviations, so its errors
    differ from the likelihood's; they are recorded, not asserted.
It also writes data/desi_dr2_bao_provenance.json.

Run from scripts/:  python make_desi_dr2_bao.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
SOURCE_DIR = DATA / "desi_dr2_bao_source"
SOURCE = {
    "repository": "https://github.com/CobayaSampler/bao_data",
    "path": "desi_bao_dr2",
    "commit": "b7b8a36e9bccb063081f811f323cada21ab5fbdd",
    "files": {
        "desi_gaussian_bao_ALL_GCcomb_mean.txt": "9ac154ab583ce759c0f7eef3c978c7c70a6ead2d18774caceadf1a350a640585",
        "desi_gaussian_bao_ALL_GCcomb_cov.txt": "252a143274c8a07c78694c119617d36594f6d7965d00319ca611c6ffb886e509",
    },
}
# this repository's row order, the order of the files being replaced: (tracer, z_eff, quantity)
ORDER = [
    ("BGS", 0.295, "DV"),
    ("LRG1", 0.51, "DM"),
    ("LRG1", 0.51, "DH"),
    ("LRG2", 0.706, "DM"),
    ("LRG2", 0.706, "DH"),
    ("LRG3+ELG1", 0.934, "DM"),
    ("LRG3+ELG1", 0.934, "DH"),
    ("ELG2", 1.321, "DM"),
    ("ELG2", 1.321, "DH"),
    ("QSO", 1.484, "DM"),
    ("QSO", 1.484, "DH"),
    ("LyA", 2.33, "DM"),
    ("LyA", 2.33, "DH"),
]
# DESI DR2 Table 4 (arXiv:2503.14738v3): (value, error) as printed, for the cross-check only
TABLE4_V3 = {
    ("BGS", "DV"): (7.942, 0.075),
    ("LRG1", "DM"): (13.588, 0.167),
    ("LRG1", "DH"): (21.863, 0.425),
    ("LRG2", "DM"): (17.351, 0.177),
    ("LRG2", "DH"): (19.455, 0.33),
    ("LRG3+ELG1", "DM"): (21.576, 0.152),
    ("LRG3+ELG1", "DH"): (17.641, 0.193),
    ("ELG2", "DM"): (27.601, 0.318),
    ("ELG2", "DH"): (14.176, 0.221),
    ("QSO", "DM"): (30.512, 0.76),
    ("QSO", "DH"): (12.817, 0.516),
    ("LyA", "DM"): (38.988, 0.531),
    ("LyA", "DH"): (8.632, 0.101),
}
TABLE4_EXCEPTION = ("LyA", "DM")    # the likelihood's 38.98897 rounds to 38.989; the table prints 38.988
NAMES = {"DV": "DV_rd", "DM": "DM_rd", "DH": "DH_rd"}


def main():
    raw = {}
    for name, digest in SOURCE["files"].items():
        data = (SOURCE_DIR / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest, f"{name} is not the pinned file"
        raw[name] = data.decode()
    rows = [l.split() for l in raw["desi_gaussian_bao_ALL_GCcomb_mean.txt"].split("\n") if l.strip() and not l.startswith("#")]
    K = np.array([[float(x) for x in l.split()] for l in raw["desi_gaussian_bao_ALL_GCcomb_cov.txt"].split("\n") if l.strip()])
    assert K.shape == (len(rows), len(rows)) == (len(ORDER), len(ORDER))

    key = {(round(float(z), 3), q.replace("_over_rs", "")): i for i, (z, _, q) in enumerate(rows)}
    assert len(key) == len(rows), "a (redshift, quantity) pair repeats in the source"
    perm = [key[(round(z, 3), q)] for _, z, q in ORDER]
    assert sorted(perm) == list(range(len(rows))), "the mapping does not use every source row once"
    C = K[np.ix_(perm, perm)]

    assert np.array_equal(C, C.T), "the covariance is not symmetric"
    assert np.linalg.eigvalsh(C).min() > 0, "the covariance is not positive definite"
    blocks = {}
    for i, (t, _, _) in enumerate(ORDER):
        blocks.setdefault(t, []).append(i)
    for a in range(len(ORDER)):
        for b in range(len(ORDER)):
            if ORDER[a][0] != ORDER[b][0]:
                assert C[a, b] == 0.0, "a cross-tracer term"

    values = [rows[i][1] for i in perm]                     # the source's own strings, full precision
    sigma = np.sqrt(np.diag(C))
    for (t, z, q), v in zip(ORDER, values):
        tab = TABLE4_V3[(t, q)][0]
        if (t, q) == TABLE4_EXCEPTION:
            assert abs(float(v) - tab) < 0.0015, "the documented Lya rounding grew"
        else:
            assert round(float(v), 3) == tab, f"{t} {q}: {v} against Table 4's {tab}"

    lines = ["tracer,z_eff,observable,value,sigma"]
    lines += [f"{t},{z},{NAMES[q]},{v},{s!r}" for (t, z, q), v, s in zip(ORDER, values, sigma.tolist())]
    (DATA / "desi_dr2_bao.csv").write_text("\n".join(lines) + "\n")
    np.save(DATA / "desi_dr2_bao_cov.npy", C)

    ratio = {f"{t} {q}": round(TABLE4_V3[(t, q)][1] / s, 4) for (t, z, q), s in zip(ORDER, sigma.tolist())}
    prov = {
        "what": "provenance of data/desi_dr2_bao.csv and data/desi_dr2_bao_cov.npy",
        "source": SOURCE,
        "generator": {"script": "scripts/make_desi_dr2_bao.py",
                       "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "order": [list(o) for o in ORDER],
        "source_rows_by_order": perm,
        "outputs_sha256": {p: hashlib.sha256((DATA / p).read_bytes()).hexdigest() for p in ("desi_dr2_bao.csv", "desi_dr2_bao_cov.npy")},
        "table4_v3_cross_check": {"agree_at_three_places": len(ORDER) - 1, "exception": list(TABLE4_EXCEPTION),
                                   "table_error_over_likelihood_error": ratio},
        "replaces": "the files added in b54c813 (2026-04-26): Table 4 v3 values and errors, correlations from no DESI source",
    }
    (DATA / "desi_dr2_bao_provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    print("wrote desi_dr2_bao.csv, desi_dr2_bao_cov.npy, desi_dr2_bao_provenance.json")


if __name__ == "__main__":
    main()
