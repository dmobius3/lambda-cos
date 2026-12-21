#!/usr/bin/env python3
"""
Writes data/pantheon_plus_zhel.csv (zHD, zHEL) from the Pantheon+ data release, for the luminosity-distance
prefactor (1 + zHEL) that Cobaya's Pantheon+ likelihood uses.

The source is Pantheon+SH0ES.dat from PantheonPlusSH0ES/DataRelease (path Pantheon+_Data/4_DISTANCES_AND_COVAR/,
commit 82af1443540fa9e046c317545c9b93cbbad573f8), committed here under data/pantheon_plus_source/ with its git blob
and SHA-256 below. The zHEL column is written as the release prints it, one row per light curve in the release's
order, which is data/pantheon_plus.csv's order.

What the script asserts before it writes:
  - the source file is the pinned bytes;
  - its zHD and m_b_corr equal data/pantheon_plus.csv row for row, so the new column lines up with the old file;
  - given the release's covariance as an argument, that it equals data/pantheon_plus_cov.npy element for element.
It also writes data/pantheon_plus_provenance.json.

Run from scripts/:  python make_pantheon_zhel.py [path/to/Pantheon+SH0ES_STAT+SYS.cov]
"""
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
SOURCE = {
    "repository": "https://github.com/PantheonPlusSH0ES/DataRelease",
    "path": "Pantheon+_Data/4_DISTANCES_AND_COVAR",
    "commit": "82af1443540fa9e046c317545c9b93cbbad573f8",
    "file": "Pantheon+SH0ES.dat",
    "git_blob": "cce857db0c15e9ce7a0e0ce77452b6ff62af969a",
    "sha256": "1cb0fc379ef066afdc2ffd1857681cc478024570d8a3eba284fb645775198cf8",
}
COV = {"file": "Pantheon+SH0ES_STAT+SYS.cov", "git_blob": "d1a1498154e7ba826df14bdbef35ebcb7f5efba1"}


def blob(b):
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def main():
    raw = (DATA / "pantheon_plus_source" / SOURCE["file"]).read_bytes()
    assert blob(raw) == SOURCE["git_blob"] and hashlib.sha256(raw).hexdigest() == SOURCE["sha256"], "not the pinned file"
    rows = [l.split() for l in raw.decode().splitlines() if l.strip()]
    head, body = rows[0], rows[1:]
    iz, ih, im = head.index("zHD"), head.index("zHEL"), head.index("m_b_corr")
    old = list(csv.reader(io.StringIO((DATA / "pantheon_plus.csv").read_text())))
    assert old[0] == ["zHD", "m_b_corr"] and len(old) - 1 == len(body) == 1701
    assert all(float(r[iz]) == float(o[0]) and float(r[im]) == float(o[1]) for r, o in zip(body, old[1:])), "rows differ"
    cov_checked = False
    if len(sys.argv) > 1:
        cb = Path(sys.argv[1]).read_bytes()
        assert blob(cb) == COV["git_blob"], "not the release's covariance"
        a = np.array(cb.decode().split(), dtype=float)
        n = int(a[0])
        assert np.array_equal(a[1:].reshape(n, n), np.load(DATA / "pantheon_plus_cov.npy")), "covariance differs"
        cov_checked = True
    out = io.StringIO()
    out.write("zHD,zHEL\n")
    for r in body:
        out.write(f"{r[iz]},{r[ih]}\n")
    (DATA / "pantheon_plus_zhel.csv").write_text(out.getvalue())
    z = np.array([float(r[iz]) for r in body]); zh = np.array([float(r[ih]) for r in body])
    cal = np.array([int(r[head.index("IS_CALIBRATOR")]) for r in body]); keep = z > 0.01
    prov = {
        "what": "provenance of data/pantheon_plus_zhel.csv, and of data/pantheon_plus.csv and data/pantheon_plus_cov.npy against the release",
        "source": SOURCE | {"covariance": COV},
        "generator": {"script": "scripts/make_pantheon_zhel.py",
                      "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "checks": {"zHD_and_m_b_corr_equal_pantheon_plus_csv": True, "covariance_equal_pantheon_plus_cov_npy": cov_checked},
        "counts": {"light_curves": int(len(z)), "zHD_above_0.01": int(keep.sum()), "below": int((~keep).sum()),
                   "calibrators_below": int(cal[~keep].sum()), "calibrators_kept": int(cal[keep].sum())},
        "max_abs_zHEL_minus_zHD_above_0.01": float(np.max(np.abs(zh - z)[keep])),
        "outputs_sha256": {"pantheon_plus_zhel.csv": hashlib.sha256((DATA / "pantheon_plus_zhel.csv").read_bytes()).hexdigest()},
    }
    (DATA / "pantheon_plus_provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    print("wrote pantheon_plus_zhel.csv, pantheon_plus_provenance.json; covariance checked:", cov_checked)


if __name__ == "__main__":
    main()
