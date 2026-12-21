"""
The sample options for the standard-sample reruns.

Five environment variables. With none of them set, every function below returns
its input unchanged (the same objects) and nothing else happens, so each script
runs exactly as at v2.1.0, apart from two corrections: fit_lcos_cmb.py's R
(--bare_R restores the old form) and template_bias.py's BA.

    LCOS_SN_ZMIN      keep supernovae with zHD > ZMIN; one mask for the vector,
                      zHEL and the covariance rows and columns (Pantheon+ as
                      DESI uses it: 0.01)
    LCOS_SN_ZHEL      1: the luminosity-distance prefactor uses zHEL, read from
                      data/pantheon_plus_zhel.csv, as Cobaya's Pantheon+
                      likelihood does; 0 or unset: zHD, as v2.1.0
    LCOS_OUT          a subfolder of results/; every results or tables path a
                      script reads or writes goes there
    LCOS_SEED         seeds numpy's global generator at import, so a chain is
                      reproducible (emcee copies that state into its sampler)
    LCOS_STEPS_SCALE  an integer k: 5000k steps and burn 1000k

With any option set, each summary JSON gains a "sample" field (record(), with the
library versions), a
script that reads the flat ΛCDM minimum stops unless the folder's
lcdm_summary.json exists and was made on the same sample (lcdm_baseline()), and
N for an information criterion is the sample's (n_data()).
"""

import json
import math
import os
import re
from pathlib import Path

import numpy as np

OPTIONS = ("LCOS_SN_ZMIN", "LCOS_SN_ZHEL", "LCOS_OUT", "LCOS_SEED", "LCOS_STEPS_SCALE")
_state = {}


def _env(k):
    v = os.environ.get(k)
    return None if v is None or v == "" else v


def active():
    return any(_env(k) is not None for k in OPTIONS)


def zmin():
    v = _env("LCOS_SN_ZMIN")
    z = 0.0 if v is None else float(v)
    if not (0.0 <= z < 0.1):
        raise SystemExit(f"stop: LCOS_SN_ZMIN={v} is outside [0, 0.1)")
    return z


def use_zhel():
    v = _env("LCOS_SN_ZHEL")
    if v not in (None, "0", "1"):
        raise SystemExit(f"stop: LCOS_SN_ZHEL={v}; use 0 or 1")
    return v == "1"


def scale_k():
    v = _env("LCOS_STEPS_SCALE")
    k = 1 if v is None else int(v)
    if k < 1:
        raise SystemExit(f"stop: LCOS_STEPS_SCALE={v}; use a positive integer")
    return k


def seed():
    v = _env("LCOS_SEED")
    return None if v is None else int(v)


def _out():
    o = _env("LCOS_OUT")
    if o is not None and (not re.fullmatch(r"[A-Za-z0-9_\-]+(/[A-Za-z0-9_\-]+)*", o)):
        raise SystemExit(f"stop: LCOS_OUT={o}; use a relative folder name")
    return o


if seed() is not None:
    np.random.seed(seed())


def sn(z, m, C, data_dir):
    """The supernova arrays for this sample, and the redshift for the distance prefactor."""
    z_hel = z
    if use_zhel():
        import pandas as pd
        t = pd.read_csv(os.path.join(str(data_dir), "pantheon_plus_zhel.csv"))
        if not np.array_equal(t["zHD"].to_numpy(float), np.asarray(z, float)):
            raise SystemExit("stop: pantheon_plus_zhel.csv's zHD column differs from pantheon_plus.csv's")
        z_hel = t["zHEL"].to_numpy(float)
    zm = zmin()
    if zm > 0:
        keep = np.asarray(z, float) > zm
        z, m, z_hel = z[keep], m[keep], z_hel[keep]
        C = C[np.ix_(keep, keep)]
    if active():
        import pandas as pd
        _state["n_sn"] = int(len(z))
        _state["n_bao"] = int(len(pd.read_csv(os.path.join(str(data_dir), "desi_dr2_bao.csv"))))
    return z, m, C, z_hel


def out(d):
    """A results directory: d itself, or d/<LCOS_OUT>/ (created)."""
    o = _out()
    if o is None:
        return d
    p = os.path.join(str(d), o) + os.sep
    os.makedirs(p, exist_ok=True)
    return p


def path(p):
    """A results or tables file path: p itself, or results/<LCOS_OUT>/<name>."""
    o = _out()
    if o is None:
        return p
    pp = Path(p)
    if pp.parent.name not in ("results", "tables"):
        raise SystemExit(f"stop: {p} is not a results or tables path")
    root = pp.parent.parent / "results" / o
    root.mkdir(parents=True, exist_ok=True)
    return str(root / pp.name)


def steps(nwalkers, nsteps, burn):
    k = scale_k()
    return nwalkers, nsteps * k, burn * k


def scale(n):
    return n * scale_k()


def versions():
    """The library stack a record was made with."""
    import platform
    from importlib.metadata import version
    return {"python": platform.python_version(), **{m: version(m) for m in ("numpy", "scipy", "pandas", "emcee")},
            "platform": platform.platform()}


def record():
    """The sample, for a summary's "sample" field; None with no option set."""
    if not active():
        return None
    return {"zmin": zmin(), "zhel": use_zhel(), "out": _out(), "seed": seed(), "steps_scale": scale_k(),
            "n_sn": _state.get("n_sn"), "n_bao": _state.get("n_bao"), "versions": versions()}


def matches(summary, what):
    """Stop unless a summary read under the options was made on this sample."""
    if not active():
        return
    mine, theirs = record(), summary.get("sample")
    keys = [k for k in ("zmin", "zhel", "n_sn") if mine.get(k) is not None]
    if theirs is None or any(theirs.get(k) != mine[k] for k in keys):
        raise SystemExit(f"stop: {what} was made on another sample ({theirs}); this run is {mine}")


def lcdm_baseline(d, default):
    """Flat ΛCDM's χ² minimum: the script's own value with no option set; otherwise
    the folder's lcdm_summary.json, which must exist and match this sample."""
    if not active():
        return default
    p = os.path.join(str(d), "lcdm_summary.json")
    if not os.path.exists(p):
        raise SystemExit(f"stop: {p} is missing; with LCOS_* options set there is no fallback")
    with open(p, encoding="utf-8") as f:
        s = json.load(f)
    matches(s, p)
    return float(s["chi2"]["total"])


def n_data(default, n_sn, n_bao):
    """N for an information criterion: the script's own value with no option set."""
    if not active():
        return default
    return int(n_sn) + int(n_bao)


def printed(summary):
    """The s0 median and 95% bound as the paper prints them: the centre to nearest,
    the upper limit up, at three decimals."""
    med = summary["posterior_quantiles"]["s0"]["median"]
    ul = summary["extras"]["s0_95UL"]
    return float(f"{med:.3f}"), math.ceil(round(ul * 1000, 6)) / 1000
