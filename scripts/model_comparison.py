"""
Optimizer minima for the model-comparison table.

Flat ΛCDM, Λcos at Ω_Λ = 0.685, wCDM and CPL, on four samples: the full file and
z > 0.01, each with the distance prefactor (1 + zHD) and (1 + zHEL).

Each model's χ² is its fit script's own, loaded from the script's source above the
sampler line, as cmb_prior_calibration.py loads the CMB fits, so the table and the
chains share one likelihood. The sample options are set row by row before each
load. Δχ², ΔAIC and ΔBIC are taken against flat ΛCDM on the same sample, with that
sample's N (its supernovae plus the 13 BAO values) and the model's extra parameters
(Λcos 0, wCDM 1, CPL 2). The paper's full-file sensitivity row is "full_zHEL", which
differs from the primary sample, "z001_zHEL", by the cut alone.

A minimum: Nelder-Mead from three starts, each polished by a second Nelder-Mead from
its end point; the lowest. Outside a script's priors its χ² is infinite, so CPL's
w0 + wa < 0 holds in the optimizer as in the sampler.

Run from scripts/:  python model_comparison.py
Writes results/model_comparison.json, or results/<LCOS_OUT>/model_comparison.json.
"""
import os
import sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # single-threaded BLAS: deterministic sums
os.environ.setdefault("MPLBACKEND", "Agg")
import contextlib
import hashlib
import io
import json

import numpy as np
from scipy.optimize import minimize

import sample

HERE = os.path.dirname(os.path.abspath(__file__))
MARKER = "sampler = emcee.EnsembleSampler"
MODELS = {   # script, extra parameters over flat ΛCDM, parameter names, starts
    "LCDM": ("fit_lcdm.py", 0, ["Om", "H0rd", "MB"],
             [[0.28, 10000, -19.35], [0.32, 10050, -19.35], [0.36, 9950, -19.35]]),
    "Lcos": ("fit_lcos.py", 0, ["s0", "H0rd", "MB"],
             [[0.002, 10000, -19.35], [0.05, 10000, -19.35], [0.15, 10000, -19.35]]),
    "wCDM": ("fit_wcdm.py", 1, ["Om", "w", "H0rd", "MB"],
             [[0.30, -1.0, 10000, -19.35], [0.30, -0.85, 10000, -19.35], [0.35, -0.9, 9900, -19.35]]),
    "CPL": ("fit_cpl.py", 2, ["Om", "w0", "wa", "H0rd", "MB"],
            [[0.30, -1.0, 0.0, 10000, -19.35], [0.30, -0.9, -0.2, 10000, -19.35], [0.32, -0.75, -0.8, 9900, -19.35]]),
}
SAMPLES = {
    "full_zHD": {"LCOS_SN_ZMIN": None, "LCOS_SN_ZHEL": None},
    "full_zHEL": {"LCOS_SN_ZMIN": None, "LCOS_SN_ZHEL": "1"},
    "z001_zHD": {"LCOS_SN_ZMIN": "0.01", "LCOS_SN_ZHEL": None},
    "z001_zHEL": {"LCOS_SN_ZMIN": "0.01", "LCOS_SN_ZHEL": "1"},
}


def span_namespace(script):
    """The script up to the line before its sampler, run with sys.argv pinned in its own directory.
    Returns its namespace and the span's SHA-256."""
    with open(os.path.join(HERE, script), encoding="utf-8") as fh:
        src = fh.read().split("\n")
    k = [i for i, l in enumerate(src) if l.startswith(MARKER)]
    assert len(k) == 1, f"the sampler line must occur once in {script}"
    span = "\n".join(src[:k[0]]) + "\n"
    ns = {"__name__": "model_comparison_span", "__file__": os.path.join(HERE, script)}
    cwd, old_argv, path = os.getcwd(), sys.argv[:], list(sys.path)
    try:
        os.chdir(HERE); sys.argv = [script]; sys.path.insert(0, HERE)
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(span, os.path.join(HERE, script), "exec"), ns)
    finally:
        os.chdir(cwd); sys.argv = old_argv; sys.path[:] = path
    return ns, hashlib.sha256(span.encode("utf-8")).hexdigest()


def minimum(f, starts):
    best = None
    for x0 in starts:
        r = minimize(f, np.array(x0, float), method="Nelder-Mead",
                     options={"xatol": 1e-7, "fatol": 1e-7, "maxiter": 40000, "maxfev": 40000, "adaptive": True})
        r = minimize(f, r.x, method="Nelder-Mead",
                     options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 40000, "maxfev": 40000, "adaptive": True})
        if best is None or r.fun < best.fun:
            best = r
    return best


def main():
    saved = {k: os.environ.get(k) for k in ("LCOS_SN_ZMIN", "LCOS_SN_ZHEL")}
    res = {"what": "optimizer minima for the model-comparison table; Δ against flat ΛCDM on the same sample",
           "method": "each fit script's own χ², loaded above its sampler line; Nelder-Mead from three starts, each polished once",
           "samples": {}, "spans": {}}
    try:
        for sname, env in SAMPLES.items():
            for k, v in env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            rows = {}
            for model, (script, extra, names, starts) in MODELS.items():
                ns, sha = span_namespace(script)
                res["spans"][script] = sha
                f = lambda x, ns=ns: -2 * ns["loglike"](x)
                r = minimum(f, starts)
                split = {k: (None if v is None else float(v)) for k, v in ns["chi2_split"](r.x).items()}
                N = int(len(ns["z_sn"]) + len(ns["bao"]))
                rows[model] = {"chi2": split, "best_fit": dict(zip(names, map(float, r.x))), "extra_params": extra,
                               "N": N, "n_sn": int(len(ns["z_sn"]))}
                print(f"{sname:10s} {model:5s} chi2 {split['total']:.4f}  " + " ".join(f"{k}={v:.5f}" for k, v in rows[model]["best_fit"].items()), flush=True)
            base = rows["LCDM"]["chi2"]["total"]
            for model, row in rows.items():
                d = row["chi2"]["total"] - base
                row["dchi2"] = d
                row["dAIC"] = d + 2 * row["extra_params"]
                row["dBIC"] = d + np.log(row["N"]) * row["extra_params"]
            res["samples"][sname] = rows
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    out = sample.path(os.path.join(HERE, "..", "results", "model_comparison.json"))
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {os.path.relpath(out)}")


if __name__ == "__main__":
    main()
