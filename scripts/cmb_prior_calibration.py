"""
§V.E's model comparison under the other calibration of the CMB distance priors.

fit_lcdm_cmb.py and fit_lcos_cmb.py use the priors Chen, Huang & Wang (2019, Table 1) derive in base ΛCDM. The same table
gives priors derived in ΛCDM+Ω_k. This script minimizes non-flat ΛCDM and Λcos with Ω_Λ free under each calibration, the same
priors for both fits each time, with each fit script's own likelihood: the script from its first line to the line before its
sampler, with sys.argv pinned and its own directory as the working directory. Only R, ℓ_A, their errors and their correlation
are replaced. Under base ΛCDM it reproduces the scripts' own minima, and refuses to write otherwise.

From scripts/:
    python cmb_prior_calibration.py
Writes results/cmb_prior_calibration.json.
"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # single-threaded BLAS: deterministic sums
os.environ.setdefault("MPLBACKEND", "Agg")
import contextlib, hashlib, io, json
import numpy as np
from scipy.optimize import minimize

import sample

HERE = os.path.dirname(os.path.abspath(__file__))
MARKER = "sampler = emcee.EnsembleSampler"
# Chen, Huang & Wang 2019, JCAP 2019(02) 028, Table 1, Planck 2018 TT,TE,EE+lowE. None keeps the fit scripts' own constants.
CALIBRATIONS = {
    "base LCDM": None,
    "LCDM+Omega_k": {"R": 1.7429, "R_err": 0.0051, "lA": 301.409, "lA_err": 0.091, "rho": 0.54},
}
FITS = [("lcdm_cmb_nonflat", "fit_lcdm_cmb.py", ["--non_flat"]),
        ("lcos_cmb_freeOL", "fit_lcos_cmb.py", ["--free_omega_lambda"])]


def span_namespace(script, argv):
    """The script up to the line before its sampler, run with sys.argv pinned in its own directory. Returns its namespace
    and the span's SHA-256."""
    with open(os.path.join(HERE, script), encoding="utf-8") as fh:
        src = fh.read().split("\n")
    k = [i for i, l in enumerate(src) if l.startswith(MARKER)]
    assert len(k) == 1, f"the sampler line must occur once in {script}"
    span = "\n".join(src[:k[0]]) + "\n"
    ns = {"__name__": "cmb_span", "__file__": os.path.join(HERE, script)}
    cwd, old_argv, path = os.getcwd(), sys.argv[:], list(sys.path)
    try:
        os.chdir(HERE); sys.argv = [script] + argv; sys.path.insert(0, HERE)
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(span, os.path.join(HERE, script), "exec"), ns)
    finally:
        os.chdir(cwd); sys.argv = old_argv; sys.path[:] = path
    return ns, hashlib.sha256(span.encode("utf-8")).hexdigest()


def minimum(f, x0):
    """Nelder-Mead from the fit's published best fit and from a point 0.1% away, each polished once; the lower."""
    out = None
    for s in (np.array(x0, float), np.array(x0, float) * (1 + 1e-3)):
        r = minimize(f, s, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-7, "maxiter": 40000, "maxfev": 40000, "adaptive": True})
        r = minimize(f, r.x, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 40000, "maxfev": 40000, "adaptive": True})
        if out is None or r.fun < out.fun:
            out = r
    return out


res = {"what": "§V.E's comparison, non-flat ΛCDM against Λcos with Ω_Λ free, under each calibration of the distance priors",
       "source": "Chen, Huang & Wang 2019, JCAP 2019(02) 028, Table 1", "calibrations": {}, "spans": {}}
for cname, P in CALIBRATIONS.items():
    out = {"priors": P or "the fit scripts' own", "fits": {}}
    for name, script, argv in FITS:
        ns, sha = span_namespace(script, argv)
        res["spans"][script] = sha
        if P is not None:
            ns["R_obs"], ns["R_err"], ns["lA_obs"], ns["lA_err"] = P["R"], P["R_err"], P["lA"], P["lA_err"]
            c = P["rho"] * P["R_err"] * P["lA_err"]
            ns["CMB_ICOV"] = np.linalg.inv([[P["R_err"]**2, c], [c, P["lA_err"]**2]])
        with open(sample.path(os.path.join(HERE, "..", "results", f"{name}_summary.json")), encoding="utf-8") as fh:
            summ = json.load(fh)
        names = list(summ["best_fit"])
        r = minimum(lambda x: -2 * ns["loglike"](x), [summ["best_fit"][p] for p in names])
        split = {k: float(v) for k, v in ns["chi2_split"](r.x).items()}
        p = dict(zip(names, map(float, r.x)))
        if "Om" in p and "OmegaL" in p:
            p["Omega_k"] = 1 - p["Om"] - p["OmegaL"] - ns["Omega_r"]
        if P is None:
            assert abs(split["total"] - summ["chi2"]["total"]) < 0.01, f"{name}: the base calibration must reproduce the fit's own minimum"
        out["fits"][name] = {"best_fit": p, "chi2": split}
        print(f"{cname:13s} {name:17s} " + " ".join(f"{k}={v:.5f}" for k, v in p.items()) + f"  chi2 {split['total']:.3f}")
    out["dchi2_lcos_free_minus_nonflat"] = out["fits"]["lcos_cmb_freeOL"]["chi2"]["total"] - out["fits"]["lcdm_cmb_nonflat"]["chi2"]["total"]
    print(f"{cname}: Δχ²(Λcos free − non-flat ΛCDM) = {out['dchi2_lcos_free_minus_nonflat']:+.3f}")
    res["calibrations"][cname] = out
with open(sample.path(os.path.join(HERE, "..", "results", "cmb_prior_calibration.json")), "w", encoding="utf-8") as fh:
    fh.write(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
