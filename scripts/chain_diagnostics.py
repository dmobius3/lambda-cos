"""
Rule R: are the chains converged, and do the printed bounds have the precision they are printed to?

For every chain of the paper's runs (<name>_chain.npy) in the results folder (results/, or results/<LCOS_OUT>/), with
5000k steps and burn 1000k (k from the chain's length), and τ emcee's integrated
autocorrelation time on the post-burn chain with c = 5, as _summary.py records it:
  R1  burn >= 10 τ, for every parameter;
  R2  post-burn steps >= 50 τ, for every parameter;
  R3  effective samples, walkers × post-burn steps / τ, at least 1000 for every parameter;
  R4  the H0rd and M_B priors are inactive: each bound lies more than five posterior
      standard deviations from the posterior median.
For the primary Λcos chain (lcos_chain.npy) and the prior rows reweighted from it, as
prior_sensitivity.py weights them (flat in s0, flat in s0^2, flat in log10 s0):
  R5  each row's Kish effective size, the s0 chain's effective samples times
      (Σw)^2 / (N Σw^2), at least 1000.
Every 95% bound on s0 gets a batch-means Monte Carlo error: the post-burn chain cut into
20 contiguous blocks of steps, all walkers pooled, the bound recomputed in each block
(weighted, for a prior row); the error is the blocks' standard deviation over √20.
  R6  the primary bound's error at most 0.0005, half a unit of its printed third decimal.
Any other bound whose error exceeds 0.0005 is marked for two decimals. Every posterior mean is reported
with its batch-means error, for the precision it is printed to.

Run from scripts/:  python chain_diagnostics.py
Writes diagnostics.json in the folder; exits 1 if any of R1 to R6 fails.
"""
import glob
import json
import os
import re
import sys

import emcee
import numpy as np

import sample

HERE = os.path.dirname(os.path.abspath(__file__))
BOUNDS = {"H0rd": (8000.0, 12000.0), "MB": (-20.0, -18.0), "M_B": (-20.0, -18.0)}
NBLOCK = 20
CHAINS = re.compile(r"(lcdm|lcos|lcos_omegaL_\d+p\d+|wcdm|cpl|lcdm_cmb|lcdm_cmb_nonflat|lcos_cmb|lcos_cmb_freeOL|clock_exponent_[ABCD])")   # the paper's chains
SE_MAX = 0.0005


def weighted_quantile(x, w, q):
    idx = np.argsort(x)
    x, w = x[idx], w[idx]
    c = np.cumsum(w) / w.sum()
    return float(np.interp(q, c, x))


def bound_and_error(s0, wfun=None):
    """s0: (steps, walkers). The 95% bound on all of it and its batch-means error."""
    flat = s0.ravel()
    full = float(np.percentile(flat, 95)) if wfun is None else weighted_quantile(flat, wfun(flat), 0.95)
    per = []
    for b in np.array_split(np.arange(s0.shape[0]), NBLOCK):
        x = s0[b].ravel()
        per.append(float(np.percentile(x, 95)) if wfun is None else weighted_quantile(x, wfun(x), 0.95))
    return full, float(np.std(per, ddof=1) / np.sqrt(NBLOCK))


def main():
    folder = sample.out(os.path.join(HERE, "..", "results", ""))
    res = {"what": "rule R on every chain in this folder", "chains": {}, "prior_rows": {}, "fail": []}
    for p in sorted(glob.glob(os.path.join(folder, "*_chain.npy"))):
        name = os.path.basename(p)[: -len("_chain.npy")]
        if not CHAINS.fullmatch(name):
            continue
        chain = np.load(p)
        steps, walkers, ndim = chain.shape
        assert steps % 5000 == 0, f"{name}: {steps} steps is not 5000k"
        k = steps // 5000
        burn = 1000 * k
        post = chain[burn:]
        sp = os.path.join(folder, f"{name}_summary.json")
        if os.path.exists(sp):
            with open(sp, encoding="utf-8") as f:
                names = json.load(f)["param_names"]
        else:
            names = ["s0", "H0rd", "M_B"]          # fit_clock_exponents.py's columns
        assert len(names) == ndim, name
        tau = emcee.autocorr.integrated_time(post, c=5, tol=0)
        ess = walkers * post.shape[0] / tau
        means = {}
        for i, n in enumerate(names):   # every posterior mean, with its batch-means error, for the print precision
            per = [float(post[blk, :, i].mean()) for blk in np.array_split(np.arange(post.shape[0]), NBLOCK)]
            means[n] = {"mean": float(post[..., i].mean()), "mc_error": float(np.std(per, ddof=1) / np.sqrt(NBLOCK))}
        r = {"k": k, "steps": steps, "burn": burn, "walkers": walkers, "params": names,
             "tau": dict(zip(names, map(float, tau))), "ess": dict(zip(names, map(float, ess))),
             "R1_burn_ge_10tau": bool(np.all(burn >= 10 * tau)), "R2_post_ge_50tau": bool(np.all(post.shape[0] >= 50 * tau)),
             "R3_ess_ge_1000": bool(np.all(ess >= 1000)), "R4_inactive": {}, "means": means}
        for i, n in enumerate(names):
            if n in BOUNDS:
                x = post[..., i].ravel(); med, sd = float(np.median(x)), float(np.std(x)); lo, hi = BOUNDS[n]
                r["R4_inactive"][n] = {"median": med, "sd": float(sd), "sd_to_lower": (med - lo) / sd, "sd_to_upper": (hi - med) / sd,
                                       "pass": bool((med - lo) > 5 * sd and (hi - med) > 5 * sd)}
        for key in ("R1_burn_ge_10tau", "R2_post_ge_50tau", "R3_ess_ge_1000"):
            if not r[key]:
                res["fail"].append(f"{name}: {key}")
        for n, v in r["R4_inactive"].items():
            if not v["pass"]:
                res["fail"].append(f"{name}: R4 {n}")
        if name.startswith("lcos") and names[0] == "s0":
            ul, se = bound_and_error(post[..., 0])
            r["s0_95UL"] = {"value": ul, "mc_error": se, "print_decimals": 3 if se <= SE_MAX else 2}
        res["chains"][name] = r
        print(f"{name:24s} k={k} tau_max={max(tau):6.1f} ess_min={min(ess):8.0f} R1-R3 "
              + ("ok" if r["R1_burn_ge_10tau"] and r["R2_post_ge_50tau"] and r["R3_ess_ge_1000"] else "FAIL")
              + (f"  s0<{r['s0_95UL']['value']:.5f} ± {r['s0_95UL']['mc_error']:.5f}" if "s0_95UL" in r else ""))
    prim = res["chains"].get("lcos")
    if prim is None:
        res["fail"].append("lcos: the primary chain is missing")
    else:
        if prim["s0_95UL"]["mc_error"] > SE_MAX:
            res["fail"].append("lcos: R6 the primary bound's Monte Carlo error exceeds 0.0005")
        chain = np.load(os.path.join(folder, "lcos_chain.npy"))[prim["burn"]:]
        s0 = chain[..., 0]
        rows = {"Flat in s_0 (baseline)": lambda x: np.ones_like(x),
                "Flat in s_0^2 (more weight at larger s_0)": lambda x: x,
                "Flat in log_10(s_0) (scale-invariant)": lambda x: 1.0 / x}
        for label, wf in rows.items():
            w = wf(s0.ravel())
            eff = float(w.sum() ** 2 / (w ** 2).sum() / w.size)
            kish = prim["ess"]["s0"] * eff
            ul, se = bound_and_error(s0, wf)
            res["prior_rows"][label] = {"kish_efficiency": eff, "kish_ess": kish, "R5_kish_ge_1000": bool(kish >= 1000),
                                        "s0_95UL": ul, "mc_error": se, "print_decimals": 3 if se <= SE_MAX else 2}
            if kish < 1000:
                res["fail"].append(f"prior row {label}: R5 Kish effective size {kish:.0f} < 1000")
            print(f"  {label:45s} kish {eff:.3f} ({kish:7.0f})  s0<{ul:.5f} ± {se:.5f}")
    out = os.path.join(folder, "diagnostics.json")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print("FAIL:\n  " + "\n  ".join(res["fail"]) if res["fail"] else "rule R: all pass")
    print(f"wrote {os.path.relpath(out)}")
    return 1 if res["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
