"""
Rule R: are the chains converged, and do the printed bounds have the precision they are printed to?

The chains are named, not found: the 17 of the standard-sample runs (with no LCOS_* option set,
v2.1.0's 15, which have no CPL chain and no --bare_R one). Each must exist with its records: a summary with the
expected parameter names (the clock chains: their post-burn CSV, the results table and, with
options set, clock_exponent_sample.json), 32 walkers and 5000k steps. With options set, every
record's "sample" field must match this run's options at the chain's k and name the frozen
sample (run_standard_sample.SPEC: zHD > 0.01, the zHEL prefactor, 1590 supernovae, 13 BAO
rows), the runner's seed for that chain, and this process's library stack. A missing or
malformed chain or record fails the rule. Every file read is listed with its SHA-256 in
diagnostics.json.

For every chain, with burn 1000k and τ emcee's integrated autocorrelation time on the post-burn
chain with c = 5, as _summary.py records it (every τ finite and positive):
  R1  burn >= 10 τ, for every parameter;
  R2  post-burn steps >= 50 τ, for every parameter;
  R3  effective samples, walkers × post-burn steps / τ, at least 1000 for every parameter;
  R4  the H0rd and M_B priors are inactive: each bound lies more than five posterior
      standard deviations from the posterior median.
For the primary Λcos chain and the prior rows reweighted from it, as prior_sensitivity.py
weights them (flat in s0, flat in s0^2, flat in log10 s0):
  R5  each row's Kish effective size, an estimate (the s0 chain's effective samples times
      (Σw)^2 / (N Σw^2)), at least 1000.
Every 95% bound on s0 gets a Monte Carlo error by batch means: the post-burn chain is cut into
contiguous blocks of steps, all walkers pooled, the bound recomputed in each block (weighted,
for a prior row), and the error is the blocks' standard deviation over √(number of blocks).
The error used is the larger of the 20-block and 10-block estimates, so a block length too
short for the chain's τ cannot shrink it; each block's length in units of τ is recorded.
  R6  the primary bound's error at most 0.0005, half a unit of its printed third decimal.
Any other bound whose error exceeds 0.0005 is marked for two decimals. Every posterior mean
is reported with its error by the same rule.

Run from scripts/:  python chain_diagnostics.py
Writes diagnostics.json in the folder; exits 1 if any of R1 to R6, or any record check, fails.
"""
import hashlib
import json
import os
import sys

import emcee
import numpy as np

import run_standard_sample as runner
import sample

HERE = os.path.dirname(os.path.abspath(__file__))
BOUNDS = {"H0rd": (8000.0, 12000.0), "MB": (-20.0, -18.0), "M_B": (-20.0, -18.0)}
BLOCKS = (20, 10)
SE_MAX = 0.0005
WALKERS = 32
L3 = ["s0", "H0rd", "MB"]
EXPECTED = {"lcdm": ["Om", "H0rd", "MB"], "lcos": L3,
            "lcos_omegaL_0p680": L3, "lcos_omegaL_0p690": L3, "lcos_omegaL_0p700": L3, "lcos_omegaL_0p715": L3,
            "wcdm": ["Om", "w", "H0rd", "MB"], "cpl": ["Om", "w0", "wa", "H0rd", "MB"],
            "lcdm_cmb": ["Om", "H0rd", "MB"], "lcdm_cmb_nonflat": ["Om", "OmegaL", "H0rd", "MB"],
            "lcos_cmb": L3, "lcos_cmb_freeOL": ["s0", "OmegaL", "H0rd", "MB"],
            "lcos_cmb_freeOL_bareR": ["s0", "OmegaL", "H0rd", "MB"],
            **{f"clock_exponent_{m}": ["s0", "H0rd", "M_B"] for m in "ABCD"}}
V210_ABSENT = ("cpl", "lcos_cmb_freeOL_bareR")          # v2.1.0 has neither


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def weighted_quantile(x, w, q):
    idx = np.argsort(x)
    x, w = x[idx], w[idx]
    c = np.cumsum(w) / w.sum()
    return float(np.interp(q, c, x))


def batch_error(series, stat):
    """series: (steps, walkers). The largest batch-means error over BLOCKS, and each estimate."""
    out = {}
    for nb in BLOCKS:
        per = [stat(series[b]) for b in np.array_split(np.arange(series.shape[0]), nb)]
        out[str(nb)] = float(np.std(per, ddof=1) / np.sqrt(nb))
    return max(out.values()), out


def bound_and_error(s0, wfun=None):
    def stat(x):
        x = x.ravel()
        return float(np.percentile(x, 95)) if wfun is None else weighted_quantile(x, wfun(x), 0.95)
    se, per = batch_error(s0, stat)
    return stat(s0), se, per


def main():
    folder = sample.out(os.path.join(HERE, "..", "results", ""))
    act = sample.active()
    mine = sample.record()
    expected = {n: p for n, p in EXPECTED.items() if act or n not in V210_ABSENT}
    res = {"what": "rule R on the named chains in this folder", "sample": mine, "files": {}, "chains": {}, "prior_rows": {}, "fail": []}
    fail = res["fail"]
    here = sample.versions()
    seed_of = {f: j[2] for j in runner.JOBS for f in j[4]}

    def need(fname, who):
        p = os.path.join(folder, fname)
        if not os.path.exists(p):
            fail.append(f"{who}: {fname} missing")
            return None
        res["files"][fname] = sha(p)
        return p

    def same_sample(theirs, who, k):
        """With options set: the record's sample is this run's (the options this process knows) at the chain's k,
        the frozen sample, the runner's seed for this chain, and this process's library stack."""
        if not act:
            return
        keys = [x for x in ("zmin", "zhel", "out") if mine.get(x) is not None]
        if theirs is None or any(theirs.get(x) != mine[x] for x in keys) or theirs.get("steps_scale") != k:
            fail.append(f"{who}: its sample record {theirs} does not match this run ({mine}) at k = {k}")
            return
        if any(theirs.get(x) != v for x, v in runner.SPEC.items()):
            fail.append(f"{who}: its sample record is not the frozen sample {runner.SPEC}: "
                        + ", ".join(f"{x} {theirs.get(x)}" for x in runner.SPEC if theirs.get(x) != runner.SPEC[x]))
        if theirs.get("seed") != seed_of[f"{who}_chain.npy"]:
            fail.append(f"{who}: seed {theirs.get('seed')}, the runner's is {seed_of[f'{who}_chain.npy']}")
        if theirs.get("versions") != here:
            fail.append(f"{who}: made on the stack {theirs.get('versions')}, not this process's {here}")

    clock_sample = None
    if any(n.startswith("clock_") for n in expected):
        need("clock_exponent_results.csv", "clock")
        if act:
            p = need("clock_exponent_sample.json", "clock")
            if p:
                with open(p, encoding="utf-8") as f:
                    clock_sample = json.load(f).get("sample")

    for name, names in expected.items():
        p = need(f"{name}_chain.npy", name)
        if p is None:
            continue
        chain = np.load(p)
        if name.startswith("clock_"):
            need(f"{name}_postburn.csv", name)
            theirs = clock_sample
        else:
            sp = need(f"{name}_summary.json", name)
            if sp is None:
                continue                                  # no summary, no parameter names: none are guessed
            with open(sp, encoding="utf-8") as f:
                s = json.load(f)
            if s.get("param_names") != names:
                fail.append(f"{name}: parameter names {s.get('param_names')}, expected {names}")
                continue
            theirs = s.get("sample")
        if chain.ndim != 3 or chain.shape[1] != WALKERS or chain.shape[2] != len(names) or chain.shape[0] % 5000:
            fail.append(f"{name}: shape {chain.shape}, expected (5000k, {WALKERS}, {len(names)})")
            continue
        steps, walkers, ndim = chain.shape
        k = steps // 5000
        same_sample(theirs, name, k)
        burn = 1000 * k
        post = chain[burn:]
        tau = emcee.autocorr.integrated_time(post, c=5, tol=0)
        if not np.all(np.isfinite(tau)) or not np.all(tau > 0):
            fail.append(f"{name}: τ {tau} not finite and positive")
            continue
        ess = walkers * post.shape[0] / tau
        means = {}
        for i, n in enumerate(names):
            se, per = batch_error(post[..., i], lambda x: float(x.mean()))
            means[n] = {"mean": float(post[..., i].mean()), "mc_error": se, "by_blocks": per}
        r = {"k": k, "steps": steps, "burn": burn, "walkers": walkers, "params": names,
             "tau": dict(zip(names, map(float, tau))), "ess": dict(zip(names, map(float, ess))),
             "block_length_in_tau_max": {str(nb): float(post.shape[0] / nb / max(tau)) for nb in BLOCKS},
             "R1_burn_ge_10tau": bool(np.all(burn >= 10 * tau)), "R2_post_ge_50tau": bool(np.all(post.shape[0] >= 50 * tau)),
             "R3_ess_ge_1000": bool(np.all(ess >= 1000)), "R4_inactive": {}, "means": means}
        for i, n in enumerate(names):
            if n in BOUNDS:
                x = post[..., i].ravel(); med, sd = float(np.median(x)), float(np.std(x)); lo, hi = BOUNDS[n]
                r["R4_inactive"][n] = {"median": med, "sd": sd, "sd_to_lower": (med - lo) / sd, "sd_to_upper": (hi - med) / sd,
                                       "pass": bool((med - lo) > 5 * sd and (hi - med) > 5 * sd)}
        for key in ("R1_burn_ge_10tau", "R2_post_ge_50tau", "R3_ess_ge_1000"):
            if not r[key]:
                fail.append(f"{name}: {key}")
        for n, v in r["R4_inactive"].items():
            if not v["pass"]:
                fail.append(f"{name}: R4 {n}")
        if name.startswith("lcos") and names[0] == "s0":
            ul, se, per = bound_and_error(post[..., 0])
            r["s0_95UL"] = {"value": ul, "mc_error": se, "by_blocks": per, "print_decimals": 3 if se <= SE_MAX else 2}
        res["chains"][name] = r
        print(f"{name:24s} k={k} tau_max={max(tau):6.1f} ess_min={min(ess):8.0f} R1-R3 "
              + ("ok" if r["R1_burn_ge_10tau"] and r["R2_post_ge_50tau"] and r["R3_ess_ge_1000"] else "FAIL")
              + (f"  s0<{r['s0_95UL']['value']:.5f} ± {r['s0_95UL']['mc_error']:.5f}" if "s0_95UL" in r else ""))
    prim = res["chains"].get("lcos")
    if prim is None:
        fail.append("lcos: the primary chain was not examined")
    else:
        if prim["s0_95UL"]["mc_error"] > SE_MAX:
            fail.append("lcos: R6 the primary bound's Monte Carlo error exceeds 0.0005")
        s0 = np.load(os.path.join(folder, "lcos_chain.npy"))[prim["burn"]:][..., 0]
        rows = {"Flat in s_0 (baseline)": lambda x: np.ones_like(x),
                "Flat in s_0^2 (more weight at larger s_0)": lambda x: x,
                "Flat in log_10(s_0) (scale-invariant)": lambda x: 1.0 / x}
        for label, wf in rows.items():
            w = wf(s0.ravel())
            eff = float(w.sum() ** 2 / (w ** 2).sum() / w.size)
            kish = prim["ess"]["s0"] * eff
            ul, se, per = bound_and_error(s0, wf)
            res["prior_rows"][label] = {"kish_efficiency": eff, "kish_ess_estimate": kish, "R5_kish_ge_1000": bool(kish >= 1000),
                                        "s0_95UL": ul, "mc_error": se, "by_blocks": per, "print_decimals": 3 if se <= SE_MAX else 2}
            if kish < 1000:
                fail.append(f"prior row {label}: R5 Kish effective size (estimate) {kish:.0f} < 1000")
            print(f"  {label:45s} kish {eff:.3f} ({kish:7.0f})  s0<{ul:.5f} ± {se:.5f}")
    out = os.path.join(folder, "diagnostics.json")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print("FAIL:\n  " + "\n  ".join(fail) if fail else "rule R: all pass")
    print(f"wrote {os.path.relpath(out)}")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
