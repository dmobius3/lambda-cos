"""
The standard-sample runs: Pantheon+ at zHD > 0.01 with the (1 + zHEL) prefactor, as DESI's
Pantheon+ likelihood uses it, with DESI DR2 BAO. Every record goes to results/standard_sample/.

Each job runs as `python -u <script> <args>` from scripts/, single-threaded, four at a time,
once the jobs it reads from have finished, with
    LCOS_SN_ZMIN=0.01  LCOS_SN_ZHEL=1  LCOS_OUT=standard_sample
and, for a chain, its pinned LCOS_SEED and its LCOS_STEPS_SCALE. The primary Λcos chain
starts at k = 24. On v2.1.0's chain (k = 1) the 95% bound's Monte Carlo error is 0.0019 by
batch means over 20 blocks and 0.0024 from the chain's effective size and the posterior
density at the bound; rule R asks for 0.0005 (chain_diagnostics.py), and the error falls as
1/√k, so k = 24 gives 0.0004 to 0.0005. Starting at 3 and doubling would stop at 24 too.

The runner stops before any job whose records already exist, so no chain overwrites
another's. A job rule R sends back is rerun with --rerun, which first moves its records into
superseded/<job>_<n>/, and --scale for its new k.

Run from scripts/:
    python run_standard_sample.py                       every job
    python run_standard_sample.py --only lcdm,lcos      those jobs (records must not exist)
    python run_standard_sample.py --rerun lcos --scale lcos=32
Logs: results/standard_sample/logs/<job>.log.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "standard_sample"
FOLDER = os.path.join(HERE, "..", "results", OUT)
BASE_ENV = {"LCOS_SN_ZMIN": "0.01", "LCOS_SN_ZHEL": "1", "LCOS_OUT": OUT, "MPLBACKEND": "Agg",
            "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
PARALLEL = 4


def fit(prefix):
    return [f"{prefix}_chain.npy", f"{prefix}_post.csv", f"{prefix}_summary.json", f"{prefix}_corner.png"]


def printed():
    sys.path.insert(0, HERE)
    import sample
    with open(os.path.join(FOLDER, "lcos_summary.json"), encoding="utf-8") as f:
        return sample.printed(json.load(f))


def growth_args(which):
    def args():
        med, ul = printed()
        return ["growth.py", "--model", "Lcos", "--s0", f"{med if which == 'median' else ul:.3f}", "--out_dir", f"../results/{OUT}/"]
    return args


OMEGA = ["0.680", "0.690", "0.700", "0.715"]
CLOCK = [f"clock_exponent_{m}_{x}" for m in "ABCD" for x in ("chain.npy", "postburn.csv")] + ["clock_exponent_results.csv"]
#        name                 argv (or a function giving it)                                      seed        k   outputs                       after
JOBS = [("lcdm",              ["fit_lcdm.py"],                                                     2026122001, 1, fit("lcdm"),                   []),
        ("lcos",              ["fit_lcos.py"],                                                     2026122002, 24, fit("lcos"),                  []),
        *[(f"lcos_{o.replace('.', 'p')}", ["fit_lcos.py", "--omega_lambda", o],                    2026122003 + i, 1,
           fit(f"lcos_omegaL_{o.replace('.', 'p')}"), []) for i, o in enumerate(OMEGA)],
        ("lcdm_cmb",          ["fit_lcdm_cmb.py"],                                                 2026122011, 1, fit("lcdm_cmb"),               []),
        ("lcdm_cmb_nonflat",  ["fit_lcdm_cmb.py", "--non_flat"],                                   2026122012, 1, fit("lcdm_cmb_nonflat"),       []),
        ("lcos_cmb",          ["fit_lcos_cmb.py"],                                                 2026122013, 1, fit("lcos_cmb"),               []),
        ("lcos_cmb_freeOL",   ["fit_lcos_cmb.py", "--free_omega_lambda"],                          2026122014, 1, fit("lcos_cmb_freeOL"),        []),
        ("wcdm",              ["fit_wcdm.py"],                                                     2026122021, 1, fit("wcdm"),                   ["lcdm"]),
        ("cpl",               ["fit_cpl.py"],                                                      2026122022, 1, fit("cpl"),                    ["lcdm"]),
        ("clock",             ["fit_clock_exponents.py"],                                          2026122031, 1, CLOCK,                         ["lcdm"]),
        ("model_comparison",  ["model_comparison.py"],                                             None, None, ["model_comparison.json"],        []),
        ("omega_lambda_scan", ["omega_lambda_scan.py"],                                            None, None, ["omega_lambda_scan.csv"],
         ["lcdm", "lcos"] + [f"lcos_{o.replace('.', 'p')}" for o in OMEGA]),
        ("prior_sensitivity", ["prior_sensitivity.py"],                                            None, None, ["prior_sensitivity.csv"],        ["lcos"]),
        ("cmb_prior_calibration", ["cmb_prior_calibration.py"],                                    None, None, ["cmb_prior_calibration.json"],
         ["lcdm_cmb_nonflat", "lcos_cmb_freeOL"]),
        ("growth_lcdm",       ["growth.py", "--model", "LCDM", "--Om", "0.315", "--out_dir", f"../results/{OUT}/"], None, None,
         ["growth_LCDM_Om0p315.csv"], []),
        ("growth_median",     growth_args("median"),                                               None, None, [],                               ["lcos"]),
        ("growth_bound",      growth_args("bound"),                                                None, None, [],                               ["lcos"]),
        ("rsd",               ["compute_rsd_chi2.py"],                                             None, None, ["rsd_chi2.csv", "rsd_residuals.csv"],
         ["growth_lcdm", "growth_median", "growth_bound"]),
        ("forecast",          ["forecast_1z.py"],                                                  None, None, ["forecast_1z.json"],             ["lcos"]),
        ("threshold_scan",    ["threshold_scan.py"],                                               None, None, ["threshold_scan.csv", "threshold_scan.pdf", "threshold_scan.png"], ["lcos"]),
        ("make_plots",        ["make_plots.py"],                                                   None, None, ["lcos_corner.pdf", "residuals.pdf"], ["lcdm", "lcos"]),
        ("diagnostics",       ["chain_diagnostics.py"],                                            None, None, ["diagnostics.json"],
         ["lcdm", "lcos", "wcdm", "cpl", "clock", "lcdm_cmb", "lcdm_cmb_nonflat", "lcos_cmb", "lcos_cmb_freeOL"]
         + [f"lcos_{o.replace('.', 'p')}" for o in OMEGA])]
NAMES = [j[0] for j in JOBS]
assert len(NAMES) == len(set(NAMES))


def outputs(job):
    name, argv = job[0], job[1]
    if name in ("growth_median", "growth_bound") and os.path.exists(os.path.join(FOLDER, "lcos_summary.json")):
        a = argv()
        return [f"growth_Lcos_s0{float(a[a.index('--s0') + 1]):.3f}".replace(".", "p") + ".csv"]
    return job[4]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--only", default="")
    ap.add_argument("--rerun", default="")
    ap.add_argument("--scale", action="append", default=[], help="job=k")
    a = ap.parse_args()
    scale = {s.split("=")[0]: int(s.split("=")[1]) for s in a.scale}
    rerun = [x for x in a.rerun.split(",") if x]
    only = [x for x in a.only.split(",") if x] or rerun or NAMES
    for n in list(only) + list(scale):
        if n not in NAMES:
            raise SystemExit(f"stop: no job {n}")
    os.makedirs(os.path.join(FOLDER, "logs"), exist_ok=True)
    jobs = [j for j in JOBS if j[0] in only]
    for j in jobs:
        if j[0] in rerun:
            have = [f for f in outputs(j) if os.path.exists(os.path.join(FOLDER, f))]
            n = 1
            while os.path.exists(os.path.join(FOLDER, "superseded", f"{j[0]}_{n}")):
                n += 1
            dest = os.path.join(FOLDER, "superseded", f"{j[0]}_{n}")
            os.makedirs(dest)
            for f in have:
                shutil.move(os.path.join(FOLDER, f), os.path.join(dest, f))
            print(f"moved {len(have)} records of {j[0]} to superseded/{j[0]}_{n}/", flush=True)
    clash = [(j[0], f) for j in jobs for f in outputs(j) if os.path.exists(os.path.join(FOLDER, f))]
    if clash:
        raise SystemExit("stop: these records exist and would be overwritten: " + ", ".join(f"{n}:{f}" for n, f in clash))
    done = set(NAMES) - set(only)          # jobs not selected are taken as finished
    running, failed = {}, []
    pending = list(jobs)
    while pending or running:
        for name, (proc, fh, t0) in list(running.items()):
            if proc.poll() is not None:
                fh.close()
                del running[name]
                mins = (time.time() - t0) / 60
                if proc.returncode == 0:
                    done.add(name)
                    print(f"done   {name} ({mins:.1f} min)", flush=True)
                else:
                    failed.append(name)
                    print(f"FAILED {name} (exit {proc.returncode}, {mins:.1f} min); see logs/{name}.log", flush=True)
        if failed:
            pending = [j for j in pending if not set(j[5]) & set(failed)]
        for j in list(pending):
            if len(running) >= PARALLEL:
                break
            name, argv, seed, k, _, after = j
            if not set(after) <= done:
                continue
            pending.remove(j)
            env = dict(os.environ, **BASE_ENV)
            for v in ("LCOS_SEED", "LCOS_STEPS_SCALE"):
                env.pop(v, None)
            if seed is not None:
                env["LCOS_SEED"] = str(seed)
                env["LCOS_STEPS_SCALE"] = str(scale.get(name, k))
            args = argv() if callable(argv) else argv
            fh = open(os.path.join(FOLDER, "logs", f"{name}.log"), "w", encoding="utf-8")
            fh.write(f"# {' '.join(args)}  seed={env.get('LCOS_SEED')}  k={env.get('LCOS_STEPS_SCALE')}\n"); fh.flush()
            proc = subprocess.Popen([sys.executable, "-u"] + args, cwd=HERE, env=env, stdout=fh, stderr=subprocess.STDOUT)
            running[name] = (proc, fh, time.time())
            print(f"start  {name}: {' '.join(args)}" + (f"  seed {seed}, k {env['LCOS_STEPS_SCALE']}" if seed else ""), flush=True)
        if pending and not running and not any(set(j[5]) <= done for j in pending):
            raise SystemExit("stop: the remaining jobs wait on jobs that did not finish: " + ", ".join(j[0] for j in pending))
        time.sleep(2)
    print("ALL DONE" if not failed else "FAILED: " + ", ".join(failed), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
