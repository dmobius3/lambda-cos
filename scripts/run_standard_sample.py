"""
The standard-sample runs: Pantheon+ at zHD > 0.01 with the (1 + zHEL) prefactor, as DESI's
Pantheon+ likelihood uses it, with DESI DR2 BAO. Every record goes to results/standard_sample/.

Each job runs as `python -u <script> <args>` from scripts/, single-threaded, four at a time,
once the jobs it reads from have finished, with
    LCOS_SN_ZMIN=0.01  LCOS_SN_ZHEL=1  LCOS_OUT=standard_sample
and, for a chain, its pinned LCOS_SEED and its LCOS_STEPS_SCALE. The primary Λcos chain runs
at k = 32. On v2.1.0's chain (k = 1) the 95% bound's Monte Carlo error is 0.0022, the larger
of the batch-means estimates over 20 blocks (0.0019) and 10 blocks (0.0022), and 0.0024 from
the chain's effective size and the posterior density at the bound; rule R asks for 0.0005
(chain_diagnostics.py), and the error falls as 1/√k, so k = 24 would give about 0.00045 to
0.00049, and k = 32 leaves a margin. A primary chain rule R sends back reruns at a larger k.
CPL and Λcos with CMB priors at fixed Ω_Λ run at k = 2; Λcos with CMB priors and Ω_Λ free,
whose s0 reaches τ of about 130 steps, at k = 8; the rest at k = 1. The --bare_R chain is that
last fit with v2.1.0's shift parameter, on its earlier seed.

Every file a job writes is registered to that job alone. provenance.json records, for each
finished job, its arguments, seed and k; the code, data and library stack it ran on (the
commit, `git rev-parse HEAD`; whether git sees scripts/ and data/ as committed; the SHA-256 of
every file git lists there; sample.versions(); the last two together are the pin); the SHA-256
of every input it read from the jobs it waits on; and of every file it wrote. From that record:
  - the runner starts only when scripts/ and data/ are committed and unchanged, and resumes or
    reruns only on the pin and commit of the jobs already recorded, unless every recorded job
    reruns (--rerun all); the pin is taken again before each launch, and a change stops every
    later launch;
  - a job runs only when each job it waits on either finishes in this run or, if not selected,
    has a provenance entry whose files are on disk unchanged; otherwise the runner stops
    before moving or running anything (a missing prerequisite);
  - the runner stops before launching any job whose records already exist, checking each
    job's file names (the growth files' come from the run's lcos_summary.json) at launch;
  - a job rule R sends back is rerun with --rerun, which first moves its records, and those of
    every job downstream of it through `after`, into superseded/, then reruns them all, with
    --scale for its new k;
  - at the end, and with --verify, every entry must name one commit, a clean tree and the
    current pin; every recorded input must equal the current record of the job that wrote it,
    every recorded file must be on disk unchanged, and the folder may hold no file that no job
    wrote. A stale or changed record fails the run.
"ALL DONE" means every job has a provenance entry and all of it agrees.

Run from scripts/:
    python run_standard_sample.py                        every job
    python run_standard_sample.py --only lcdm,lcos       those jobs (records must not exist)
    python run_standard_sample.py --rerun lcos --scale lcos=48
    python run_standard_sample.py --rerun all              every job again, on new code
    python run_standard_sample.py --verify               check the record, run nothing
Logs: results/standard_sample/logs/<job>.log.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
OUT = "standard_sample"
FOLDER = os.path.join(HERE, "..", "results", OUT)
PROV = os.path.join(FOLDER, "provenance.json")
PINNED = ("scripts", "data")
SPEC = {"zmin": 0.01, "zhel": True, "n_sn": 1590, "n_bao": 13}   # the frozen sample: chain_diagnostics.py holds every record to it
BASE_ENV = {"LCOS_SN_ZMIN": str(SPEC["zmin"]), "LCOS_SN_ZHEL": "1" if SPEC["zhel"] else "0", "LCOS_OUT": OUT, "MPLBACKEND": "Agg",
            "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
PARALLEL = 4
NOT_RECORDS = ("logs", "superseded", "provenance.json")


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
CLOCK = ([f"clock_exponent_{m}_{x}" for m in "ABCD" for x in ("chain.npy", "postburn.csv")]
         + ["clock_exponent_results.csv", "clock_exponent_sample.json"])
#        name                 argv (or a function giving it)                                      seed        k   outputs                       after
JOBS = [("lcdm",              ["fit_lcdm.py"],                                                     2026122001, 1, fit("lcdm"),                   []),
        ("lcos",              ["fit_lcos.py"],                                                     2026122002, 32, fit("lcos"),                  []),
        *[(f"lcos_{o.replace('.', 'p')}", ["fit_lcos.py", "--omega_lambda", o],                    2026122003 + i, 1,
           fit(f"lcos_omegaL_{o.replace('.', 'p')}"), []) for i, o in enumerate(OMEGA)],
        ("lcdm_cmb",          ["fit_lcdm_cmb.py"],                                                 2026122011, 1, fit("lcdm_cmb"),               []),
        ("lcdm_cmb_nonflat",  ["fit_lcdm_cmb.py", "--non_flat"],                                   2026122012, 1, fit("lcdm_cmb_nonflat"),       []),
        ("lcos_cmb",          ["fit_lcos_cmb.py"],                                                 2026122013, 2, fit("lcos_cmb"),               []),
        ("lcos_cmb_freeOL",   ["fit_lcos_cmb.py", "--free_omega_lambda"],                          2026122015, 8, fit("lcos_cmb_freeOL"),        []),
        ("lcos_cmb_freeOL_bareR", ["fit_lcos_cmb.py", "--free_omega_lambda", "--bare_R"],          2026122014, 1, fit("lcos_cmb_freeOL_bareR"),  []),
        ("wcdm",              ["fit_wcdm.py"],                                                     2026122021, 1, fit("wcdm"),                   ["lcdm"]),
        ("cpl",               ["fit_cpl.py"],                                                      2026122022, 2, fit("cpl"),                    ["lcdm"]),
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
         ["lcos", "growth_lcdm", "growth_median", "growth_bound"]),
        ("forecast",          ["forecast_1z.py"],                                                  None, None, ["forecast_1z.json"],             ["lcos"]),
        ("threshold_scan",    ["threshold_scan.py"],                                               None, None, ["threshold_scan.csv", "threshold_scan.pdf", "threshold_scan.png"], ["lcos"]),
        ("template_bias",     ["template_bias.py"],                                                None, None, ["template_bias.csv", "template_bias.pdf", "template_bias.png"], []),
        ("template_conditions", ["template_conditions.py"],                                        None, None,
         ["template_conditions.csv", "template_conditions.pdf", "template_conditions.png"], ["lcos", "threshold_scan"]),
        ("make_plots",        ["make_plots.py"],                                                   None, None, ["lcos_corner.pdf", "residuals.pdf", "residuals.png"], ["lcdm", "lcos"]),
        ("diagnostics",       ["chain_diagnostics.py"],                                            None, None, ["diagnostics.json"],
         ["lcdm", "lcos", "wcdm", "cpl", "clock", "lcdm_cmb", "lcdm_cmb_nonflat", "lcos_cmb", "lcos_cmb_freeOL", "lcos_cmb_freeOL_bareR"]
         + [f"lcos_{o.replace('.', 'p')}" for o in OMEGA])]
NAMES = [j[0] for j in JOBS]
BY = {j[0]: j for j in JOBS}
_static = [f for j in JOBS for f in j[4]]
assert len(NAMES) == len(set(NAMES)) and len(_static) == len(set(_static)), "a job name or a file has two owners"


def outputs(job):
    """The files a job writes; the growth files' names come from the run's lcos_summary.json."""
    name, argv = job[0], job[1]
    if name in ("growth_median", "growth_bound"):
        if not os.path.exists(os.path.join(FOLDER, "lcos_summary.json")):
            return []
        a = argv()
        return [f"growth_Lcos_s0{float(a[a.index('--s0') + 1]):.3f}".replace(".", "p") + ".csv"]
    return list(job[4])


def dependents(names):
    """names and every job downstream of them through `after`."""
    out, grow = set(names), True
    while grow:
        grow = False
        for j in JOBS:
            if j[0] not in out and set(j[5]) & out:
                out.add(j[0]); grow = True
    return out


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def pin():
    """The code, data and library stack: the commit; whether git sees scripts/ and data/ as committed;
    the SHA-256 of every file git lists there (tracked, or untracked and not ignored); sample.versions().
    "pin" hashes the files and the stack, so it survives commits elsewhere in the repository."""
    sys.path.insert(0, HERE)
    import sample

    def git(*a):
        return subprocess.run(["git", "-C", ROOT] + list(a), capture_output=True, text=True)
    ls, head, st = git("ls-files", "-co", "--exclude-standard", "-z", "--", *PINNED), git("rev-parse", "HEAD"), git("status", "--porcelain", "--", *PINNED)
    h = hashlib.sha256()
    for f in sorted(set(x for x in ls.stdout.split("\0") if x)):
        p = os.path.join(ROOT, f)
        h.update(f.encode() + b"\0" + (sha(p) if os.path.exists(p) else "(deleted)").encode() + b"\n")
    env = {"commit": head.stdout.strip() if head.returncode == 0 else None,
           "clean": ls.returncode == 0 and st.returncode == 0 and st.stdout.strip() == "",
           "files": h.hexdigest() if ls.returncode == 0 else None, "versions": sample.versions()}
    env["pin"] = hashlib.sha256(json.dumps([env["files"], env["versions"]], sort_keys=True).encode()).hexdigest()
    return env


def load_prov():
    if not os.path.exists(PROV):
        return {}
    with open(PROV, encoding="utf-8") as f:
        return json.load(f)


def save_prov(prov):
    tmp = PROV + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(prov, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, PROV)


def intact(prov, name):
    """A recorded job whose files are all on disk, unchanged."""
    e = prov.get(name)
    return e is not None and all(os.path.exists(os.path.join(FOLDER, f)) and sha(os.path.join(FOLDER, f)) == h for f, h in e["outputs"].items())


def verify(prov, cur):
    """Problems with the record: entries on other code, data, libraries or commits; changed or missing
    files; stale inputs; files no job wrote."""
    bad, owner = [], {}
    if not cur["clean"]:
        bad.append("scripts/ or data/ differ from the commit (git status)")
    commits = sorted({e.get("env", {}).get("commit") or "none" for e in prov.values()})
    if len(commits) > 1:
        bad.append(f"the entries name {len(commits)} commits: " + ", ".join(commits))
    for name, e in prov.items():
        env = e.get("env", {})
        if env.get("pin") != cur["pin"]:
            bad.append(f"{name}: ran on other code, data or libraries than the current ones")
        elif not env.get("clean") or not env.get("commit"):
            bad.append(f"{name}: ran on uncommitted code or data")
    for name, e in prov.items():
        for f, h in e["outputs"].items():
            owner[f] = (name, h)
            p = os.path.join(FOLDER, f)
            if not os.path.exists(p):
                bad.append(f"{name}: {f} is missing")
            elif sha(p) != h:
                bad.append(f"{name}: {f} changed after its job wrote it")
    for name, e in prov.items():
        for f, h in e["inputs"].items():
            if f not in owner:
                bad.append(f"{name}: stale, built from {f}, which no recorded job now holds")
            elif owner[f][1] != h:
                bad.append(f"{name}: stale, built from an earlier {f} than {owner[f][0]}'s record")
    if os.path.isdir(FOLDER):
        for root, dirs, files in os.walk(FOLDER):
            rel = os.path.relpath(root, FOLDER)
            if rel.split(os.sep)[0] in NOT_RECORDS:
                continue
            for f in files:
                r = os.path.normpath(os.path.join(rel, f))
                if r not in NOT_RECORDS and r not in owner and not r.endswith(".tmp"):
                    bad.append(f"{r}: no recorded job wrote it")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--only", default="")
    ap.add_argument("--rerun", default="")
    ap.add_argument("--scale", action="append", default=[], help="job=k")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.join(FOLDER, "logs"), exist_ok=True)
    prov = load_prov()
    cur = pin()
    if a.verify:
        bad = verify(prov, cur)
        print("\n".join(bad) if bad else f"record agrees: {len(prov)} of {len(JOBS)} jobs recorded", flush=True)
        return 1 if bad else 0
    scale = {s.split("=")[0]: int(s.split("=")[1]) for s in a.scale}
    rerun = set(NAMES) if a.rerun == "all" else dependents([x for x in a.rerun.split(",") if x])
    only = set([x for x in a.only.split(",") if x]) | rerun or set(NAMES)
    for n in only | set(scale):
        if n not in NAMES:
            raise SystemExit(f"stop: no job {n}")
    # the code: committed, and the recorded jobs' own unless every one of them reruns
    if not cur["clean"] or not cur["commit"]:
        raise SystemExit("stop: scripts/ and data/ must be committed and unchanged (git status), so the record can name the code")
    other = sorted(n for n, e in prov.items() if (e.get("env", {}).get("pin"), e.get("env", {}).get("commit")) != (cur["pin"], cur["commit"]))
    if set(other) - rerun:
        raise SystemExit("stop: these jobs ran on other code, data, libraries or another commit than the current ones: "
                         + ", ".join(other) + "; --rerun all reruns every job")
    # prerequisites: every job a selected job waits on finishes in this run or is recorded intact
    missing = sorted({d for n in only for d in BY[n][5] if d not in only and not intact(prov, d)})
    if missing:
        raise SystemExit("stop: missing prerequisite (no intact record): " + ", ".join(missing))
    # reruns: move the records of the job and everything downstream of it, then forget them
    if rerun:
        names = {n: outputs(BY[n]) for n in rerun}            # before any file moves: the growth names
        for n in sorted(rerun):
            have = [f for f in set(names[n]) | set(prov.get(n, {}).get("outputs", {})) if os.path.exists(os.path.join(FOLDER, f))]
            log = os.path.join(FOLDER, "logs", f"{n}.log")
            i = 1
            while os.path.exists(os.path.join(FOLDER, "superseded", f"{n}_{i}")):
                i += 1
            dest = os.path.join(FOLDER, "superseded", f"{n}_{i}")
            os.makedirs(dest)
            for f in have:
                shutil.move(os.path.join(FOLDER, f), os.path.join(dest, f))
            if os.path.exists(log):
                shutil.move(log, os.path.join(dest, f"{n}.log"))
            if n in prov:
                with open(os.path.join(dest, "provenance.json"), "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(prov.pop(n), indent=1, sort_keys=True) + "\n")
            print(f"moved {len(have)} records of {n} to superseded/{n}_{i}/", flush=True)
        save_prov(prov)
    jobs = [j for j in JOBS if j[0] in only]
    clash = [(j[0], f) for j in jobs for f in outputs(j) if os.path.exists(os.path.join(FOLDER, f))]
    if clash:
        raise SystemExit("stop: these records exist and would be overwritten: " + ", ".join(f"{n}:{f}" for n, f in clash))
    done = set(NAMES) - only                  # not selected: recorded intact (checked above) or not needed
    running, failed = {}, []
    pending = list(jobs)
    while pending or running:
        for name, (proc, fh, t0, inputs, outs) in list(running.items()):
            if proc.poll() is not None:
                fh.close()
                del running[name]
                mins = (time.time() - t0) / 60
                lost = [f for f in outs if not os.path.exists(os.path.join(FOLDER, f))]
                if proc.returncode == 0 and not lost:
                    j = BY[name]
                    prov[name] = {"argv": proc.args[2:], "seed": j[2], "k": None if j[2] is None else int(proc.env_k), "env": proc.env_pin,
                                  "inputs": inputs, "outputs": {f: sha(os.path.join(FOLDER, f)) for f in outs}}
                    save_prov(prov)
                    done.add(name)
                    print(f"done   {name} ({mins:.1f} min)", flush=True)
                else:
                    failed.append(name)
                    why = f"exit {proc.returncode}" if proc.returncode else "missing " + ", ".join(lost)
                    print(f"FAILED {name} ({why}, {mins:.1f} min); see logs/{name}.log", flush=True)
        if failed:
            drop = dependents(failed) - set(failed)
            pending = [j for j in pending if j[0] not in drop]
        for j in list(pending):
            if len(running) >= PARALLEL:
                break
            name, argv, seed, k, _, after = j
            if not set(after) <= done:
                continue
            pending.remove(j)
            outs = outputs(j)
            here = [f for f in outs if os.path.exists(os.path.join(FOLDER, f))]
            if here or not outs:
                failed.append(name)
                print(f"FAILED {name}: " + ("these records exist: " + ", ".join(here) if here else "no file names"), flush=True)
                continue
            now = pin()
            if (now["pin"], now["commit"], now["clean"]) != (cur["pin"], cur["commit"], True):
                failed.append("the code")
                print(f"FAILED: scripts/, data/, the commit or the libraries changed during the run; {name} and every later job do not start", flush=True)
                pending = []
                break
            inputs = {f: sha(os.path.join(FOLDER, f)) for d in after for f in prov[d]["outputs"]}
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
            proc.env_k, proc.env_pin = env.get("LCOS_STEPS_SCALE"), now
            running[name] = (proc, fh, time.time(), inputs, outs)
            print(f"start  {name}: {' '.join(args)}" + (f"  seed {seed}, k {env['LCOS_STEPS_SCALE']}" if seed else ""), flush=True)
        if pending and not running and not any(set(j[5]) <= done for j in pending):
            failed.append("scheduler")
            print("FAILED: the remaining jobs wait on jobs that did not finish: " + ", ".join(j[0] for j in pending), flush=True)
            break
        time.sleep(2)
    bad = verify(prov, pin())
    for b in bad:
        print("RECORD " + b, flush=True)
    if failed or bad:
        print("FAILED: " + ", ".join(failed + (["the record"] if bad else [])), flush=True)
        return 1
    print("ALL DONE" if len(prov) == len(JOBS) else f"PARTIAL: {len(prov)} of {len(JOBS)} jobs recorded, all agreeing", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
