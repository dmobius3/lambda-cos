"""
Rerun every script in this folder and compare what it writes with the deposited records.

Each script runs with LCOS_ANALYSIS_OUT set to rerun/, in the order its inputs need, so nothing in records/ is
read or changed. A rerun on the library stack the records were made on (records/stack.json) should give the
same numbers to the last digit; on another stack the minimizers stop at slightly different points. The
tolerance is 1e-4 absolute or 1e-3 relative, and 10% for the few sampled quantities (emcee and Metropolis
chains with fixed seeds). LOOSE names the numbers that the data or the chains do not pin down. They are counted,
and reported when they move, but a move is not a failure.

usage: python -B run_all.py                    everything, one script at a time (about ten minutes)
       python -B run_all.py --at_once 2        two scripts at a time (some use two processes each)
       python -B run_all.py --only clock       some of them; each needs its inputs in rerun/
       python -B run_all.py --compare          compare what is in rerun/ already
       python -B run_all.py --deposit          write into records/ instead, and compare nothing
"""
import argparse
import csv
import json
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
AFTER = {"sign_fits": [], "cmb_grid": [], "template_density": [], "criterion_matter": [], "criteria_grid": [],
         "template_cmb": [], "clock": [], "template_fits": [],
         "limits": ["sign_fits", "cmb_grid"], "sign_by_data": ["sign_fits"], "growth_fits": ["sign_by_data", "cmb_grid"],
         "growth_variants": ["limits"], "amplitude_and_profile": ["growth_fits"], "cmb_summary": ["sign_by_data"],
         "standard_library/fits": []}
WRITES = {**{n: [f"{n}.json"] for n in AFTER}, "template_fits": ["template_fits.json", "template_fits.csv"],
          "standard_library/fits": ["fits.json"]}
SAMPLED = ("posterior", "mixing")
SKIP = ("what", "sha256")
LOOSE = ("/tau_s0_",                                            # mixing times: one of the two chains mixes badly, which is its point
         "clocks_free_OL/0/s0", "clocks_free_OL/0/Omega_L",     # two integer clocks whose best fits lie along a flat
         "clocks_free_OL/1/s0", "clocks_free_OL/1/Omega_L")     # direction; their change in chi^2 is held to the tolerance


def deposited(f):
    return HERE / ("standard_library" if f == "fits.json" else "records") / f


def leaves(x, at=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{at}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{at}/{i}")
    else:
        yield at, x


def load(p):
    if p.suffix == ".csv":
        def num(v):
            try:
                return float(v)
            except ValueError:
                return v
        with open(p, encoding="utf-8") as f:
            return [{k: num(v) for k, v in r.items()} for r in csv.DictReader(f)]
    return json.loads(p.read_text(encoding="utf-8"))


def compare(f, folder):
    """(numbers compared, numbers equal, the largest difference and where, loose numbers that moved, problems)"""
    a, b = (dict(leaves(load(p))) for p in (deposited(f), folder / f))
    bad = [f"only in one: {k}" for k in sorted(set(a) ^ set(b))][:5]
    n = same = moved = 0
    top = (0.0, "")
    for k in a.keys() & b.keys():
        x, y = a[k], b[k]
        if any(s in k for s in SKIP):
            continue
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            if x != y:
                bad.append(f"{k}: {x} and {y}")
            continue
        n += 1
        same += x == y
        d = abs(x - y)
        if any(s in k for s in LOOSE):
            moved += d > max(1e-4, 1e-3 * abs(x))
            continue
        top = max(top, (d, k))
        rel = 0.10 if any(s in k for s in SAMPLED) else 1e-3
        if not d <= max(1e-4, rel * abs(x)):
            bad.append(f"{k}: {x} and {y}")
    return n, same, top, moved, bad


def main():
    ap = argparse.ArgumentParser(description="Rerun the analysis and compare it with the deposited records.")
    ap.add_argument("--only", default="")
    ap.add_argument("--at_once", type=int, default=1)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--deposit", action="store_true")
    a = ap.parse_args()
    names = [x for x in a.only.split(",") if x] or list(AFTER)
    for n in names:
        if n not in AFTER:
            raise SystemExit(f"stop: no script {n}")
    folder = HERE / ("records" if a.deposit else "rerun")
    folder.mkdir(exist_ok=True)
    failed, running, todo = [], {}, [] if a.compare else list(names)
    while todo or running:
        for n, (p, log, t0) in list(running.items()):
            if p.poll() is None:
                continue
            log.close()
            del running[n]
            print(f"{'done  ' if p.returncode == 0 else 'FAILED'} {n} ({time.time() - t0:.0f} s)", flush=True)
            if p.returncode:
                failed.append(n)
                print((folder / f"{n.replace('/', '_')}.log").read_text(encoding="utf-8")[-1500:])
        for n in list(todo):
            waits = [d for d in AFTER[n] if d in todo or d in running]
            if any(d in failed for d in AFTER[n]):
                todo.remove(n)
                failed.append(n)
            elif not waits and len(running) < a.at_once:
                todo.remove(n)
                out = HERE / "standard_library" if a.deposit and n.startswith("standard") else folder
                log = open(folder / f"{n.replace('/', '_')}.log", "w", encoding="utf-8")
                env = dict(os.environ, LCOS_ANALYSIS_OUT=str(out), PYTHONIOENCODING="utf-8")
                running[n] = (subprocess.Popen([sys.executable, "-B", "-u", str(HERE / f"{n}.py")], env=env, cwd=HERE,
                                               stdout=log, stderr=subprocess.STDOUT), log, time.time())
        time.sleep(0.5)
    if a.deposit:
        sys.path.insert(0, str(HERE.parent / "scripts"))
        import sample
        (folder / "stack.json").write_text(json.dumps(sample.versions(), indent=1) + "\n")
    else:
        for f in [f for n in names if n not in failed for f in WRITES[n]]:
            if not (folder / f).exists():
                failed.append(f)
                print(f"missing {f}")
                continue
            n, same, top, moved, bad = compare(f, folder)
            print(f"{'agrees' if not bad else 'DIFFERS'} {f}: {same} of {n} numbers identical"
                  + (f"; largest difference {top[0]:.2g} at {top[1]}" if top[0] else "")
                  + (f"; {moved} loose numbers moved" if moved else ""))
            for b in bad[:8]:
                print("    " + b)
            failed += [f] if bad else []
    print("FAILED: " + ", ".join(failed) if failed else "ALL AGREE" if not a.deposit else "ALL WRITTEN")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
