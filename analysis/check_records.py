"""
Check the standard-sample records without rerunning them.

results/standard_sample/ holds the production records of run_standard_sample.py as that runner wrote them, less
the files too large for the repository: the posterior samples as CSV (each is its chain past burn-in) and the
eight chains run at k > 1. Those eight are in results/standard_sample_thinned/, one step in k, so every chain
here has 5000 steps. provenance.json keeps the SHA-256 of every file, including the ones left out.

1. Every file on disk has the SHA-256 the runner recorded, and the files left out are the ones named above.
2. scripts/ and data/ are the code and data the records were made with (the runner's own hash of them).
3. Every chain gives the means and the 95% limits on s0 in diagnostics.json: the nine kept whole to 1e-9, the
   eight thinned ones within five Monte Carlo errors of the full chain's.
4. rule R passed on every chain (diagnostics.json).

`run_standard_sample.py --verify` is stricter: it asks for the full files and the original library stack, so
it passes only where the runs were made or remade. `run_standard_sample.py --rerun all` remakes them, seeds
and all; that takes hours, and the longest chain alone took over four.

usage: python -B check_records.py            (seconds; needs numpy)
       python -B check_records.py --thin     writes standard_sample_thinned/ from the full chains
"""
import hashlib
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
FULL, THIN = ROOT / "results" / "standard_sample", ROOT / "results" / "standard_sample_thinned"
KEEP_OUT = ("logs", "superseded")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(name):
    return json.loads((FULL / name).read_text(encoding="utf-8"))


def left_out(f, k):
    return f.endswith(("_post.csv", "_postburn.csv")) or (f.endswith("_chain.npy") and k > 1)


def code_and_data():
    """run_standard_sample.pin()'s hash of scripts/ and data/, from the folders themselves"""
    files = sorted(p.relative_to(ROOT).as_posix() for d in ("scripts", "data") for p in (ROOT / d).rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store")
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode() + b"\0" + sha(ROOT / f).encode() + b"\n")
    return h.hexdigest()


def main():
    prov, diag = load("provenance.json"), load("diagnostics.json")
    k_of = {f"{n}_chain.npy": c["k"] for n, c in diag["chains"].items()}
    if "--thin" in sys.argv[1:]:
        THIN.mkdir(exist_ok=True)
        for f, k in sorted(k_of.items()):
            if k > 1:
                np.save(THIN / f, np.load(FULL / f, mmap_mode="r")[k - 1::k])
                print(f"{f}: one step in {k}")
    bad = []
    recorded = {f: h for e in prov.values() for f, h in e["outputs"].items()}
    here = {p.relative_to(FULL).as_posix() for p in FULL.rglob("*") if p.is_file()
            and p.relative_to(FULL).parts[0] not in KEEP_OUT and p.name not in ("provenance.json", ".DS_Store")}
    wrong = [f for f in sorted(here & set(recorded)) if sha(FULL / f) != recorded[f]]
    absent = [f for f in sorted(set(recorded) - here) if not left_out(f, k_of.get(f, 1))]
    extra = sorted(here - set(recorded))
    bad += [f"{f}: not the recorded file" for f in wrong] + [f"{f}: missing" for f in absent] + [f"{f}: no job wrote it" for f in extra]
    print(f"1. {len(here & set(recorded)) - len(wrong)} of {len(recorded)} recorded files here, unchanged; {len(set(recorded) - here)} left out")
    pins = {e["env"]["files"] for e in prov.values()}
    ok = pins == {code_and_data()}
    bad += [] if ok else ["scripts/ or data/ are not what the records were made with"]
    print(f"2. scripts/ and data/ {'are' if ok else 'ARE NOT'} the recorded ones (commit {next(iter(prov.values()))['env']['commit'][:7]})")
    whole = thinned = 0
    for name, c in sorted(diag["chains"].items()):
        k, f = c["k"], f"{name}_chain.npy"
        chain = np.load((FULL if k == 1 else THIN) / f)
        if chain.shape != (5000, c["walkers"], len(c["params"])):
            bad.append(f"{f}: shape {chain.shape}")
            continue
        post = chain[1000:]
        for i, p in enumerate(c["params"]):
            m, d = c["means"][p], float(post[..., i].mean())
            if abs(d - m["mean"]) > (1e-9 * abs(m["mean"]) if k == 1 else 5 * m["mc_error"]):
                bad.append(f"{name}: the mean of {p} is {d}, recorded {m['mean']}")
        if "s0_95UL" in c:
            u, d = c["s0_95UL"], float(np.percentile(post[..., 0], 95))
            if abs(d - u["value"]) > (1e-9 if k == 1 else 5 * u["mc_error"]):
                bad.append(f"{name}: the 95% limit on s0 is {d}, recorded {u['value']}")
        whole, thinned = whole + (k == 1), thinned + (k > 1)
    print(f"3. {whole} whole chains and {thinned} thinned ones read against diagnostics.json")
    bad += [f"rule R: {x}" for x in diag["fail"]]
    print(f"4. rule R: {len(diag['fail'])} failures on {len(diag['chains'])} chains")
    print("\n".join(["FAILED"] + bad) if bad else "ALL PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
