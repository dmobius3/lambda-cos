"""Every fit made with plain_core.py: the sign of the (1+z) coefficient on eleven sets of data, and CPL, BA, JBP, a polynomial and
wCDM fitted to noise-free Λcos and flat ΛCDM distances with the matter density held or fitted.

usage: python3 -B fits.py            Writes fits.json (about two minutes, two processes; no packages needed).
"""
import json, os, time
from multiprocessing import Pool
from plain_core import *


def phase(s):
    Q = {"H0rd fitted": {}, "no crossing forced": {}, "with CMB priors": {}}
    a = 0.315 / (1 - s * s)
    for t in ("CPL", "BA", "JBP"):
        for lab, tr in (("clock", clock(s)), ("flat LCDM, same alpha", lcdm(a))):
            for k, om in (("held", 0.315), ("fitted", None)):
                Q["H0rd fitted"][f"{s} | {lab} | {t} | {k}"] = template2(t, tr, om)
        Q["no crossing forced"][f"{s} | {t}"] = {k: template2(t, clock(s), 0.315, w0=-1.0,
                hold=h)["chi2"] - template2(t, clock(s), 0.315, hold=h)["chi2"] for k,
            h in (("H0rd held", True), ("H0rd fitted", False))}
        for m, o in (("alpha", a), ("Omega_m", 0.315)):
            for n in (None, "full file"):
                Q["with CMB priors"][f"{s} | {t} | CMB measures {m} | {'supernovae' if n else 'no supernovae'}"] = template2(t,
                    clock(s), cmb_om=o, sample=n)
    return Q


def main():
    t0 = time.time()
    R = {"what": "fits of the free-sign law and of w(z) templates, standard library only", "sign": {},
        "templates": {}, "scan": {}}
    for n, k in {"z > 0.01": dict(sample="z > 0.01"), "full file": dict(sample="full file"), "BAO alone": {},
        "z > 0.01 and CMB, A in R": dict(sample="z > 0.01", use_cmb=True),
        "z > 0.01 and CMB, A + B in R": dict(sample="z > 0.01", use_cmb=True, bare=True),
        "full file and CMB, A in R": dict(sample="full file", use_cmb=True),
        "full file and CMB, A + B in R": dict(sample="full file", use_cmb=True, bare=True),
        "BAO and CMB, A in R": dict(use_cmb=True), "BAO and CMB, A + B in R": dict(use_cmb=True, bare=True),
        "z > 0.01, C = 0.685": dict(sample="z > 0.01", C=0.685),
        "full file, C = 0.685": dict(sample="full file", C=0.685)}.items():
        R["sign"][n] = v = lean(**k)
        print(f"{n:30s}", {a: round(b, 4) for a, b in v.items()}, flush=True)
    for s in (0.389, 0.171):
        a = 0.315 / (1 - s * s)
        for lab, tr in (("clock", clock(s)), ("flat LCDM, same alpha", lcdm(a))):
            for t in ("CPL", "BA", "JBP", "poly", "wCDM"):
                for om in (0.315, None):
                    v = R["templates"][f"{s} | {lab} | {t} | {'fitted' if om is None else 'held'}"] = template(t,
                        tr, om)
                    print(s, lab, t, om, round(v["Om"], 4), [round(x, 4) for x in v["p"]],
                        round(v["chi2"], 4), v["crosses"], v["above"], flush=True)
    for i in range(1, 41):
        s = i / 100
        R["scan"][s] = {t: {k: template(t, clock(s), om) for k,
                om in (("held", 0.315), ("fitted", None))} for t in ("CPL", "BA", "JBP")}
    for t in ("CPL", "BA", "JBP"):
        print(t, "held: values of s0 that cross",
            sum(bool(v[t]["held"]["crosses"]) for v in R["scan"].values()), "fitted:",
            sum(bool(v[t]["fitted"]["crosses"]) for v in R["scan"].values()), "fitted, largest w0",
            max(v[t]["fitted"]["p"][0] for v in R["scan"].values()))
    R["direction"] = {}  # held densities within 0.048 of alpha: which way each template crosses
    for s in (0.171, 0.389):
        a = 0.315 / (1 - s * s)
        for t in ("CPL", "BA", "JBP"):
            for k in range(-12, 13):
                v = template(t, clock(s), a + 0.004 * k)
                R["direction"][f"{s} | {t} | {0.004 * k:+.3f}"] = "" if not v["crosses"] else "below -1 today" if v["p"][0] < -1 else "above -1 today"
    print({x: [min(float(k.split("|")[2]) for k, v in R["direction"].items() if v == x),
                max(float(k.split("|")[2]) for k, v in R["direction"].items() if v == x)] for x
            in ("below -1 today", "above -1 today")})
    R["input with its own Omega_L fitted, 0.315 held"] = {f"{n} | {s}": turned(n, s) for n, s in TURNED}
    with Pool(2) as pool:
        parts = pool.map(phase, [i / 100 for i in range(1, 41)] + [0.171, 0.389])
    for k in parts[0]:
        R[k] = {a: b for q in parts for a, b in q[k].items()}
    R["s0 limit, Omega_L free"] = {n: limit(n) for n in SN}
    print(R["s0 limit, Omega_L free"])
    out = pathlib.Path(os.environ.get("LCOS_ANALYSIS_OUT") or D) / "fits.json"
    out.write_text(json.dumps(R, indent=1) + "\n")
    print(round(time.time() - t0, 1), "s")

if __name__ == "__main__":
    main()
