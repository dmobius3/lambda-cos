"""
What the (1+z)^1 term can and cannot be seen by: the forecasts of check 5 of the
Alcock-Paczynski forecast script (mode-identity-theory, temporal-budget/ap_floor_data.py),
ported to numpy and computed at this sample's printed s0 median and 95% bound.

The model at fixed Ω_Λ, with u = 1 + z and no radiation term:
    E^2 = (1 - Ω_Λ)/(1 - s0^2) u^3 - (1 - Ω_Λ) s0^2/(1 - s0^2) u + Ω_Λ.
At each s0 it gives, with Ω_m = 1 - Ω_Λ:
  - the (1+z)^1 term's share of H^2 at z = 1, and H/H_ΛCDM - 1 at z = 1, 1.5 and 2;
  - per 0.5% bin in H at z = 0.9, 1.2, 1.5 and 1.8: the gap to ΛCDM in sigma, and the
    (1+z)^1 term alone (half its share of H^2, since H goes as E) in sigma;
  - 13 values at the DESI DR2 BAO points, 0.5% each and uncorrelated, the amplitude
    c/(H0 r_d) profiled: the separation of s0 from 0 at Ω_m = 1 - Ω_Λ, and with Ω_m
    refitted (flat ΛCDM, golden-section search on Ω_m in [0.05, 0.60]).
Distance integrals use Simpson's rule with 800 intervals, as the source does.

Run from scripts/:  python forecast_1z.py
With no LCOS_* option it runs at v2.1.0's printed 0.067 and 0.171 and the source's own
0.15; with the options set, at the folder's lcos_summary.json printed median and bound. Either
way it also runs at that summary's exact bound ("bound_exact"): under E-D1 a bound derived
from s0's bound, such as the share of H^2, is computed there and rounded up.
Writes results/forecast_1z.json, or results/<LCOS_OUT>/forecast_1z.json.
"""
import json
import math
import os

import numpy as np
import pandas as pd

import sample

OL = 0.685
NINT = 800
ZBIN = (0.9, 1.2, 1.5, 1.8)
HERE = os.path.dirname(os.path.abspath(__file__))


def e2(z, ol, s0):
    u, s2 = 1 + np.asarray(z, float), s0 * s0
    return (1 - ol) / (1 - s2) * u ** 3 - (1 - ol) * s2 / (1 - s2) * u + ol


def integ(z, ol, s0):
    x = np.linspace(0.0, z, NINT + 1)
    w = np.ones(NINT + 1); w[1:-1:2] = 4; w[2:-1:2] = 2
    return float(np.sum(w / np.sqrt(e2(x, ol, s0))) * (z / NINT) / 3)


def golden(fn, a, b, tol=1e-7):
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = fn(c), fn(d)
    while b - a > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = fn(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = fn(d)
    x = (a + b) / 2
    return x, fn(x)


def points():
    bao = pd.read_csv(os.path.join(HERE, "..", "data", "desi_dr2_bao.csv"))
    q = {"DV_rd": "DV", "DM_rd": "DM", "DH_rd": "DH"}
    return [(float(z), q[o]) for z, o in zip(bao["z_eff"], bao["observable"])]


def model_vec(pts, ol, s0):
    out = []
    for z, q in pts:
        dm, dh = integ(z, ol, s0), 1 / math.sqrt(float(e2(z, ol, s0)))
        out.append({"DM": dm, "DH": dh, "DV": (z * dm * dm * dh) ** (1 / 3)}[q])
    return np.array(out)


def forecast(s, ol=OL, half=0.5, frac=0.005):
    be = (1 - ol) * s * s / (1 - s * s)
    share = be * 2 / float(e2(1.0, ol, s))
    gaps = {z: math.sqrt(float(e2(z, ol, s) / e2(z, ol, 0.0))) - 1 for z in (1.0, 1.5, 2.0)}
    per = {z: {"gap_sigma": (math.sqrt(float(e2(z, ol, s) / e2(z, ol, 0.0))) - 1) / frac,
               "term_alone_sigma": half * be * (1 + z) / float(e2(z, ol, s)) / frac} for z in ZBIN}
    pts = points()
    d = model_vec(pts, ol, s)
    ci = 1 / (frac * d) ** 2
    dcd = float(np.sum(d * ci * d))

    def chi2(o, s0):
        x = model_vec(pts, o, s0)
        xcx, xcd = float(np.sum(x * ci * x)), float(np.sum(x * ci * d))
        return dcd - xcd * xcd / xcx

    fixed = math.sqrt(max(0.0, chi2(ol, 0.0)))
    om, c = golden(lambda om_: chi2(1 - om_, 0.0), 0.05, 0.60)
    return {"s0": s, "share_of_H2_at_z1": share, "H_gap_at": {str(z): g for z, g in gaps.items()},
            "per_bin_0p5pct": {str(z): v for z, v in per.items()},
            "thirteen_values_0p5pct": {"sigma_fixed_Om": fixed, "sigma_Om_refitted": math.sqrt(max(0.0, c)), "Om_refitted": om}}


def main():
    with open(sample.path(os.path.join(HERE, "..", "results", "lcos_summary.json")), encoding="utf-8") as f:
        s = json.load(f)
    sample.matches(s, "lcos_summary.json")
    if sample.active():
        med, ul = sample.printed(s)
        values = {"median": med, "bound": ul}
    else:
        values = {"median": 0.067, "bound": 0.171, "source_s0_0.15": 0.15}
    values["bound_exact"] = float(s["extras"]["s0_95UL"])
    res = {"what": "check 5 of temporal-budget/ap_floor_data.py, ported, at the printed s0 values and at the record's exact bound",
           "rounding": "E-D1: a bound derived from s0's bound (the share of H^2) is computed at the exact bound, bound_exact, "
                       "and rounded up; figures quoted at s0 = a printed value use that value",
           "Omega_Lambda": OL, "at": {k: forecast(v) for k, v in values.items()}}
    for k, r in res["at"].items():
        t = r["thirteen_values_0p5pct"]
        print(f"{k:16s} s0 = {r['s0']:.7g}: share {100 * r['share_of_H2_at_z1']:.3f}%; gaps "
              + ", ".join(f"z = {z}: {100 * g:.2f}%" for z, g in r["H_gap_at"].items())
              + "; per bin " + "; ".join(f"z = {z}: {v['gap_sigma']:.2f}/{v['term_alone_sigma']:.2f}" for z, v in r["per_bin_0p5pct"].items())
              + f"; 13 values {t['sigma_fixed_Om']:.2f} sigma fixed, {t['sigma_Om_refitted']:.2f} refitted (Omega_m {t['Om_refitted']:.4f})")
    out = sample.path(os.path.join(HERE, "..", "results", "forecast_1z.json"))
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(res, indent=1) + "\n")
    print(f"wrote {os.path.relpath(out)}")


if __name__ == "__main__":
    main()
