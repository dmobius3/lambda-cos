"""CPL, BA and JBP on noise-free Λcos supernovae and BAO: CMB priors added, and Ω_Λ fitted (Appendix C of the paper).

1. templates  the matter density fitted, to supernovae (z > 0.01), BAO and the CMB distance priors of the same
              history. If the shift parameter reads α, s0 runs from 0.01 to 0.40; if it reads Ω_m, to 0.153.
2. free       Ω_Λ fitted to the supernovae and BAO at each s0, which leaves α below 0.315. The templates are then
              fitted to noise-free data from that history, with the density held at 0.315 and no CMB.
For each fit: the parameters, χ², and where the template's w crosses -1 up to z = 2.33.

usage: python -B -u template_cmb.py          Writes records/template_cmb.json (under a minute, two processes).
"""
from core import *
SCAN = [round(0.01 * i, 3) for i in range(1, 41)] + [0.153]


def lcos(s0, om=OM, bare=False):
    a = om / (1 - s0**2)
    return Mock(a, om - a, 1 - om, rom=om if bare else a)


def alpha(s0):
    """the (1+z)^3 coefficient that supernovae and BAO prefer at this s0, with Omega_Lambda free"""
    n, w, one = sample(False)
    D = n["bao"].value.values

    def r(p):
        a, h = p
        b = -a * s0 * s0
        E = np.sqrt(a * (1 + G) ** 3 + b * (1 + G) + 1 - a - b)
        x = w(5 * np.log10((1 + n["z_hel"]) * np.interp(n["z_sn"], G, ct(1 / E, G, initial=0))) - n["m"])
        return np.concatenate([WB @ (bao(E, h * H0) - D), x - one * (one @ x)])
    return float(least_squares(r, [0.303, 1.0], x_scale=.01, xtol=1e-13, ftol=1e-13, gtol=1e-13).x[0])


def template(job):
    t, case = job
    r = {}
    if case == "free":
        for s0 in (0.05, 0.1, 0.153, 0.2, 0.3, 0.42):
            a = alpha(s0)
            x = fit(lcos(s0, om=a * (1 - s0 * s0)), t, use="BS", om=OM)
            r[str(s0)] = dict(alpha=a, w0=x[1], wa=x[2], chi2=x[4], cross=cross(t, x[1], x[2]))
        return f"{t}, Omega_Lambda free, density held at 0.315", r
    for s0 in SCAN:
        if case == "Omega_m" and s0 > 0.153:
            continue
        x = fit(lcos(s0, bare=case == "Omega_m"), t, use="BSC")
        assert -7.9 < x[2] < 0.89 and -3.9 < x[1] < 1.9                                       # inside fit()'s bounds
        r[str(s0)] = dict(Om=x[0], w0=x[1], wa=x[2], chi2=x[4], cross=cross(t, x[1], x[2]))
    return f"{t}, {case} in R", r


if __name__ == "__main__":
    with multiprocessing.get_context("fork").Pool(2) as P:
        done = dict(P.map(template, [(t, case) for t in T3 for case in ("alpha", "Omega_m", "free")], 1))
    rec = {"what": __doc__.split("\n")[0], "templates": {k: v for k, v in done.items() if " in R" in k},
           "free": {k: v for k, v in done.items() if " in R" not in k}}
    (REC / "template_cmb.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    for k, r in done.items():
        x = r["0.153"]
        print(f"{k}: {sum(bool(v['cross']) for v in r.values())} of {len(r)} cross; at s0 = 0.153, w0 = {x['w0']:.3f},",
              f"wa = {x['wa']:.3f}, crossing at {x['cross'] or 'none'}")
