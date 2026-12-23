"""Which data set the sign of the (1+z) coefficient, and what the limit on s0 at fixed Ω_Λ measures.

1. blocks   B fitted with either sign, C free, on each combination of supernovae (z > 0.01), BAO and the CMB
            distance priors.
2. zmin     the same on supernovae and BAO as the lowest supernova redshift rises.
3. profile  χ² against B, minimized over everything else, above its lowest value; make_figure_sign.py draws it.
4. restate  the 95% limit on s0 at Ω_Λ = 0.685 rebuilt from flat ΛCDM's matter density alone: α = 0.315/(1 - s0²)
            under flat ΛCDM's constraint, flat in s0.
No fit is bounded except by E² > 0 over the integrals; `edge` says whether a best fit comes near that.

usage: python -B -u sign_by_data.py          Writes records/sign_by_data.json. Needs sign_fits.json.
"""
from core import *
F = json.loads((REC / "sign_fits.json").read_text())["fits"]
OBS = np.array([1.7502, 301.47])


def cut(z):
    keep = os.environ["LCOS_SN_ZMIN"]
    os.environ["LCOS_SN_ZMIN"] = str(z)
    try:
        n = mc.span_namespace("fit_cpl.py")[0]
    finally:
        os.environ["LCOS_SN_ZMIN"] = keep
    Fa, low = n["cfac"]
    w = lambda r: solve_triangular(Fa, r, lower=low, trans=0 if low else 1, check_finite=False)
    one = w(np.ones(len(n["m"])))
    return n, w, one / np.linalg.norm(one)


def solver(S, use, bare=False):
    n, w, one = S
    D = n["bao"].value.values
    rad = OR if "C" in use else 0.0

    def r(b, c, h):
        a = 1 - b - c - rad
        f = lambda z: a * (1 + z) ** 3 + b * (1 + z) + c
        e2 = f(G) + rad * (1 + G) ** 4
        m = a + b if bare else a
        if not (e2.min() > 0 and m > 0 and ("C" not in use or f(ZC).min() > 0)):
            return np.full(2000, 1e3)
        E = np.sqrt(e2)
        out = []
        if "B" in use:
            out.append(WB @ (bao(E, h * H0) - D))
        if "S" in use:
            x = w(5 * np.log10((1 + n["z_hel"]) * np.interp(n["z_sn"], G, ct(1 / E, G, initial=0))) - n["m"])
            out.append(x - one * (one @ x))
        if "C" in use:
            out.append(WC @ (cmb(f, m, h * H0) - OBS))
        x = np.concatenate(out)
        return np.pad(x, (0, 2000 - len(x)))
    H = use != "S"

    def low(B=None):
        def g(p):
            q = list(p)
            b = B if B is not None else q.pop(0)
            return r(b, q.pop(0), q.pop(0) if H else 1.0)
        # A near 0.3 or 0.38: inside E^2 > 0
        starts = [([b] if B is None else []) + [c] + ([1.01] if H else []) for b
            in ((0.0, 0.2) if B is None else (B,)) for c in (0.70 - b, 0.62 - b)]
        s = min((least_squares(g, x, x_scale=.01, xtol=1e-12, ftol=1e-12, gtol=1e-12) for x in starts),
            key=lambda s: s.cost)
        q = list(s.x)
        assert s.cost < 1e4 and s.success, (B, s.cost)
        return 2 * s.cost, (B if B is not None else q.pop(0)), q.pop(0)
    return low


def row(S, use, bare=False):
    low = solver(S, use, bare)
    top, b, c = low()
    flat, _, cf = low(0.0)
    a = 1 - b - c - (OR if "C" in use else 0)
    f = lambda v: low(v)[0] - top - 1
    st = 0.004 if bare and "C" in use else 0.05

    def side(d):
        v = b + d * st
        while f(v) < 0 and abs(v - b) < 1.5:
            v += d * st
        return float(brentq(f, *sorted((b, v)), xtol=1e-5)) if f(v) > 0 else None
    return dict(A=float(a), B=float(b), C=float(c), lo=side(-1), hi=side(1), chi2=top, dchi2=top - flat,
        sigma=float(np.sign(b) * np.sqrt(max(flat - top, 0))), flat_Om=float(1 - cf), n_sn=len(S[0]["m"]),
        edge=bool(np.min(a * (1 + G) ** 3 + b * (1 + G) + c) < 0.05))


S = sample(False)
rec = {"what": __doc__.split("\n")[0], "blocks": {}, "zmin": {}}
for name, use, bare in (("SN+BAO", "SB", 0), ("SN", "S", 0), ("BAO", "B", 0), ("BAO+CMB, A in R", "BC", 0),
    ("BAO+CMB, A + B in R", "BC", 1), ("SN+CMB, A in R", "SC", 0), ("SN+CMB, A + B in R", "SC", 1),
    ("all, A in R", "SBC", 0), ("all, A + B in R", "SBC", 1)):
    rec["blocks"][name] = x = row(S, use, bool(bare))
    print(f"{name:22s} B {x['B']:+.4f} [{x['lo']}, {x['hi']}] C {x['C']:.3f} A {x['A']:.4f} dchi2 {x['dchi2']:+.3f} sigma {x['sigma']:+.2f} flat Om {x['flat_Om']:.4f} edge {x['edge']}",
        flush=True)

for a, b in (("SN+BAO", "standard"), ("all, A in R", "with_cmb"), ("all, A + B in R", "with_cmb_bare")):
    assert abs(rec["blocks"][a]["B"] - F[b]["B"]) < 2e-4 and abs(rec["blocks"][a]["dchi2"]
        - F[b]["dchi2"]) < 2e-3, (a, rec["blocks"][a], F[b])

for z in (0.01, 0.015, 0.02, 0.023, 0.03, 0.04, 0.05, 0.07, 0.099):
    rec["zmin"][str(z)] = x = row(cut(z), "SB")
    print(f"z > {z:<6} n {x['n_sn']} B {x['B']:+.4f} [{x['lo']:.3f}, {x['hi']:.3f}] C {x['C']:.3f} sigma {x['sigma']:+.2f}",
        flush=True)

rec["profile"] = {}
for name, T_, use, bs in (("SN+BAO", S, "SB", np.linspace(-0.16, 0.54, 29)),
    ("full file", sample(True), "SB", np.linspace(-0.04, 0.64, 29)),
    ("SN+BAO+CMB", S, "SBC", np.linspace(-0.16, 0.18, 30)),
    ("BAO+CMB", S, "BC", np.linspace(-0.26, 0.16, 31))):
    low = solver(T_, use)
    top, b, _ = low()
    rec["profile"][name] = dict(at=float(b), B=bs.tolist(), rise=[float(low(v)[0] - top) for v in bs],
        at_zero=float(low(0.0)[0] - top))
    print(name, round(b, 4), round(rec["profile"][name]["at_zero"], 3), flush=True)

assert abs(rec["profile"]["full file"]["at_zero"] + F["full_file"]["dchi2"]) < 2e-3
# flat LCDM's chi^2 above its minimum, against the matter density
sg = np.linspace(0.001, 0.4, 4001)
f = lambda v: chi2(S, B=0.0, C=1 - v)[0] - rec["blocks"]["SN+BAO"]["chi2"] + rec["blocks"]["SN+BAO"]["dchi2"]
om = np.linspace(0.28, 0.345, 40)
c2 = np.array([f(v) for v in om])
rec["restate"] = {}
for lab, l in (("Gaussian 0.305 +- 0.008", lambda a: -((a - 0.305) / 0.008) ** 2 / 2),
    ("flat LCDM's own profile", lambda a: -np.interp(a, om, c2) / 2)):
    p = np.exp(l(OM / (1 - sg**2))) * (OM / (1 - sg**2) < om[-1])
    k = ct(p, sg, initial=0)
    rec["restate"][lab] = float(np.interp(0.95, k / k[-1], sg))

a, b = (rec["blocks"][k] for k in ("SN+BAO", "BAO+CMB, A in R"))
rec["s0"] = {"sinh clock at the SN+BAO best fit": float(np.sqrt(a["B"] / a["A"])),
    "Lcos at the BAO+CMB best fit, A in R": float(np.sqrt(-b["B"] / b["A"]))}

print(rec["restate"], rec["s0"])
(REC / "sign_by_data.json").write_text(json.dumps(rec, indent=1) + "\n")
