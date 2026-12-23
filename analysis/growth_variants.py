"""Growth between its two assumptions, the w_eff criterion without supernovae, and the starting rate.

1. partial  a share x of α is smooth, 0 <= x <= s0² (x = s0² is Ω_m alone clustering). χ² against flat ΛCDM at the
            same α, and the share that costs 3.84, with the amplitude from the CMB and with it raised or lowered
            by 2%.
2. literal  criterion_matter.py's criterion on BAO with the CMB priors and no supernovae, for A or A + B in R, and
            for flat ΛCDM. Radiation is removed first. The standard sample must repeat limits.json.
3. start    how far the changes in χ² at α = 0.302 move if radiation enters the starting rate at z = 1000 as well:
            the growing mode 1 + 1.5 a/a_eq, with the amplitude recalibrated to the same table.

usage: python -B -u growth_variants.py       Writes records/growth_variants.json. Needs limits.json.
"""
from growth_fits import *
rec = {"what": __doc__.split("\n")[0], "partial": {"A": 0.302}, "literal": {}}
A = 0.302
for s0 in (0.3, 0.42):
    B = -A * s0**2
    C = 1 - OR - A - B
    row = {}
    for lab, k in (("amplitude from the CMB", 1.0), ("raised by 2%", 1.02), ("lowered by 2%", 0.98)):
        f0 = c2(fs8(A, 0.0, 1 - OR - A, A, amp=k * AMP))
        f = lambda x: c2(fs8(A, B, C, A * (1 - x), amp=k * AMP)) - f0
        xs = [0.0, 0.05 * s0**2, 0.01, 0.017, 0.02, 0.05, s0**2]
        row[lab] = dict(share=xs, dchi2=[f(x) for x in xs],
            share_at_3p84=float(brentq(lambda x: f(x) - 3.84, 0.0, s0**2)))
    rec["partial"][str(s0)] = row
    print(s0, {k: (round(v["share_at_3p84"], 4), [round(x, 2) for x in v["dchi2"]]) for k, v in row.items()})

n, w, one = sample(False)
D = n["bao"].value.values


def resid(a, b, h, bare, sn):
    c = 1 - a - b - OR
    f = lambda z: a * (1 + z) ** 3 + b * (1 + z) + c
    e2 = f(G) + OR * (1 + G) ** 4
    if not e2.min() > 0 or a + b <= 0:
        return np.full(1605 if sn else 15, 1e3)
    E = np.sqrt(e2)
    out = [WB @ (bao(E, h * H0) - D), WC @ (cmb(f, a + b if bare else a, h * H0) - OBS)]
    if sn:
        x = w(5 * np.log10((1 + n["z_hel"]) * np.interp(n["z_sn"], G, ct(1 / E, G, initial=0))) - n["m"])
        out.append(x - one * (one @ x))
    return np.concatenate(out)


def low(f, starts):
    s = min((least_squares(f, x, x_scale=.01, xtol=1e-13, ftol=1e-13, gtol=1e-13) for x in starts),
        key=lambda r: r.cost)
    assert s.cost < 1e4
    return s

for data, sn in (("standard sample + CMB", True), ("BAO + CMB", False)):
    fl = low(lambda p: resid(p[0], 0.0, p[1], False, sn), ([0.303, 1.0],))
    at = low(lambda p: resid(OM, 0.0, p[0], False, sn), ([1.0],))
    q = {"flat LCDM": dict(Om=float(fl.x[0]), sigma=float(np.sqrt(2 * (at.cost - fl.cost))))}
    for name, bare in (("A in R", False), ("A + B in R", True)):
        b = low(lambda p: resid(*p, bare, sn), ([0.30, 0.004, 1.0], [0.304, 0.012, 1.0], [0.296, -0.05, 1.0]))
        a_, b_ = map(float, b.x[:2])
        s = {}
        for z in (0.0, 0.5, 1.0, 1.5, 2.0, 2.33):
            y2 = (1 + z) ** 2
            e = low(lambda p: resid(p[0], 3 * (OM - p[0]) * y2, p[1], bare, sn),
                ([0.31, 1.0], [0.3149, 1.0], [0.303, 1.0]))
            s[str(z)] = float(np.sqrt(max(2 * (e.cost - b.cost), 0))) * (1 if 3 * (a_ - OM) * y2 + b_ < 0 else
                -1)
        q[name] = dict(A=a_, B=b_, sigma=s)
        if max(s.values()) > 2 > min(s.values()):  # the redshift at which it reaches 2 sigma
            g = lambda z: float(np.sqrt(max(2 * (low(lambda p: resid(p[0], 3 * (OM - p[0]) * (1 + z) ** 2,
                            p[1], bare, sn), ([0.31, 1.0], [0.3149, 1.0], [0.303, 1.0])).cost - b.cost), 0)))
            q[name]["z_at_2_sigma"] = float(brentq(lambda z: g(z) - 2, 0.0, 2.33, xtol=1e-4))
            q[name]["sigma_at_0.4"] = g(0.4)
    rec["literal"][data] = q
    print(data, json.dumps({k: (round(v["sigma"], 2) if k == "flat LCDM"
                    else {z: round(x, 2) for z, x in v["sigma"].items()}) for k, v in q.items()}))

old = json.loads((REC / "limits.json").read_text())["literal"]
new = rec["literal"]["standard sample + CMB"]
assert abs(old["flat LCDM"]["sigma"] - new["flat LCDM"]["sigma"]) < 2e-3 and all(abs(old[k]["sigma"][z]
        - new[k]["sigma"][z]) < 3e-3 for k in ("A in R", "A + B in R") for z in old[k]["sigma"])


def from_start(A, B, cl, mode):
    E2 = lambda N: A * np.exp(-3 * N) + B * np.exp(-N) + 1 - OR - A - B + OR * np.exp(-4 * N)
    dl = lambda N: (-3 * A * np.exp(-3 * N) - B * np.exp(-N) - 4 * OR * np.exp(-4 * N)) / (2 * E2(N))
    y = 1.5 * A / OR / 1001
    p = (np.sqrt(1 + 24 * cl / A) - 1) / 4 * (y / (1 + y) if mode else 1)
    return solve_ivp(lambda N, u: [u[1], -(2 + dl(N)) * u[1] + 1.5 * cl * np.exp(-3 * N) / E2(N) * u[0]],
        (-np.log(1001.0), 0.0), [1.0, p], rtol=1e-9, atol=1e-12, dense_output=True).sol(-np.log(1 + ZF))

rows = {"all of alpha, 0.42": (0.42, A), "only Omega_m, 0.153": (0.153, A * (1 - 0.153**2)),
    "only Omega_m, 0.42": (0.42, A * (1 - 0.42**2)),
    "smooth share 1.8%": (0.42, A * (1 - rec["partial"]["0.42"]["amplitude from the CMB"]["share_at_3p84"]))}
st = {}
for mode in (0, 1):
    k = float(np.mean(SF / from_start(FID_OM, 0.0, FID_OM, mode)[0]))
    x = lambda s0, cl: c2(k * from_start(A, -A * s0**2, cl, mode)[1])
    f0 = x(0.0, A)
    st[("matter era", "with radiation")[mode]] = {n_: x(*v) - f0 for n_, v in rows.items()}

rec["start"] = {**st, "largest move": max(abs(st["matter era"][n_] - st["with radiation"][n_]) for n_
        in rows)}
print("start", rec["start"]["largest move"])
assert rec["start"]["largest move"] < 0.2 and abs(st["matter era"]["smooth share 1.8%"] - 3.84) < 5e-3
(REC / "growth_variants.json").write_text(json.dumps(rec, indent=1) + "\n")
