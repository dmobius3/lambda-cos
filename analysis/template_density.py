"""Templates fitted to Λcos as the matter density changes, the sign fit with Ω_Λ held, and the reach of future BAO.

1. sign      B with Ω_Λ = C held at 0.685, on the standard sample and on the full supernova file.
2. beside_w  what the (1+z) term adds to a free constant w: χ² minimized at each w, with B free and with B = 0.
3. density   CPL, BA and JBP fitted, noise-free, to Λcos at s0 = 0.153 and to flat ΛCDM with the same (1+z)³
             coefficient, through the standard sample's likelihood with H0 r_d and M_B free and the matter
             density held at each value in turn: 0.315, a grid (CPL only), and the two densities a CMB
             analysis of that Λcos history would return, with α or Ω_m in R.
   prior     the same with a Gaussian prior of width 0.0073 at each of the three densities.
4. no_cross  the same at 0.315 with w0 = -1 held, the least a template pays for not crossing.
5. reach     thirteen independent BAO values at a given precision, H0 r_d free: how far Λcos lies from the
             best flat ΛCDM.

usage: python -B -u template_density.py      Writes records/template_density.json (two processes).
"""
from core import *


def data(_):
    out = {}
    for name, full in (("standard", False), ("full_file", True)):
        S = sample(full)
        assert len(S[0]["m"]) == (1701 if full else 1590)
        top, b, _c = chi2(S, C=0.685)
        at0 = chi2(S, B=0.0, C=0.685)[0]
        flat = chi2(S, B=0.0)[0]
        f = lambda v: chi2(S, B=v, C=0.685)[0] - top - 1
        out[name] = dict(C=0.685, B=b, B_lo=brentq(f, b - 0.04, b), B_hi=brentq(f, b, b + 0.04),
            dchi2_vs_B0_same_C=top - at0, B0_same_C_vs_flat_LCDM=at0 - flat, dchi2_vs_flat_LCDM=top - flat)
    S = sample(False)
    flat = chi2(S, B=0.0)[0]
    ws = [round(-1.5 + 0.05 * i, 3) for i in range(27)] + [-0.68, -0.67, -0.664, -0.65]
    prof = {w: (chi2(S, B=0.0, w=w)[0] - flat, *chi2(S, w=w)) for w in sorted(set(ws))}
    return dict(sign=out, beside_w=dict(w=[*prof], B0=[v[0] for v in prof.values()],
            B_free=[v[1] - flat for v in prof.values()], B=[v[2] for v in prof.values()]))


def one(job):
    t, truth, om = job
    m = Mock(A, OM - A, 1 - OM) if truth == "Lcos" else Mock(A, 0, 1 - A)
    x = fit(m, t, use="BS", om=om)
    return dict(template=t, truth=truth, held=om, w0=x[1], wa=x[2], h=x[3] / H0, chi2=x[4],
        z=[float(v) for v in cross(t, x[1], x[2])])


def cmb_density(bare):
    """the matter density flat LCDM returns from the shift parameter and acoustic scale of Lcos at the limit; bare: Omega_m, not alpha, in R.  Radiation as in
    fit_lcos_cmb.py: Omega_m = 1 - Omega_Lambda - Omega_r on both sides, so E(0) = 1 (the integrals add Omega_r (1+z)^4 themselves)"""
    o = OM - OR
    a = o / (1 - S0**2)
    truth = cmb(lambda z: a * (1 + z) ** 3 + (o - a) * (1 + z) + 1 - OM, o if bare else a, H0)
    f = lambda p: WC @ (cmb(lambda z: p[0] * (1 + z) ** 3 + 1 - p[0] - OR, p[0], p[1] * H0) - truth)
    s = least_squares(f, [OM, 1.0], x_scale=[.01, .01], xtol=1e-14, ftol=1e-14)
    assert 2 * s.cost < 1e-12
    return float(s.x[0])


def prior(job):
    t, o = job
    x = fit(Mock(A, OM - A, 1 - OM), t, use="BS", prior=(o, 0.0073))
    return dict(template=t, centre=o, width=0.0073, Om=x[0], w0=x[1], wa=x[2], chi2=x[4],
        z=[float(v) for v in cross(t, x[1], x[2])])


def reach(s0, a, sig):
    m = Mock(a, -a * s0**2, 1 - a + a * s0**2)
    r = lambda p: (bao(np.sqrt(p[0] * (1 + G) ** 3 + 1 - p[0]), p[1] * H0) / m.bao - 1) / sig
    s = least_squares(r, [a, 1.0], x_scale=[.01, .01], xtol=1e-13, ftol=1e-13)
    return dict(s0=s0, A=a, B=m.B, Omega_L=m.C, precision=sig, sigma=float((2 * s.cost) ** 0.5),
        Om=float(s.x[0]))


if __name__ == "__main__":
    cm = {"A in R": cmb_density(False), "A + B in R": cmb_density(True)}
    grid = [round(0.280 + 0.0025 * i, 4) for i in range(25)]
    jobs = [("CPL", tr, o) for tr in ("Lcos", "LCDM") for o in grid if o != OM] + [(t, tr,
            o) for t in T3 for tr in ("Lcos", "LCDM") for o in (OM, *cm.values())]
    with multiprocessing.get_context("fork").Pool(2) as P:
        d = P.apply_async(data, (0,))
        fits = P.map(one, jobs, chunksize=2)
        pr = P.map(prior, [(t, o) for t in T3 for o in (OM, *cm.values())])
        rec = d.get()
    rec.update(s0=S0, A=A, cmb_density=cm, density=fits, prior=pr)
    m = Mock(A, OM - A, 1 - OM)
    rec["no_cross"] = {}
    for t in T3:
        a, n = fit(m, t, use="BS", om=OM), fit(m, t, use="BS", om=OM, w0=-1.0)
        rec["no_cross"][t] = dict(dchi2=n[4] - a[4], wa=n[2], z=[float(v) for v in cross(t, n[1], n[2])])
    rec["reach"] = [reach(0.153, A, 0.005), reach(0.40, 0.302, 0.005)]
    (REC / "template_density.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: rec[k] for k in ("sign", "beside_w", "cmb_density", "no_cross", "reach")}))
    for x in fits:
        if x["template"] != "CPL" or x["held"] not in grid or x["held"] in (0.28, 0.29, 0.3, 0.31, OM, 0.32,
            0.325, 0.33, 0.34):
            print(x["template"], x["truth"],
                f"{x['held']:.4f} w0 {x['w0']:+.4f} wa {x['wa']:+.4f} chi2 {x['chi2']:.3f}", x["z"])
