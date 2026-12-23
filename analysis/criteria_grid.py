"""The sign and w_eff parts of the published falsification criteria, on every combination of data (Table 5 of the paper).

The data are BAO, either supernova sample (z > 0.01, or the full file), or both; without the CMB distance priors,
or with them and A or A + B as the matter density in R. That is 15 combinations. For each:

free        the significance of B against B = 0 with C free, with the sign of B.
sigma_C     the significance of C > 0. If the fit's own A + B is subtracted as matter, w_eff < -1 today needs both
            B > 0 and C > 0, so its significance is the smaller of free and sigma_C.
held        the significance of B with C held at 0.685, where the two criteria are one test. gain: what a free B
            gains in χ² there, and what flat ΛCDM gains by fitting its density.
held_plain  held, when 0.315 itself is subtracted with the CMB priors, not 0.315 less radiation. The remainder is
            then -(B + Ω_r)(1+z)³ + B(1+z) + C, which falls today when B > -1.5 Ω_r.
one         with C free and 0.315 (1+z)³ subtracted: the significance of w_eff < -1 at one redshift up to 2.33,
            the largest there is. At z it is the smaller of two, for the remainder being positive and for it
            falling, each from the fit repeated on its boundary. past_2: the range of z where it passes 2. None
            where the best fit has w_eff >= -1 throughout.
some        the same subtraction: the significance of w_eff < -1 at some redshift up to 2.33. The remainder starts
            at 0.685, so this is that it falls somewhere in the range. Its slope is monotonic in (1+z)², so
            "nowhere" means that it rises at both ends, and the fit is repeated on that region's two edges.
flat        the same reading for flat ΛCDM: how far its fitted density lies below 0.315.
B_range     where χ² is within 1 of its minimum, for the fits past 2.2.

usage: python -B -u criteria_grid.py         Writes records/criteria_grid.json (under a minute, two processes).
"""
from core import *
OBS = np.array([1.7502, 301.47])
TOP = 2.33
NAMES = {"z > 0.01": "standard supernovae", "full file": "full supernova file"}


def low(f, starts):
    r = min((least_squares(f, x, x_scale=.01, xtol=1e-13, ftol=1e-13, gtol=1e-13) for x in starts),
            key=lambda r: r.cost)
    return (2 * r.cost if r.cost < 1e4 else np.inf), r.x


def block(job):
    sn, use_bao, pri = job
    n, w, one = sample(sn == "full file")
    D = n["bao"].value.values
    rad = OR if pri else 0.0
    H = use_bao or bool(pri)                                    # H0 r_d is fitted unless the supernovae are alone
    size = 13 * use_bao + 2 * bool(pri) + (len(n["m"]) if sn else 0)

    def resid(a, b, h=1.0):
        c = 1 - a - b - rad
        f = lambda z: a * (1 + z) ** 3 + b * (1 + z) + c
        e2 = f(G) + rad * (1 + G) ** 4
        if not e2.min() > 0 or a + b <= 0:
            return np.full(size, 1e3)
        E = np.sqrt(e2)
        r = []
        if use_bao:
            r.append(WB @ (bao(E, h * H0) - D))
        if pri:
            r.append(WC @ (cmb(f, a + b if pri == "A + B" else a, h * H0) - OBS))
        if sn:
            I = ct(1 / E, G, initial=0)
            x = w(5 * np.log10((1 + n["z_hel"]) * np.interp(n["z_sn"], G, I)) - n["m"])
            r.append(x - one * (one @ x))
        return np.concatenate(r)

    def fit(g, *starts):
        """chi^2 minimized over the parameters of g, which gives A and B, and over H0 r_d where it enters"""
        return low(lambda p: resid(*g(p), *p[-1:] if H else ()), [list(x) + ([1.0] if H else []) for x in starts])

    def fixed(a, b):
        """chi^2 with A and B held"""
        return low(lambda p: resid(a, b, p[0]), ([1.0],))[0] if H else float((resid(a, b) ** 2).sum())
    root = lambda v: float(np.sqrt(max(v, 0)))
    top, x = fit(lambda p: p[:2], (.3, .01), (.25, .2), (.296, -.05), (.2, .7))
    a, b = map(float, x[:2])
    c = 1 - a - b - rad
    flat, xf = fit(lambda p: (p[0], 0.0), (.303,), (.33,))

    # C held at 0.685
    M = 1 - 0.685 - rad
    held, xh = fit(lambda p: (M - p[0], p[0]), (.01,), (-.01,))
    zero = fixed(M, 0.0)
    plain = None
    if pri:
        plain = root(fixed(M + 1.5 * rad, -1.5 * rad) - held) * (1 if xh[0] > -1.5 * rad else -1)

    # C free, 0.315 subtracted: X the remainder at y = 1 + z, dX its slope
    s = lambda v: root(v - top) if np.isfinite(v) else 99.0
    X = lambda y: (a - OM) * y**3 + b * y + c
    dX = lambda y: 3 * (a - OM) * y * y + b

    def fall(z):
        v = fit(lambda p: (p[0], 3 * (OM - p[0]) * (1 + z) ** 2), (.31,), (.3149,), (.29,), (.33,))[0]
        return s(v) * (1 if dX(1 + z) < 0 else -1)

    def pos(z):
        if z < 0.2:                                             # X is near 0.685 there whatever the fit
            return 99.0
        v = fit(lambda p: (p[0], -((p[0] - OM) * (1 + z) ** 3 + 1 - p[0] - rad) / z), (.3,), (.27,), (.33,),
                (.2,))[0]
        return s(v) * (1 if X(1 + z) > 0 else -1)
    both = lambda z: min(fall(z), pos(z))
    known = fixed(OM, 0.0)
    some = None
    if min(dX(1.0), dX(1 + TOP)) < 0:
        end, xe = fit(lambda p: (p[0], 3 * (OM - p[0]) * (1 + TOP) ** 2), (.31,), (.3149,), (.29,))
        now, xn = fit(lambda p: (p[0], 3 * (OM - p[0])), (.3151,), (.33,))
        some = min(s(end if xe[0] <= OM else known), s(now if xn[0] >= OM else known))
    sigma_C = s(fit(lambda p: (p[0], 1 - rad - p[0]), (.2,), (.1,), (.05,), (.3,))[0])
    q = dict(A=a, B=b, C=c, free=s(flat) * (1 if b > 0 else -1), sigma_C=sigma_C,
             held=root(zero - held) * (1 if xh[0] > 0 else -1), held_plain=plain, held_B=float(xh[0]),
             gain={"B, C held": zero - held, "flat LCDM": zero - flat}, flat_Om=float(xf[0]),
             flat=root(known - flat) * (1 if xf[0] < OM else -1), some=some, falls_today=fall(0.0),
             positive_at_top=pos(TOP))
    if abs(q["free"]) > 2.2:
        rise = lambda v: s(fit(lambda p: (p[0], v), (a,), (.303,))[0]) - 1
        q["B_range"] = [float(brentq(rise, b, b + d, xtol=1e-5)) for d in (-0.3, 0.3)]

    # the best single redshift: evidence that X falls grows with z and evidence that it is positive shrinks
    zs = np.r_[np.linspace(0, 2.25, 10), TOP]
    m = [both(z) for z in zs]
    i = int(np.argmax(m))
    q["one"] = None
    if max(m) > 0:
        lo, hi = zs[max(i - 1, 0)], zs[min(i + 1, len(zs) - 1)]
        for _ in range(16):
            p1, p2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            lo, hi = (p1, hi) if both(p1) < both(p2) else (lo, p2)
        z = max((lo + hi) / 2, zs[i], key=both)
        q["one"] = dict(z=float(z), sigma=both(z))
        if both(z) > 2:
            two = lambda v: both(v) - 2
            q["one"]["past_2"] = [0.0 if m[0] > 2 else float(brentq(two, 0.0, z, xtol=1e-3)),
                                  TOP if m[-1] > 2 else float(brentq(two, z, TOP, xtol=1e-3))]
    name = " + ".join(([NAMES[sn]] if sn else []) + (["BAO"] if use_bao else [])) + (f", {pri} in R" if pri else "")
    return name, q


if __name__ == "__main__":
    data = ((None, True), ("z > 0.01", False), ("full file", False), ("z > 0.01", True), ("full file", True))
    jobs = [(sn, use_bao, pri) for sn, use_bao in data for pri in (None, "A", "A + B")]
    with multiprocessing.get_context("fork").Pool(2) as P:
        fits = dict(P.map(block, jobs, 1))
    rec = {"what": __doc__.split("\n")[0], "top": TOP, "fits": fits}
    (REC / "criteria_grid.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    for k, q in fits.items():
        one = f"{q['one']['sigma']:.2f} at z = {q['one']['z']:.2f}" if q["one"] else "none"
        print(f"{k:40} C free {q['free']:+.2f}, held {q['held']:+.2f}; w_eff < -1 with 0.315 subtracted: {one};",
              "somewhere:", "none" if q["some"] is None else f"{q['some']:.2f}", f"; flat LCDM {q['flat']:+.2f}")
