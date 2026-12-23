"""A limit on β that needs no prior, and the growth results when the CMB amplitude carries an error.

1. profile  the (1+z) coefficient at which χ², minimized over the rest, is 2.71 or 3.84 above flat ΛCDM's, SN+BAO.
2. lean     the sign fit of SN+BAO with growth when the CMB amplitude has a Gaussian error of 0.7% (Planck's own on
            σ_8, 0.8111 ± 0.0060), 1% or 2%, and when it also follows each fit's own matter density.
3. tie      how the amplitude at z = 1000 on DESI's scale moves with ω_m at fixed A_s: σ_s8 from the Eisenstein-Hu
            shape without wiggles, the scale tied to r_d. A check on size, not a Boltzmann code.
4. limits   the 95% limits on s0 with growth, the amplitude marginalized over the same errors.

usage: python -B -u amplitude_and_profile.py Writes records/amplitude_and_profile.json (about a minute, two
                                             processes). Needs growth_fits.json.
"""
from growth_fits import *
OB = 0.02237
WF = 0.143014
RDF = 147.05


def shape(wm):
    """sigma of the matter-era field at fixed A_s on DESI's 8 Mpc/h, moved with r_d; Eisenstein and Hu 1998, Eqs. 26 and 28 to 31"""
    fb = OB / wm
    s = 44.5 * np.log(9.83 / wm) / np.sqrt(1 + 10 * OB**0.75)
    al = 1 - 0.328 * np.log(431 * wm) * fb + 0.38 * np.log(22.3 * wm) * fb**2
    k = np.exp(np.linspace(np.log(1e-4), np.log(20), 4000))
    q = k * (2.7255 / 2.7) ** 2 / (wm * (al + (1 - al) / (1 + (0.43 * k * s) ** 4)))
    L = np.log(2 * np.e + 1.8 * q)
    T = L / (L + (14.2 + 731 / (1 + 62.5 * q)) * q * q)
    x = k * 8 / FID_H * (wm / WF) ** -0.23
    W = 3 * (np.sin(x) - x * np.cos(x)) / x**3
    return np.sqrt(np.trapezoid(k**4 * (k / 0.05) ** (0.9649 - 1) * T**2 * W**2, np.log(k))) / wm


def early(wm):  # the same at z = 1000: undo the growing mode 1 + 1.5 a/a_eq that carries it to the matter era
    y = wm / (OR * FID_H**2) / 1001
    return shape(wm) * wm * (1 + 1.5 * y) / y / wm

TIE = float((np.log(early(WF * 1.01)) - np.log(early(WF * 0.99))) / (np.log(1.01) - np.log(0.99)))


S = None


def fit(kind):
    """SN+BAO+growth, B of either sign, C and H0 r_d free, all of A clustering; kind = (width of the amplitude's prior, tied to omega_m or not)"""
    width, tied = kind
    n, w, one = S
    D = n["bao"].value.values

    def res(b, c, h, x=1.0):
        a = 1 - b - c
        e2 = a * (1 + G) ** 3 + b * (1 + G) + c
        if not (e2.min() > 0 and a > 0):
            return np.full(1620, 1e3)
        E = np.sqrt(e2)
        r = w(5 * np.log10((1 + n["z_hel"]) * np.interp(n["z_sn"], G, ct(1 / E, G, initial=0))) - n["m"])
        # sqrt(omega) r_d(omega) = sqrt(A) H0 r_d / 100, r_d as omega^-0.23
        wm = (np.sqrt(a) * h * H0 / 100 / (RDF * (0.1432 / WF) ** 0.23)) ** (1 / 0.27) * WF ** (-0.23
            / 0.27) if tied else WF
        v = fs8(a, b, c, a, amp=AMP * x * (wm / WF) ** TIE)
        return np.concatenate([WB @ (bao(E, h * H0) - D), r - one * (one @ r), (v - OBSG) / SIG,
                [(x - 1) / width if width else 0.0]])
    fr = width > 0

    def low(B=None):
        t = min((least_squares((lambda p: res(*p)) if B is None else (lambda p: res(B, *p)),
                    ([b] if B is None else []) + [0.70 - b, 1.01] + ([1.0] if fr else []), x_scale=0.01,
                    xtol=1e-11, ftol=1e-11, gtol=1e-11) for b in ((0.0, 0.15) if B is None else (B,))),
            key=lambda t: t.cost)
        assert t.success and t.cost < 1e4
        return t
    t, z = low(), low(0.0)
    b = float(t.x[0])
    return dict(B=b, C=float(t.x[1]), dchi2=2 * (t.cost - z.cost),
        sigma=float(np.sign(b) * np.sqrt(max(2 * (z.cost - t.cost), 0))),
        amplitude=float(t.x[3]) if fr else 1.0)


def limit(which):
    g = Grid(S)
    x = np.linspace(0.90, 1.10, 41)
    base = {}
    out = {}
    # f sigma_s8 at the CMB amplitude
    F = np.array([[fs8(a, -a * s * s, 1 - a * (1 - s * s), a if which == "alpha" else a * (1 - s * s), rad=OR)
                for a in g.a[::3]] for s in g.s])
    for width in (0, 0.0074, 0.01, 0.02):
        if width:
            c = (((x[:, None, None, None] * F - OBSG) / SIG) ** 2).sum(-1)
            e = -2 * np.log(np.trapezoid(np.exp(-(c - c.min(0)) / 2 - ((x - 1) / width)[:, None, None] ** 2
                        / 2), x, axis=0) / (width * np.sqrt(2 * np.pi))) + c.min(0)
        else:
            e = (((F - OBSG) / SIG) ** 2).sum(-1)
        out[str(width)] = g.limit("s0", RectBivariateSpline(g.s, g.a[::3], e)(g.s, g.a))
    return which, out


if __name__ == "__main__":
    import time
    t0 = time.time()
    S = sample(False)
    rec = {"what": __doc__.split("\n")[0], "tie": TIE}
    flat, _, cf = chi2(S, B=0.0)
    rec["profile"] = {}
    for d in (2.71, 3.84):
        b = float(brentq(lambda v: chi2(S, B=v)[0] - flat - d, -0.12, -0.005, xtol=1e-5))
        c = chi2(S, B=b)[2]
        rec["profile"][str(d)] = dict(beta=-b, A=1 - b - c, s0=float(np.sqrt(-b / (1 - b - c))))
    print("profile", rec["profile"], "d ln amplitude / d ln omega_m %.3f" % TIE, flush=True)
    kinds = [(0, False), (0.0074, False), (0.01, False), (0.02, False), (0, True), (0.0074, True),
        (0.01, True)]
    with multiprocessing.get_context("fork").Pool(2) as P:
        a, b = P.map_async(fit, kinds, chunksize=1), P.map_async(limit, ["alpha", "Omega_m"], chunksize=1)
        rec["lean"] = {f"{k[0]} {'tied' if k[1] else 'not tied'}": v for k, v in zip(kinds, a.get())}
        rec["limits"] = dict(b.get())
    for k, v in rec["lean"].items():
        print(k, {x: round(y, 4) for x, y in v.items()})
    print(rec["limits"], "seconds", round(time.time() - t0))
    old = json.loads((REC / "growth_fits.json").read_text())
    assert abs(rec["lean"]["0 not tied"]["sigma"]
        - old["sign"]["SN+BAO"]["growth"]["sigma"]) < 3e-3 and abs(rec["limits"]["alpha"]["0"]
        - old["limits"]["SN+BAO"]["with growth, alpha clusters"]["s0"]) < 2e-3 and abs(rec["limits"]["Omega_m"]["0"]
        - old["limits"]["SN+BAO"]["with growth, Omega_m clusters"]["s0"]) < 2e-3
    (REC / "amplitude_and_profile.json").write_text(json.dumps(rec, indent=1) + "\n")
