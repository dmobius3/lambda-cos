"""The growth of structure in Λcos, and the limit on s0 with Ω_Λ free under other priors and on noise-free data.

1. limits   the 95% limit on s0 with Ω_Λ free, by direct integration (flat priors on s0, Ω_Λ in [0.5, 0.85] and
            H0 r_d; M_B integrated out), for priors flat in s0, s0² and log s0, on the data and on noise-free
            flat ΛCDM distances with the data's covariance.
2. curves   growth χ² against flat ΛCDM with the same (1+z)³ coefficient, as s0 rises, for two assumptions: all of
            α clusters, or only Ω_m = α(1 - s0²). The (1+z) term is smooth in both; in the second, so is the rest
            of α.
3. joint    the limits of 1 with the growth data added.
4. sign     B fitted with either sign on four sets of data, without and with the growth data, all of A clustering.
5. arms     the curves with the amplitude free, moved by 2%, with σ_s8 tied to its value today, without radiation,
            from another starting redshift, and with DESI's distances from the same six samples conditioned on.

Growth data: fσ_s8 of the six DESI DR1 samples, ShapeFit with BAO, from their App. A (Eqs. A.13 to A.24) of
DESI 2024 V, arXiv:2411.12021v5. σ_s8 is the amplitude at 8 Mpc/h of DESI's fiducial cosmology, scaled by r_d
over its fiducial value (their Eq. 4.10), so it does not depend on H0. The model's amplitude is DESI's fiducial
one (their Table 11, from Planck) at high redshift: at z = 1000 the (1+z) term is 1e-6 s0² of the matter term, and
the early universe is that of flat ΛCDM. scripts/compute_rsd_chi2.py instead holds σ_8 fixed today, which hides
the difference between the two assumptions. Linear growth on subhorizon scales in general relativity.

usage: python -B -u growth_fits.py   Writes records/growth_fits.json (a minute or two, two processes).
                                     Needs sign_by_data.json and cmb_grid.json.
"""
from core import *
from scipy.integrate import solve_ivp
from scipy.interpolate import RectBivariateSpline
OBS = np.array([1.7502, 301.47])
# Table 11
ZF = np.array([0.295, 0.510, 0.706, 0.919, 1.317, 1.491])
SF = np.array([0.6936, 0.6210, 0.5638, 0.5108, 0.4320, 0.4042])
FS = np.array([0.4723, 0.4733, 0.4608, 0.4398, 0.3944, 0.3750])
FID_OM, FID_H = 0.143014 / 0.6736**2, 0.6736  # omega_b 0.02237 + omega_cdm 0.1200 + omega_nu 0.000644
# D_V/r_d, D_H/D_M, f sigma_s8
VEC = np.array([[7.920703, 3.014389, 0.396326], [12.621670, 1.574992, 0.547632],
        [15.924595, 1.181734, 0.479541], [19.772506, 0.825195, 0.438454], [24.247096, 0.486334, 0.372661],
        [25.768648, 0.425629, 0.436849]])

# upper triangle, shape marginalized
UP = 1e-4 * np.array([[239.901232, -61.419576, 23.441205, 726.794608, -145.787490, 80.924891],
        [185.794784, -2.289289, 9.575015, 30.722651, -14.614473, 35.284297],
        [310.004892, 6.627447, 9.878373, 15.261852, -8.194175, 23.061044],
        [300.214114, -2.141102, 8.238180, 5.531413, -4.054349, 17.011310],
        [1205.501318, -15.845487, 29.543675, 4.516231, -3.345970, 11.811326],
        [2601.484225, -2.427625, 40.332929, 5.679769, -7.100070, 21.028703]])

OBSG, SIG = VEC[:, 2], np.sqrt(UP[:, 5])


def grow(A, B, C, cl, rad=OR, z0=1000.0, zs=ZF):
    """f D at zs and D today, both per unit amplitude at z = 1000; cl is the density that clusters"""
    def E2(N):
        return A * np.exp(-3 * N) + B * np.exp(-N) + C + rad * np.exp(-4 * N)

    def dl(N):
        return (-3 * A * np.exp(-3 * N) - B * np.exp(-N) - 4 * rad * np.exp(-4 * N)) / (2 * E2(N))
    N0, Na = -np.log(1 + z0), -np.log(1001.0)
    p = (np.sqrt(1 + 24 * cl / A) - 1) / 4
    s = solve_ivp(lambda N, y: [y[1], -(2 + dl(N)) * y[1] + 1.5 * cl * np.exp(-3 * N) / E2(N) * y[0]],
        (N0, 0.0), [1.0, p], rtol=1e-9, atol=1e-12, dense_output=True)
    return s.sol(-np.log(1 + np.asarray(zs))), s.y[0, -1], (s.sol(Na)[0] if z0 > 1000 else 1.0)


# sigma_s8 at z = 1000, from the table's six values
(fD, d0, _) = grow(FID_OM, 0.0, 1 - FID_OM - OR, FID_OM)
AMP = float(np.mean(SF / fD[0]))
# the same calibration when radiation is left out: it slows growth after z = 1000
AMP0 = float(np.mean(SF / grow(FID_OM, 0.0, 1 - FID_OM, FID_OM, rad=0.0)[0][0]))


def fs8(A, B, C, cl, amp=AMP, today=None, **k):
    y, now, a0 = grow(A, B, C, cl, **k)
    return y[1] * (amp / a0 if today is None else today / now)


def c2(v):
    return float((((v - OBSG) / SIG) ** 2).sum())


def free(v):
    return c2(v * (v * OBSG / SIG**2).sum() / (v * v / SIG**2).sum())


def cond(v, A, B, C, h):
    """growth chi^2 given the model's own D_V/r_d and D_H/D_M at the six redshifts"""
    E = np.sqrt(A * (1 + G) ** 3 + B * (1 + G) + C)
    M = C0 / h * np.interp(ZF, G, ct(1 / E, G, initial=0))
    H = C0 / h / np.interp(ZF, G, E)
    t = 0.0
    for i in range(6):
        a, b, c, d, e, f = UP[i]
        g = np.array([(ZF[i] * M[i] ** 2 * H[i]) ** (1 / 3), H[i] / M[i]]) - VEC[i, :2]
        K_ = np.array([c, e]) @ np.linalg.inv([[a, b], [b, d]])
        t += (OBSG[i] + K_ @ g - v[i]) ** 2 / (f - K_ @ [c, e])
    return float(t)


class Grid:
    """ln L on (s0, alpha), H0 r_d and M_B integrated out; every residual but the supernovae's is linear in u = H0 / (H0 r_d)"""
    def __init__(s, S, cmbp=False, bare=False, mock=None, s0=None, al=None):
        n, w, one = S
        D = n["bao"].value.values
        rad = OR if cmbp else 0.0
        s.rad = rad
        s.s, s.a = s0 if s0 is not None else np.linspace(0.001, 0.85,
            69), al if al is not None else np.linspace(0.258, 0.350, 24)
        m = n["m"]
        if mock is not None:
            E = np.sqrt(mock * (1 + G) ** 3 + 1 - mock)
            D = bao(E, 1.005 * H0)
            m = 5 * np.log10((1 + n["z_hel"]) * np.interp(n["z_sn"], G, ct(1 / E, G, initial=0)))
        hh = np.linspace(9300, 10900, 1201)
        u = H0 / hh
        s.l = np.empty((len(s.s), len(s.a)))
        for i, x in enumerate(s.s):
            for j, a in enumerate(s.a):
                b, c = -a * x * x, 1 - rad - a * (1 - x * x)
                f = lambda z: a * (1 + z) ** 3 + b * (1 + z) + c
                e2 = f(G) + rad * (1 + G) ** 4
                if e2.min() <= 0:
                    s.l[i, j] = -1e4
                    continue
                E = np.sqrt(e2)
                r = w(5 * np.log10((1 + n["z_hel"]) * np.interp(n["z_sn"], G, ct(1 / E, G, initial=0))) - m)
                r -= one * (one @ r)
                t, o = WB @ bao(E, H0), WB @ D
                if cmbp:
                    v = cmb(f, a + b if bare else a, H0)
                    t, o, k = np.r_[t, WC @ [0, v[1]]], np.r_[o, WC @ [OBS[0] - v[0], OBS[1]]], 0
                q = (t @ t) * u * u - 2 * (t @ o) * u + o @ o
                s.l[i, j] = -(r @ r + q.min()) / 2 + np.log(np.trapezoid(np.exp(-(q - q.min()) / 2), hh))

    def limit(s, prior="s0", extra=None, lo=0.5, hi=0.85, q=0.95):
        Sg = np.unique(np.r_[np.linspace(s.s[0], s.s[-1], 1601), np.geomspace(s.s[0], s.s[-1], 1201)])
        Ag = np.linspace(s.a[0], s.a[-1], 801)
        L = RectBivariateSpline(s.s, s.a, s.l + (0 if extra is None else -extra / 2))(Sg, Ag)
        J = 1 - Sg[:, None] ** 2
        o = 1 - s.rad - Ag[None] * J
        w = np.exp(L - L.max()) * J * {"s0": 1, "s0^2": Sg[:, None],
            "log s0": 1 / Sg[:, None]}[prior] * ((o > lo) & (o < hi))
        p = np.trapezoid(w, Ag, axis=1)
        k = ct(p, Sg, initial=0)
        return float(np.interp(q * k[-1], k, Sg))

    def growth(s, which, **k):
        return np.array([[c2(fs8(a, -a * x * x, 1 - s.rad - a * (1 - x * x), a if which == "alpha" else a
                        * (1 - x * x), rad=s.rad or OR, **k)) for a in s.a[::3]] for x in s.s])


def job(x):
    S = sample(False)
    name = x[0]
    if name == "SN+BAO":
        g = Grid(S)
    elif name == "mock":
        g = Grid(S, mock=0.30421)
    elif name == "CMB":
        g = Grid(S, cmbp=True, s0=np.linspace(0.001, 0.80, 65), al=np.linspace(0.284, 0.320, 22))
    else:
        g = Grid(S, cmbp=True, bare=True, s0=np.linspace(0.001, 0.20, 41), al=np.linspace(0.284, 0.320, 22))
    out = {p: g.limit(p) for p in ("s0", "s0^2", "log s0")}
    if name != "mock":
        for w in ("alpha", "Omega_m"):
            e = RectBivariateSpline(g.s, g.a[::3], g.growth(w))(g.s, g.a)
            out["with growth, %s clusters" % w] = {p: g.limit(p, e) for p in ("s0", "s0^2", "log s0")}
    return name, out


SIGN = [(n, k) for n in ("SN+BAO", "full file", "SN+BAO+CMB", "BAO+CMB") for k in ("no growth",
        "growth")] + [("SN+BAO", k) for k in ("distances given", "amplitude +2%", "amplitude -2%",
        "amplitude free")] + [("SN+BAO+CMB", "distances given"), ("BAO+CMB", "distances given")]


def sign(name, kind):
    """B of either sign, C and H0 r_d free, A in the shift parameter where the CMB priors are used, all of A clustering"""
    n, w, one = sample(name == "full file")
    D = n["bao"].value.values
    cm = "CMB" in name
    sn = name != "BAO+CMB"
    rad = OR if cm else 0.0
    am = {"amplitude +2%": 1.02, "amplitude -2%": 0.98}.get(kind, 1.0)
    fr = kind == "amplitude free"

    def g(b, c, h, x=1.0):
        a = 1 - b - c - rad
        v = fs8(a, b, c, a, amp=am * x * AMP)
        if kind != "distances given":
            return (v - OBSG) / SIG
        E = np.sqrt(a * (1 + G) ** 3 + b * (1 + G) + c)
        M = C0 / (h * H0) * np.interp(ZF, G, ct(1 / E, G, initial=0))
        H = C0 / (h * H0) / np.interp(ZF, G, E)
        out = []
        for i in range(6):
            p, q, r_, d, e, f = UP[i]
            k = np.array([r_, e]) @ np.linalg.inv([[p, q], [q, d]])
            out.append((v[i] - OBSG[i] - k @ (np.array([(ZF[i] * M[i] ** 2 * H[i]) ** (1 / 3), H[i] / M[i]])
                        - VEC[i, :2])) / np.sqrt(f - k @ [r_, e]))
        return np.array(out)

    def res(b, c, h, x=1.0):
        a = 1 - b - c - rad
        f = lambda z: a * (1 + z) ** 3 + b * (1 + z) + c
        e2 = f(G) + rad * (1 + G) ** 4
        if not (e2.min() > 0 and a > 0):
            return np.full(2000, 1e3)
        E = np.sqrt(e2)
        out = [WB @ (bao(E, h * H0) - D)]
        if sn:
            r = w(5 * np.log10((1 + n["z_hel"]) * np.interp(n["z_sn"], G, ct(1 / E, G, initial=0))) - n["m"])
            out.append(r - one * (one @ r))
        if cm:
            out.append(WC @ (cmb(f, a, h * H0) - OBS))
        if kind != "no growth":
            out.append(g(b, c, h, x))
        r = np.concatenate(out)
        return np.pad(r, (0, 2000 - len(r)))

    def low(B=None):
        t = min((least_squares((lambda p: res(*p)) if B is None else (lambda p: res(B, *p)),
                    ([b] if B is None else []) + [0.70 - b, 1.01] + ([1.0] if fr else []), x_scale=0.01,
                    xtol=1e-11, ftol=1e-11, gtol=1e-11) for b in ((0.0, 0.15) if B is None else (B,))),
            key=lambda t: t.cost)
        assert t.success and t.cost < 1e4
        q = list(t.x)
        return 2 * float(t.cost), (B if B is not None else float(q.pop(0))), *map(float, q)
    top, zero = low(), low(0.0)
    b = top[1]
    f = lambda v: low(v)[0] - top[0] - 1
    side = lambda d: float(brentq(f, *sorted((b, b + d)), xtol=1e-4))
    st = 0.15 if sn and not cm else 0.09
    return dict(B=b, lo=side(-st), hi=side(st), C=top[2], dchi2=top[0] - zero[0],
        sigma=float(np.sign(b) * np.sqrt(max(zero[0] - top[0], 0))),
        growth=float((g(b, *top[2:]) ** 2).sum()), growth_flat=float((g(0.0, *zero[2:]) ** 2).sum()),
        **({"amplitude": top[4]} if fr else {}))


if __name__ == "__main__":
    import time
    T0_ = time.time()
    rec = {"what": __doc__.split("\n")[0],
        "data": dict(z=ZF.tolist(), fsigma_s8=OBSG.tolist(), sigma=SIG.tolist(),
            fiducial_sigma_s8=SF.tolist(), fiducial_fsigma_s8=FS.tolist()),
        "fiducial": dict(Omega_m=FID_OM, amplitude_at_1000=AMP, sigma_s8=(AMP * fD[0]).tolist(),
            fsigma_s8=(AMP * fD[1]).tolist(), chi2=c2(AMP * fD[1]), today=float(AMP * d0))}
    print("fiducial: table over ours, sigma_s8", np.round(SF / (AMP * fD[0]) - 1, 4), "f sigma_s8",
        np.round(FS / (AMP * fD[1]) - 1, 4), "chi2 %.3f, table's %.3f" % (rec["fiducial"]["chi2"], c2(FS)))
    a = 0.302
    ref = {}
    rec["curves"] = {"A": a, "s0": [0.05, 0.1, 0.153, 0.2, 0.25, 0.3, 0.35, 0.4, 0.42, 0.43]}
    arms = {"main": {}, "amplitude +2%": dict(amp=1.02 * AMP), "amplitude -2%": dict(amp=0.98 * AMP),
        "sigma_s8 today held": dict(today=AMP * d0), "no radiation": dict(rad=0.0, amp=AMP0),
        "from z = 300": dict(z0=300.0)}

    def val(kind, x, cl):
        A_, B_ = a, -a * x * x
        C_ = 1 - OR - A_ - B_
        c = A_ if cl == "alpha" else A_ + B_
        if kind == "amplitude free":
            return free(fs8(A_, B_, C_, c))
        if kind == "distances given":
            return cond(fs8(A_, B_, C_, c), A_, B_, C_, 1.008 * H0)
        if kind == "from z = 300":
            y, now, _ = grow(A_, B_, C_, c, z0=300.0)
            r = grow(a, 0.0, 1 - OR - a, a)[0][0][5] / grow(a, 0.0, 1 - OR - a, a, z0=300.0)[0][0][5]
            return c2(y[1] * AMP * r)
        return c2(fs8(A_, B_, C_, c, **arms[kind]))
    for cl in ("alpha", "Omega_m"):
        for k in [*arms, "amplitude free", "distances given"]:
            f0 = val(k, 0.0, cl)
            rec["curves"].setdefault(cl, {})[k] = [val(k, x, cl) - f0 for x in rec["curves"]["s0"]]
            rec["curves"].setdefault("flat", {})[k] = f0
            print(f"{cl:8s} {k:22s} flat {f0:.2f} ", " ".join("%+.2f" % v for v in rec["curves"][cl][k]))
    v = AMP
    f = fs8(a, 0.0, 1 - OR - a, a)
    w = (f * f / SIG**2).sum()
    rec["amplitude"] = dict(best_over_planck=float((f * OBSG / SIG**2).sum() / w), error=float(w**-0.5))
    print("amplitude the growth data prefer, over Planck's:", rec["amplitude"])
    with multiprocessing.get_context("fork").Pool(2) as P:
        rec["limits"] = dict(P.map(job, [("SN+BAO",), ("mock",), ("CMB",), ("CMB bare",)], chunksize=1))
    print(json.dumps(rec["limits"], indent=1))
    rec["sign"] = {}
    with multiprocessing.get_context("fork").Pool(2) as P:
        for (name, kind), v in zip(SIGN, P.starmap(sign, SIGN, chunksize=1)):
            rec["sign"].setdefault(name, {})[kind] = v
            print(f"{name:18s} {kind:16s} B {v['B']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] C {v['C']:.3f} dchi2 {v['dchi2']:+.2f} sigma {v['sigma']:+.2f} growth {v['growth']:.2f} flat {v['growth_flat']:.2f}")
    S = sample(False)
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(lambda q: chi2(S, B=-q * 0.42**2, C=1 - q * (1 - 0.42**2))[0], bounds=(0.29, 0.33),
        method="bounded")
    rec["B_at_0.42"] = dict(A=float(r.x), B=float(-r.x * 0.42**2))
    print(rec["B_at_0.42"])
    F_ = json.loads((REC / "sign_by_data.json").read_text())["blocks"]
    assert all(abs(rec["sign"][k]["no growth"]["B"] - F_[v]["B"]) < 3e-4
        and abs(rec["sign"][k]["no growth"]["dchi2"] - F_[v]["dchi2"]) < 3e-3 for k,
        v in (("SN+BAO", "SN+BAO"), ("SN+BAO+CMB", "all, A in R"), ("BAO+CMB", "BAO+CMB, A in R")))
    old = json.loads((REC / "cmb_grid.json").read_text())
    assert abs(rec["limits"]["SN+BAO"]["s0"]
        - old["SN+BAO, Omega_L free"]["s0_95UL"]) < 2e-3 and abs(rec["limits"]["CMB"]["s0"]
        - old["bounds"]["alpha"]["free"]["s0_95UL"]) < 2e-3 and abs(rec["limits"]["CMB bare"]["s0"]
        - old["bounds"]["Omega_m"]["free"]["s0_95UL"]) < 1e-3
    (REC / "growth_fits.json").write_text(json.dumps(rec, indent=1) + "\n")
    print("seconds", round(time.time() - T0_))
