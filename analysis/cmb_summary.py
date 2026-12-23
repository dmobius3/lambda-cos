"""Does the choice of CMB summary move the (1+z) coefficient?

Fontanet et al. compress the CMB to (θ*, ω_b, matter density), not (R, l_A), and find a larger B for supernovae with
the CMB. Here the same data are fitted with that summary: DESI DR2's published mean and covariance for
(θ*, ω_b, ω_bc), arXiv:2503.14738, Eqs. 35 and 36.

r* is the sound-horizon integral to Hu and Sugiyama's z*, and r_d DESI's Eq. 2. Free: B, C, H0, ω_b, ω_bc, M_B. The
(1+z)³ coefficient is the matter density.
    nu      ω_m = ω_bc + 0.06/93.14 of massive neutrinos, which is what the prior means.
    no_nu   ω_bc read as all of the matter.
Each row: the best fit, the profile's interval at χ²_min + 1, and the posterior median and 68% limits under Fontanet
et al.'s flat priors on H0, Ω_cdm, Ω_b and B (their Table 2), from a Metropolis chain with a fixed seed.

usage: python -B -u cmb_summary.py   Writes records/cmb_summary.json (a minute or two). Needs sign_by_data.json.
"""
from core import *
CL = 299792.458
COLD = json.loads((REC / "sign_by_data.json").read_text())["blocks"]
MU = np.array([0.01041, 0.02223, 0.14208])
COV = 1e-9 * np.array([[0.006621, 0.12444, -1.1929], [0.12444, 21.344, -94.001], [-1.1929, -94.001, 1488.4]])
WE = np.linalg.cholesky(np.linalg.inv(COV)).T
# photons; with massless neutrinos: omega_r
OG = 2.4728e-5
ORAD = OG * (1 + 0.22710732 * 3.046)


def zstar(b, m):
    g1 = 0.0783 * b**-0.238 / (1 + 39.5 * b**0.763)
    g2 = 0.560 / (1 + 21.1 * b**1.81)
    return 1048 * (1 + 0.00124 * b**-0.738) * (1 + g1 * m**g2)


def rstar(b, m):
    # c_s da/(a^2 H), a dx = da
    zs = zstar(b, m)
    x = np.linspace(np.log(1e-9), -np.log1p(zs), 3000)
    a = np.exp(x)
    cs = 1 / np.sqrt(3 * (1 + 0.75 * b / OG * a))
    return CL / 100 * np.trapezoid(cs / np.sqrt(m / a + ORAD / a**2 ) , x)


def rd(b, bc):
    return 147.05 * (b / 0.02236) ** -0.13 * (bc / 0.1432) ** -0.23


def build(S, use, nu):
    n, w, one = S
    D = n["bao"].value.values

    def r(b, h, ob, obc):  # h in units of 100 km/s/Mpc
        m = obc + (0.06 / 93.14 if nu else 0)
        A = m / h**2
        rad = ORAD / h**2
        c = 1 - A - b - rad
        e2 = A * (1 + G) ** 3 + b * (1 + G) + c + rad * (1 + G) ** 4
        if not (e2.min() > 0 and 0.5 < h < 1):
            return None
        zs = zstar(ob, m)
        lz = LZ / LZ[-1] * np.log1p(zs)
        z = np.exp(lz) - 1
        f = A * (1 + z) ** 3 + b * (1 + z) + c + rad * (1 + z) ** 4
        dm = CL / (100 * h) * np.trapezoid((1 + z) / np.sqrt(f), lz)
        E = np.sqrt(e2)
        out = [WE @ (np.array([rstar(ob, m) / dm, ob, obc]) - MU)]
        if "B" in use:
            out.append(WB @ (bao(E, 100 * h * rd(ob, obc)) - D))
        if "S" in use:
            x = w(5 * np.log10((1 + n["z_hel"]) * np.interp(n["z_sn"], G, ct(1 / E, G, initial=0))) - n["m"])
            out.append(x - one * (one @ x))
        return np.concatenate(out)
    return r


def row(S, use, nu, n=30000):
    r = build(S, use, nu)
    size = len(r(0.0, 0.68, 0.02223, 0.142))
    big = np.full(size, 1e3)
    sc = np.array([0.05, 0.005, 1.5e-4, 1.2e-3])

    def low(B=None):
        g = (lambda p: (lambda x: big if x is None else x)(r(*p))) if B is None else (lambda p: (lambda x: big
                if x is None else x)(r(B, *p)))
        s = min((least_squares(g, ([b0] if B is None else []) + [h0, 0.02223, 0.142], x_scale=sc if B is None
                    else sc[1:], xtol=1e-12, ftol=1e-12, gtol=1e-12) for b0,
                h0 in ((0.0, 0.68), (0.1, 0.67))), key=lambda s: s.cost)
        assert s.cost < 1e4
        return s
    s = low()
    top = 2 * s.cost
    b = float(s.x[0])
    f = lambda v: 2 * low(v).cost - top - 1
    flat = 2 * low(0.0).cost
    C = np.linalg.inv(s.jac.T @ s.jac)
    sb = np.sqrt(C[0, 0])
    lo, hi = brentq(f, b - 3 * sb, b, xtol=1e-5), brentq(f, b, b + 3 * sb, xtol=1e-5)
    # posterior by chain on a fast chi^2: the supernovae enter through 60 knots (RQ), exact to 1e-3
    n_, w, one = S
    q = build(S, use.replace("S", ""), nu)
    dm_ = n_["m"]
    E = lambda b_, h, ob, obc: (lambda m: np.sqrt(m / h**2 * (1 + G) ** 3 + b_ * (1 + G) + 1 - m / h**2 - b_
            - ORAD / h**2 + ORAD / h**2 * (1 + G) ** 4))(obc + (0.06 / 93.14 if nu else 0))
    eb = E(*s.x)
    mb = muk(eb)
    xb = w(mu(eb) - dm_)
    xb -= one * (one @ xb)
    lin = 2 * PM.T @ xb
    c0 = float(xb @ xb)

    def chi(p):
        h, oc, ob, b_ = p
        if not (0.6 < h < 0.9 and 0.1 < oc < 0.5 and 0.02 < ob < 0.06 and abs(b_) < 0.5):
            return np.inf
        x = q(b_, h, ob * h * h, (oc + ob) * h * h)
        if x is None:
            return np.inf
        d = muk(E(b_, h, ob * h * h, (oc + ob) * h * h)) - mb
        y = RQ @ d
        return float(x @ x) + (c0 + lin @ d + y @ y if "S" in use else 0)
    h, ob, obc = s.x[1:]
    x0 = np.array([h, (obc - ob) / h**2, ob / h**2, b])
    assert abs(chi(x0) - top) < 0.02, (chi(x0), top)
    J = np.array([[0, 1, 0, 0], [0, -2 * (obc - ob) / h**3, -1 / h**2, 1 / h**2],
            [0, -2 * ob / h**3, 1 / h**2, 0], [1, 0, 0, 0]])
    L = np.linalg.cholesky(J @ C @ J.T + 1e-16 * np.eye(4)) * 1.1
    rng = np.random.default_rng(7)
    x, cx = x0, chi(x0)
    ch = []
    acc = 0
    for i in range(n):
        y = x + L @ rng.standard_normal(4)
        cy = chi(y)
        if np.log(rng.random()) < (cx - cy) / 2:
            x, cx = y, cy
            acc += 1
        ch.append(x[3])
    ch = np.array(ch[n // 10:])
    h1, h2 = (np.median(v) for v in np.array_split(ch, 2))
    a, m_, c = np.percentile(ch, [15.865, 50, 84.135])
    return dict(B=b, lo=lo, hi=hi, sigma=float(np.sign(b) * np.sqrt(max(flat - top, 0))), chi2=top,
        h=float(h), Om_bc=float(obc / h**2),
        posterior=dict(median=float(m_), minus=float(m_ - a), plus=float(c - m_),
            halves=[float(h1), float(h2)], accept=acc / n))


def job(j):
    return row(S, *j)


if __name__ == "__main__":
    print("r_* at the prior's mean", round(rstar(0.02223, 0.14208 + 0.06 / 93.14), 3), "z_*",
        round(zstar(0.02223, 0.1427), 2), "r_d", round(rd(0.02223, 0.14208), 3), flush=True)
    S = sample(False)
    theirs = {"SC": (0.107, 0.065, 0.063), "BC": (-0.020, 0.049, 0.049), "SBC": (0.033, 0.039, 0.039)}
    ours = {"SC": "SN+CMB, A in R", "BC": "BAO+CMB, A in R", "SBC": "all, A in R"}
    jobs = [(u, nu) for u in ("SC", "BC", "SBC") for nu in (True, False)]
    with multiprocessing.get_context("fork").Pool(2) as P:
        res = P.map(job, jobs, chunksize=1)
    rec = {"what": __doc__.split("\n")[0], "prior": dict(mean=MU.tolist(), cov=COV.tolist()), "rows": {}}
    for (u, nu), x in zip(jobs, res):
        rec["rows"][f"{u} {'nu' if nu else 'no_nu'}"] = x
        o = COLD[ours[u]]
        p = x["posterior"]
        print(f"{u:4s}{'nu' if nu else 'no_nu':6s} best {x['B']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}] {x['sigma']:+.2f} sigma | posterior {p['median']:+.4f} -{p['minus']:.4f} +{p['plus']:.4f} (halves {p['halves'][0]:+.3f} {p['halves'][1]:+.3f}, acc {p['accept']:.2f}) | R and l_A {o['B']:+.4f} | Fontanet {theirs[u]} | h {x['h']:.4f} Om {x['Om_bc']:.4f}",
            flush=True)
    (REC / "cmb_summary.json").write_text(json.dumps(rec, indent=1) + "\n")
