"""The shift parameter's coefficient in Λcos with CMB distance priors: what α in place of the bare Ω_m changes.

Data: the standard sample, DESI DR2 BAO, and Chen, Huang & Wang's priors. The χ² terms are
fit_lcos_cmb.py's own, loaded above its sampler line; --bare_R gives v2.1.0's form.

1. Limits without a chain. SN χ² is quadratic in M_B, and the BAO and CMB χ² are quadratic in
   u = 1/H0rd, so three evaluations a node give each. M_B integrates out exactly, H0rd on a grid, and s0
   and Ω_Λ on a grid in (s0, α) with dΩ_Λ = (1 - s0²) dα. The prior is the fits': flat in s0, Ω_Λ, H0rd
   and M_B, with Ω_Λ inside (0.5, 0.85), enforced on a fine splined grid. Repeated on every second node,
   and with the free fit's prior flat in log s0 and in s0². The SN+BAO limit with Ω_Λ free comes from the
   same steps without the CMB term.
2. Minima, by model_comparison.py's minimum(), at both calibrations of the priors.
3. Mixing. The same nodes, splined, give a fast copy of the free fit's posterior (α form). emcee runs on
   it with the script's 32 walkers and starts, stepping in Ω_Λ and in α, long enough to measure τ.
4. The template at the free limit: template_conditions.py's free SN+BAO CPL fit to the noise-free mock at
   s0 = 0.3965 and Ω_Λ = 0.746, on the constant-α curve.

usage: python -B cmb_grid.py         Writes records/cmb_grid.json (a few minutes, two processes).
"""
import hashlib, json, os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"

from multiprocessing import get_context
import numpy as np
from scipy.integrate import cumulative_trapezoid as ct
from scipy.interpolate import RectBivariateSpline

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RECORDS = os.path.abspath(os.environ.get("LCOS_ANALYSIS_OUT") or os.path.join(HERE, "records"))
OUT = os.path.join(RECORDS, "cmb_grid.json")
SCR = os.path.join(ROOT, "scripts")
sys.path.insert(0, SCR)
for k in [k for k in os.environ if k.startswith("LCOS_") and k != "LCOS_ANALYSIS_OUT"]:
    os.environ.pop(k)

os.environ["LCOS_SN_ZMIN"], os.environ["LCOS_SN_ZHEL"] = "0.01", "1"
import model_comparison as mc

OR = 9.15e-5
M0, H0 = -19.36, 10080.0
CAL = {"base LCDM": (1.7502, 0.0046, 301.47, 0.09, 0.46),
    "LCDM+Omega_k": (1.7429, 0.0051, 301.409, 0.091, 0.54)}

GRID = {"alpha": (np.linspace(0.001, 0.80, 113), np.linspace(0.284, 0.320, 25)),
    "Omega_m": (np.linspace(0.001, 0.20, 57), np.linspace(0.284, 0.320, 25)),
    "SN+BAO": (np.linspace(0.001, 0.85, 86), np.linspace(0.258, 0.350, 31))}

OL_PRIOR = (0.5, 0.85)
FIXED = np.linspace(0.001, 0.25, 125)


def load(bare):
    ns = mc.span_namespace("fit_lcos_cmb.py")[0]
    ns["args"].bare_R = bare
    return ns


def setcal(ns, c):
    R, a, l, b, r = CAL[c]
    ns.update(R_obs=R, lA_obs=l, CMB_ICOV=np.linalg.inv([[a * a, r * a * b], [r * a * b, b * b]]))


def node(ns, s, o):
    """SN χ² = c0 dM² + c1 dM + c2; BAO and CMB χ² each d0 du² + d1 du + d2; dM = M_B - M0, du = H0/H0rd - 1."""
    M, U = np.array([-0.04, 0.0, 0.04]), np.array([-0.03, 0.0, 0.03])
    return [*np.polyfit(M, [ns["sn_chi2"](s, o, M0 + m) for m in M], 2),
        *np.polyfit(U, [ns["bao_chi2"](s, o, H0 / (1 + x)) for x in U], 2),
        *np.polyfit(U, [ns["cmb_chi2"](s, o, H0 / (1 + x)) for x in U], 2)]


def work(task):
    coef, what, i, n = task
    ns = load(coef == "Omega_m")
    if what == "fixed":
        return [node(ns, s, 0.685) for s in FIXED[i::n]]
    s_, a_ = GRID[coef]
    return [[node(ns, s, 1 - OR - a * (1 - s * s)) for a in a_] for s in s_[i::n]]


def gather(pool, coef, what, n=4):
    parts = pool.map(work, [(coef, what, i, n) for i in range(n)])
    m = len(FIXED) if what == "fixed" else len(GRID[coef][0])
    full = [None] * m
    for i, p in enumerate(parts):
        full[i::n] = p
    return np.array(full)


def join(n, cmb=True):
    """The six coefficients: SN, and BAO with or without CMB."""
    return np.concatenate([n[..., :3], n[..., 3:6] + (n[..., 6:] if cmb else 0)], axis=-1)


def lnp(c):
    """ln of the likelihood integrated over M_B (exactly) and H0rd (grid), up to a constant."""
    h = np.linspace(9500, 10700, 1201)
    x = H0 / h - 1
    sn = c[..., 2] - c[..., 1]**2 / (4 * c[..., 0]) + np.log(c[..., 0])
    q = c[..., 3, None] * x**2 + c[..., 4, None] * x + c[..., 5, None]
    m = q.min(-1)
    return -(sn + m) / 2 + np.log(np.trapezoid(np.exp(-(q - m[..., None]) / 2), h, axis=-1))


def quant(x, p, f):
    c = ct(p, x, initial=0)
    return float(np.interp(f * c[-1], c, x))


def summary_fixed(l, x):
    p = np.exp(l - l.max())
    return {"s0_95UL": quant(x, p, 0.95), "s0_median": quant(x, p, 0.5), "edge": float(p[-1])}


def summary_free(l, s, a, prior="s0", support=True):
    S = np.unique(np.concatenate([np.linspace(s[0], s[-1], 2401), np.geomspace(s[0], s[-1], 1201)]))
    A = np.linspace(a[0], a[-1], 1201)
    L = RectBivariateSpline(s, a, l)(S, A)
    p = np.exp(L - L.max())
    J = 1 - S[:, None]**2
    o = 1 - OR - A[None, :] * J
    in_ = (o > OL_PRIOR[0]) & (o < OL_PRIOR[1])
    w = p * J * {"s0": 1, "log s0": 1 / S[:, None], "s0^2": S[:, None]}[prior]
    out_ = w * ~in_
    if support:
        w = w * in_
    ps, pa = np.trapezoid(w, A, axis=1), np.trapezoid(w, S, axis=0)
    v = w * np.gradient(S)[:, None]
    k = np.argsort(o.ravel())
    W = np.cumsum(v.ravel()[k])
    W /= W[-1]
    return {"s0_95UL": quant(S, ps, 0.95), "s0_median": quant(S, ps, 0.5),
        "alpha_16_50_84": [quant(A, pa, f) for f in (0.16, 0.5, 0.84)],
        "Omega_L_16_50_84": [float(np.interp(f, W, o.ravel()[k])) for f in (0.16, 0.5, 0.84)],
        "edge_s0": float(ps[-1] / ps.max()), "edge_alpha": float(max(pa[0], pa[-1]) / pa.max()),
        "weight_outside_Omega_L_prior": float(np.trapezoid(np.trapezoid(out_, A, axis=1), S)
            / np.trapezoid(np.trapezoid(p * J * {"s0": 1, "log s0": 1 / S[:, None],
                    "s0^2": S[:, None]}[prior], A, axis=1), S))}


def template():
    """template_conditions.py's free SN+BAO fit on the constant-α curve, at the free bound."""
    import contextlib, io
    import template_conditions as tc
    s0, ol = 0.3965, 0.746
    tc.OL, tc.OM = ol, 1 - ol
    span = mc.span_namespace

    def at(script):
        r = span(script)
        if script == "fit_lcos.py":
            r[0].update({k: ol for k, v in list(r[0].items()) if isinstance(v, float) and v == 0.685})
        return r
    mc.span_namespace = at
    with contextlib.redirect_stdout(io.StringIO()):
        c = tc.sn_bao_rows([s0])[0]
    return {"s0": s0, "Omega_L": ol, "alpha": (1 - ol) / (1 - s0**2),
        **{k: float(c[k]) for k in ("fit_Om", "fit_w0", "fit_wa", "chi2")},
        "crosses": bool(np.isfinite(c["crossing_z"]))}


def minima(coef):
    ns = load(coef == "Omega_m")
    f = lambda s, o, h, m: ns["sn_chi2"](s, o, m) + ns["bao_chi2"](s, o, h) + ns["cmb_chi2"](s, o, h)
    out = {}
    for c in CAL:
        setcal(ns, c)
        r = mc.minimum(lambda x: f(*x) if 0.001 <= x[0] < 0.99 and 0.5 < x[1] < 0.85 else 1e9,
            [[0.002, 0.697, H0, M0], [0.15, 0.704, H0, M0]])
        q = mc.minimum(lambda x: f(x[0], 0.685, x[1], x[2]) if 0.001 <= x[0] < 0.99 else 1e9,
            [[0.002, 9920, M0], [0.05, 9920, M0]])
        out[c] = {"free": {"chi2": float(r.fun), "s0": float(r.x[0]), "Omega_L": float(r.x[1])},
            "fixed_0.685": {"chi2": float(q.fun), "s0": float(q.x[0])}}
    return out


def mixing(c, s, a, in_alpha, nsteps=150000):
    import emcee
    sp = [RectBivariateSpline(s, a, c[..., i]) for i in range(6)]

    def lp(T):
        s0, x, h, m = T.T
        ok = (s0 > 0.001) & (s0 < s[-1]) & (h > 8000) & (h < 12000) & (m > -20) & (m < -18)
        J = 1 - np.where(ok, s0, 0.1)**2
        al = x if in_alpha else (1 - OR - x) / J
        o = 1 - OR - al * J
        ok = ok & (al > a[0]) & (al < a[-1]) & (o > 0.5) & (o < 0.85)
        s_, a_ = np.where(ok, s0, 0.1), np.where(ok, al, 0.3)
        u, d = H0 / h - 1, m - M0
        k = [f.ev(s_, a_) for f in sp]
        v = -0.5 * (k[0] * d * d + k[1] * d + k[2] + k[3] * u * u + k[4] * u + k[5]) + (np.log(J) if in_alpha
            else 0)
        return np.where(ok, v, -np.inf)

    np.random.seed(5)
    p0 = np.array([0.1, 0.7, 10000, -19.3]) + np.array([1e-2, 5e-3, 50, 1e-2]) * np.random.randn(32, 4)
    if in_alpha:
        p0[:, 1] = (1 - OR - p0[:, 1]) / (1 - p0[:, 0]**2)
    e = emcee.EnsembleSampler(32, 4, lp, vectorize=True)
    e.run_mcmc(p0, nsteps)
    q = e.get_chain()[nsteps // 5:].copy()
    if in_alpha:
        q[..., 1] = 1 - OR - q[..., 1] * (1 - q[..., 0]**2)
    tau = emcee.autocorr.integrated_time(q, c=5, tol=0)
    return {"steps": nsteps, "tau_s0_OmegaL_H0rd_MB": [float(t) for t in tau],
        "s0_95UL": float(np.percentile(q[..., 0], 95)), "acceptance": float(e.acceptance_fraction.mean())}


def job(x):
    return x[0](*x[1:])


if __name__ == "__main__":
    res = {"what": __doc__.strip().splitlines()[0],
        "script_sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
        "scripts_sha256": {f: hashlib.sha256(open(os.path.join(ROOT, f), "rb").read()).hexdigest() for f
            in ("scripts/fit_lcos_cmb.py", "scripts/model_comparison.py", "scripts/sample.py",
                "scripts/template_conditions.py")}, "bounds": {}, "minima": {}, "mixing": {}}
    with get_context("spawn").Pool(2) as pool:
        nodes = {}
        for coef in ("alpha", "Omega_m"):
            s, a = GRID[coef]
            fx, fr = join(gather(pool, coef, "fixed")), join(gather(pool, coef, "free"))
            nodes[coef] = fr
            res["bounds"][coef] = {"fixed_0.685": summary_fixed(lnp(fx), FIXED),
                "free": summary_free(lnp(fr), s, a),
                "half_grid": {"fixed_0.685": summary_fixed(lnp(fx[::2]), FIXED[::2])["s0_95UL"],
                    "free": summary_free(lnp(fr[::2, ::2]), s[::2], a[::2])["s0_95UL"]}}
            print(coef, json.dumps(res["bounds"][coef], indent=1), flush=True)
        s, a = GRID["alpha"]
        l = lnp(nodes["alpha"])
        res["free_bound_by_prior"] = {q: summary_free(l, s, a, q)["s0_95UL"] for q in ("s0", "log s0",
                "s0^2")}
        res["free_bound_without_the_Omega_L_edges"] = summary_free(l, s, a, support=False)["s0_95UL"]
        t, b = GRID["SN+BAO"]
        l = lnp(join(gather(pool, "SN+BAO", "free"), cmb=False))
        res["SN+BAO, Omega_L free"] = {**summary_free(l, t, b),
            "half_grid": summary_free(l[::2, ::2], t[::2], b[::2])["s0_95UL"]}
        print(json.dumps({k: res[k] for k in list(res)[-3:]}, indent=1), flush=True)
        s, a = GRID["alpha"]
        r = pool.map(job, [(minima, "alpha"), (minima, "Omega_m"), (mixing, nodes["alpha"], s, a, False),
                (mixing, nodes["alpha"], s, a, True), (template,)], chunksize=1)
    res["minima"] = {"alpha": r[0], "Omega_m": r[1]}
    res["mixing"] = {"stepping in Omega_L": r[2], "stepping in alpha": r[3]}
    res["template_at_the_free_bound"] = r[4]
    print(json.dumps(res["minima"], indent=1), json.dumps(res["mixing"], indent=1),
        json.dumps(r[4], indent=1))
    os.makedirs(RECORDS, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
