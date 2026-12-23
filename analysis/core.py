"""Shared pieces for the fits in this folder.

The history is E² = A(1+z)³ + B(1+z) + C with A + B + C = 1. Λcos is -A < B <= 0, with s0² = -B/A,
Ω_Λ = C and α = A; flat ΛCDM is B = 0.

Data blocks:
    B   the 13 DESI DR2 BAO distances
    S   the supernovae: the standard sample (zHD > 0.01, 1590) unless a function is told otherwise
    C   the CMB distance priors, (R, l_A), Chen, Huang & Wang 2019, base ΛCDM
The data, covariances and constants are the fit scripts' own, loaded from scripts/. M_B is always
minimized or integrated exactly.

Mock is a noise-free truth, fit() a template w(z) fitted to one, chi2() the free-sign fit to the data.
Scripts that import this module write to records/, or to the folder LCOS_ANALYSIS_OUT names.
"""
import json, multiprocessing, os, pathlib, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"

HERE = pathlib.Path(__file__).resolve().parent
repo = HERE.parent
REC = pathlib.Path(os.environ.get("LCOS_ANALYSIS_OUT") or HERE / "records").resolve()
REC.mkdir(parents=True, exist_ok=True)
os.environ.update(LCOS_SN_ZMIN="0.01", LCOS_SN_ZHEL="1", LCOS_OUT="standard_sample", MPLBACKEND="Agg")
os.chdir(repo / "scripts")
sys.path.insert(0, str(repo / "scripts"))
sys.argv = sys.argv[:1]
import numpy as np
from scipy.integrate import cumulative_trapezoid as ct
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares, brentq
import template_conditions as tc
import model_comparison as mc
N = mc.span_namespace("fit_cpl.py")[0]
FAC, LOW = N["cfac"]
ZH, ZS = N["z_hel"], N["z_sn"]
WB = np.linalg.cholesky(tc.CINV).T
K, ZB = tc.KIND, tc.Z
C0 = tc.C
G = np.linspace(0, 2.5, 4000)
LZ = np.linspace(0, np.log(1091.0), 6000)
ZC = np.exp(LZ) - 1
OR = 9.15e-5
RAT = 147.05 / 144.39
WC = np.linalg.cholesky(np.linalg.inv([[0.0046**2, 0.46 * 0.0046 * 0.09], [0.46 * 0.0046 * 0.09, 0.09**2]])).T
H0 = tc.H0RD
# M_B minimized exactly
wh = lambda r: solve_triangular(FAC, r, lower=LOW, trans=0 if LOW else 1, check_finite=False)
ONE = wh(np.ones(len(ZS)))
ONE /= np.linalg.norm(ONE)
# the dark energy density over its value today, for each template
DE = {
    "CPL": lambda z, w, a: (1 + z) ** (3 * (1 + w + a)) * np.exp(-3 * a * z / (1 + z)),
    "BA": lambda z, w, a: (1 + z) ** (3 * (1 + w)) * (1 + z * z) ** (1.5 * a),
    "JBP": lambda z, w, a: (1 + z) ** (3 * (1 + w)) * np.exp(1.5 * a * (z / (1 + z)) ** 2),
}

FZ = {"CPL": lambda z: z / (1 + z), "BA": lambda z: z * (1 + z) / (1 + z * z),
    "JBP": lambda z: z / (1 + z) ** 2}


# supernovae: a fit's residual is 5 log10 of a ratio of distances, smooth in z, so 60 knots in ln z carry it; the whitened 1590-point sum becomes a 60 x 60 one
from scipy.interpolate import CubicSpline
KN = np.exp(np.linspace(np.log(ZS.min() * 0.999), np.log(ZS.max() * 1.001), 60))
PM = wh(CubicSpline(np.log(KN), np.eye(60))(np.log(ZS)))
PM -= np.outer(ONE, ONE @ PM)
RQ = np.linalg.qr(PM, mode="r")


def muk(E):
    return 5 * np.log10(CubicSpline(G, ct(1 / E, G, initial=0))(KN))


def bao(E, h):
    I = ct(1 / E, G, initial=0)
    M, H = C0 / h * np.interp(ZB, G, I), C0 / h / np.interp(ZB, G, E)
    return np.where(K == "DV_rd", (ZB * M**2 * H) ** (1 / 3), np.where(K == "DM_rd", M, H))


def mu(E):
    I = ct(1 / E, G, initial=0)
    return 5 * np.log10((1 + ZH) * np.interp(ZS, G, I))


def cmb(E2, om, h):
    I = np.trapezoid(np.exp(LZ) / np.sqrt(E2(ZC) + OR * (1 + ZC) ** 4), LZ)
    return np.array([np.sqrt(om) * I, np.pi * C0 * RAT / h * I])


class Mock:
    """the truth: A, B, C with A + B + C = 1; rom is the matter coefficient that enters R"""
    def __init__(s, A, B, C, h=H0, rom=None):
        s.A, s.B, s.C, s.h = A, B, C, h
        s.E2 = lambda z: A * (1 + z) ** 3 + B * (1 + z) + C
        e = np.sqrt(s.E2(G))
        s.bao, s.muk, s.e = bao(e, h), muk(e), e
        s.cmb = cmb(s.E2, rom if rom else A, h)


def fit(m, t="CPL", use="B", om=None, h=None, prior=None, w0=None):
    """noise-free fit; om, h, w0: held at that value, or free if None; prior = (centre, width) on Om. Returns Om, w0, wa, h, chi2"""
    def full(p):
        q = list(p)
        return (om if om is not None else q.pop(0)), (w0 if w0 is not None else q.pop(0)), q.pop(0), (h
            if h is not None else q.pop(0) * H0)

    def res(p):
        o, w, a, hh = full(p)
        d = DE[t]
        E = np.sqrt(np.maximum(o * (1 + G) ** 3 + (1 - o) * d(G, w, a), 1e-12))
        r = []
        if "B" in use:
            r.append(WB @ (bao(E, hh) - m.bao))
        if "S" in use:
            r.append(RQ @ (muk(E) - m.muk))
        if "C" in use:
            r.append(WC @ (cmb(lambda z: o * (1 + z) ** 3 + (1 - o) * d(z, w, a), o, hh) - m.cmb))
        if prior:
            r.append([(o - prior[0]) / prior[1]])
        return np.concatenate(r)
    best = None
    for o, w, a in ((m.A, -1.0, 0.0), (1 - m.C, -1.02 if m.B < 0 else -0.98, 0.2 if m.B < 0 else -0.2),
        (1 - m.C, -0.9, -0.3)):
        x = ([o] if om is None else []) + ([w] if w0 is None else []) + [a] + ([1.0] if h is None else [])
        s = ([0.01] if om is None else []) + ([0.02] if w0 is None else []) + [0.1] + ([0.01] if h is None
            else [])
        lo = ([0.01] if om is None else []) + ([-4] if w0 is None else []) + [-8] + ([0.5] if h is None
            else [])
        hi = ([0.99] if om is None else []) + ([2] if w0 is None else []) + [8 if "C" not in use
            else 0.9] + ([2.0] if h is None else [])
        r = least_squares(res, x, bounds=(lo, hi), x_scale=s, xtol=1e-13, ftol=1e-13, gtol=1e-13)
        if best is None or r.cost < best.cost:
            best = r
    return (*map(float, full(best.x)), 2 * float(best.cost))


def cross(t, w, a, top=2.33):
    z = np.linspace(0, top, 2331)
    y = w + 1 + a * FZ[t](z)
    k = np.nonzero(y[1:] * y[:-1] < 0)[0]
    return [round(float(z[i] + (z[i + 1] - z[i]) * y[i] / (y[i] - y[i + 1])), 3) for i in k]


S0, OM, T3 = 0.153, 0.315, ("CPL", "BA", "JBP")
A = OM / (1 - S0**2)


def sample(full):
    keep = os.environ["LCOS_SN_ZMIN"]
    os.environ["LCOS_SN_ZMIN"] = "" if full else "0.01"
    try:
        n = mc.span_namespace("fit_cpl.py")[0]
    finally:
        os.environ["LCOS_SN_ZMIN"] = keep
    F, low = n["cfac"]
    w = lambda r: solve_triangular(F, r, lower=low, trans=0 if low else 1, check_finite=False)
    one = w(np.ones(len(n["m"])))
    return n, w, one / np.linalg.norm(one)


def chi2(S, B=None, C=None, w=-1.0):
    """(chi2, B, C) with B and C each held or, if None, fitted; dark energy C (1+z)^(3(1+w)) beside A (1+z)^3 + B (1+z)"""
    n, wh_, one = S
    D = n["bao"].value.values

    def r(p):
        q = list(p)
        b = B if B is not None else q.pop(0)
        c = C if C is not None else q.pop(0)
        h = q.pop(0) * H0
        e2 = (1 - b - c) * (1 + G) ** 3 + b * (1 + G) + c * (1 + G) ** (3 * (1 + w))
        if not e2.min() > 0:
            return np.full(len(n["m"]) + 13, 1e3)
        E = np.sqrt(e2)
        I = ct(1 / E, G, initial=0)
        x = wh_(5 * np.log10((1 + n["z_hel"]) * np.interp(n["z_sn"], G, I)) - n["m"])
        return np.concatenate([WB @ (bao(E, h) - D), x - one * (one @ x)])
    best = min((least_squares(r, ([b0] if B is None else []) + ([c0] if C is None else []) + [1.01],
                xtol=1e-12, ftol=1e-12, gtol=1e-12) for b0 in ((0.0, 0.2) if B is None else (0,)) for c0
            in ((0.69, 0.5) if C is None else (0,))), key=lambda s: s.cost)
    q = list(best.x)
    b = B if B is not None else float(q.pop(0))
    return 2 * float(best.cost), b, C if C is not None else float(q.pop(0))
