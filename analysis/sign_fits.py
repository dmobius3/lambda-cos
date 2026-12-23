"""The sign of the (1+z) coefficient, and the integer clocks with Ω_Λ free.

1. E² = A(1+z)³ + B(1+z) + C with A + B + C = 1 is Λcos when -A < B <= 0, with s0² = -B/A and Ω_Λ = C.
   Here B may take either sign. Fitted to the standard sample, to the full supernova file, and to the
   standard sample with the CMB distance priors, R built from A or from A + B (the bare Ω_m), radiation
   included. Least squares on whitened residuals from three starts. The likelihoods are the fit scripts'
   own: each must give the same χ² at the minimum, and flat ΛCDM's recorded one at B = 0. The interval is
   the profile's, at χ²_min + 1. On the allowed side, B < 0, the profile must rise from B = 0. Each
   minimum is split into its supernova, BAO and CMB terms.
2. The clocks n = 0, -1, +1 and -1/2 of fit_clock_exponents.py on the standard sample with s0 and Ω_Λ
   both free, from nine starts.
3. compute_rsd_chi2.py's growth χ² with α as the clustering density in place of Ω_m = 1 - Ω_Λ. This
   holds σ_8 fixed today, as that script does; growth_fits.py sets the amplitude early, where it matters.

This script does not use core.py: the two solve the same fits separately, and sign_by_data.py checks
that they agree.

usage: python -B sign_fits.py        Writes records/sign_fits.json (about a minute).
"""
import json, os, pathlib, sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"

HERE = pathlib.Path(__file__).resolve().parent
repo, out = HERE.parent, pathlib.Path(os.environ.get("LCOS_ANALYSIS_OUT") or HERE / "records").resolve()
os.environ.update(LCOS_SN_ZMIN="0.01", LCOS_SN_ZHEL="1", LCOS_OUT="standard_sample", MPLBACKEND="Agg")
os.chdir(repo / "scripts")
sys.path.insert(0, str(repo / "scripts"))
sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.linalg import solve_triangular
from scipy.optimize import brentq, least_squares
import growth, model_comparison as mc

RES = repo / "results/standard_sample"
load = lambda f: json.loads((RES / f).read_text(encoding="utf-8"))


def cpl_namespace(sample):
    """fit_cpl.py's data and likelihood on one of model_comparison.py's samples"""
    keep = os.environ["LCOS_SN_ZMIN"]
    os.environ["LCOS_SN_ZMIN"] = mc.SAMPLES[sample]["LCOS_SN_ZMIN"] or ""
    try:
        return mc.span_namespace("fit_cpl.py")[0]
    finally:
        os.environ["LCOS_SN_ZMIN"] = keep


NS = {k: cpl_namespace(k) for k in ("z001_zHEL", "full_zHEL")}
N, Q = NS["z001_zHEL"], mc.span_namespace("fit_lcos_cmb.py")[0]
FAC, LOW = N["cfac"]
BARE = False
WB = np.linalg.cholesky(N["Cbao_inv"]).T
WC = np.linalg.cholesky(Q["CMB_ICOV"]).T
g, c, KIND, ZB, OBS = N["zgrid"], N["c"], N["bao"].observable.values, N["bao"].z_eff.values, N["bao"].value.values
xh, UNIT = np.linspace(0, np.log1p(Q["z_star"]), 6000), np.array([1, 1, 1e4, 1.0])


def res(v, cmb):
    A, B, h, M = v
    Or = Q["Omega_r"] if cmb else 0.0
    C = 1 - A - B - Or
    return resid(lambda z: A * (1 + z) ** 3 + B * (1 + z) + C + Or * (1 + z) ** 4, A, h, M, cmb,
        A + B if BARE else A)


def resid(e2, A, h, M, cmb=False, pre=None):
    """whitened residuals of any E^2 against the sample, and against the CMB priors with R's prefactor pre"""
    if not e2(g).min() > 0:
        return np.full(len(N["m"]) + 13 + 2 * cmb, 1e3)
    E = np.sqrt(e2(g))
    I = cumulative_trapezoid(1 / E, g, initial=0)
    sn = N["m"] - M - 5 * np.log10((1 + N["z_hel"]) * (c / 70) * np.interp(N["z_sn"], g, I)) - 25
    DM, DH = c / h * np.interp(ZB, g, I), c / h / np.interp(ZB, g, E)
    pred = np.where(KIND == "DV_rd", (ZB * DM ** 2 * DH) ** (1 / 3), np.where(KIND == "DM_rd", DM, DH))
    r = [solve_triangular(FAC, sn, lower=LOW, trans=0 if LOW else 1, check_finite=False), WB @ (pred - OBS)]
    if cmb:
        z = np.expm1(xh)
        D = np.trapezoid(np.exp(xh) / np.sqrt(e2(z)), xh) if hasattr(np,
            "trapezoid") else np.trapz(np.exp(xh) / np.sqrt(e2(z)), xh)
        r.append(WC @ np.array([np.sqrt(pre) * D - Q["R_obs"], np.pi * c / h * Q["R_DRAG_OVER_R_STAR"] * D
                    - Q["lA_obs"]]))
    return np.concatenate(r)


def fit(cmb, B=None):
    f = (lambda y: res(y * UNIT, cmb)) if B is None else (lambda y: res(np.array([y[0], B, y[1] * 1e4, y[2]]),
            cmb))
    fits = [least_squares(f, x if B is None else [x[0], *x[2:]], xtol=1e-14, ftol=1e-14,
            gtol=1e-14) for x in ([0.30, 0.0, 1.0, -19.36], [0.33, -0.05, 1.0, -19.36],
            [0.27, 0.1, 1.0, -19.36])]
    b = min(fits, key=lambda r: r.cost)
    assert max(r.cost for r in fits) - b.cost < 1e-7
    return 2 * b.cost, (b.x * UNIT if B is None else np.array([b.x[0], B, b.x[1] * 1e4, b.x[2]]))


def split(v, cmb):
    x, n = res(v, cmb) ** 2, len(N["m"])
    return {"SN": x[:n].sum(), "BAO": x[n:n + 13].sum(), "CMB": x[n + 13:].sum()}


rec = {"form": "E^2 = A(1+z)^3 + B(1+z) + C, E(0) = 1; Lcos when -A < B <= 0", "fits": {}}
M, CMB0 = load("model_comparison.json")["samples"], load("lcdm_cmb_summary.json")["chi2"]["total"]
for name, cmb, base, sample, BARE in (("standard", False, M["z001_zHEL"]["LCDM"]["chi2"]["total"],
        "z001_zHEL", False), ("full_file", False, M["full_zHEL"]["LCDM"]["chi2"]["total"], "full_zHEL",
        False), ("with_cmb", True, CMB0, "z001_zHEL", False),
    ("with_cmb_bare", True, CMB0, "z001_zHEL", True)):
    N = NS[sample]
    FAC, LOW = N["cfac"]
    assert len(N["m"]) == {"z001_zHEL": 1590, "full_zHEL": 1701}[sample]
    top, v = fit(cmb)
    flat, w = fit(cmb, 0.0)
    assert abs(flat - base) < 2e-4, (flat, base)
    N["E"] = lambda z, A, B, _: np.sqrt(A * (1 + z) ** 3 + B * (1 + z) + 1 - A - B)
    if not cmb:
        assert abs(N["chi2_split"]([v[0], v[1], 0.0, v[2], v[3]])["total"] - top) < 1e-8
    side = [fit(cmb, B)[0] - flat for B in (-0.01, -0.02, -0.05, -0.1)]
    assert 0 < side[0] < side[1] < side[2] < side[3], side
    lo, hi = (brentq(lambda B: fit(cmb, B)[0] - top - 1, v[1] + s * a, v[1] + s * b_, xtol=1e-7) for s, a,
        b_ in ((-1, 1e-4, 0.1 if cmb else 0.2), (1, 1e-4, 0.1 if cmb else 0.2)))
    rec["fits"][name] = {"A": v[0], "B": v[1], "B_lo": lo, "B_hi": hi,
        "C": 1 - v[0] - v[1] - (Q["Omega_r"] if cmb else 0), "H0rd": v[2], "MB": v[3], "chi2": top,
        "chi2_flat_LCDM": flat, "dchi2": top - flat, "Om_flat": w[0], "terms": split(v, cmb),
        "terms_flat_LCDM": split(w, cmb)}
    print(name, rec["fits"][name])

N, BARE = NS["z001_zHEL"], False
FAC, LOW = N["cfac"]
flat = rec["fits"]["standard"]["chi2_flat_LCDM"]
rec["clocks_free_OL"] = {}


def clock(n):
    return lambda y: resid(lambda z: (1 - y[1]) * (1 + z) ** (2 - 2 * n) * (1 - (y[0] / (1 + z)) ** 2)
        / (1 - y[0] ** 2) + y[1], 1, y[2] * 1e4, y[3])

for n in (0, -1, 1, -0.5):
    b = min((least_squares(clock(n), [s, L, 0.95, -19.3],
                bounds=([0.001, -2, 0.1, -21], [0.99, 0.99, 3, -17])) for s in (0.1, 0.5, 0.9) for L
            in (0.3, 0.7, 0.9)), key=lambda r: r.cost)
    rec["clocks_free_OL"][str(n)] = {"s0": b.x[0], "Omega_L": b.x[1], "dchi2": 2 * b.cost - flat}
    print(n, rec["clocks_free_OL"][str(n)])

d = pd.read_csv("../data/desi_dr1_fs_fsigma8.csv", comment="#")
z, o, s = d.z_eff.values, d.fsigmas8.values, d.sigma_fsigmas8.values


def rsd(om, E):
    a, b, f = growth.solve_growth(om, E)
    y = np.interp(z, a, growth.fsigma8(a, b, f))
    return y, float((((o - y) / s) ** 2).sum())

old = pd.read_csv(RES / "rsd_chi2.csv").chi2_RSD.values
y0, c0 = rsd(0.315, growth.make_E_lcdm(0.315))
y1, c1 = rsd(0.315, growth.make_E_lcos(0.153))
y2, c2 = rsd(0.315 / (1 - 0.153 ** 2), growth.make_E_lcos(0.153))
assert abs(c0 - old[0]) < 1e-3 and abs(c1 - old[2]) < 1e-3, (c0, c1, old)
rec["growth"] = {"s0": 0.153, "dchi2_Om_clusters": c1 - c0, "dchi2_alpha_clusters": c2 - c0,
    "largest_change_fs8_Om_clusters": float(abs(y1 / y0 - 1).max()),
    "largest_change_fs8_alpha_clusters": float(abs(y2 / y0 - 1).max()),
    "fractional_errors": [float((s / o).min()), float((s / o).max())]}

print(rec["growth"])
out.mkdir(exist_ok=True)
(out / "sign_fits.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
