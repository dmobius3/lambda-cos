"""Templates with every parameter fitted, on noise-free Λcos data.

1. Flat ΛCDM at the 95% limit on s0, with Ω_m held at the mock's 0.315 and with Ω_m fitted.
2. BA and JBP on supernovae and BAO with every parameter fitted, at template_conditions.py's 41 values of s0 and at
   0.389. The mock is template_conditions.py's and the likelihood and priors are fit_cpl.py's; only the dark energy
   density changes. The minimum is found by least squares on the whitened residuals from four starts, and fit_cpl.py's
   own likelihood must give the same χ² there and a larger one at every point beside it. CPL goes through the same path
   and must give all 41 of template_conditions.csv's rows.
3. The crossings of w = -1 over all of 0 < a < 1, for these fits and for template_bias.csv's.

usage: python -B template_fits.py            Writes records/template_fits.json and records/template_fits.csv.
"""
import csv, json, os, pathlib, sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"

HERE = pathlib.Path(__file__).resolve().parent
repo, out = HERE.parent, pathlib.Path(os.environ.get("LCOS_ANALYSIS_OUT") or HERE / "records").resolve()
os.environ.update(LCOS_SN_ZMIN="0.01", LCOS_SN_ZHEL="1", LCOS_OUT="standard_sample", MPLBACKEND="Agg")
os.chdir(repo / "scripts")
sys.path.insert(0, str(repo / "scripts"))
sys.argv = sys.argv[:1]
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares
import template_conditions as tc
import model_comparison as mc

RES = repo / "results/standard_sample"
# rho_DE(z)/rho_DE(0) = exp(3 int (1 + w) dz/(1 + z)) in closed form, and w(a)
DENS = {
    "CPL": lambda z, w0, wa: (1 + z) ** (3 * (1 + w0 + wa)) * np.exp(-3 * wa * z / (1 + z)),
    "BA": lambda z, w0, wa: (1 + z) ** (3 * (1 + w0)) * (1 + z * z) ** (1.5 * wa),
    "JBP": lambda z, w0, wa: (1 + z) ** (3 * (1 + w0)) * np.exp(1.5 * wa * (z / (1 + z)) ** 2),
}

W = {
    "CPL": lambda a, w0, wa: w0 + wa * (1 - a),
    "BA": lambda a, w0, wa: w0 + wa * (1 - a) / (a * a + (1 - a) ** 2),
    "JBP": lambda a, w0, wa: w0 + wa * a * (1 - a),
}

A = np.linspace(1, 0, 200001)[:-1]


def crossings(name, w0, wa):
    y = W[name](A, w0, wa) + 1
    k = np.nonzero(np.sign(y[1:]) != np.sign(y[:-1]))[0]
    return [float(1 / (A[i] + (A[i + 1] - A[i]) * y[i] / (y[i] - y[i + 1])) - 1) for i in k]


def put(s0, ns):
    E = tc.E_lcos(s0)
    I = tc.cumulative_trapezoid(1 / E, tc.GRID, initial=0)
    n0 = ns[0]
    mock = tc.MB + 5 * np.log10((1 + n0["z_hel"]) * (tc.C / 70) * np.interp(n0["z_sn"], tc.GRID, I)) + 25
    for n in ns:
        n["m"] = mock
        n["bao"] = n["bao"].assign(value=tc.bao_obs(E, tc.H0RD))


N = mc.span_namespace("fit_cpl.py")[0]  # the fit's data, priors and likelihood
FAC, LOW = N["cfac"]
WB = np.linalg.cholesky(N["Cbao_inv"]).T
KIND, ZB, UNIT = N["bao"].observable.values, N["bao"].z_eff.values, np.array([1.0, 1.0, 1.0, 1e4, 1.0])
LO, HI = np.array([0.01, -3, -3, 8000, -20]) / UNIT, np.array([0.99, 1, 2, 12000, -18]) / UNIT


def free(name, s0):
    """name fitted with everything free; the minimum by least squares, judged by fit_cpl.py's own likelihood"""
    put(s0, [N])
    d, g = DENS[name], N["zgrid"]
    obs = N["bao"].value.values
    N["E"] = lambda z, Om, w0, wa: np.sqrt(Om * (1 + z) ** 3 + (1 - Om) * d(z, w0, wa))

    def res(y):
        Om, w0, wa, h, M = y * UNIT
        E = N["E"](g, Om, w0, wa)
        I = cumulative_trapezoid(1 / E, g, initial=0)
        sn = N["m"] - M - 5 * np.log10((1 + N["z_hel"]) * (N["c"] / 70) * np.interp(N["z_sn"], g, I)) - 25
        DM, DH = N["c"] / h * np.interp(ZB, g, I), N["c"] / h / np.interp(ZB, g, E)
        pred = np.where(KIND == "DV_rd", (ZB * DM ** 2 * DH) ** (1 / 3), np.where(KIND == "DM_rd", DM, DH))
        return np.concatenate([solve_triangular(FAC, sn, lower=LOW, trans=0 if LOW else 1,
                    check_finite=False), WB @ (pred - obs)])
    a = tc.OM / (1 - s0 ** 2)
    H, M = tc.H0RD, tc.MB
    fits = [least_squares(res, np.array(x) / UNIT, bounds=(LO, HI), xtol=1e-14, ftol=1e-14,
            gtol=1e-14) for x in ([tc.OM, -1.0, 0.0, H, M], [a, -1.0, 0.0, H, M], [tc.OM, -1.02, 0.2, H, M],
            [0.33, -0.95, -0.3, H, M])]
    b = min(fits, key=lambda f: f.cost)
    x, chi2 = b.x * UNIT, 2 * b.cost
    own = lambda v: -2 * N["loglike"](v)
    assert abs(own(x) - chi2) < 1e-8 and max(f.cost for f in fits) - b.cost < 1e-9, (name, s0, own(x), chi2,
        [f.cost for f in fits])
    for k, h in enumerate((1e-3, 1e-3, 1e-2, 5.0, 1e-3)):
        for s in (h, -h):
            v = x.copy()
            v[k] += s
            assert own(v) > own(x), (name, s0, k)
    Om, w0, wa, h, m = map(float, x)
    return {"template": name, "s0": s0, "Om": Om, "w0": w0, "wa": wa, "H0rd": h, "MB": m, "chi2": float(chi2),
        "w_max": float(W[name](A, w0, wa).max()),
        "crossings": " ".join(f"{z:.4f}" for z in crossings(name, w0, wa))}


def main():
    s0 = tc.sample.printed(json.loads((RES / "lcos_summary.json").read_text(encoding="utf-8")))[1]
    L, F = (mc.span_namespace(f)[0] for f in ("fit_lcos.py", "fit_lcdm.py"))
    put(s0, [L, F])
    assert L["chi2_split"]([s0, tc.H0RD, tc.MB])["total"] < 1e-8
    held = mc.minimum(lambda x: -2 * F["loglike"]([tc.OM, *x]), [[tc.H0RD, tc.MB], [1.01 * tc.H0RD, tc.MB]])
    fit = mc.minimum(lambda x: -2 * F["loglike"](x),
        [[tc.OM, tc.H0RD, tc.MB], [tc.OM / (1 - s0**2), tc.H0RD, tc.MB]])
    rows = list(csv.DictReader(open(RES / "template_conditions.csv", encoding="utf-8")))
    cpl = {float(r["s0"]): r for r in rows if r["data"] == "SN+BAO" and r["model"] == "CPL"}
    svals = sorted(cpl) + [0.389]
    R = [free(t, s) for t in ("BA", "JBP") for s in svals] + [free("CPL", s) for s in sorted(cpl)]
    off = max(abs(r[k] - float(cpl[r["s0"]]["fit_" + k])) for r in R if r["template"] == "CPL" for k in ("Om",
            "w0", "wa"))
    assert off < 1e-4, off
    R = sorted((r for r in R if r["template"] != "CPL"), key=lambda r: (r["template"], r["s0"]))
    out.mkdir(exist_ok=True)
    with open(out / "template_fits.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(R[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(R)
    T = {r["parameterization"]: r for r in csv.DictReader(open(RES / "template_bias.csv", encoding="utf-8"))
        if r["parameterization"] in W}
    rec = {"s0": s0, "Om_held": tc.OM, "chi2_held": float(held.fun), "Om_free": float(fit.x[0]),
        "chi2_free": float(fit.fun), "cpl_through_this_path_agrees_to": off,
        "held_crossings_all_a": {k: crossings(k, float(r["w0"]), float(r["w1_or_wa"])) for k, r in T.items()}}
    (out / "template_fits.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(rec)
    for t in ("BA", "JBP"):
        x = [r for r in R if r["template"] == t]
        print(t, len(x), "fits; w0 max", max(r["w0"] for r in x), "wa max", max(r["wa"] for r in x),
            "largest w anywhere", max(r["w_max"] for r in x), "crossing:",
            sum(bool(r["crossings"]) for r in x))


if __name__ == "__main__":
    main()
