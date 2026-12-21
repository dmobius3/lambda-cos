"""
What the CPL template returns on Λcos, by which parameters are fitted (Fig. 2).

CPL is fitted to noise-free Λcos data at every s0 of threshold_scan.csv:
  - on the 13 DESI DR2 BAO values, under four conditions: Ω_m held at the mock's 0.315 or free, times
    H0 r_d held at the mock's value or free. The held-held row is threshold_scan.py's own fit, and must
    reproduce it;
  - on SN+BAO with fit_cpl.py's own likelihood and priors, Ω_m, w0, wa, H0 r_d and M_B all free. The mock
    supernovae sit at the sample's redshifts and carry its covariance and its distance prefactor.
Flat ΛCDM is fitted to the same SN+BAO mock with fit_lcdm.py's likelihood, Ω_m, H0 r_d and M_B free.
The fit scripts are loaded above their sampler lines, as model_comparison.py loads them.

BAO-only minima: Nelder-Mead from three starts, each restarted twice from its end point; the lowest. The
SN+BAO minima are model_comparison.py's minimum(), from four starts. A crossing is a z > 0 where the fitted
w0 + wa (1 - a) equals -1.

Run from scripts/, after threshold_scan.py:  python template_conditions.py
Writes, in results/ or results/<LCOS_OUT>/:
    template_conditions.csv     one row per data set, model, condition and s0
    template_conditions.png     Fig. 2 (also .pdf)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # single-threaded BLAS: deterministic sums
os.environ.setdefault("MPLBACKEND", "Agg")
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize

import model_comparison as mc
import sample

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "")
C = 299792.458
OL = 0.685
OM = 1 - OL
H0RD = 67.4 * 147.1          # the mock's H0 r_d, as in template_bias.py and threshold_scan.py
MB = -19.35                  # the mock's M_B; free in every SN fit
BLUE, ORANGE, INK = "#257de0", "#f47230", "#191919"

bao = pd.read_csv(DATA + "desi_dr2_bao.csv")
Z, KIND = bao.z_eff.values, bao.observable.values
CINV = np.linalg.inv(np.load(DATA + "desi_dr2_bao_cov.npy"))
GRID = np.linspace(0, 2.5, 4000)


def E_lcos(s0):
    return np.sqrt(OM / (1 - s0**2) * (1 + GRID)**3 - OM * s0**2 / (1 - s0**2) * (1 + GRID) + OL)


def E_cpl(om, w0, wa):
    return np.sqrt(om * (1 + GRID)**3 + (1 - om) * (1 + GRID)**(3 * (1 + w0 + wa)) * np.exp(-3 * wa * GRID / (1 + GRID)))


def bao_obs(E, h0rd):
    I = cumulative_trapezoid(1 / E, GRID, initial=0)
    DM, DH = C / h0rd * np.interp(Z, GRID, I), C / h0rd / np.interp(Z, GRID, E)
    return np.where(KIND == "DV_rd", (Z * DM**2 * DH)**(1 / 3), np.where(KIND == "DM_rd", DM, DH))


def crossing(w0, wa):
    """The z > 0 where w0 + wa (1 - a) = -1, or NaN."""
    x = (-1 - w0) / wa if wa else np.nan          # x = 1 - a
    return x / (1 - x) if 0 < x < 1 else np.nan


def bao_fit(s0, free_om, free_h):
    """CPL on the BAO mock: Ω_m and H0 r_d each held at the mock's value or free."""
    mock = bao_obs(E_lcos(s0), H0RD)

    def unpack(p):
        return (p[2] if free_om else OM), p[0], p[1], (p[-1] if free_h else 1.0)

    def chi2(p):
        om, w0, wa, h = unpack(p)
        if not (0.01 < om < 0.99 and 0.5 < h < 2.0):
            return 1e9
        d = bao_obs(E_cpl(om, w0, wa), h * H0RD) - mock
        return float(d @ CINV @ d)

    best = None
    for om, w0, wa in ((OM, -1.0, 0.0), (OM / (1 - s0**2), -1.0, 0.0), (OM, -1.02, 0.2)):
        x = [w0, wa] + ([om] if free_om else []) + ([1.0] if free_h else [])
        for _ in range(3):
            r = minimize(chi2, x, method="Nelder-Mead",
                         options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 60000, "maxfev": 60000, "adaptive": True})
            x = r.x
        if best is None or r.fun < best.fun:
            best = r
    om, w0, wa, h = unpack(best.x)
    return {"Om": om, "w0": w0, "wa": wa, "H0rd": h * H0RD, "chi2": best.fun}


def row(data, model, om, h, s0, fit):
    r = {"data": data, "model": model, "Om_is": om, "H0rd_is": h, "s0": s0, "fit_Om": fit["Om"], "fit_w0": fit.get("w0"), "fit_wa": fit.get("wa"),
         "fit_H0rd": fit["H0rd"], "fit_MB": fit.get("MB"), "chi2": fit["chi2"],
         "crossing_z": crossing(fit["w0"], fit["wa"]) if model == "CPL" else None}
    print(f"{data:7s} {model:5s} Ω_m {om:4s} H0rd {h:4s} s0 {s0:.3f} " + " ".join(f"{k}={v:.6g}" for k, v in fit.items()), flush=True)
    return r


def sn_bao_rows(svals):
    ns = {m: mc.span_namespace(s)[0] for m, s in (("Lcos", "fit_lcos.py"), ("CPL", "fit_cpl.py"), ("LCDM", "fit_lcdm.py"))}
    L = ns["Lcos"]
    out = []
    for s0 in svals:
        E = E_lcos(s0)
        I = cumulative_trapezoid(1 / E, GRID, initial=0)
        mock = MB + 5 * np.log10((1 + L["z_hel"]) * (C / 70) * np.interp(L["z_sn"], GRID, I)) + 25
        for n in ns.values():                     # each likelihood reads its data vectors from its own namespace
            n["m"] = mock
            n["bao"] = n["bao"].assign(value=bao_obs(E, H0RD))
        truth = L["chi2_split"]([s0, H0RD, MB])["total"]
        if not truth < 1e-8:
            raise SystemExit(f"stop: Λcos's own likelihood gives the mock χ² = {truth} at s0 = {s0}, not 0")
        a = OM / (1 - s0**2)
        r = mc.minimum(lambda x: -2 * ns["CPL"]["loglike"](x),
                       [[OM, -1.0, 0.0, H0RD, MB], [a, -1.0, 0.0, H0RD, MB], [OM, -1.02, 0.2, H0RD, MB], [0.33, -0.95, -0.3, H0RD, MB]])
        out.append(row("SN+BAO", "CPL", "free", "free", s0, dict(zip(("Om", "w0", "wa", "H0rd", "MB", "chi2"), [*map(float, r.x), float(r.fun)]))))
        r = mc.minimum(lambda x: -2 * ns["LCDM"]["loglike"](x), [[OM, H0RD, MB], [a, H0RD, MB]])
        out.append(row("SN+BAO", "LCDM", "free", "free", s0, dict(zip(("Om", "H0rd", "MB", "chi2"), [*map(float, r.x), float(r.fun)]))))
    return out


def figure(df, line, folder):
    """Fig. 2: the fitted w0 and wa against s0, Ω_m held (BAO, H0 r_d held) and free (SN+BAO)."""
    cpl = df[df.model == "CPL"]
    held = cpl[(cpl.data == "BAO") & (cpl.Om_is == "held") & (cpl.H0rd_is == "held")]
    free = cpl[cpl.data == "SN+BAO"]
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 7), sharex=True)
    for ax, col, ref, name in ((axes[0], "fit_w0", -1, r"$w_0$"), (axes[1], "fit_wa", 0, r"$w_a$")):
        ax.axhline(ref, color=INK, lw=0.8, ls="--")
        ax.axvline(line, color=INK, lw=0.8, ls=":")
        ax.plot(held.s0, held[col], "-", color=BLUE, lw=2, label=r"$\Omega_m$ held (BAO)")
        ax.plot(free.s0, free[col], "-.", color=ORANGE, lw=2, label=r"$\Omega_m$ free (SN+BAO)")
        ax.set_ylabel("Fitted CPL " + name)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="lower left", frameon=False)
    axes[1].text(line + 0.005, 0.8 * held.fit_wa.max(), "95% bound", fontsize=10, color=INK)
    axes[1].set_xlabel(r"$s_0$ of the $\Lambda$cos mock")
    axes[1].set_xlim(0, 0.41)
    fig.tight_layout()
    fig.savefig(folder + "template_conditions.png", dpi=200)
    fig.savefig(folder + "template_conditions.pdf")


def main():
    folder = sample.out(os.path.join(HERE, "..", "results", ""))
    scan = pd.read_csv(folder + "threshold_scan.csv")
    with open(folder + "lcos_summary.json", encoding="utf-8") as f:
        s = json.load(f)
    sample.matches(s, "lcos_summary.json")
    rows = []
    for free_om in (False, True):
        for free_h in (False, True):
            for s0 in scan.s0:
                rows.append(row("BAO", "CPL", "free" if free_om else "held", "free" if free_h else "held", s0, bao_fit(s0, free_om, free_h)))
    same = pd.DataFrame(rows[:len(scan)])
    off = max(abs(same.fit_w0 - scan.w0).max(), abs(same.fit_wa - scan.wa).max(), abs(same.chi2 - scan.chi2).max())
    if not off < 1e-4:
        raise SystemExit(f"stop: the held-held fits miss threshold_scan.csv by {off}")
    print(f"held-held reproduces threshold_scan.csv to {off:.1e}")
    rows += sn_bao_rows(scan.s0)
    df = pd.DataFrame(rows)
    df.to_csv(folder + "template_conditions.csv", index=False)
    for (d, m, o, h), g in df[df.model == "CPL"].groupby(["data", "model", "Om_is", "H0rd_is"]):
        print(f"{d} Ω_m {o} H0rd {h}: {g.crossing_z.notna().sum()} of {len(g)} cross; w0 max {g.fit_w0.max():.6f}")
    figure(df, sample.printed(s)[1], folder)
    print("wrote template_conditions.csv, .png and .pdf")


if __name__ == "__main__":
    main()
