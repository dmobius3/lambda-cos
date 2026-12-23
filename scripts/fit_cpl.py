"""
CPL (w0waCDM) MCMC fit to Pantheon+ + DESI DR2 BAO: w(a) = w0 + wa (1 - a).

The positive control for the DESI comparison. Priors on Ω_m, w0 and wa, and the
constraint w0 + wa < 0, are those of DESI's background-only analysis (DESI 2024
VI, Table 2): Ω_m in U[0.01, 0.99], w0 in U[-3, 1], wa in U[-3, 2]. H0rd and MB
keep the other fits' ranges; H0rd in (8000, 12000) km/s is r_d h in (80, 120)
Mpc, narrower than DESI's U[10, 1000] Mpc, and must stay inactive.

DESI quotes marginalized posterior means and 68% credible intervals; "extras"
carries the posterior means beside the summary's quantiles.

Run:
    python fit_cpl.py
Outputs (under ../results/):
    cpl_chain.npy, cpl_post.csv, cpl_summary.json, cpl_corner.png
"""

import json
import numpy as np, pandas as pd, emcee
from scipy.integrate import cumulative_trapezoid
from scipy.linalg import cho_factor, cho_solve
import matplotlib.pyplot as plt, corner

from _summary import write_summary
import sample

# ---------------- CONFIG ----------------
nwalkers, nsteps, burn = sample.steps(32, 5000, 1000)
data_dir = "../data/"
out_dir = sample.out("../results/")
c = 299792.458
N_data = 1714  # 1701 SN + 13 BAO

# Read flat ΛCDM baseline chi2_min from its summary (defensive: handle either schema),
# with a hardcoded fallback if the file is unreadable or absent.
import os
def _lcdm_baseline():
    HARDCODED = 1772.865
    path = out_dir + "lcdm_summary.json"
    if not os.path.exists(path):
        return HARDCODED
    try:
        with open(path) as f:
            d = json.load(f)
        if isinstance(d.get("chi2"), dict) and "total" in d["chi2"]:
            return float(d["chi2"]["total"])  # new schema
        if "chi2_min" in d:
            return float(d["chi2_min"])  # old schema
        return HARDCODED
    except Exception:
        return HARDCODED
LCDM_chi2_baseline = _lcdm_baseline()
if __name__ == "__main__":   # with LCOS_* options set: the folder's own ΛCDM minimum, or stop
    LCDM_chi2_baseline = sample.lcdm_baseline(out_dir, LCDM_chi2_baseline)

# ---------------- DATA ----------------
sn = pd.read_csv(data_dir+"pantheon_plus.csv")
z_sn, m = sn.zHD.values, sn.m_b_corr.values
C = np.load(data_dir+"pantheon_plus_cov.npy")
z_sn, m, C, z_hel = sample.sn(z_sn, m, C, data_dir)
cfac = cho_factor(C)

bao = pd.read_csv(data_dir+"desi_dr2_bao.csv")
Cbao = np.load(data_dir+"desi_dr2_bao_cov.npy")
Cbao_inv = np.linalg.inv(Cbao)
N_data = sample.n_data(N_data, len(z_sn), len(bao))

# ---------------- MODEL ----------------
zgrid = np.linspace(0, 2.5, 4000)

def E(z, Om, w0, wa):
    return np.sqrt(Om*(1+z)**3 + (1-Om)*(1+z)**(3*(1+w0+wa))*np.exp(-3*wa*z/(1+z)))

def sn_chi2(Om, w0, wa, MB):
    Ez = E(zgrid, Om, w0, wa)
    I = cumulative_trapezoid(1/Ez, zgrid, initial=0)
    mu = 5*np.log10((1+z_hel)*(c/70)*np.interp(z_sn,zgrid,I))+25
    d = m - MB - mu
    return float(d @ cho_solve(cfac, d))

def bao_chi2(Om, w0, wa, H0rd):
    Ez = E(zgrid, Om, w0, wa)
    I = cumulative_trapezoid(1/Ez, zgrid, initial=0)
    DM = c/H0rd*np.interp(bao.z_eff, zgrid, I)
    DH = c/H0rd/np.interp(bao.z_eff, zgrid, Ez)
    out=[]
    i=0
    for _,row in bao.iterrows():
        if row.observable=="DV_rd":
            out.append((row.z_eff*DM[i]**2*DH[i])**(1/3))
        elif row.observable=="DM_rd":
            out.append(DM[i])
        else:
            out.append(DH[i])
        i+=1
    pred = np.array(out)
    d = pred - bao.value.values
    return float(d @ Cbao_inv @ d)

def chi2_split(theta):
    Om, w0, wa, H0rd, MB = theta
    csn = sn_chi2(Om, w0, wa, MB)
    cbao = bao_chi2(Om, w0, wa, H0rd)
    return {"total": csn + cbao, "SN": csn, "BAO": cbao, "CMB": None}

def loglike(theta):
    Om,w0,wa,H0rd,MB = theta
    if not (0.01<Om<0.99 and -3<w0<1 and -3<wa<2 and w0+wa<0 and 8000<H0rd<12000 and -20<MB<-18):
        return -np.inf
    return -0.5 * chi2_split(theta)["total"]

bounds_check = lambda x: 0.01<x[0]<0.99 and -3<x[1]<1 and -3<x[2]<2 and x[1]+x[2]<0 and 8000<x[3]<12000 and -20<x[4]<-18

# ---------------- MCMC ----------------
p0 = np.array([0.3, -0.9, -0.2, 10000, -19.3]) + 1e-2*np.random.randn(nwalkers, 5)
sampler = emcee.EnsembleSampler(nwalkers, 5, loglike)
sampler.run_mcmc(p0, nsteps, progress=True)

chain = sampler.get_chain()
np.save(out_dir+"cpl_chain.npy",chain)

post = chain[burn:].reshape(-1, 5)
pd.DataFrame(post, columns=["Om","w0","wa","H0rd","MB"]).to_csv(out_dir+"cpl_post.csv", index=False)

log_prob_post = sampler.get_log_prob()[burn:].reshape(-1)
acceptance = float(np.mean(sampler.acceptance_fraction))

summary = write_summary(
    out_path=out_dir+"cpl_summary.json",
    model_name="CPL (w0waCDM)",
    param_names=["Om", "w0", "wa", "H0rd", "MB"],
    post_chain=post,
    chain_post_burn=chain[burn:],
    log_prob_post=log_prob_post,
    chi2_func=chi2_split,
    bounds_check=bounds_check,
    acceptance=acceptance,
)

# extras: Δχ²/ΔAIC/ΔBIC vs flat ΛCDM (2 extra parameters), from the optimized
# best fit whose chi2.total the summary reports; the baseline is ΛCDM's
# chi2.total, the same kind of minimum.
delta_chi2 = summary["chi2"]["total"] - LCDM_chi2_baseline
summary["extras"] = {
    "delta_chi2_vs_LCDM": float(delta_chi2),
    "delta_AIC_vs_LCDM": float(delta_chi2 + 2 * 2),  # +2 per extra parameter
    "delta_BIC_vs_LCDM": float(delta_chi2 + np.log(N_data) * 2),
    "posterior_mean": {k: float(v) for k, v in zip(["Om", "w0", "wa", "H0rd", "MB"], post.mean(axis=0))},
    "N_data": int(N_data),
    "LCDM_chi2_baseline": float(LCDM_chi2_baseline),
}
with open(out_dir+"cpl_summary.json", "w") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

corner.corner(post, labels=["Ωm","w0","wa","H0rd","MB"])
plt.savefig(out_dir+"cpl_corner.png")

print(f"Done. See {out_dir}cpl_summary.json")
