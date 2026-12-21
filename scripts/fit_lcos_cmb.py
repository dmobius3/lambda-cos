"""
Λcos MCMC fit with Pantheon+ + DESI DR2 BAO + Planck compressed CMB distance priors (§5.5).

Compressed CMB priors (Planck 2018):
    R   = 1.7502 ± 0.0046     shift parameter
    l_A = 301.47 ± 0.09       acoustic scale
    Correlated Gaussians, corr(R, l_A) = 0.46: the R-l_A block of Chen, Huang & Wang's Table 1 covariance, which
    marginalizes their Ω_b h² prior (these fits carry no Ω_b h²).

R   = sqrt(α) * ∫₀^z* dz/E(z),  α = Ω_m/(1 - s0²),  z* = 1090
    α is the effective matter coefficient adopted for this background-level test: in R's definition one ω_m is both
    the prefactor and the matter coefficient inside the distance integral (Elgarøy & Multamäki 2007, A&A 471, 65,
    Eqs. 1 and 2), and this E(z) carries α(1+z)³ at z*. The background doesn't say how much of α clusters as physical
    matter, which the compressed priors assume. v2.1.0 used the bare Ω_m; --bare_R keeps that form, as a sensitivity
    row.
l_A = π * c / (H0 r_s(z*)) * ∫₀^z* dz/E(z),        r_s(z*) = r_d / (r_drag / r*)
    r_drag / r* = 147.05 / 144.39 Mpc: Planck 2018 VI, Table 2, base ΛCDM, TT,TE,EE+lowE, the likelihood
    the R and l_A priors come from (Chen, Huang & Wang 2019, JCAP 02, 028). A fixed ΛCDM ratio,
    so the CMB test is conditional on it.
Radiation Ω_r = 9.15e-5 is included in E(z) for the high-z integral.
The z* integral runs on 6000 points uniform in ln(1+z).

Run:
    python fit_lcos_cmb.py                       # Ω_Λ = 0.685 fixed, 3 params (s0, H0rd, MB)
    python fit_lcos_cmb.py --free_omega_lambda   # Ω_Λ free, 4 params (s0, ΩΛ, H0rd, MB)
    python fit_lcos_cmb.py --omega_lambda 0.700  # Ω_Λ fixed at alternative value
    python fit_lcos_cmb.py --free_omega_lambda --bare_R   # R built from Ω_m instead of α, as in v2.1.0

Outputs (under ../results/):
    Fixed Ω_Λ = 0.685:  lcos_cmb_chain.npy, lcos_cmb_post.csv, lcos_cmb_summary.json, lcos_cmb_corner.png
    Free Ω_Λ:           lcos_cmb_freeOL_*.{npy,csv,json,png}
    Fixed alt Ω_Λ:      lcos_cmb_omegaL_<v>_*.{npy,csv,json,png}
    With --bare_R:      the same names with _bareR added

With Ω_Λ free the CMB priors fix α and leave s0 and Ω_Λ along the curve Ω_Λ = 1 - Ω_r - α(1 - s0²), which the
sampler crosses slowly (τ of several thousand steps in Ω_Λ). So that fit steps in (s0, α, H0rd, MB), with the
Jacobian |dΩ_Λ/dα| = 1 - s0² that keeps the prior flat in Ω_Λ, and the chain is stored in Ω_Λ. With --bare_R
the priors hold s0 near its floor, and the fit steps in Ω_Λ, as v2.1.0's did.

The summary JSON uses the harmonized schema from _summary.py. With Ω_Λ free its extras carry α's 16/50/84
percentiles, taken over the joint chain.
"""

import argparse
import numpy as np, pandas as pd, emcee
from scipy.integrate import cumulative_trapezoid
from scipy.linalg import cho_factor, cho_solve
import matplotlib.pyplot as plt, corner

from _summary import write_summary
import sample

parser = argparse.ArgumentParser(description="Λcos + SN + BAO + CMB distance priors.")
parser.add_argument("--omega_lambda", type=float, default=0.685,
                    help="Cosmological constant Ω_Λ (default 0.685; ignored if --free_omega_lambda).")
parser.add_argument("--free_omega_lambda", action="store_true",
                    help="Sample Ω_Λ as a free parameter (4-param fit).")
parser.add_argument("--bare_R", action="store_true",
                    help="Build the shift parameter R from the bare Ω_m, as v2.1.0 did, instead of α = Ω_m/(1 - s0²).")
args = parser.parse_args()

nwalkers, nsteps, burn = sample.steps(32, 5000, 1000)
data_dir = "../data/"
out_dir = sample.out("../results/")
ΩΛ_fixed = args.omega_lambda
free_OL = args.free_omega_lambda

if free_OL:
    suffix = "_freeOL"
elif abs(ΩΛ_fixed - 0.685) < 1e-6:
    suffix = ""
else:
    suffix = "_omegaL_" + f"{ΩΛ_fixed:.3f}".replace(".", "p")
if args.bare_R:
    suffix += "_bareR"
out_prefix = f"lcos_cmb{suffix}"

print(f"Λcos+CMB: free_omega_lambda={free_OL}, ΩΛ_fixed={ΩΛ_fixed}, output prefix = {out_prefix}")

R_obs, R_err = 1.7502, 0.0046
lA_obs, lA_err = 301.47, 0.09
z_star = 1090.0
R_DRAG_OVER_R_STAR = 147.05 / 144.39   # r_drag / r*, Planck 2018 VI Table 2, TT,TE,EE+lowE
RHO_R_LA = 0.46   # corr(R, l_A), Chen, Huang & Wang 2019 Table 1, base ΛCDM, TT,TE,EE+lowE
CMB_ICOV = np.linalg.inv([[R_err**2, RHO_R_LA*R_err*lA_err], [RHO_R_LA*R_err*lA_err, lA_err**2]])
Omega_r = 9.15e-5
c = 299792.458

sn = pd.read_csv(data_dir+"pantheon_plus.csv")
z_sn, m = sn.zHD.values, sn.m_b_corr.values
C = np.load(data_dir+"pantheon_plus_cov.npy")
z_sn, m, C, z_hel = sample.sn(z_sn, m, C, data_dir)
cfac = cho_factor(C)

bao = pd.read_csv(data_dir+"desi_dr2_bao.csv")
Cbao = np.load(data_dir+"desi_dr2_bao_cov.npy")
Cbao_inv = np.linalg.inv(Cbao)

zgrid_low = np.linspace(0, 2.5, 4000)
x_high = np.linspace(0, np.log1p(z_star), 6000)   # uniform in ln(1+z)
zgrid_high = np.expm1(x_high)

def E_lcos(z, s0, OL):
    """Λcos H/H0 with radiation included for the high-z integral."""
    Om = 1 - OL - Omega_r
    return np.sqrt(Om/(1-s0**2)*(1+z)**3 - Om*s0**2/(1-s0**2)*(1+z) + OL + Omega_r*(1+z)**4)

def sn_chi2(s0, OL, MB):
    Ez = E_lcos(zgrid_low, s0, OL)
    I = cumulative_trapezoid(1/Ez, zgrid_low, initial=0)
    mu = 5*np.log10((1+z_hel)*(c/70)*np.interp(z_sn, zgrid_low, I)) + 25
    d = m - MB - mu
    return float(d @ cho_solve(cfac, d))

def bao_chi2(s0, OL, H0rd):
    Ez = E_lcos(zgrid_low, s0, OL)
    I = cumulative_trapezoid(1/Ez, zgrid_low, initial=0)
    DM = c/H0rd*np.interp(bao.z_eff, zgrid_low, I)
    DH = c/H0rd/np.interp(bao.z_eff, zgrid_low, Ez)
    pred = []
    i = 0
    for _, row in bao.iterrows():
        if row.observable == "DV_rd":
            pred.append((row.z_eff*DM[i]**2*DH[i])**(1/3))
        elif row.observable == "DM_rd":
            pred.append(DM[i])
        else:
            pred.append(DH[i])
        i += 1
    pred = np.array(pred)
    d = pred - bao.value.values
    return float(d @ Cbao_inv @ d)

def cmb_chi2(s0, OL, H0rd):
    Ez = E_lcos(zgrid_high, s0, OL)
    I = cumulative_trapezoid((1+zgrid_high)/Ez, x_high, initial=0)   # dz = (1+z) d ln(1+z)
    int_to_zstar = float(I[-1])
    Om = 1 - OL - Omega_r
    R_model = np.sqrt(Om if args.bare_R else Om/(1-s0**2)) * int_to_zstar   # E(z*) carries α = Ω_m/(1-s0²)
    lA_model = np.pi * c / (H0rd / R_DRAG_OVER_R_STAR) * int_to_zstar   # H0 r_s(z*) = H0 r_d / (r_drag / r*)
    d = np.array([R_model - R_obs, lA_model - lA_obs])
    return float(d @ CMB_ICOV @ d)

def chi2_split(theta):
    if free_OL:
        s0, OL, H0rd, MB = theta
    else:
        s0, H0rd, MB = theta
        OL = ΩΛ_fixed
    csn = sn_chi2(s0, OL, MB)
    cbao = bao_chi2(s0, OL, H0rd)
    ccmb = cmb_chi2(s0, OL, H0rd)
    return {"total": csn + cbao + ccmb, "SN": csn, "BAO": cbao, "CMB": ccmb}

def loglike(theta):
    if free_OL:
        s0, OL, H0rd, MB = theta
        if not (0.001 < s0 < 0.99 and 0.5 < OL < 0.85 and 8000 < H0rd < 12000 and -20 < MB < -18):
            return -np.inf
    else:
        s0, H0rd, MB = theta
        if not (0.001 < s0 < 0.99 and 8000 < H0rd < 12000 and -20 < MB < -18):
            return -np.inf
    return -0.5 * chi2_split(theta)["total"]

if free_OL:
    bounds_check = lambda x: 0.001 < x[0] < 0.99 and 0.5 < x[1] < 0.85 and 8000 < x[2] < 12000 and -20 < x[3] < -18
    p0 = np.array([0.1, 0.7, 10000, -19.3]) + np.array([1e-2, 5e-3, 50, 1e-2])*np.random.randn(nwalkers, 4)
    ndim = 4
    param_names = ["s0", "OmegaL", "H0rd", "MB"]
    labels = ["s₀", "Ω_Λ", "H0rd", "MB"]
    fixed = None
else:
    bounds_check = lambda x: 0.001 < x[0] < 0.99 and 8000 < x[1] < 12000 and -20 < x[2] < -18
    p0 = np.array([0.1, 10000, -19.3]) + np.array([1e-2, 50, 1e-2])*np.random.randn(nwalkers, 3)
    ndim = 3
    param_names = ["s0", "H0rd", "MB"]
    labels = ["s₀", "H0rd", "MB"]
    fixed = {"omega_lambda": float(ΩΛ_fixed)}

in_alpha = free_OL and not args.bare_R

def swap(theta):
    """Ω_Λ to α = (1 - Ω_Λ - Ω_r)/(1 - s0²) in the second column."""
    t = np.array(theta, float)
    t[..., 1] = (1 - Omega_r - t[..., 1])/(1 - t[..., 0]**2)
    return t

def swap_back(phi):
    """α to Ω_Λ in the second column."""
    t = np.array(phi, float)
    t[..., 1] = 1 - Omega_r - t[..., 1]*(1 - t[..., 0]**2)
    return t

def loglike_alpha(phi):
    """loglike at (s0, α, H0rd, MB), with ln|dΩ_Λ/dα|: the prior stays flat in Ω_Λ."""
    if not 0.001 < phi[0] < 0.99:
        return -np.inf
    return loglike(swap_back(phi)) + np.log(1 - phi[0]**2)

sampler = emcee.EnsembleSampler(nwalkers, ndim, loglike_alpha if in_alpha else loglike)
sampler.run_mcmc(swap(p0) if in_alpha else p0, nsteps, progress=True)

chain = swap_back(sampler.get_chain()) if in_alpha else sampler.get_chain()
np.save(out_dir+f"{out_prefix}_chain.npy", chain)

post = chain[burn:].reshape(-1, ndim)
pd.DataFrame(post, columns=param_names).to_csv(out_dir+f"{out_prefix}_post.csv", index=False)

log_prob_post = sampler.get_log_prob()[burn:].reshape(-1)
if in_alpha:
    log_prob_post = log_prob_post - np.log(1 - post[:, 0]**2)      # the likelihood alone
acceptance = float(np.mean(sampler.acceptance_fraction))

# Extras: s0_95UL is meaningful for both fixed and free (it's a property of the s0 marginal)
extras = {"s0_95UL": float(np.percentile(post[:,0], 95)), "R_coefficient": "Omega_m" if args.bare_R else "alpha"}

if free_OL:
    q = np.percentile(swap(post)[:, 1], [16, 50, 84])          # α of each sample
    extras["alpha_quantiles"] = {"16": float(q[0]), "median": float(q[1]), "84": float(q[2])}

if free_OL:
    model_name = "Λcos (Ω_Λ free) + CMB priors"
elif abs(ΩΛ_fixed - 0.685) < 1e-6:
    model_name = "Λcos + CMB priors"
else:
    model_name = f"Λcos (Ω_Λ = {ΩΛ_fixed}) + CMB priors"
if args.bare_R:
    model_name += ", R from the bare Ω_m"

write_summary(
    out_path=out_dir+f"{out_prefix}_summary.json",
    model_name=model_name,
    param_names=param_names,
    post_chain=post,
    chain_post_burn=chain[burn:],
    log_prob_post=log_prob_post,
    chi2_func=chi2_split,
    bounds_check=bounds_check,
    acceptance=acceptance,
    fixed=fixed,
    extras=extras,
)

corner.corner(post, labels=labels)
plt.savefig(out_dir+f"{out_prefix}_corner.png")

print(f"Done. See {out_dir}{out_prefix}_summary.json")
