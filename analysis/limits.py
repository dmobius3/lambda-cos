"""The 95% limit on s0 with Ω_Λ free, where the posterior of s0 peaks, and two readings of the w_eff criterion.

On the standard sample.
1. literal   the criterion of criterion_matter.py with the CMB distance priors: the significance of
             w_eff(z) < -1 for A or A + B in R, and the same for flat ΛCDM, where B = 0 and w_eff < -1 at every
             redshift exactly when Ω_m < 0.315.
2. variable  with 1 - Ω_Λ subtracted, the redshift where X = C - B [(1+z)³ - (1+z)] reaches zero in the two best
             fits without the CMB.
3. limit     the 95% limit on s0 from supernovae and BAO with Ω_Λ free, by direct integration, without
             radiation, as the SN+BAO fits have it, and with it.
4. mode      the posterior of s0 at Ω_Λ = 0.685 by the same integration: where it is highest, and its 95%
             limit, to compare with the chain's.

usage: python -B -u limits.py                Writes records/limits.json. Needs sign_fits.json and cmb_grid.json.
"""
from core import *
from scipy.interpolate import RectBivariateSpline
F = json.loads((REC / "sign_fits.json").read_text())["fits"]
n, w, one_ = sample(False)
D = n["bao"].value.values
r0 = w(5 * np.log10(1 + n["z_hel"]) - n["m"])
r0 -= one_ * (one_ @ r0)
OBS = np.array([1.7502, 301.47])
rec = {"what": __doc__.split("\n")[0], "subtracted": OM}


# 1 and 2
def resid(a, b, h, bare):
    c = 1 - a - b - OR
    f = lambda z: a * (1 + z) ** 3 + b * (1 + z) + c
    e2 = f(G) + OR * (1 + G) ** 4
    if not e2.min() > 0 or a + b <= 0:
        return np.full(len(n["m"]) + 15, 1e3)
    E = np.sqrt(e2)
    x = w(5 * np.log10((1 + n["z_hel"]) * np.interp(n["z_sn"], G, ct(1 / E, G, initial=0))) - n["m"])
    return np.concatenate([WB @ (bao(E, h) - D), x - one_ * (one_ @ x),
            WC @ (cmb(f, a + b if bare else a, h) - OBS)])


def low(f, starts, scale):
    return min((least_squares(f, s, x_scale=scale, xtol=1e-13, ftol=1e-13, gtol=1e-13) for s in starts),
        key=lambda r: r.cost)

flat = low(lambda p: resid(p[0], 0.0, p[1] * H0, False), ([0.303, 1.0],), [.01, .01])
at = low(lambda p: resid(OM, 0.0, p[0] * H0, False), ([1.0],), [.01])
fl = 2 * flat.cost
assert abs(fl - F["with_cmb"]["chi2_flat_LCDM"]) < 2e-3, fl
rec["literal"] = {"flat LCDM": dict(Om=float(flat.x[0]), sigma=float(np.sqrt(2 * at.cost - fl)))}
for name, bare in (("A in R", False), ("A + B in R", True)):
    k = "with_cmb_bare" if bare else "with_cmb"
    b = low(lambda p: resid(p[0], p[1], p[2] * H0, bare), ([0.30, 0.004, 1.0], [0.304, 0.012, 1.0]),
        [.01, .01, .01])
    top = 2 * b.cost
    A_, B_ = map(float, b.x[:2])
    assert abs(top - F[k]["chi2"]) < 2e-3 and abs(A_ - F[k]["A"]) < 1e-4, (top, A_)

    def sig(z):
        y2 = (1 + z) ** 2
        e = low(lambda p: resid(p[0], 3 * (OM - p[0]) * y2, p[1] * H0, bare),
            ([0.31, 1.0], [0.3149, 1.0], [0.303, 1.0]), [.01, .01])
        return float(np.sqrt(max(2 * e.cost - top, 0))) * (1 if 3 * (A_ - OM) * y2 + B_ < 0 else -1)
    rec["literal"][name] = dict(A=A_, B=B_, chi2=top,
        sigma={str(z): sig(z) for z in (0.0, 0.5, 1.0, 1.5, 2.0, 2.33)})

print(json.dumps(rec["literal"], indent=1))
rec["variable"] = {k: brentq(lambda z: F[k]["C"] - F[k]["B"] * ((1 + z) ** 3 - (1 + z)), 0.01,
        5) for k in ("standard", "full_file")}
print(rec["variable"])
# each best fit is the flat LCDM limit
rec["Lcos_alpha_at_its_best_fit"] = {"SN+BAO": F["standard"]["Om_flat"],
    "full file": F["full_file"]["Om_flat"], "with CMB priors": F["with_cmb"]["Om_flat"]}


# 3 and 4
def lnp(s, a, rad, c=None):
    """ln of the likelihood integrated over M_B (exactly) and H0 r_d (on a grid)"""
    c = 1 - a * (1 - s * s) - rad if c is None else c
    E = np.sqrt(a * (1 + G) ** 3 - a * s * s * (1 + G) + c + rad * (1 + G) ** 4)
    x = PM @ muk(E) + r0
    sn = x @ x - R2
    U = np.array([-0.03, 0.0, 0.03])
    q = np.polyfit(U, [((WB @ (bao(E, H0 / (1 + u)) - D)) ** 2).sum() for u in U], 2)
    h = np.linspace(9300, 10900, 801)
    v = np.polyval(q, H0 / h - 1)
    m = v.min()
    return -(sn + m) / 2 + np.log(np.trapezoid(np.exp(-(v - m) / 2), h))

R2 = r0 @ r0
quant = lambda x, p, f: float(np.interp(f, (k := ct(p, x, initial=0)) / k[-1], x))
s, a = np.linspace(0.001, 0.85, 86), np.linspace(0.258, 0.350, 31)
S, Af = np.unique(np.r_[np.linspace(s[0], s[-1], 2401), np.geomspace(s[0], s[-1], 1201)]), np.linspace(a[0],
    a[-1], 1201)
rec["limit"] = {}
for name, rad in (("without radiation", 0.0), ("with radiation", OR)):
    L = np.array([[lnp(x, y, rad) for y in a] for x in s])

    def bound(L, s, a):
        P = RectBivariateSpline(s, a, L)(S, Af)
        P = np.exp(P - P.max())
        J = 1 - S[:, None] ** 2
        o = 1 - rad - Af[None] * J
        return quant(S, np.trapezoid(P * J * ((o > 0.5) & (o < 0.85)), Af, axis=1), 0.95)
    rec["limit"][name] = dict(s0_95UL=bound(L, s, a), half_grid=bound(L[::2, ::2], s[::2], a[::2]))

print(rec["limit"])
g = json.loads((REC / "cmb_grid.json").read_text())["SN+BAO, Omega_L free"]["s0_95UL"]
assert abs(rec["limit"]["with radiation"]["s0_95UL"] - g) < 1e-3, g
x = np.linspace(0.001, 0.30, 300)
l = np.array([lnp(v, OM / (1 - v * v), 0.0, 1 - OM) for v in x])
p = np.exp(l - l.max())
rec["mode"] = dict(s0_at_maximum=float(x[p.argmax()]), falls_from_there=bool((np.diff(l) < 0).all()),
    s0_95UL=quant(x, p, 0.95), half_grid=quant(x[::2], p[::2], 0.95))
print(rec["mode"])
(REC / "limits.json").write_text(json.dumps(rec, indent=1) + "\n")
