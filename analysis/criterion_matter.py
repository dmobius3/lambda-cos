"""How significant is w_eff < -1 when 0.315 (1+z)³ is removed as matter while Ω_Λ is free?

X = E² - 0.315 y³ with y = 1 + z, so w_eff(z) < -1 where X > 0 and X' = 3 (A - 0.315) y² + B < 0. Each
condition is tested on its own, by repeating the fit on its boundary; the square root of the rise in χ² above
the free fit is its nominal significance.
sigma            X falls at z: the boundary is X'(z) = 0, B = 3 (0.315 - A) y². Negative where the best fit has
                 X' > 0. X(0) = 0.685 whatever the fit, so X' < 0 at z puts w_eff below -1 somewhere from 0 to z,
                 and this is also the significance of that.
sigma_positive   X is positive at z: the boundary is X(z) = 0.
both             w_eff < -1 at one given z needs both, so its significance there is the smaller of the two. The
                 redshift where that is largest, and its value.
SN+BAO, on the standard sample and on the full supernova file; limits.py and growth_variants.py add the CMB
priors, for sigma alone.

usage: python -B -u criterion_matter.py      Writes records/criterion_matter.json (seconds).
"""
from core import *
rec = {"what": __doc__.split("\n")[0], "subtracted": OM, "samples": {}}
for name, full in (("standard", False), ("full_file", True)):
    S = sample(full)
    n, w, one_ = S
    D = n["bao"].value.values
    top, B, C = chi2(S)
    A_ = 1 - B - C

    def edge(y, limit=False):
        """chi^2 minimized on X'(z) = 0; limit: A = 0.315, where the boundary goes as z grows without bound"""
        def r(p):
            a, b, h = (OM, p[0], p[1] * H0) if limit else (p[0], 3 * (OM - p[0]) * y * y, p[1] * H0)
            e2 = a * (1 + G) ** 3 + b * (1 + G) + 1 - a - b
            if not e2.min() > 0:
                return np.full(len(n["m"]) + 13, 1e3)
            E = np.sqrt(e2)
            x = w(5 * np.log10((1 + n["z_hel"]) * np.interp(n["z_sn"], G, ct(1 / E, G, initial=0))) - n["m"])
            return np.concatenate([WB @ (bao(E, h) - D), x - one_ * (one_ @ x)])
        return min(2 * float(least_squares(r, [s, 1.01], x_scale=[0.01, 0.01], xtol=1e-12, ftol=1e-12,
                    gtol=1e-12).cost) for s in ((0.0, 0.1) if limit else (0.30, 0.312)))

    def edge0(y):
        """chi^2 minimized on X(z) = 0"""
        def r(p):
            a, h = p[0], p[1] * H0
            b = ((OM - a) * y**3 - 1 + a) / (y - 1)
            e2 = a * (1 + G) ** 3 + b * (1 + G) + 1 - a - b
            if not e2.min() > 0:
                return np.full(len(n["m"]) + 13, 1e3)
            E = np.sqrt(e2)
            x = w(5 * np.log10((1 + n["z_hel"]) * np.interp(n["z_sn"], G, ct(1 / E, G, initial=0))) - n["m"])
            return np.concatenate([WB @ (bao(E, h) - D), x - one_ * (one_ @ x)])
        return min(2 * float(least_squares(r, [s, 1.01], x_scale=[0.01, 0.01], xtol=1e-12, ftol=1e-12,
                    gtol=1e-12).cost) for s in (0.26, 0.30))
    slope = lambda y: 3 * (A_ - OM) * y * y + B
    X_ = lambda y: (A_ - OM) * y**3 + B * y + C
    sig = lambda z: float(np.sqrt(max(edge(1 + z) - top, 0))) * (1 if slope(1 + z) < 0 else -1)
    pos = lambda z: float(np.sqrt(max(edge0(1 + z) - top, 0))) * (1 if X_(1 + z) > 0 else -1)
    two = brentq(lambda z: sig(z) - 2, 2.0, 3.5, xtol=1e-4)
    meet = brentq(lambda z: sig(z) - pos(z), 1.5, 2.7, xtol=1e-4)     # one rises with z there, the other falls
    rec["samples"][name] = dict(A=A_, B=B, C=C, chi2=top, turn=float(np.sqrt(B / (3 * (OM - A_))) - 1),
        sigma={str(z): sig(z) for z in (0.0, 1.0, 1.5, 2.0, 2.33)},
        sigma_positive={str(z): pos(z) for z in (1.0, 1.5, 2.0, 2.33)}, both={"z": meet, "sigma": sig(meet)}, X_at_2p33=X_(3.33), two_sigma_at=two,
        X_there=X_(1 + two), sigma_at_infinite_z=float(np.sqrt(edge(0, True) - top)))
    print(name, json.dumps(rec["samples"][name]))

(REC / "criterion_matter.json").write_text(json.dumps(rec, indent=1) + "\n")
