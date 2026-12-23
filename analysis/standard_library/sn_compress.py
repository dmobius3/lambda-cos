"""The Pantheon+ term in a form a few kilobytes long. A fit's residual is 5 log10 of a distance ratio, smooth in redshift, so knots
in ln z carry it. For each sample χ² = c + |R d + r|², with d = 5 log10(D_fit/D_ref) at the knots, D the comoving distance in units
of c/H0, and M_B minimized out.

usage: python -B sn_compress.py      Writes sn_compressed.json, and prints four exact values beside the compressed ones.
"""
import json, pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from core import sample, np, G, ct
from scipy.interpolate import CubicSpline
out = {"what": "the Pantheon+ term, compressed: chi^2 = c + |R d + r|^2",
    "reference": "flat LCDM, Omega_m = 0.31", "samples": {}}

Eref = np.sqrt(0.31 * (1 + G) ** 3 + 0.69)
Iref = ct(1 / Eref, G, initial=0)
for name, full in (("z > 0.01", False), ("full file", True)):
    n, w, one = sample(full)
    z = n["z_sn"]
    kn = np.exp(np.linspace(np.log(z.min() * 0.999), np.log(z.max() * 1.001), 40))
    x = w(5 * np.log10((1 + n["z_hel"]) * np.interp(z, G, Iref)) - n["m"])
    x -= one * (one @ x)
    M = w(CubicSpline(np.log(kn), np.eye(40))(np.log(z)))
    M -= np.outer(one, one @ M)
    Q, R = np.linalg.qr(M)
    r = Q.T @ x
    out["samples"][name] = {"n": len(z), "knots": kn.tolist(), "R": R.tolist(), "r": r.tolist(),
        "c": float(x @ x - r @ r)}
    for A, B, C in ((0.2927, 0.1751, 0.5322), (0.3226, -0.0076, 0.685), (0.29, 0.306, 0.404),
        (0.304, 0, 0.696)):
        E = np.sqrt(A * (1 + G) ** 3 + B * (1 + G) + C)
        I = ct(1 / E, G, initial=0)
        y = w(5 * np.log10((1 + n["z_hel"]) * np.interp(z, G, I)) - n["m"])
        y -= one * (one @ y)
        d = 5 * np.log10(CubicSpline(G, I)(kn) / CubicSpline(G, Iref)(kn))
        u = R @ d + r
        print(name, A, B, "exact", round(float(y @ y), 4), "compressed",
            round(float(u @ u) + out["samples"][name]["c"], 4))

(HERE / "sn_compressed.json").write_text(json.dumps(out) + "\n")
