"""The clock: the squared rate in terms of the wave, the class of clocks it belongs to, and what the sine stands in for.

1. identity  with S = sin(t/2) and Ψ = cos(t/2), dS/dt = Ψ/2 and the squared rate at n = -1/2 is Ψ²/(4 S³), so
             K = (1+z)³ Ψ²/Ψ0². With no cosmological constant τ is cosmic time and the squared rate is H².
2. class     for a smooth clock that is odd in t, (dS/dt)² = c² (1 - k S² + ...) with c = S'(0) and
             k = -S'''(0)/c³. k > 0 for clocks that slow at first.
3. stand-in  how far the distances of other slowing clocks are from the sine's, up to z = 2.33, at the same k s0²
             with the matter coefficient fitted; and how far flat ΛCDM's are.
4. shares    S² today at two limits on s0, and the phase.

usage: python -B -u clock.py                 Writes records/clock.json (seconds).
"""
import json, os, pathlib
import numpy as np
from scipy.integrate import cumulative_trapezoid as ct
from scipy.optimize import minimize_scalar
REC = pathlib.Path(os.environ.get("LCOS_ANALYSIS_OUT") or pathlib.Path(__file__).resolve().parent / "records")
REC.mkdir(parents=True, exist_ok=True)
rec = {"what": __doc__.split("\n")[0]}
z = np.linspace(0, 2.33, 2331)
# 1
s0 = 0.42
t = np.linspace(1e-4, 2 * np.arcsin(s0), 400001)
S, P = np.sin(t / 2), np.cos(t / 2)
tau = ct(S**0.5, t, initial=0)
H = np.gradient(np.log(S), tau)[2000:-5]
y = (s0 / S)[2000:-5]
K = (y**3 - s0**2 * y) / (1 - s0**2)
rec["identity"] = dict(rate_squared_vs_K=float(np.abs((H / (P[-1] / (2 * s0**1.5)))**2 / K - 1).max()),
    Psi_form=float(np.abs(y**3 * P[2000:-5]**2 / P[-1]**2 / K - 1).max()))

assert max(rec["identity"].values()) < 1e-5
# 2: S(t), (dS/dt)^2/c^2 as an exact function of S, k, c
C = {"sin(t/2)": (lambda t: np.sin(t / 2), lambda S: 1 - S**2, 1.0, 0.5),
    "tanh(t)": (np.tanh, lambda S: (1 - S**2)**2, 2.0, 1.0),
    "t/sqrt(1+t^2)": (lambda t: t / np.sqrt(1 + t * t), lambda S: (1 - S**2)**3, 3.0, 1.0),
    "arctan(t)": (np.arctan, lambda S: np.cos(S)**4, 2.0, 1.0),
    "t": (lambda t: t, lambda S: 1 + 0 * S, 0.0, 1.0),
    "sinh(t/2)": (lambda t: np.sinh(t / 2), lambda S: 1 + S**2, -1.0, 0.5)}

u = np.linspace(-0.6, 0.6, 4001)
for n, (f, g, k, c) in C.items():
    d = np.gradient(f(u), u, edge_order=2)
    assert np.allclose((d / c)[5:-5]**2, g(f(u))[5:-5], rtol=1e-6) and np.allclose(f(u), -f(-u)), n
    h = 0.02
    d3 = (f(2 * h) - 2 * f(h) + 2 * f(-h) - f(-2 * h)) / (2 * h**3)
    assert abs(-d3 / c**3 - k) < 5e-3, (n, d3)
    e = 1e-3
    assert abs((1 - g(e)) / e**2 - k) < 1e-4


# 3
def compare(e1, e0):
    D = lambda e: ct(1 / e, z, initial=0)[1:]
    return float(np.abs(D(e1) / D(e0) - 1).max()), float(np.abs(e1 / e0 - 1).max())


def fitted(shape, e0):
    f = lambda q: compare(np.sqrt(q * shape + 1 - q), e0)[0]
    b = minimize_scalar(f, bounds=(0.2, 0.4), method="bounded", options=dict(xatol=1e-9))
    D_, E_ = compare(np.sqrt(b.x * shape + 1 - b.x), e0)
    return dict(distance=D_, H=E_, matter=float(b.x))

A = 0.302
rec["stand_in"] = {}
for s0 in (0.153, 0.42):
    a = A * (1 - s0**2)
    sh = lambda g, x: (1 + z)**3 * g(x / (1 + z)) / g(x)
    e0 = np.sqrt(a * sh(C["sin(t/2)"][1], s0) + 1 - a)
    row = {n: fitted(sh(g, s0 / np.sqrt(k)), e0) for n,
        (_, g, k, _c) in C.items() if k > 0 and n != "sin(t/2)"}
    row["flat LCDM"] = fitted((1 + z)**3, e0)
    rec["stand_in"][str(s0)] = row
    print(s0, {n: (f"{100 * v['distance']:.4f}%", f"H {100 * v['H']:.3f}%") for n, v in row.items()})
# 4
rec["shares"] = {str(s): dict(S2=s * s, Psi2=1 - s * s, phase=float(2 * np.arcsin(s)),
        of_the_clock=float(2 * np.arcsin(s) / np.pi)) for s in (0.153, 0.42)}
print(rec["shares"], rec["identity"])
(REC / "clock.json").write_text(json.dumps(rec, indent=1) + "\n")
