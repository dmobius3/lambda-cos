"""The same fits in Python's standard library alone: E² = A(1+z)³ + B(1+z) + C and the w(z) templates, against DESI DR2 BAO, a
compressed form of the Pantheon+ term (sn_compressed.json) and the Planck distance priors.

Written separately from the numpy code in the folder above, so agreement between the two is a check.
"""
import csv, json, math, pathlib
D = pathlib.Path(__file__).resolve().parent
DATA = D.parents[1] / "data"
X5 = (0.0, 0.5384693101056831, -0.5384693101056831, 0.9061798459386640, -0.9061798459386640)
W5 = (0.5688888888888889, 0.4786286704993665, 0.4786286704993665, 0.2369268850561891, 0.2369268850561891)
BAO = [(float(r["z_eff"]), r["observable"],
        float(r["value"])) for r in csv.DictReader(open(DATA / "desi_dr2_bao.csv"))]
# DESI's released covariance, put in the order of desi_dr2_bao.csv: DESI's files list D_H before D_M at z = 2.33
SOURCE = DATA / "desi_dr2_bao_source"
AS_RELEASED = [l.split() for l in open(SOURCE / "desi_gaussian_bao_ALL_GCcomb_mean.txt")
    if not l.startswith("#")]

RAW = [[float(x) for x in l.split()] for l in open(SOURCE / "desi_gaussian_bao_ALL_GCcomb_cov.txt")]
ORDER = [[(float(z), q[:2]) for z, _, q in AS_RELEASED].index((z, q[:2])) for z, q, _ in BAO]
COV = [[RAW[i][j] for j in ORDER] for i in ORDER]
SN = json.loads((D / "sn_compressed.json").read_text())["samples"]
H0RD = 67.4 * 147.1
CL = 299792.458
OR = 9.15e-5
RAT = 147.05 / 144.39


def chol(M):
    n = len(M)
    L = [[0.0] * n for _ in M]
    for i in range(n):
        for j in range(i + 1):
            s = M[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
            L[i][j] = math.sqrt(s) if i == j else s / L[j][j]
    return L


def white(L, v):
    y = []
    for i, x in enumerate(v):
        y.append((x - sum(L[i][k] * y[k] for k in range(i))) / L[i][i])
    return y

LB = chol(COV)
LC = chol([[0.0046**2, 0.46 * 0.0046 * 0.09], [0.46 * 0.0046 * 0.09, 0.09**2]])


def chi_int(e2, nodes):
    """int_0^z dz/E at each of the sorted nodes; five-point Gauss on steps of at most 0.05"""
    out, a, s = [], 0.0, 0.0
    for b in nodes:
        k = max(1, math.ceil((b - a) / 0.05))
        h = (b - a) / k
        for i in range(k):
            c = a + (i + 0.5) * h
            s += h / 2 * sum(w / math.sqrt(e2(c + h / 2 * x)) for x, w in zip(X5, W5))
        out.append(s)
        a = b
    return out


def bao(e2, h):
    zs = sorted({z for z, _, _ in BAO})
    I = dict(zip(zs, chi_int(e2, zs)))
    out = []
    for z, k, _ in BAO:
        m, d = CL / h * I[z], CL / h / math.sqrt(e2(z))
        out.append((z * m * m * d) ** (1 / 3) if "V" in k else m if "M" in k else d)
    return out

REF = {n: chi_int(lambda z: 0.31 * (1 + z) ** 3 + 0.69, s["knots"]) for n, s in SN.items()}


def sn(e2, name):
    s = SN[name]
    d = [5 * math.log10(a / b) for a, b in zip(chi_int(e2, s["knots"]), REF[name])]
    return [sum(x * y for x, y in zip(R, d)) + r for R, r in zip(s["R"], s["r"])]


def cmb(e2, om, h):
    n, L, s = 60, math.log(1091.0), 0.0
    for i in range(n):
        for x, w in zip(X5, W5):
            u = L / n * (i + 0.5 + x / 2)
            z = math.exp(u) - 1
            s += L / n / 2 * w * math.exp(u) / math.sqrt(e2(z) + OR * (1 + z) ** 4)
    return [math.sqrt(om) * s, math.pi * CL * RAT / h * s]


def lsq(f, x, step):
    """Gauss-Newton with halving, numerical derivatives; returns (chi2, x)"""
    x = list(x)
    r = f(x)
    c = sum(a * a for a in r)
    for _ in range(60):
        n = len(x)
        J = []
        for i in range(n):
            u, v = x[:], x[:]
            u[i] += step[i]
            v[i] -= step[i]
            J.append([(a - b) / (2 * step[i]) for a, b in zip(f(u), f(v))])
        M = [[sum(a * b for a, b in zip(J[i], J[j])) for j in range(n)] for i in range(n)]
        g = [-sum(a * b for a, b in zip(J[i], r)) for i in range(n)]
        L = chol([[M[i][j] + (1e-12 * M[i][i] if i == j else 0) for j in range(n)] for i in range(n)])
        y = white(L, g)
        d = [0.0] * n
        for i in reversed(range(n)):
            d[i] = (y[i] - sum(L[k][i] * d[k] for k in range(i + 1, n))) / L[i][i]
        t = 1.0
        while True:
            try:
                q = f([a + t * b for a, b in zip(x, d)])
                e = sum(a * a for a in q)
            except ValueError:
                e = math.inf
            if e <= c or t < 1e-6:
                break
            t /= 2
        if e > c or c - e < 1e-13 * (1 + c) and t == 1:
            return min(c, e), ([a + t * b for a, b in zip(x, d)] if e <= c else x)
        x, r, c = [a + t * b for a, b in zip(x, d)], q, e
    return c, x


# ---------- B with either sign
def sign_fit(sample=None, use_bao=True, use_cmb=False, bare=False, C=None, B=None):
    """(chi2, A, B, C); B or C may be held"""
    rad = OR if use_cmb else 0.0

    def parts(p):
        q = list(p)
        b = B if B is not None else q.pop(0)
        c = C if C is not None else q.pop(0)
        return 1 - b - c - rad, b, c, q.pop(0) if q else 1.0

    def f(p):
        a, b, c, h = parts(p)
        g = lambda z: a * (1 + z) ** 3 + b * (1 + z) + c
        e = lambda z: g(z) + rad * (1 + z) ** 4
        o = []
        if use_bao:
            o += white(LB, [x - v for x, (_, _, v) in zip(bao(e, h * H0RD), BAO)])
        if sample:
            o += sn(e, sample)
        if use_cmb:
            o += white(LC, [x - y for x, y in zip(cmb(g, a + b if bare else a, h * H0RD), (1.7502, 301.47))])
        return o
    x0 = ([0.02] if B is None else []) + ([0.68 - (B or 0)] if C is None else []) + [1.01]
    c2, x = lsq(f, x0, [1e-4] * len(x0))
    a, b, c, _ = parts(x)
    return c2 + (SN[sample]["c"] if sample else 0), a, b, c


def lean(**k):
    t = sign_fit(**k)
    z = sign_fit(**{**k, "B": 0.0})
    d = t[0] - z[0]
    return {"A": t[1], "B": t[2], "C": t[3], "dchi2": d, "sigma": math.copysign(math.sqrt(max(-d, 0)), t[2]),
        "flat_Om": 1 - z[3]}


# ---------- templates fitted to noise-free BAO distances, H0 r_d held at the mock's value
DE = {"CPL": lambda z, w, a: (1 + z) ** (3 * (1 + w + a)) * math.exp(-3 * a * z / (1 + z)), "BA": lambda z, w,
    a: (1 + z) ** (3 * (1 + w)) * (1 + z * z) ** (1.5 * a), "JBP": lambda z, w,
    a: (1 + z) ** (3 * (1 + w)) * math.exp(1.5 * a * (z / (1 + z)) ** 2), "wCDM": lambda z, w,
    a: (1 + z) ** (3 * (1 + w))}


def poly(z, w0, w1, w2):
    u = z / (1 + z)
    return (1 + z) ** (3 * (1 + w0 + w1 + w2)) * math.exp(-3 * (w1 * u + w2 * (u + u * u / 2)))

FZ = {"CPL": lambda z: z / (1 + z), "BA": lambda z: z * (1 + z) / (1 + z * z),
    "JBP": lambda z: z / (1 + z) ** 2, "wCDM": lambda z: 0.0}


def clock(s0, om=0.315):
    a = om / (1 - s0**2)
    return lambda z: a * (1 + z) ** 3 - a * s0**2 * (1 + z) + 1 - om


def best_vacuum(s0, name):
    """the Omega_Lambda that fits the supernovae and BAO best at a given s0, H0 r_d fitted too"""
    return lsq(lambda p: (lambda e: white(LB, [x - v for x, (_, _, v) in zip(bao(e, p[1] * H0RD), BAO)])
            + sn(e, name))(clock(s0, 1 - p[0])), [0.70, 1.01], [1e-4, 1e-4])[1][0]


def lcdm(a):
    return lambda z: a * (1 + z) ** 3 + 1 - a


def crossing(y):
    zs = [i * 0.001 for i in range(2331)]
    v = [y(z) for z in zs]
    return [round(z, 2) for z, a, b in zip(zs, v, v[1:]) if a * b < 0 and max(map(abs, v)) > 1e-6]


def template(t, truth, om=None):
    m = bao(truth, H0RD)
    k = 3 if t == "poly" else 1 if t == "wCDM" else 2

    def f(p):
        q = list(p)
        o = om if om is not None else q.pop(0)
        g = (lambda z: poly(z, *q)) if t == "poly" else (lambda z: DE[t](z, q[0], q[1] if k == 2 else 0))
        return white(LB, [x - y for x, y in zip(bao(lambda z: o * (1 + z) ** 3 + (1 - o) * g(z), H0RD), m)])
    x0 = ([0.32] if om is None else []) + [-1.0] + [0.0] * (k - 1)
    c, x = lsq(f, x0, [1e-4] * len(x0))
    q = x[:]
    o = om if om is not None else q.pop(0)
    w = (lambda z: 1 + q[0] + q[1] * z / (1 + z) + q[2] * (z / (1 + z)) ** 2) if t == "poly" else (lambda z: 1
        + q[0] + (q[1] * FZ[t](z) if k == 2 else 0))
    return {"Om": o, "p": q, "chi2": c, "crosses": crossing(w),
        "above": min(w(i * 0.01) for i in range(234)) > 1e-6}


# ---------- the same templates with H0 r_d fitted too, and with CMB priors or supernova distances of the same noise-free history added
def template2(t, truth, om=None, w0=None, hold=False, cmb_om=None, sample=None):
    """om, w0: held values, or None to fit; hold: H0 r_d held; cmb_om: the density the CMB is taken to measure in the input (None: no CMB); sample: whose supernovae"""
    rad = OR if cmb_om else 0.0
    g0 = lambda z: truth(z) - rad
    e0 = lambda z: g0(z) + rad * (1 + z) ** 4
    mb = bao(e0, H0RD)
    mc = cmb(g0, cmb_om, H0RD) if cmb_om else None
    ms = sn(e0, sample) if sample else None

    def parts(p):
        q = list(p)
        h = 1.0 if hold else q.pop(0)
        o = om if om is not None else q.pop(0)
        return h, o, w0 if w0 is not None else q.pop(0), q.pop(0)

    def res(p):
        h, o, w, a = parts(p)
        g = lambda z: o * (1 + z) ** 3 + (1 - o - rad) * DE[t](z, w, a)
        e = lambda z: g(z) + rad * (1 + z) ** 4
        r = white(LB, [x - y for x, y in zip(bao(e, h * H0RD), mb)])
        if cmb_om:
            r += white(LC, [x - y for x, y in zip(cmb(g, o, h * H0RD), mc)])
        if sample:
            r += [x - y for x, y in zip(sn(e, sample), ms)]
        return r

    def f(p):
        try:
            return res(p)
        except (OverflowError, ZeroDivisionError):
            raise ValueError("outside the fit's range")
    best = []  # with CMB priors JBP can have two minima, so those fits start on both sides of w0 = -1
    for H, O, W, A in ((1.0, 0.32, -1.0, 0.0),) + (((0.84, 0.448, 0.5, -5.5),) if cmb_om else ()):
        x0 = ([] if hold else [H]) + ([O] if om is None else []) + ([W] if w0 is None else []) + [A]
        try:
            best.append(lsq(f, x0, [1e-4] * len(x0)))
        except ValueError:
            pass
    out = []
    for c, x in sorted(best, key=lambda y: y[0]):
        h, o, w, a = parts(x)
        out.append({"h": h, "Om": o, "p": [w, a], "chi2": c,
                "crosses": crossing(lambda z: 1 + w + a * FZ[t](z))})
    if len(out) == 2 and abs(out[0]["p"][0] - out[1]["p"][0]) > 0.02:
        out[0]["other"] = out[1]
    return out[0]


def turned(name, s0):
    """the held and fitted density on an input whose own Omega_Lambda is fitted, for the clock and for flat LCDM with the same (1+z)^3 coefficient"""
    o = best_vacuum(s0, name)
    a = (1 - o) / (1 - s0**2)
    return {"Omega_L": o, "alpha": a,
        "fits": {f"{lab} | {t} | {k} | H0rd {'held' if h else 'fitted'}": template2(t, tr, om, hold=h)
            for lab, tr in (("clock", clock(s0, 1 - o)), ("flat LCDM", lcdm(a))) for t in ("CPL", "BA", "JBP")
            for k, om in (("held", 0.315), ("fitted", None)) for h in (True, False)}}

TURNED = (("full file", 0.171), ("z > 0.01", 0.153))


# ---------- the 95% limit on s0 with Omega_Lambda free between 0.5 and 0.85: flat priors, H0 r_d at its best value for each pair
def limit(name, ns=60, nc=50, top=0.8):
    wv = white(LB, [v for _, _, v in BAO])
    G = []
    for i in range(ns):
        s = (i + 0.5) * top / ns
        row = []
        for j in range(nc):
            o = 0.5 + 0.35 * (j + 0.5) / nc
            a = (1 - o) / (1 - s * s)
            e = lambda z: a * (1 + z) ** 3 - a * s * s * (1 + z) + o
            m = white(LB, bao(e, H0RD))
            q = sum(x * v for x, v in zip(m, wv)) / sum(x * x for x in m)
            row.append(sum((q * x - v) ** 2 for x, v in zip(m, wv)) + sum(x * x for x in sn(e, name)))
        G.append(row)
    lo = min(map(min, G))
    p = [sum(math.exp((lo - c) / 2) for c in r) for r in G]
    T = 0.95 * sum(p)
    acc = 0.0
    for i, x in enumerate(p):
        if acc + x >= T:
            return (i + (T - acc) / x) * top / ns
        acc += x
