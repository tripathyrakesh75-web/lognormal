#!/usr/bin/env python3
"""
All the Python code for the paper in one file.

    python all_code.py            # write the scripts to rev/, ext/, new/ and run them all
    python all_code.py --extract  # only write the scripts

The full run takes about 20 minutes on one core and needs about 3 GB of memory.
Each script is kept as its own block below and runs in its own process, because
they reuse variable names.
"""
import os
import subprocess
import sys

SOURCES = {}


# ==========================================================================================
# rev/study_rev.py
# ==========================================================================================
SOURCES['rev/study_rev.py'] = r'''#!/usr/bin/env python3
"""
Revision study: independent checks, mesh/correlation-length resolution, Gaussian-tail law with
confidence intervals, bound tightness for indeterminate beams, importance-sampling reference
for lognormal-field failure probabilities, and a tail test for an indeterminate Gaussian-field beam.

Usage (run from this folder):
    python3 study_rev.py A B J I          # fast deterministic checks
    python3 study_rev.py C D              # Gaussian tail law, sample-mean behaviour   (~4 min)
    python3 study_rev.py E F              # compliance-bound tightness, mesh study     (~6 min)
    python3 study_rev.py G H              # importance sampling, indeterminate tail    (~4 min)
Each call writes res_<sections>.json, figs/*.pdf and tab_*.tex.  Random seeds are fixed.
"""
import sys, json, time, warnings
from fractions import Fraction
from math import factorial
import numpy as np
from scipy import integrate, optimize
from scipy.stats import norm, chi2, beta as betad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
T0 = time.time()
C_G, C_L, C_K, C_3 = "#1f5fa8", "#d4571a", "#2b2b2b", "#2a8a4a"
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
L, B, D = 1.0, 0.012, 0.010
I = B * D ** 3 / 12.0
E0 = 2.0e11
P = 30.0
res = {}


def tlog(msg):
    print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)


# ----------------------------------------------------------------------------------------------
# common objects
# ----------------------------------------------------------------------------------------------
def corr(n, theta):
    x = (np.arange(n) + 0.5) / n
    return np.exp(-np.abs(x[:, None] - x[None, :]) / theta)


def chol(A):
    return np.linalg.cholesky(A + 1e-12 * np.eye(A.shape[0]))


def kern(case, x):
    if case == "tip":
        return (1 - x) ** 2
    if case == "udl":
        return (1 - x) ** 3
    if case == "ss":
        return np.where(x <= 0.5, x ** 2, (1 - x) ** 2)
    raise ValueError(case)


def weights(case, n):
    gx, gw = np.polynomial.legendre.leggauss(6)
    e = np.linspace(0, 1, n + 1)
    a, b = e[:-1, None], e[1:, None]
    xq = 0.5 * (b - a) * gx[None, :] + 0.5 * (a + b)
    w = (kern(case, xq) * gw[None, :]).sum(1)
    return w / w.sum()


def cant_weights(n):
    e = np.arange(n)
    return ((n - e) ** 3 - (n - e - 1) ** 3) / n ** 3


def gamma_continuum(theta):
    t = np.longdouble(theta)
    return float(18 * (t / 5 - t ** 2 / 2 + 2 * t ** 3 / 3 - 4 * t ** 6
                       + 2 * (t ** 4 + 2 * t ** 5 + 2 * t ** 6) * np.exp(-1 / t)))


class LogN:
    def __init__(self, sigma, theta, n):
        self.sigma, self.theta, self.n = sigma, theta, n
        self.s2 = np.log1p(sigma ** 2)
        self.R = corr(n, theta)
        self.Rg = np.log1p(sigma ** 2 * self.R) / self.s2
        self.Lg = chol(self.Rg)

    def X(self, M, rng):
        Z = rng.standard_normal((self.n, M))
        return np.exp(-np.sqrt(self.s2) * (self.Lg @ Z) + self.s2 / 2)


def moments(w, R, sigma):
    A = 1.0 + sigma ** 2 * R
    m1 = 1.0 + sigma ** 2
    m2 = m1 ** 2 * (w @ A @ w)
    m3 = m1 ** 3 * np.einsum("i,j,k,ij,ik,jk->", w, w, w, A, A, A, optimize=True)
    var = m2 - m1 ** 2
    skew = (m3 - 3 * m1 * m2 + 2 * m1 ** 3) / var ** 1.5
    return m1, var, skew


def q_norm(m1, var, p):
    return m1 + norm.isf(p) * np.sqrt(var)


def q_fw(m1, var, p):
    s2 = np.log1p(var / m1 ** 2)
    return m1 * np.exp(-0.5 * s2 + np.sqrt(s2) * norm.isf(p))


def q_sl3(m1, var, skew, p):
    om = optimize.brentq(lambda o: (o + 2) * np.sqrt(o - 1) - skew, 1 + 1e-14, 1e7)
    s2 = np.log(om)
    mL = np.sqrt(var) / np.sqrt(om - 1)
    return (m1 - mL) + np.exp(np.log(mL) - 0.5 * s2 + np.sqrt(s2) * norm.isf(p))


def fw_pf(k, m1, var):
    s2 = np.log1p(var / m1 ** 2)
    mu = np.log(m1) - s2 / 2
    return float(norm.sf((np.log(k) - mu) / np.sqrt(s2)))


def clopper(k, M, a=0.05):
    lo = betad.ppf(a / 2, k, M - k + 1) if k > 0 else 0.0
    hi = betad.ppf(1 - a / 2, k + 1, M - k) if k < M else 1.0
    return float(lo), float(hi)


# ----------------------------------------------------------------------------------------------
# generic finite element beam (Euler-Bernoulli, element-wise constant modulus)
# ----------------------------------------------------------------------------------------------
class FEBeam:
    def __init__(self, n, fixed, f_full):
        self.n = n
        h = L / n
        ke = (I / h ** 3) * np.array([[12, 6 * h, -12, 6 * h], [6 * h, 4 * h * h, -6 * h, 2 * h * h],
                                      [-12, -6 * h, 12, -6 * h], [6 * h, 2 * h * h, -6 * h, 4 * h * h]])
        self.ke = ke
        nd = 2 * (n + 1)
        G = np.zeros((n, nd, nd))
        for e in range(n):
            ix = np.arange(2 * e, 2 * e + 4)
            G[e][np.ix_(ix, ix)] = ke
        free = np.array([i for i in range(nd) if i not in set(fixed)])
        self.free, self.nd = free, nd
        self.G = G[:, free][:, :, free]
        self.nf = len(free)
        self.Gflat = self.G.reshape(n, self.nf * self.nf)
        self.f = f_full[free]
        K0 = np.tensordot(np.full(n, E0), self.G, axes=(0, 0))
        u0 = np.linalg.solve(K0, self.f)
        full = np.zeros(nd)
        full[free] = u0
        U = np.array([full[2 * e:2 * e + 4] @ ke @ full[2 * e:2 * e + 4] for e in range(n)])
        self.s = U / U.sum()
        self.C0 = float(self.f @ u0)
        self.u0 = u0

    def solve(self, E, chunk=10000):
        """returns (compliance f.u, u) for samples E (M, n) in Pa"""
        M = E.shape[0]
        comp = np.empty(M)
        us = []
        for s in range(0, M, chunk):
            K = (E[s:s + chunk] @ self.Gflat).reshape(-1, self.nf, self.nf)
            u = np.linalg.solve(K, np.broadcast_to(self.f, (K.shape[0], self.nf))[..., None])[..., 0]
            comp[s:s + chunk] = u @ self.f
            us.append(u)
        return comp, np.vstack(us)

    def compliance(self, E, chunk=10000):
        return self.solve(E, chunk)[0]


def make_case(name, n):
    nd = 2 * (n + 1)
    f = np.zeros(nd)
    h = L / n
    if name == "CC_P":                       # clamped-clamped, midspan point load
        fixed = [0, 1, 2 * n, 2 * n + 1]
        f[2 * (n // 2)] = P
    elif name == "PC_P":                     # propped cantilever, midspan point load
        fixed = [0, 1, 2 * n]
        f[2 * (n // 2)] = P
    elif name == "CONT_P":                   # two equal spans, load at midpoint of the first span
        fixed = [0, 2 * (n // 2), 2 * n]
        f[2 * (n // 4)] = P
    elif name == "CC_Q":                     # clamped-clamped, uniform load (total P)
        fixed = [0, 1, 2 * n, 2 * n + 1]
        q = P / L
        for e in range(n):
            f[2 * e:2 * e + 4] += np.array([q * h / 2, q * h * h / 12, q * h / 2, -q * h * h / 12])
    elif name == "CANT_P":                   # cantilever tip load (statically determinate)
        fixed = [0, 1]
        f[2 * n] = P
    elif name == "CANT_Q":                   # cantilever, uniform load (total P), statically determinate
        fixed = [0, 1]
        q = P / L
        for e in range(n):
            f[2 * e:2 * e + 4] += np.array([q * h / 2, q * h * h / 12, q * h / 2, -q * h * h / 12])
    elif name == "SS_P":                     # simply supported, midspan point load, statically determinate
        fixed = [0, 2 * n]
        f[2 * (n // 2)] = P
    else:
        raise ValueError(name)
    return FEBeam(n, fixed, f)


# ==============================================================================================
# A. independent analytical / quadrature verification
# ==============================================================================================
def sec_A():
    tlog("A: independent verification")
    out = {}
    w = lambda x: 3 * (1 - x) ** 2

    # (1) closed form Gamma(theta) versus adaptive double quadrature (scipy dblquad, not the same code path)
    rows = []
    for th in (0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 50.0):
        val, err = integrate.dblquad(lambda v, u: 2 * w(u) * w(v) * np.exp(-(u - v) / th), 0, 1,
                                     lambda u: 0.0, lambda u: u, epsabs=1e-13, epsrel=1e-13)
        cf = gamma_continuum(th)
        rows.append(dict(theta=th, quad=val, closed=cf, abs_diff=abs(val - cf), est_err=err))
    out["gamma_quad"] = rows

    # (2) exact rational Laurent series of the closed form in s = 1/theta (large correlation length)
    coef = {}

    def add(p, c):
        coef[p] = coef.get(p, 0) + c

    add(-1, Fraction(18, 5)); add(-2, Fraction(-9)); add(-3, Fraction(12)); add(-6, Fraction(-72))
    for k in range(0, 16):
        ek = Fraction((-1) ** k, factorial(k))
        for p0, c0 in ((-4, 36), (-5, 72), (-6, 72)):
            add(p0 + k, c0 * ek)
    ser = {p: coef[p] for p in sorted(coef) if p <= 3}
    out["series_large_theta"] = {str(p): [c.numerator, c.denominator] for p, c in ser.items()}
    # independent: coefficient of 1/theta is -E|U-V| for U,V iid with density w
    EUV, _ = integrate.dblquad(lambda v, u: abs(u - v) * w(u) * w(v), 0, 1, lambda u: 0.0, lambda u: 1.0,
                               epsabs=1e-13, epsrel=1e-13)
    out["EUV_quad"] = EUV
    out["EUV_series"] = float(-ser[1])

    # (3) small-theta slopes 2*int(what^2) for the three load cases
    from scipy.integrate import quad
    sl = {}
    for case, f in (("tip", lambda u: (3 * (1 - u) ** 2) ** 2),
                    ("udl", lambda u: (4 * (1 - u) ** 3) ** 2),
                    ("ss", lambda u: (12 * u ** 2 if u <= 0.5 else 12 * (1 - u) ** 2) ** 2)):
        v, _ = quad(f, 0, 1, points=[0.5] if case == "ss" else None, epsabs=1e-14, epsrel=1e-14)
        sl[case] = 2 * v
    out["slope_exact"] = sl
    out["slope_fraction"] = {"tip": "18/5", "udl": "32/7", "ss": "18/5"}
    # numerical check: discrete Gamma_N(theta)/theta at small theta (N large), linear extrapolation in theta
    num = {}
    for case in ("tip", "udl", "ss"):
        vals = []
        for th in (0.008, 0.004):
            n = 4000
            wv = weights(case, n)
            x = (np.arange(n) + 0.5) / n
            Rm = np.exp(-np.abs(x[:, None] - x[None, :]) / th)
            vals.append(float(wv @ Rm @ wv) / th)
            del Rm
        num[case] = dict(g008=vals[0], g004=vals[1], extrap=2 * vals[1] - vals[0])
    out["slope_numeric"] = num

    # (4) Gauss-Hermite check of the closed-form moments (no Monte Carlo): N=3 elements
    wv = np.array([0.5, 0.3, 0.2])
    xp = np.array([0.1, 0.45, 0.9])
    th, sg = 0.7, 0.5
    R = np.exp(-np.abs(xp[:, None] - xp[None, :]) / th)
    s2 = np.log1p(sg ** 2)
    Rg = np.log1p(sg ** 2 * R) / s2
    Lg = np.linalg.cholesky(Rg)
    z, wt = np.polynomial.hermite_e.hermegauss(70)
    wt = wt / np.sqrt(2 * np.pi)
    Z = np.stack(np.meshgrid(z, z, z, indexing="ij"), -1).reshape(-1, 3)
    W = (wt[:, None, None] * wt[None, :, None] * wt[None, None, :]).reshape(-1)
    g = np.sqrt(s2) * Z @ Lg.T
    Dv = np.exp(-g + s2 / 2) @ wv
    gh = [float((W * Dv ** k).sum()) for k in (1, 2, 3)]
    A = 1 + sg ** 2 * R
    m1 = 1 + sg ** 2
    cf = [m1, m1 ** 2 * (wv @ A @ wv), m1 ** 3 * np.einsum("i,j,k,ij,ik,jk->", wv, wv, wv, A, A, A)]
    out["gauss_hermite"] = dict(gh=gh, closed=[float(c) for c in cf],
                                rel_diff=[abs(a - b) / b for a, b in zip(gh, cf)], nodes=70)
    res["A"] = out
    tlog("A done")


# ==============================================================================================
# B. mesh / correlation-length resolution of the discrete variance factor
# ==============================================================================================
def sec_B():
    tlog("B: Gamma_N versus theta")
    ths = [0.05, 0.1, 0.25, 0.5, 1.0]
    Ns = [10, 20, 40, 80, 160, 320, 640, 1280]
    tab = {}
    for th in ths:
        gc = gamma_continuum(th)
        row = []
        for n in Ns:
            w = cant_weights(n)
            row.append(float(w @ corr(n, th) @ w) / gc - 1)
        tab[str(th)] = row
    res["B"] = dict(theta=ths, N=Ns, rel_err=tab)
    # rule of thumb: smallest N in the list with |rel err| < 5% and < 1%
    rule = {}
    for th in ths:
        r = np.abs(tab[str(th)])
        n5 = next((n for n, e in zip(Ns, r) if e < 0.05), None)
        n1 = next((n for n, e in zip(Ns, r) if e < 0.01), None)
        rule[str(th)] = dict(N5=n5, N1=n1)
    res["B"]["rule"] = rule
    lines = ["\\begin{tabular}{@{}r" + "r" * len(Ns) + "@{}}\\toprule",
             "$d_c/L$ & " + " & ".join(f"$N={n}$" for n in Ns) + "\\\\\\midrule"]
    for th in ths:
        lines.append(f"{th:g} & " + " & ".join(f"{100*v:+.1f}" for v in tab[str(th)]) + "\\\\")
    lines.append("\\bottomrule\\end{tabular}")
    open("tab_mesh_rev.tex", "w").write("\n".join(lines))
    tlog("B done")


# ==============================================================================================
# J. status of FORM-type bounds versus dimension
# ==============================================================================================
def sec_J():
    rows = []
    for b in (3.0, 4.0, 5.0):
        for n in (1, 2, 5, 10, 20, 40):
            rows.append(dict(beta=b, N=n, ratio=float(chi2.sf(b * b, n) / norm.sf(b))))
    res["J"] = rows
    lines = ["\\begin{tabular}{@{}rrrrrrr@{}}\\toprule",
             "$\\beta$ & $N=1$ & $2$ & $5$ & $10$ & $20$ & $40$\\\\\\midrule"]
    for b in (3.0, 4.0, 5.0):
        v = [r["ratio"] for r in rows if r["beta"] == b]
        lines.append(f"{b:g} & " + " & ".join((f"{x:.1f}" if x < 1e3 else f"{x:.2g}") for x in v) + "\\\\")
    lines.append("\\bottomrule\\end{tabular}")
    open("tab_chi2ratio.tex", "w").write("\n".join(lines).replace("e+0", "\\times10^{").replace("e+", "\\times10^{"))
    # make exponent braces valid
    txt = open("tab_chi2ratio.tex").read()
    import re
    txt = re.sub(r"(\d(?:\.\d+)?)\\times10\^\{(\d+)", r"$\1\\times10^{\2}$", txt)
    open("tab_chi2ratio.tex", "w").write(txt)


# ==============================================================================================
# I. the closed form also holds for non-positive moduli (determinate cantilever)
# ==============================================================================================
def sec_I():
    tlog("I: closed form with negative moduli")
    n = 10
    beam = make_case("CANT_P", n)
    rng = np.random.default_rng(5)
    w = cant_weights(n)
    Rc = corr(n, 1.0)
    out = {}
    for sg in (0.4, 0.5):
        M = 400000
        al = sg * (rng.standard_normal((M, n)) @ chol(Rc).T)
        Ey = 1 + al
        neg = (Ey <= 0).any(1)
        idx = np.where(neg)[0][:6000]
        _, u = beam.solve(E0 * Ey[idx])
        li = int(np.where(beam.free == 2 * n)[0][0])
        fe = u[:, li]
        d0 = P * L ** 3 / (3 * E0 * I)
        cf = d0 * (1.0 / Ey[idx]) @ w
        ok = np.abs(cf / d0) < 200
        rel = np.abs(fe - cf) / np.abs(cf)
        out[str(sg)] = dict(n_neg_samples=int(len(idx)), n_used=int(ok.sum()), max_rel_diff=float(rel[ok].max()),
                            median_rel_diff=float(np.median(rel[ok])))
    res["I"] = out
    tlog("I done")


# ==============================================================================================
# C. Gaussian tail law with confidence intervals
# ==============================================================================================
XS = np.logspace(np.log10(2.0), np.log10(4000.0), 48)


def tail_counts(sigma, theta, n, M, seed, chunk=2_000_000):
    w = cant_weights(n)
    Lc = chol(corr(n, theta))
    rng = np.random.default_rng(seed)
    up = np.zeros(len(XS) + 1)
    dn = np.zeros(len(XS) + 1)
    for a in range(0, M, chunk):
        m = min(chunk, M - a)
        T = (1.0 / (1.0 + sigma * (rng.standard_normal((m, n)) @ Lc.T))) @ w
        tp = T[T > XS[0]]
        tn = -T[T < -XS[0]]
        up += np.bincount(np.searchsorted(XS, tp, side="left"), minlength=len(XS) + 1)
        dn += np.bincount(np.searchsorted(XS, tn, side="left"), minlength=len(XS) + 1)
    cu = np.cumsum(up[::-1])[::-1][1:]
    cd = np.cumsum(dn[::-1])[::-1][1:]
    return cu.astype(np.int64), cd.astype(np.int64)


def sec_C():
    tlog("C: Gaussian tails")
    out = {}
    cfgs = [(0.3, 1.0, 10, 100_000_000), (0.4, 1.0, 10, 100_000_000), (0.5, 1.0, 10, 100_000_000),
            (0.4, 0.1, 10, 50_000_000), (0.4, 5.0, 10, 50_000_000), (0.4, 1.0, 40, 50_000_000)]
    for i, (sg, th, n, M) in enumerate(cfgs):
        cu, cd = tail_counts(sg, th, n, M, 424200 + i)
        Cc = float(norm.pdf(1 / sg) / sg)
        key = f"{sg}_{th}_{n}"
        out[key] = dict(sigma=sg, theta=th, n=n, M=M, C=Cc, xs=XS.tolist(), up=cu.tolist(), dn=cd.tolist())
        tlog(f"  {key} done")
    res["C"] = out

    json.dump(out, open("res_C_counts.json", "w"))

    def ratio_arrays(cnt, M, C):
        cnt = np.asarray(cnt)
        ci = np.array([clopper(int(c), M) for c in cnt])
        return XS * cnt / M / C, XS * ci[:, 0] / C, XS * ci[:, 1] / C

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for (key, col, lab) in (("0.3_1.0_10", C_G, "$\\sigma=0.3$"), ("0.4_1.0_10", C_L, "$\\sigma=0.4$"),
                            ("0.5_1.0_10", C_3, "$\\sigma=0.5$")):
        d = out[key]
        for tail, ls, nm in (("up", "-", "upper"), ("dn", "--", "lower")):
            cnt = np.array(d[tail])
            ok = cnt >= 25
            r, lo, hi = ratio_arrays(cnt, d["M"], d["C"])
            ax[0].plot(XS[ok], r[ok], ls, color=col, lw=1.0, label=f"{lab} {nm}")
            ax[0].fill_between(XS[ok], lo[ok], hi[ok], color=col, alpha=0.15, lw=0)
    ax[0].axhline(1, color="k", lw=0.8)
    ax[0].set_xscale("log")
    ax[0].set_ylim(0.3, 3.2)
    ax[0].set_xlabel("$x$")
    ax[0].set_ylabel("$x\\,P(\\pm D>x)/C(\\sigma)$")
    ax[0].legend(fontsize=6, ncol=2, loc="upper right")
    ax[0].set_title("(a) $\\theta=1$: $10^8$ samples, 95% intervals", fontsize=8)
    for (key, col, lab) in (("0.4_0.1_10", C_G, "$\\theta=0.1,\\ N=10$"), ("0.4_1.0_10", C_L, "$\\theta=1,\\ N=10$"),
                            ("0.4_5.0_10", C_3, "$\\theta=5,\\ N=10$"), ("0.4_1.0_40", C_K, "$\\theta=1,\\ N=40$")):
        d = out[key]
        cnt = np.array(d["up"])
        ok = cnt >= 25
        r, lo, hi = ratio_arrays(cnt, d["M"], d["C"])
        ax[1].plot(XS[ok], r[ok], "-", color=col, lw=1.0, label=lab)
        ax[1].fill_between(XS[ok], lo[ok], hi[ok], color=col, alpha=0.15, lw=0)
    ax[1].axhline(1, color="k", lw=0.8)
    ax[1].set_xscale("log")
    ax[1].set_ylim(0.3, 3.2)
    ax[1].set_xlabel("$x$")
    ax[1].set_title("(b) $\\sigma=0.4$, upper tail, other correlation/mesh", fontsize=8)
    ax[1].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig("figs/fig_tailratio.pdf")
    plt.close(fig)

    xsel = [10, 30, 100, 300, 1000, 3000]
    idx = [int(np.argmin(np.abs(XS - x))) for x in xsel]
    lines = ["\\begin{tabular}{@{}rr" + "r" * len(idx) + "@{}}\\toprule",
             "$\\sigma$ & tail & " + " & ".join(f"$x\\approx{XS[i]:.0f}$" for i in idx) + "\\\\\\midrule"]
    for key in ("0.3_1.0_10", "0.4_1.0_10", "0.5_1.0_10"):
        d = out[key]
        for tail, nm in (("up", "upper"), ("dn", "lower")):
            r, lo, hi = ratio_arrays(d[tail], d["M"], d["C"])
            cells = []
            for i in idx:
                cells.append("--" if d[tail][i] < 25 else f"{r[i]:.2f} ({lo[i]:.2f}--{hi[i]:.2f})")
            lines.append(f"{d['sigma']} & {nm} & " + " & ".join(cells) + "\\\\")
        if key != "0.5_1.0_10":
            lines.append("\\addlinespace")
    lines.append("\\bottomrule\\end{tabular}")
    open("tab_tailratio.tex", "w").write("\n".join(lines))
    tlog("C done")


# ==============================================================================================
# D. behaviour of the Gaussian-field sample mean
# ==============================================================================================
def sec_D():
    tlog("D: sample means")
    n, th, sg = 10, 1.0, 0.5
    w = cant_weights(n)
    Lc = chol(corr(n, th))
    rng = np.random.default_rng(777)
    Cc = float(norm.pdf(1 / sg) / sg)
    out = {"C": Cc, "cauchy_scale": float(np.pi * Cc), "iqr_theory": float(2 * np.pi * Cc), "rows": []}
    for nn, reps in ((10 ** 3, 2000), (10 ** 4, 2000), (10 ** 5, 2000)):
        means = np.empty(reps)
        for r in range(reps):
            T = (1.0 / (1.0 + sg * (rng.standard_normal((nn, n)) @ Lc.T))) @ w
            means[r] = T.mean()
        q = np.quantile(means, [0.25, 0.5, 0.75])
        out["rows"].append(dict(n=nn, reps=reps, q25=float(q[0]), median=float(q[1]), q75=float(q[2]),
                                iqr=float(q[2] - q[0])))
        tlog(f"  n={nn} done")
    # lognormal contrast: same sigma, same n
    fld = LogN(sg, th, n)
    lr = []
    for nn, reps in ((10 ** 3, 2000), (10 ** 4, 2000), (10 ** 5, 2000)):
        means = np.empty(reps)
        for r in range(reps):
            means[r] = (w @ fld.X(nn, rng)).mean()
        q = np.quantile(means, [0.25, 0.75])
        lr.append(dict(n=nn, iqr=float(q[1] - q[0])))
    out["lognormal_rows"] = lr
    res["D"] = out
    lines = ["\\begin{tabular}{@{}rrrrr@{}}\\toprule",
             "$n$ & median & IQR (Gaussian) & $2\\pi C(\\sigma)$ & IQR (lognormal)\\\\\\midrule"]
    for a, b in zip(out["rows"], lr):
        lines.append(f"{a['n']:,} & {a['median']:.3f} & {a['iqr']:.3f} & {out['iqr_theory']:.3f} & {b['iqr']:.4f}\\\\".replace(",", "\\,"))
    lines.append("\\bottomrule\\end{tabular}")
    open("tab_samplemean.tex", "w").write("\n".join(lines))
    tlog("D done")


# ==============================================================================================
# E. tightness of the compliance bound; F. mesh study
# ==============================================================================================
def tightness(case, n, theta, sigma, M, seed):
    beam = make_case(case, n)
    s = beam.s
    fld = LogN(sigma, theta, n)
    rng = np.random.default_rng(seed)
    X = fld.X(M, rng)
    R = beam.compliance(E0 / X.T) / beam.C0
    Rub = s @ X
    Rlb = 1.0 / (s @ (1.0 / X))          # Voigt-type lower bound 1 / sum_e s_e (E_e/E_0)
    slack = Rub / R - 1
    slack_lb = R / Rlb - 1
    m1, var, skew = moments(s, fld.R, sigma)
    out = dict(case=case, n=n, theta=theta, sigma=sigma, M=M, viol=int((slack < -1e-9).sum()),
               min_slack=float(slack.min()), mean_slack=float(slack.mean()), q99_slack=float(np.quantile(slack, 0.99)),
               max_slack=float(slack.max()), meanR=float(R.mean()), cov_R=float(R.std() / R.mean()),
               cov_ub=float(np.sqrt(var) / m1), mean_ub=float(m1),
               viol_lb=int((slack_lb < -1e-9).sum()), min_slack_lb=float(slack_lb.min()),
               mean_slack_lb=float(slack_lb.mean()), mean_lb=float(Rlb.mean()))
    for p in (0.1, 0.01, 0.001):
        qf = float(np.quantile(R, 1 - p))
        qu = float(np.quantile(Rub, 1 - p))
        cf = int((R > qf).sum())
        cu = int((Rub > qf).sum())
        out[f"q_{p:g}"] = qu / qf - 1
        out[f"qlb_{p:g}"] = float(np.quantile(Rlb, 1 - p)) / qf - 1
        out[f"pl_{p:g}"] = int((Rlb > qf).sum()) / max(cf, 1)
        out[f"pb_{p:g}"] = cu / max(cf, 1)
        out[f"fw_{p:g}"] = fw_pf(qf, m1, var) / p
    return out


def sec_E():
    tlog("E: bound tightness grid")
    cases = ["CC_P", "PC_P", "CONT_P", "CC_Q"]
    rows = []
    k = 0
    for case in cases:
        for th in (0.1, 0.5, 1.0, 5.0):
            for sg in (0.1, 0.3, 0.5):
                k += 1
                rows.append(tightness(case, 20, th, sg, 400_000, 9000 + k))
        tlog(f"  {case} done")
    res["E"] = rows
    res["E_total_samples"] = int(sum(r["M"] for r in rows))
    res["E_total_viol"] = int(sum(r["viol"] for r in rows))
    # table at sigma = 0.3
    nm = {"CC_P": "clamped--clamped, midspan load", "PC_P": "propped cantilever, midspan load",
          "CONT_P": "two-span, load at span centre", "CC_Q": "clamped--clamped, uniform load"}
    lines = ["\\begin{tabular}{@{}llrrrrr@{}}\\toprule",
             "case & $d_c/L$ & $\\overline{D_{\\rm ub}/D-1}$ [\\%] & $q_{0.01}$ excess [\\%] & $q_{0.001}$ excess [\\%] & $P_b/p$ at $p=10^{-2}$ & $P_b/p$ at $p=10^{-3}$\\\\\\midrule"]
    for case in cases:
        first = True
        for th in (0.1, 0.5, 1.0, 5.0):
            r = [x for x in rows if x["case"] == case and x["theta"] == th and x["sigma"] == 0.3][0]
            lines.append(f"{nm[case] if first else ''} & {th:g} & {100*r['mean_slack']:.1f} & {100*r['q_0.01']:.1f} & "
                         f"{100*r['q_0.001']:.1f} & {r['pb_0.01']:.2f} & {r['pb_0.001']:.2f}\\\\")
            first = False
        if case != cases[-1]:
            lines.append("\\addlinespace")
    lines.append("\\bottomrule\\end{tabular}")
    open("tab_tight.tex", "w").write("\n".join(lines))
    # figure: q-excess at p = 1e-3 versus theta for sigma in {0.1,0.3,0.5}
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.5), sharey=True)
    for j, case in enumerate(cases):
        for sg, col in ((0.1, C_G), (0.3, C_L), (0.5, C_3)):
            sel = sorted([x for x in rows if x["case"] == case and x["sigma"] == sg], key=lambda x: x["theta"])
            ax[j].semilogx([x["theta"] for x in sel], [100 * x["q_0.001"] for x in sel], "o-", ms=3, color=col, label=f"$\\sigma={sg}$")
        ax[j].set_title(case.replace("_", "-"), fontsize=8)
        ax[j].set_xlabel("$d_c/L$")
    ax[0].set_ylabel("$q_{0.001}(D_{\\rm ub})/q_{0.001}(D)-1$ [%]")
    ax[0].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig("figs/fig_tight.pdf")
    plt.close(fig)
    tlog("E done")


def sec_F():
    tlog("F: mesh study")
    rows = []
    k = 0
    for th in (0.1, 0.5):
        for n in (10, 20, 40, 80):
            k += 1
            rows.append(tightness("CC_P", n, th, 0.3, 30_000, 7000 + k))
            tlog(f"  theta={th} N={n}")
    res["F"] = rows
    lines = ["\\begin{tabular}{@{}rrrrrrr@{}}\\toprule",
             "$d_c/L$ & $N$ & $\\mathrm{CoV}(D)$ (FE) & $\\mathrm{CoV}(D_{\\rm ub})$ (closed form) & mean excess of bound [\\%] & $q_{0.01}$ excess [\\%] & violations\\\\\\midrule"]
    for th in (0.1, 0.5):
        for r in [x for x in rows if x["theta"] == th]:
            lines.append(f"{th:g} & {r['n']} & {r['cov_R']:.4f} & {r['cov_ub']:.4f} & {100*r['mean_slack']:.1f} & {100*r['q_0.01']:.1f} & {r['viol']}\\\\")
        if th == 0.1:
            lines.append("\\addlinespace")
    lines.append("\\bottomrule\\end{tabular}")
    open("tab_meshfe.tex", "w").write("\n".join(lines))
    tlog("F done")


# ==============================================================================================
# G. importance-sampling reference (design-point IS) for lognormal-field failure probabilities,
#    and quantile calibration of four approximations down to p = 1e-8
# ==============================================================================================
def design_point(k, w, fld):
    a = np.sqrt(fld.s2)
    Lg = fld.Lg

    def Dfun(u):
        return w @ np.exp(-a * (Lg @ u) + fld.s2 / 2)

    def grad(u):
        X = np.exp(-a * (Lg @ u) + fld.s2 / 2)
        return -a * Lg.T @ (w * X)

    g0 = grad(np.zeros(fld.n))
    d0 = g0 / np.linalg.norm(g0)
    t = optimize.brentq(lambda t: Dfun(t * d0) - k, 0.0, 80.0)
    r = optimize.minimize(lambda u: 0.5 * u @ u, t * d0, jac=lambda u: u, method="SLSQP",
                          constraints=[{"type": "eq", "fun": lambda u: Dfun(u) - k, "jac": grad}],
                          options={"ftol": 1e-15, "maxiter": 300})
    return r.x


def is_prob(k, w, fld, M, rng, chunk=500_000):
    """P(D > k) by importance sampling with a unit-covariance Gaussian centred at the FORM design point."""
    us = design_point(k, w, fld)
    a = np.sqrt(fld.s2)
    s1 = s2 = 0.0
    for c in range(0, M, chunk):
        m = min(chunk, M - c)
        z = rng.standard_normal((m, fld.n))
        u = us + z
        Rv = np.exp(-a * (u @ fld.Lg.T) + fld.s2 / 2) @ w
        wt = np.exp(-z @ us - 0.5 * us @ us)
        tt = (Rv > k) * wt
        s1 += tt.sum()
        s2 += (tt ** 2).sum()
    mean = s1 / M
    var = max(s2 / M - mean ** 2, 0.0) / M
    return float(mean), float(np.sqrt(var)), float(np.linalg.norm(us))


def q_form(p, w, fld):
    """threshold k at which the FORM lower bound Phi(-beta(k)) equals p."""
    z = norm.isf(p)
    k_lo = float(np.exp(fld.s2 / 2)) * (1 + 1e-9)
    k_hi = 2.0 * (1 + fld.sigma ** 2)
    while np.linalg.norm(design_point(k_hi, w, fld)) < z:
        k_hi *= 1.6
    return optimize.brentq(lambda k: np.linalg.norm(design_point(k, w, fld)) - z, k_lo, k_hi, xtol=1e-12)



def sorm_prob(k, w, fld):
    """Breitung second-order estimate Phi(-beta) prod (1 - beta c_i)^(-1/2); c_i = principal curvatures
    of the (convex) safe-set boundary at the design point."""
    from scipy.linalg import null_space
    us = design_point(k, w, fld)
    a = np.sqrt(fld.s2)
    beta = float(np.linalg.norm(us))
    X = np.exp(-a * (fld.Lg @ us) + fld.s2 / 2)
    g = -a * fld.Lg.T @ (w * X)
    H = a * a * fld.Lg.T @ ((w * X)[:, None] * fld.Lg)
    nvec = us / beta
    T = null_space(nvec[None, :])
    c = np.linalg.eigvalsh(T.T @ H @ T / (g @ nvec))
    c = np.clip(c, 0.0, None)
    fac = np.prod((1.0 - beta * c) ** -0.5) if np.all(beta * c < 1) else np.inf
    return float(norm.sf(beta) * fac)


def q_sorm(p, w, fld):
    k_lo = float(np.exp(fld.s2 / 2)) * (1 + 1e-9)
    k_hi = 2.0 * (1 + fld.sigma ** 2)
    while sorm_prob(k_hi, w, fld) > p:
        k_hi *= 1.6
    return optimize.brentq(lambda k: np.log(sorm_prob(k, w, fld)) - np.log(p), k_lo, k_hi, xtol=1e-12)


def sec_G():
    tlog("G: importance sampling")
    n = 10
    w = cant_weights(n)
    rng = np.random.default_rng(31337)
    out = []
    # (i) code check: IS versus plain Monte Carlo where plain MC is feasible
    chk = []
    fld = LogN(0.4, 1.0, n)
    m1, var, skew = moments(w, fld.R, 0.4)
    kk = [q_fw(m1, var, 1e-3), q_fw(m1, var, 1e-4)]
    M_mc = 40_000_000
    hits = np.zeros(2)
    for c in range(0, M_mc, 2_000_000):
        Dv = w @ fld.X(2_000_000, rng)
        hits += [(Dv > k).sum() for k in kk]
    for k, h in zip(kk, hits):
        pm, se, _ = is_prob(k, w, fld, 2_000_000, rng)
        lo, hi = clopper(int(h), M_mc)
        chk.append(dict(k=float(k), mc=float(h / M_mc), mc_lo=lo, mc_hi=hi, is_=pm, is_se=se))
    res["G_check"] = chk
    tlog("  IS code check done")
    # (ii) quantile calibration: for target p, threshold from each approximation, actual P by IS
    ps = (1e-3, 1e-4, 1e-5, 1e-6, 1e-8)
    for sg in (0.1, 0.2, 0.3, 0.4, 0.5):
        for th in (0.1, 1.0, 5.0):
            fld = LogN(sg, th, n)
            m1, var, skew = moments(w, fld.R, sg)
            for p in ps:
                for name, k in (("normal", q_norm(m1, var, p)), ("FW", q_fw(m1, var, p)),
                                ("SL3", q_sl3(m1, var, skew, p)), ("FORM", q_form(p, w, fld)),
                                ("SORM", q_sorm(p, w, fld))):
                    pm, se, beta = is_prob(k, w, fld, 2_000_000, rng)
                    out.append(dict(sigma=sg, theta=th, p=p, method=name, k=float(k), P=pm, se=se, beta=beta,
                                    ratio=pm / p, ci=1.96 * se / p))
        tlog(f"  sigma={sg} done")
    res["G"] = out
    meth = ("normal", "FW", "SL3", "FORM", "SORM")
    lab = {"normal": "normal", "FW": "2-moment LN", "SL3": "3-moment SLN", "FORM": "FORM", "SORM": "SORM"}
    # summary table: over all 15 (sigma, theta) configurations; worst |P/p - 1| per method and p; and range
    lines = ["\\begin{tabular}{@{}l" + "r" * len(ps) + "@{}}\\toprule",
             "method & " + " & ".join(f"$p=10^{{{int(round(np.log10(p)))}}}$" for p in ps) + "\\\\\\midrule"]
    for m in meth:
        cells = []
        for p in ps:
            rr = np.array([x["ratio"] for x in out if x["method"] == m and x["p"] == p])
            cells.append(f"{rr.min():.2f}--{rr.max():.2f}" if rr.max() < 100 else f"{rr.min():.2f}--{rr.max():.3g}")
        lines.append(f"{lab[m]} & " + " & ".join(cells) + "\\\\")
    lines.append("\\bottomrule\\end{tabular}")
    open("tab_is_summary.tex", "w").write("\n".join(lines))
    # detailed table for two configurations
    lines = ["\\begin{tabular}{@{}rrr|rrrrr@{}}\\toprule",
             "$\\sigma$ & $d_c/L$ & $p$ & normal & 2-mom.\\ LN & 3-mom.\\ SLN & FORM & SORM\\\\\\midrule"]
    for sg in (0.2, 0.4):
        for th in (0.1, 1.0):
            for p in ps:
                cells = []
                for name in meth:
                    r = [x for x in out if x["sigma"] == sg and x["theta"] == th and x["p"] == p and x["method"] == name][0]
                    cells.append(f"{r['ratio']:.2f}$\\pm${r['ci']:.2f}")
                lines.append(f"{sg} & {th:g} & $10^{{{int(round(np.log10(p)))}}}$ & " + " & ".join(cells) + "\\\\")
            lines.append("\\addlinespace")
    lines[-1] = "\\bottomrule\\end{tabular}"
    open("tab_is.tex", "w").write("\n".join(lines))
    # figure
    colr = {"normal": "#7a7a7a", "FW": C_G, "SL3": C_L, "FORM": C_3, "SORM": "#8e44ad"}
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.4), sharey="row")
    for i, sg in enumerate((0.2, 0.5)):
        for j, th in enumerate((0.1, 1.0, 5.0)):
            for m in meth:
                if m == "normal":
                    continue          # normal approximation is off scale; it is in the tables
                rr = [x for x in out if x["sigma"] == sg and x["theta"] == th and x["method"] == m]
                rr.sort(key=lambda x: -x["p"])
                ax[i, j].errorbar([x["p"] for x in rr], [x["ratio"] for x in rr], yerr=[x["ci"] for x in rr],
                                  fmt="o-", ms=3, lw=1, capsize=2, color=colr[m], label=lab[m])
            ax[i, j].set_xscale("log")
            ax[i, j].set_yscale("log")
            ax[i, j].axhline(1, color="k", lw=0.7)
            ax[i, j].set_title(f"$\\sigma={sg}$, $d_c/L={th:g}$", fontsize=8)
            if i == 1:
                ax[i, j].set_xlabel("target $p$")
        ax[i, 0].set_ylabel("actual exceedance / $p$")
    ax[0, 0].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig("figs/fig_is.pdf")
    plt.close(fig)
    tlog("G done")


# ==============================================================================================
# H. tail of a Gaussian-field *indeterminate* beam
# ==============================================================================================
def sec_H():
    tlog("H: indeterminate Gaussian tail")
    n = 10
    beam = make_case("CC_P", n)
    s = beam.s
    Lc = chol(corr(n, 1.0))
    xs = np.array([3, 10, 30, 100, 300, 1000, 3000], float)
    out = {}
    for sg in (0.4, 0.5):
        rng = np.random.default_rng(int(1000 * sg) + 3)
        M = 12_000_000
        up = np.zeros(len(xs), dtype=np.int64)
        dn = np.zeros(len(xs), dtype=np.int64)
        up_ub = np.zeros(len(xs), dtype=np.int64)
        for c in range(0, M, 200_000):
            al = sg * (rng.standard_normal((200_000, n)) @ Lc.T)
            Ey = 1 + al
            Rr = beam.compliance(E0 * Ey) / beam.C0
            Rub = (1.0 / Ey) @ s
            for i, x in enumerate(xs):
                up[i] += (Rr > x).sum()
                dn[i] += (Rr < -x).sum()
                up_ub[i] += (Rub > x).sum()
        Cc = float(norm.pdf(1 / sg) / sg)
        out[str(sg)] = dict(M=M, C=Cc, xs=xs.tolist(), up=up.tolist(), dn=dn.tolist(), up_ub=up_ub.tolist())
        tlog(f"  sigma={sg} done")
    res["H"] = out
    lines = ["\\begin{tabular}{@{}rlrrrrrrr@{}}\\toprule",
             "$\\sigma$ & quantity & " + " & ".join(f"$x={int(x)}$" for x in xs) + "\\\\\\midrule"]
    for sg in ("0.4", "0.5"):
        d = out[sg]
        for key, nm in (("up", "$xP(D>x)/C$"), ("dn", "$xP(D<-x)/C$"), ("up_ub", "$xP(D_{\\rm ub}>x)/C$")):
            cells = []
            for x, c in zip(xs, d[key]):
                cells.append("--" if c < 10 else f"{x*c/d['M']/d['C']:.2f}")
            lines.append(f"{sg} & {nm} & " + " & ".join(cells) + "\\\\")
        lines.append("\\addlinespace")
    lines[-1] = "\\bottomrule\\end{tabular}"
    open("tab_indet_tail.tex", "w").write("\n".join(lines))
    tlog("H done")



# ==============================================================================================
# K. deterministic checks of the identities behind the compliance bound
# ==============================================================================================
def sec_K():
    tlog("K: identities of the compliance bound")
    out = {}
    rng = np.random.default_rng(2718)
    for case in ("CC_P", "PC_P", "CONT_P", "CC_Q"):
        beam = make_case(case, 20)
        s = beam.s
        n = beam.n
        # (a) energy fractions: nonnegative, sum to one, and equal to the gradient of the normalised
        #     compliance with respect to the flexibility ratios at X = 1 (central differences)
        def Ct(X):
            return beam.compliance(E0 / X[None, :])[0] / beam.C0
        fd = np.empty(n)
        h = 1e-5
        for e in range(n):
            Xp = np.ones(n); Xm = np.ones(n)
            Xp[e] += h; Xm[e] -= h
            fd[e] = (Ct(Xp) - Ct(Xm)) / (2 * h)
        # (b) concavity in X and convexity in E on random pairs; (c) sample-wise bound on arbitrary X
        cav_min, cvx_min, bnd_min = np.inf, np.inf, np.inf
        for _ in range(4000):
            X = np.exp(rng.normal(0, 1.0, n)); Y = np.exp(rng.normal(0, 1.0, n)); t = rng.uniform()
            lhs = Ct(t * X + (1 - t) * Y)
            rhs = t * Ct(X) + (1 - t) * Ct(Y)
            cav_min = min(cav_min, (lhs - rhs) / rhs)
            El = lambda Z: beam.compliance((E0 / Z)[None, :])[0] / beam.C0
            lhs2 = El(1 / (t / X + (1 - t) / Y))      # modulus E = t E_X + (1-t) E_Y  with E = 1/X
            rhs2 = t * El(X) + (1 - t) * El(Y)
            cvx_min = min(cvx_min, (rhs2 - lhs2) / rhs2)
            bnd_min = min(bnd_min, (s @ X - Ct(X)) / Ct(X))
        out[case] = dict(n=n, s_min=float(s.min()), s_sum_err=float(abs(s.sum() - 1)),
                         grad_fd_maxdiff=float(np.abs(fd - s).max()), concavity_min_gap=float(cav_min),
                         convexity_min_gap=float(cvx_min), bound_min_slack=float(bnd_min))
        tlog(f"  {case} done")
    res["K"] = out


# ==============================================================================================
# L. exact (quadrature) tail of R = w1/a1 + w2/a2 for two correlated Gaussian moduli
# ==============================================================================================
def two_term_tail(x, w1, w2, rho, sg, upper=True):
    """P(R > x) (upper) or P(R < -x) (lower), a_i ~ N(1, sg^2) with correlation rho, by 1-D quadrature."""
    s = sg * np.sqrt(1 - rho ** 2)

    def inner(a1):
        c = (x - w1 / a1) if upper else (-x - w1 / a1)
        m = 1 + rho * (a1 - 1)
        if upper:
            if c > 0:
                return norm.cdf((w2 / c - m) / s) - norm.cdf(-m / s)
            if c < 0:
                return norm.sf(-m / s) + norm.cdf((w2 / c - m) / s)
            return norm.sf(-m / s)
        else:
            if c < 0:
                return norm.cdf(-m / s) - norm.cdf((w2 / c - m) / s)
            if c > 0:
                return norm.cdf(-m / s) + norm.sf((w2 / c - m) / s)
            return norm.cdf(-m / s)

    f = lambda a1: norm.pdf((a1 - 1) / sg) / sg * inner(a1)
    pts = sorted(set([0.0, w1 / x if upper else -w1 / x]))
    lo, hi = 1 - 12 * sg, 1 + 12 * sg
    tot = 0.0
    edges = [lo] + [p for p in pts if lo < p < hi] + [hi]
    for u, v in zip(edges[:-1], edges[1:]):
        val, _ = integrate.quad(f, u, v, epsabs=1e-17, epsrel=1e-12, limit=400)
        tot += val
    return tot


def sec_L():
    tlog("L: two-term exact tail")
    out = []
    sg = 0.4
    C = float(norm.pdf(1 / sg) / sg)
    for rho in (0.0, 0.5, 0.9, 0.99):
        for x in (10.0, 100.0, 1e3, 1e4, 1e5, 1e6):
            up = two_term_tail(x, 0.5, 0.5, rho, sg, True)
            dn = two_term_tail(x, 0.5, 0.5, rho, sg, False)
            out.append(dict(rho=rho, x=x, up=x * up / C, dn=x * dn / C))
    res["L"] = out
    lines = ["\\begin{tabular}{@{}rrrrrrr@{}}\\toprule",
             "$\\rho$ & $x=10$ & $10^2$ & $10^3$ & $10^4$ & $10^5$ & $10^6$\\\\\\midrule"]
    for rho in (0.0, 0.5, 0.9, 0.99):
        for key, nm in (("up", "upper"), ("dn", "lower")):
            v = [r[key] for r in out if r["rho"] == rho]
            lines.append(f"{rho:g} ({nm}) & " + " & ".join(f"{t:.4f}" for t in v) + "\\\\")
        if rho != 0.99:
            lines.append("\\addlinespace")
    lines.append("\\bottomrule\\end{tabular}")
    open("tab_twoterm.tex", "w").write("\n".join(lines))
    tlog("L done")



# ==============================================================================================
# M. finite element check of the weighted-sum representation for the three determinate load cases
# ==============================================================================================
def sec_M():
    tlog("M: FE versus weighted sum, determinate cases")
    out = {}
    n = 20
    rng = np.random.default_rng(99)
    for case, fe, key, dof in (("tip", "CANT_P", "tip", 2 * n), ("udl", "CANT_Q", "udl", 2 * n),
                               ("ss", "SS_P", "ss", 2 * (n // 2))):
        beam = make_case(fe, n)
        w = weights(key, n)
        fld = LogN(0.5, 0.5, n)
        X = fld.X(20000, rng)
        _, u = beam.solve(E0 / X.T)
        li = int(np.where(beam.free == dof)[0][0])
        r_fe = u[:, li] / beam.u0[li]
        r_w = w @ X
        out[case] = dict(max_rel_diff=float(np.max(np.abs(r_fe - r_w) / r_w)), weight_sum_err=float(abs(w.sum() - 1)),
                         s_vs_w_maxdiff=float(np.abs(beam.s - w).max()))
        tlog(f"  {case} done")
    res["M"] = out


if __name__ == "__main__":
    secs = sys.argv[1:] or ["A", "B", "J", "I"]
    for s in secs:
        globals()["sec_" + s]()
    with open("res_" + "".join(secs) + ".json", "w") as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    tlog("ALL DONE")
'''


# ==========================================================================================
# rev/make_tables_post.py
# ==========================================================================================
SOURCES['rev/make_tables_post.py'] = r'''#!/usr/bin/env python3
"""
Post-processing: builds the remaining LaTeX tables and the numbers.tex macro file from the
res_*.json files written by study_rev.py (no random numbers are drawn here).
Run after all sections of study_rev.py have been run (see ../reproduce.sh).
"""
import json, glob
import numpy as np
from scipy.stats import norm


def load(pattern):
    out = {}
    for f in sorted(glob.glob(pattern)):
        out.update(json.load(open(f)))
    return out


R = load("res_*.json")
mac = []


def M(name, val):
    mac.append("\\newcommand{\\%s}{%s}" % (name, val))


def sci(x, d=1):
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10 ** e
    return f"{m:.{d}f}\\times10^{{{e}}}"


# ------------------------------------------------------------------ deterministic checks table
A, I_, K, L_, Mm = R["A"], R["I"], R["K"], R["L"], R["M"]
gq = A["gamma_quad"]
rows = []
rows.append(("FE solution versus $\\delta_0\\sum_e w_eX_e$, 20 elements, $2\\times10^{4}$ lognormal samples ($\\sigma=0.5$)",
             "tip load / UDL / midspan load", f"{max(Mm[c]['max_rel_diff'] for c in Mm):.1e}"))
rows.append(("same, Gaussian moduli including non-positive values ($\\sigma=0.4,\\,0.5$; 10 elements)",
             "cantilever, tip load", f"{max(v['max_rel_diff'] for v in I_.values()):.1e}"))
rows.append(("$\\Gamma(\\theta)$, closed form \\eqref{eq:gamma} versus adaptive double quadrature, $\\theta\\in[0.01,5]$",
             "cantilever, tip load", f"{max(g['abs_diff'] for g in gq if g['theta'] <= 5):.1e}"))
rows.append(("$\\E|U-V|$ for density $3(1-u)^2$ (quadrature) versus the coefficient $3/14$ of $-1/\\theta$ in the exact large-$\\theta$ series",
             "cantilever, tip load", f"{abs(A['EUV_quad']-A['EUV_series']):.1e}"))
rows.append(("closed-form moments $\\E[D^k]$, $k\\le3$, versus Gauss--Hermite quadrature ($70^3$ nodes, no sampling)",
             "3 elements, $\\sigma=0.5$", f"{max(A['gauss_hermite']['rel_diff']):.1e}"))
rows.append(("energy fractions: $\\min s_e$ / $|\\sum s_e-1|$ / gradient of $D$ at $\\mathbf X=\\mathbf1$ versus $s_e$ (central differences)",
             "4 indeterminate beams, 20 elements",
             f"{min(v['s_min'] for v in K.values()):.1e} / {max(v['s_sum_err'] for v in K.values()):.0e} / {max(v['grad_fd_maxdiff'] for v in K.values()):.0e}"))
rows.append(("smallest relative concavity gap in $\\mathbf X$ / convexity gap in $\\mathbf E$ / bound slack, $4000$ random pairs per beam",
             "same",
             f"{min(v['concavity_min_gap'] for v in K.values()):.0e} / {min(v['convexity_min_gap'] for v in K.values()):.0e} / {min(v['bound_min_slack'] for v in K.values()):.0e}"))
lines = ["\\begin{tabular}{@{}p{0.60\\textwidth}p{0.22\\textwidth}r@{}}\\toprule",
         "check & case & result\\\\\\midrule"]
for a, b, c in rows:
    lines.append(f"{a} & {b} & {c}\\\\\\addlinespace")
lines[-1] = lines[-1].replace("\\\\\\addlinespace", "\\\\")
lines.append("\\bottomrule\\end{tabular}")
open("tab_det.tex", "w").write("\n".join(lines))
M("detFE", f"{max(Mm[c]['max_rel_diff'] for c in Mm):.0e}".replace("e-", "\\times10^{-") + "}")
M("detGamma", f"{max(g['abs_diff'] for g in gq if g['theta'] <= 5):.0e}".replace("e-", "\\times10^{-") + "}")

# ------------------------------------------------------------------ IS summary split by theta
G = R["G"]
meth = ("normal", "FW", "SL3", "FORM")
lab = {"normal": "normal", "FW": "2-moment LN", "SL3": "3-moment SLN", "FORM": "FORM"}
ps = (1e-3, 1e-4, 1e-5, 1e-6, 1e-8)


def rng_cell(m, p, ths):
    rr = np.array([x["ratio"] for x in G if x["method"] == m and x["p"] == p and x["theta"] in ths])
    lo, hi = rr.min(), rr.max()
    f = (lambda v: f"{v:.2f}" if v < 100 else "$" + sci(v, 0) + "$")
    return f"{f(lo)}--{f(hi)}"


for tag, ths, cap in (("long", (1.0, 5.0), "d_c/L\\ge1"), ("short", (0.1,), "d_c/L=0.1")):
    lines = ["\\begin{tabular}{@{}l" + "r" * len(ps) + "@{}}\\toprule",
             "method & " + " & ".join(f"$p=10^{{{int(round(np.log10(p)))}}}$" for p in ps) + "\\\\\\midrule"]
    for m in meth:
        lines.append(f"{lab[m]} & " + " & ".join(rng_cell(m, p, ths) for p in ps) + "\\\\")
    lines.append("\\bottomrule\\end{tabular}")
    open(f"tab_is_{tag}.tex", "w").write("\n".join(lines))


# summary over all configurations, five methods (rewritten here so cells are in math mode)
lab5 = dict(lab, SORM="SORM")
lines = ["\\begin{tabular}{@{}l" + "r" * len(ps) + "@{}}\\toprule",
         "method & " + " & ".join(f"$p=10^{{{int(round(np.log10(p)))}}}$" for p in ps) + "\\\\\\midrule"]
for m in ("normal", "FW", "SL3", "FORM", "SORM"):
    cells = []
    for p in ps:
        rr = np.array([x["ratio"] for x in G if x["method"] == m and x["p"] == p])
        g = (lambda v: f"{v:.2f}" if v < 100 else "$" + sci(v, 0) + "$")
        cells.append(f"{g(rr.min())}--{g(rr.max())}")
    lines.append(f"{lab5[m]} & " + " & ".join(cells) + "\\\\")
lines.append("\\bottomrule\\end{tabular}")
open("tab_is_summary.tex", "w").write("\n".join(lines))


def mx(m, p, ths):
    return max(x["ratio"] for x in G if x["method"] == m and x["p"] == p and x["theta"] in ths)


def mn(m, p, ths):
    return min(x["ratio"] for x in G if x["method"] == m and x["p"] == p and x["theta"] in ths)


for m in ("FW", "SL3", "FORM", "normal"):
    for p, pn in ((1e-3, "A"), (1e-4, "B"), (1e-6, "C"), (1e-8, "D")):
        for ths, tn in (((1.0, 5.0), "Long"), ((0.1,), "Short")):
            M(f"is{m}{tn}{pn}", f"{mx(m, p, ths):.2f}" if mx(m, p, ths) < 100 else sci(mx(m, p, ths), 0))
M("isMinAny", f"{min(x['ratio'] for x in G if x['method'] in ('FW','SL3')):.3f}")
M("isFORMmin", f"{min(x['ratio'] for x in G if x['method']=='FORM'):.3f}")
M("isCImax", f"{100*max(x['ci']/x['ratio'] for x in G if x['method'] in ('FW','SL3','normal')):.0f}")
M("isCImaxF", f"{100*max(x['ci']/x['ratio'] for x in G):.0f}")
M("isBetaMax", f"{max(x['beta'] for x in G):.2f}")
M("isNcfg", f"{len(set((x['sigma'], x['theta']) for x in G))}")
chk = R["G_check"]
M("isChkA", f"{chk[0]['is_']:.3e}"); M("isChkAmc", f"{chk[0]['mc']:.3e}")
M("isChkB", f"{chk[1]['is_']:.3e}"); M("isChkBmc", f"{chk[1]['mc']:.3e}")

# ------------------------------------------------------------------ tail macros
for s in ("0.3", "0.4", "0.5"):
    sg = float(s)
    M("kappa" + {"0.3": "Three", "0.4": "Four", "0.5": "Five"}[s], f"{norm.pdf(1/sg)/sg:.4f}")
twot = {(r["rho"], r["x"]): r for r in L_}
M("twoUpHundred", f"{twot[(0.0,100.0)]['up']:.4f}")
M("twoUpMillion", f"{twot[(0.0,1e6)]['up']:.5f}")
M("twoUpHundredRho", f"{twot[(0.99,100.0)]['up']:.4f}")
M("twoDnHundred", f"{twot[(0.0,100.0)]['dn']:.4f}")
if "E" in R:
    E = R["E"]
    M("tightN", f"{R['E_total_samples']:,}".replace(",", "\\,"))
    M("tightViol", f"{R['E_total_viol']}")
    M("tightNcfg", f"{len(E)}")
    M("tightMeanMax", f"{100*max(x['mean_slack'] for x in E):.1f}")
    M("tightQMax", f"{100*max(max(x['q_0.01'], x['q_0.001']) for x in E):.1f}")
    M("tightPbMax", f"{max(x['pb_0.001'] for x in E):.2f}")
    M("tightPbMaxLong", f"{max(x['pb_0.001'] for x in E if x['theta']>=1):.2f}")
    M("tightMinSlack", f"{min(x['min_slack'] for x in E):.1e}")
if "D" in R:
    D = R["D"]
    M("meanIQRtheory", f"{D['iqr_theory']:.3f}")
open("numbers.tex", "w").write("% generated by make_tables_post.py\n" + "\n".join(mac) + "\n")
print("written", len(mac), "macros")
'''


# ==========================================================================================
# ext/study_ext.py
# ==========================================================================================
SOURCES['ext/study_ext.py'] = r'''#!/usr/bin/env python3
"""
Exact moments, tail law and design quantiles for the deflection of statically
determinate beams with a lognormal (moment-matched) or Gaussian modulus field.

Key identity (unit-load method): delta = int M(x) m(x) / (E(x) I) dx = delta0 * sum_i w_i * E0 / E_i
with weights w_i >= 0, sum w_i = 1 (piecewise-constant modulus on cells).

Run: python3 study_ext.py     -> figs/*.pdf, tab_*.tex, results_ext.json  (about 5-8 minutes)
"""
import json, time, warnings
import numpy as np
from scipy.stats import norm, skew as sp_skew
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
T0 = time.time()
L = 1.0
C_N, C_2, C_3, C_G = "#7a7a7a", "#1f5fa8", "#d4571a", "#2a8a4a"
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
res = {}

# ----------------------------------------------------------------------------
# Beam cases: normalised influence kernel k(x) (M*m / I up to a constant)
# ----------------------------------------------------------------------------
def kern(case, x):
    if case == "tip":                      # cantilever, tip point load
        return (L - x) ** 2
    if case == "udl":                      # cantilever, uniform load, tip deflection
        return (L - x) ** 3
    if case == "ss":                       # simply supported, midspan point load, midspan deflection
        return np.where(x <= L / 2, x ** 2, (L - x) ** 2)
    raise ValueError(case)


def weights(case, N):
    """Cell weights w_i = int_cell k / int k  (sum = 1). N must be even for 'ss'."""
    gx, gw = np.polynomial.legendre.leggauss(6)
    e = np.linspace(0, L, N + 1)
    a, b = e[:-1, None], e[1:, None]
    xq = 0.5 * (b - a) * gx[None, :] + 0.5 * (a + b)
    w = (kern(case, xq) * gw[None, :]).sum(1) * 0.5 * (e[1] - e[0])
    return w / w.sum()


def corr(kind, N, dcL):
    x = (np.arange(N) + 0.5) * L / N
    r = np.abs(x[:, None] - x[None, :])
    dc = dcL * L
    if kind == "exp":
        return np.exp(-r / dc)
    if kind == "mat32":
        a = np.sqrt(3) * r / dc
        return (1 + a) * np.exp(-a)
    raise ValueError(kind)


# ----------------------------------------------------------------------------
# Closed-form raw moments of delta/delta0 for the moment-matched lognormal field
#   E[prod_{k=1}^p E0/E(x_k)] = (1+s^2)^p * prod_{i<j} (1 + s^2 R_ij)
# ----------------------------------------------------------------------------
def moments(w, R, sig):
    s2 = sig ** 2
    A = 1.0 + s2 * R
    m1 = 1.0 + s2
    r2 = (1 + s2) ** 2 * (w @ A @ w)
    U = A * w[None, :]
    r3 = (1 + s2) ** 3 * np.sum(w * np.sum((U @ A) * U, axis=1))
    var = r2 - m1 ** 2
    k3 = r3 - 3 * m1 * r2 + 2 * m1 ** 3
    theta = w @ R @ w
    return {"mean": m1, "var": var, "skew": k3 / var ** 1.5, "theta": theta,
            "var_closed": (1 + s2) ** 2 * s2 * theta}


def q_normal(mo, p):
    return mo["mean"] + norm.isf(p) * np.sqrt(mo["var"])


def q_ln2(mo, p):
    z2 = np.log1p(mo["var"] / mo["mean"] ** 2)
    return mo["mean"] * np.exp(-0.5 * z2 + np.sqrt(z2) * norm.isf(p))


def q_ln3(mo, p):
    """shifted lognormal matched to mean, variance, skewness."""
    g = mo["skew"]
    om = brentq(lambda o: (o + 2) * np.sqrt(o - 1) - g, 1 + 1e-14, 1e7)
    sg2 = np.log(om)
    mL = np.sqrt(mo["var"]) / np.sqrt(om - 1)
    tau = mo["mean"] - mL
    mu = np.log(mL) - 0.5 * sg2
    return tau + np.exp(mu + np.sqrt(sg2) * norm.isf(p))


# ----------------------------------------------------------------------------
# Monte Carlo for the lognormal field
# ----------------------------------------------------------------------------
def sampler_factor(R, sig):
    s2 = np.log1p(sig ** 2)
    Rg = np.log1p(sig ** 2 * R) / s2
    lam, V = np.linalg.eigh(Rg)
    return np.sqrt(s2), V * np.sqrt(np.clip(lam, 0, None)), float(lam.min())


def mc_delta(w, R, sig, M, rng, chunk=250000):
    s, B, lmin = sampler_factor(R, sig)
    out = np.empty(M)
    for a in range(0, M, chunk):
        m = min(chunk, M - a)
        g = s * (rng.standard_normal((m, len(w))) @ B.T)
        out[a:a + m] = np.exp(0.5 * s * s - g) @ w
    return out, lmin


rng = np.random.default_rng(20261025)

# ----------------------------------------------------------------------------
# Check 0: weights reproduce the finite element tip deflection exactly
# ----------------------------------------------------------------------------
b_, d_, E0, Pl = 0.012, 0.010, 2e11, 30.0
Ib = b_ * d_ ** 3 / 12
N0 = 10
h = L / N0
ke = (Ib / h ** 3) * np.array([[12, 6 * h, -12, 6 * h], [6 * h, 4 * h * h, -6 * h, 2 * h * h],
                               [-12, -6 * h, 12, -6 * h], [6 * h, 2 * h * h, -6 * h, 4 * h * h]])
G = np.zeros((N0, 2 * N0 + 2, 2 * N0 + 2))
for e_ in range(N0):
    ix = np.arange(2 * e_, 2 * e_ + 4)
    G[e_][np.ix_(ix, ix)] = ke
G = G[:, 2:, 2:]
f = np.zeros(2 * N0)
f[2 * N0 - 2] = Pl
R10 = corr("exp", N0, 1.0)
s_, B_, _ = sampler_factor(R10, 0.3)
Es = E0 * np.exp(0.5 * s_ ** 2 - s_ * (rng.standard_normal((2000, N0)) @ B_.T))
Es = E0 * E0 / Es          # E = E0^2 / (E0 exp(...)) -> still lognormal-type values, arbitrary positive test moduli
K = np.einsum("me,eij->mij", Es, G)
u = np.linalg.solve(K, np.broadcast_to(f, (2000, 2 * N0))[..., None])[..., 0]
tipFE = u[:, 2 * N0 - 2]
delta0 = Pl * L ** 3 / (3 * E0 * Ib)
w10 = weights("tip", N0)
tip_w = delta0 * (w10[None, :] * E0 / Es).sum(1)
res["check_fe"] = {"max_rel_diff": float(np.max(np.abs(tipFE - tip_w) / tip_w))}
print("check FE:", res["check_fe"], flush=True)

# ----------------------------------------------------------------------------
# Experiment 1+2: moments and quantile calibration on a grid (cantilever tip load)
# ----------------------------------------------------------------------------
t = time.time()
N = 40
M_MC = 2_000_000
sigs = [0.1, 0.2, 0.3, 0.4, 0.5]
dcs = [0.1, 0.5, 1.0, 5.0]
ps = [0.1, 0.01, 0.001]
rows = []


def run_config(case, kind, sig, dcL, M, N=N):
    w = weights(case, N)
    R = corr(kind, N, dcL)
    mo = moments(w, R, sig)
    x, lmin = mc_delta(w, R, sig, M, rng)
    m, v = x.mean(), x.var()
    z = (x - m)
    k4 = np.mean(z ** 4) / v ** 2
    row = {"case": case, "kernel": kind, "sigma": sig, "dcL": dcL, "lam_min": lmin,
           "mean_cf": mo["mean"], "mean_mc": float(m), "z_mean": float((m - mo["mean"]) / np.sqrt(v / M)),
           "var_cf": mo["var"], "var_mc": float(v),
           "z_var": float((v - mo["var"]) / (v * np.sqrt((k4 - 1) / M))),
           "skew_cf": mo["skew"], "skew_mc": float(sp_skew(x)), "theta": mo["theta"],
           "var_identity_err": abs(mo["var"] - mo["var_closed"]) / mo["var"], "cal": {}}
    for p in ps:
        qmc = float(np.quantile(x, 1 - p))
        d = {"q_mc": qmc}
        for name, fn in (("norm", q_normal), ("ln2", q_ln2), ("ln3", q_ln3)):
            q = float(fn(mo, p))
            phat = float((x > q).mean())
            d[name] = {"q": q, "phat_over_p": phat / p, "qerr": q / qmc - 1}
        row["cal"][str(p)] = d
    return row


for kind in ("exp", "mat32"):
    for sig in sigs:
        for dcL in dcs:
            rows.append(run_config("tip", kind, sig, dcL, M_MC))
    print(f"grid {kind} done {time.time()-t:.0f}s", flush=True)
res["grid"] = rows

# other load cases
other = []
for case in ("udl", "ss"):
    for sig in (0.2, 0.4):
        for dcL in (0.5, 1.0):
            other.append(run_config(case, "exp", sig, dcL, 1_000_000))
res["other"] = other
print(f"other cases done {time.time()-t:.0f}s", flush=True)

# correlation of the compliance field (self-reciprocal property)
w1 = np.ones(8) / 8
Rt = corr("exp", 8, 1.0)
s_, B_, _ = sampler_factor(Rt, 0.4)
Zc = rng.standard_normal((1_000_000, 8)) @ B_.T * s_
Eo = np.exp(Zc - 0.5 * s_ ** 2)        # E/E0
Cc = 1 / Eo
res["selfrecip"] = {"corr_E_maxdiff": float(np.abs(np.corrcoef(Eo.T) - Rt).max()),
                    "corr_C_maxdiff": float(np.abs(np.corrcoef(Cc.T) - Rt).max()),
                    "cov_E_mean": float(Eo.mean()), "cov_C_mean": float(Cc.mean()),
                    "cov_C_cov": float(Cc.std() / Cc.mean()), "expected_mean_C": 1.16,
                    "cov_E": float(Eo.std() / Eo.mean())}

# ----------------------------------------------------------------------------
# Theta(dc/L): variance reduction function, asymptotics, mesh convergence
# ----------------------------------------------------------------------------
dcg = np.logspace(-2, 1.5, 40)
theta = {}
for case in ("tip", "udl", "ss"):
    w = weights(case, 400)
    theta[case] = [float(w @ corr("exp", 400, d) @ w) for d in dcg]
res["theta"] = {"dc": dcg.tolist(), **theta}
asym = {"tip": 18 / 5, "udl": 32 / 7, "ss": 18 / 5}
Ns = [10, 20, 40, 80, 160, 320, 640]
conv = {"N": Ns, "theta": [float(weights("tip", n) @ corr("exp", n, 1.0) @ weights("tip", n)) for n in Ns]}
tt = np.array(conv["theta"])
conv["richardson"] = float((4 * tt[-1] - tt[-2]) / 3)   # midpoint rule is second order
res["theta_conv"] = conv
res["asym_check"] = {c: float(theta[c][0] / (dcg[0])) for c in theta}
res["asym_theory"] = asym

fig, ax = plt.subplots(figsize=(4.4, 3.0))
for case, lab, c in (("tip", "cantilever, tip load", C_3), ("udl", "cantilever, UDL", C_2), ("ss", "simply supp., midspan load", C_G)):
    ax.loglog(dcg, theta[case], color=c, label=lab)
    ax.loglog(dcg[:12], asym[case] * dcg[:12], ":", color=c, lw=1)
ax.loglog(dcg, np.ones_like(dcg), "k--", lw=0.6)
ax.set_xlabel("correlation length $d_c/L$")
ax.set_ylabel("$\\Gamma=\\mathbf{w}^{\\top}\\mathbf{R}\\mathbf{w}$")
ax.legend(fontsize=7)
fig.savefig("figs/fig_theta.pdf")
plt.close(fig)
print(f"theta done {time.time()-t:.0f}s", flush=True)

# ----------------------------------------------------------------------------
# Experiment 3: Gaussian modulus field -> heavy-tailed deflection, tail index 1
#   P(delta/delta0 > t) ~ c/t,  c = phi(1/sigma)/sigma, independent of d_c and mesh
# ----------------------------------------------------------------------------
t = time.time()
Nt = 10
wt = weights("tip", Nt)
Lc = np.linalg.cholesky(corr("exp", Nt, 1.0) + 1e-12 * np.eye(Nt))
tvals = np.array([5, 10, 20, 50, 100])
Mg, ch = 20_000_000, 1_000_000
ckpt = [10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6, 2 * 10 ** 6, 5 * 10 ** 6, 10 ** 7, 2 * 10 ** 7]
tail = {}
runstd = {}
for sig in (0.3, 0.4, 0.5):
    rg = np.random.default_rng(int(1000 * sig))
    up = np.zeros(len(tvals))
    dn = np.zeros(len(tvals))
    S1 = S2 = 0.0
    n_done = 0
    std_at = {}
    for a in range(0, Mg, ch):
        al = sig * (rg.standard_normal((ch, Nt)) @ Lc.T)
        x = ((1.0 / (1.0 + al)) @ wt)
        for i, tv in enumerate(tvals):
            up[i] += np.count_nonzero(x > tv)
            dn[i] += np.count_nonzero(x < -tv)
        if a == 0:
            for c_ in ckpt:
                if c_ <= ch:
                    xs = x[:c_]
                    std_at[c_] = float(xs.std())
        else:
            pass
        S1 += x.sum()
        S2 += (x ** 2).sum()
        n_done += ch
        if n_done in ckpt:
            std_at[n_done] = float(np.sqrt(S2 / n_done - (S1 / n_done) ** 2))
    cth = float(norm.pdf(1 / sig) / sig)
    tail[str(sig)] = {"c_theory": cth, "t": tvals.tolist(), "p_up": (up / Mg).tolist(), "p_dn": (dn / Mg).tolist(),
                      "ratio_up": ((up / Mg) * tvals / cth).tolist(), "ratio_dn": ((dn / Mg) * tvals / cth).tolist(),
                      "counts_up": up.tolist()}
    runstd[str(sig)] = std_at
    print(f"tail sigma={sig} done {time.time()-t:.0f}s", flush=True)
res["tail"] = tail
res["runstd"] = runstd


# tail law for other correlation lengths / meshes (leading coefficient should not depend on them)
tail2 = []
for (sg, dcL, Nn) in ((0.4, 0.1, 10), (0.4, 5.0, 10), (0.4, 1.0, 20), (0.3, 0.1, 20)):
    wN = weights("tip", Nn)
    LcN = np.linalg.cholesky(corr("exp", Nn, dcL) + 1e-12 * np.eye(Nn))
    rg = np.random.default_rng(int(7000 * sg + 13 * Nn + 100 * dcL))
    upN = np.zeros(len(tvals)); dnN = np.zeros(len(tvals)); MM = 10_000_000
    for a in range(0, MM, 500_000):
        x = (1.0 / (1.0 + sg * (rg.standard_normal((500_000, Nn)) @ LcN.T))) @ wN
        for i, tv in enumerate(tvals):
            upN[i] += np.count_nonzero(x > tv); dnN[i] += np.count_nonzero(x < -tv)
    cth = float(norm.pdf(1 / sg) / sg)
    tail2.append({"sigma": sg, "dcL": dcL, "N": Nn, "ratio_up": ((upN / MM) * tvals / cth).tolist(),
                  "ratio_dn": ((dnN / MM) * tvals / cth).tolist(), "counts_up": upN.tolist()})
res["tail2"] = tail2
tab = ["\\begin{tabular}{@{}rrrrrrr@{}}\\toprule",
       "$\\sigma$ & $d_c/L$ & $N$ & $t=20$ & $t=50$ & $t=100$ & $t=100$ (lower tail)\\\\\\midrule"]
for r in tail2:
    tab.append(f"{r['sigma']} & {r['dcL']:g} & {r['N']} & {r['ratio_up'][2]:.2f} & {r['ratio_up'][3]:.2f} & {r['ratio_up'][4]:.2f} & {r['ratio_dn'][4]:.2f}\\\\")
tab.append("\\bottomrule\\end{tabular}")
open("tab_tail2.tex", "w").write("\n".join(tab))
print(f"tail2 done {time.time()-t:.0f}s", flush=True)

# lognormal reference survival (sigma=0.4, dc=L, N=10) for the figure
xl, _ = mc_delta(wt, corr("exp", Nt, 1.0), 0.4, 4_000_000, rng)
tg = np.logspace(0.0, 2.2, 30)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
for sig, c, mk in ((0.3, C_2, "o"), (0.4, C_3, "s"), (0.5, C_G, "^")):
    d = tail[str(sig)]
    ax[0].loglog(d["t"], d["p_up"], mk, color=c, ms=4, label=f"Gaussian $\\sigma={sig}$ (MC)")
    ax[0].loglog(tg, d["c_theory"] / tg, "-", color=c, lw=0.8)
ax[0].loglog(tg, [(xl > v).mean() if (xl > v).any() else np.nan for v in tg], "k-", lw=1.2, label="lognormal $\\sigma=0.4$ (MC)")
ax[0].set_xlabel("threshold $t=\\delta/\\delta_0$")
ax[0].set_ylabel("$P(\\delta/\\delta_0>t)$")
ax[0].set_ylim(1e-8, 1)
ax[0].legend(fontsize=6.5, loc="lower left")
ax[0].set_title("(a) upper tail; lines: $c/t$, $c=\\varphi(1/\\sigma)/\\sigma$", fontsize=8)
Ms = np.array(ckpt)
for sig, c, mk in ((0.3, C_2, "o"), (0.4, C_3, "s"), (0.5, C_G, "^")):
    ax[1].loglog(Ms, [runstd[str(sig)][m] for m in ckpt], mk + "-", color=c, ms=4, lw=0.8, label=f"Gaussian $\\sigma={sig}$")
mo4 = moments(wt, corr("exp", Nt, 1.0), 0.4)
ax[1].axhline(np.sqrt(mo4["var"]), color="k", lw=1.2, label="lognormal $\\sigma=0.4$ (exact)")
ax[1].loglog(Ms, 53.0 * np.sqrt(Ms / 1e6), "--", color="gray", lw=0.8, label="$\\propto\\sqrt{M}$")
ax[1].set_xlabel("sample size $M$")
ax[1].set_ylabel("sample std of $\\delta/\\delta_0$")
ax[1].legend(fontsize=6.5, loc="upper left")
ax[1].set_title("(b) sample standard deviation does not converge", fontsize=8)
fig.tight_layout()
fig.savefig("figs/fig_tail.pdf")
plt.close(fig)

# ----------------------------------------------------------------------------
# Figure: calibration of quantile approximations (tip load, exp kernel, p=1e-3)
# ----------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
for j, dcL in enumerate((0.1, 1.0, 5.0)):
    sel = [r for r in rows if r["kernel"] == "exp" and r["dcL"] == dcL]
    for name, c, lab in (("norm", C_N, "normal"), ("ln2", C_2, "2-moment lognormal"), ("ln3", C_3, "3-moment shifted lognormal")):
        ax[j].semilogy([r["sigma"] for r in sel], [r["cal"]["0.001"][name]["phat_over_p"] for r in sel], "o-", ms=3, color=c, label=lab)
    ax[j].axhline(1, color="k", lw=0.8)
    ax[j].set_title(f"$d_c/L={dcL:g}$", fontsize=9)
    ax[j].set_xlabel("$\\sigma$")
ax[0].set_ylabel("actual exceedance $/\\,p$, $p=10^{-3}$")
ax[0].legend(fontsize=6.5, loc="upper left")
fig.tight_layout()
fig.savefig("figs/fig_calib.pdf")
plt.close(fig)

# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
def fmt(x, d=3):
    return f"{x:.{d}g}"


# T1: verification summary per kernel
tab = ["\\begin{tabular}{@{}lrrrrr@{}}\\toprule",
       "kernel & configs & $\\max|z_{\\rm mean}|$ & $\\max|z_{\\rm var}|$ & max skew error [\\%] & $\\min\\lambda(\\mathbf R_g)$\\\\\\midrule"]
for kind, nm in (("exp", "exponential"), ("mat32", "Mat\\'ern 3/2")):
    sel = [r for r in rows if r["kernel"] == kind]
    tab.append(f"{nm} & {len(sel)} & {max(abs(r['z_mean']) for r in sel):.2f} & {max(abs(r['z_var']) for r in sel):.2f} & "
               f"{100*max(abs(r['skew_mc']/r['skew_cf']-1) for r in sel):.1f} & {fmt(min(r['lam_min'] for r in sel),2)}\\\\")
sel = other
tab.append(f"other load cases & {len(sel)} & {max(abs(r['z_mean']) for r in sel):.2f} & {max(abs(r['z_var']) for r in sel):.2f} & "
           f"{100*max(abs(r['skew_mc']/r['skew_cf']-1) for r in sel):.1f} & {fmt(min(r['lam_min'] for r in sel),2)}\\\\")
tab.append("\\bottomrule\\end{tabular}")
open("tab_verif.tex", "w").write("\n".join(tab))

# T2: calibration (tip, exp), selected rows
tab = ["\\begin{tabular}{@{}rr|rrr|rrr@{}}\\toprule",
       " & & \\multicolumn{3}{c|}{$p=10^{-2}$: actual $P/p$} & \\multicolumn{3}{c}{$p=10^{-3}$: actual $P/p$}\\\\",
       "$\\sigma$ & $d_c/L$ & normal & 2-mom. & 3-mom. & normal & 2-mom. & 3-mom.\\\\\\midrule"]
for sig in (0.2, 0.3, 0.4, 0.5):
    for dcL in (0.1, 1.0, 5.0):
        r = [q for q in rows if q["kernel"] == "exp" and q["sigma"] == sig and q["dcL"] == dcL][0]
        a, b = r["cal"]["0.01"], r["cal"]["0.001"]
        tab.append(f"{sig:.1f} & {dcL:g} & {a['norm']['phat_over_p']:.2f} & {a['ln2']['phat_over_p']:.2f} & {a['ln3']['phat_over_p']:.2f} & "
                   f"{b['norm']['phat_over_p']:.2f} & {b['ln2']['phat_over_p']:.2f} & {b['ln3']['phat_over_p']:.2f}\\\\")
    if sig != 0.5:
        tab.append("\\addlinespace")
tab.append("\\bottomrule\\end{tabular}")
open("tab_calib.tex", "w").write("\n".join(tab))

# T3: summary of quantile errors over the whole grid (both kernels + other cases)
tab = ["\\begin{tabular}{@{}llrrr@{}}\\toprule",
       "$p$ & method & median $|q/q_{\\rm MC}-1|$ [\\%] & max $|q/q_{\\rm MC}-1|$ [\\%] & max $|P/p-1|$ [\\%]\\\\\\midrule"]
allr = rows + other
for p in ps:
    for name, nm in (("norm", "normal"), ("ln2", "2-moment lognormal"), ("ln3", "3-moment shifted lognormal")):
        qe = np.array([abs(r["cal"][str(p)][name]["qerr"]) for r in allr]) * 100
        pe = np.array([abs(r["cal"][str(p)][name]["phat_over_p"] - 1) for r in allr]) * 100
        tab.append(f"{p:g} & {nm} & {np.median(qe):.2f} & {qe.max():.2f} & {pe.max():.0f}\\\\")
    if p != ps[-1]:
        tab.append("\\addlinespace")
tab.append("\\bottomrule\\end{tabular}")
open("tab_qerr.tex", "w").write("\n".join(tab))

# T4: tail law
tab = ["\\begin{tabular}{@{}rrrrrrr@{}}\\toprule",
       "$\\sigma$ & $c=\\varphi(1/\\sigma)/\\sigma$ & & $t=5$ & $t=20$ & $t=50$ & $t=100$\\\\\\midrule"]
for sig in ("0.3", "0.4", "0.5"):
    d = tail[sig]
    ix = [0, 2, 3, 4]
    tab.append(f"{sig} & {d['c_theory']:.4f} & $tP(\\delta>t)/c$ & " + " & ".join(f"{d['ratio_up'][i]:.2f}" for i in ix) + "\\\\")
    tab.append(f" & & $tP(\\delta<-t)/c$ & " + " & ".join(f"{d['ratio_dn'][i]:.2f}" for i in ix) + "\\\\")
tab.append("\\bottomrule\\end{tabular}")
open("tab_tail.tex", "w").write("\n".join(tab))

# T5: mesh convergence of Theta
tab = ["\\begin{tabular}{@{}lrrrrrrrr@{}}\\toprule",
       "$N$ & " + " & ".join(str(n) for n in Ns) + " & extrap.\\\\\\midrule",
       "$\\Theta_N$ & " + " & ".join(f"{v:.5f}" for v in conv["theta"]) + f" & {conv['richardson']:.5f}\\\\",
       "\\bottomrule\\end{tabular}"]
open("tab_conv.tex", "w").write("\n".join(tab))

with open("results_ext.json", "w") as fh:
    json.dump(res, fh, indent=1)
print(f"ALL DONE in {time.time()-T0:.0f}s", flush=True)
'''


# ==========================================================================================
# ext/fig_gamma.py
# ==========================================================================================
SOURCES['ext/fig_gamma.py'] = r'''#!/usr/bin/env python3
"""sqrt(Gamma) for the tip-loaded cantilever: closed form and meshes of 10, 20 and 40 elements."""
import os, sys
import matplotlib.pyplot as plt
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "rev"))
from study_rev import cant_weights, corr, gamma_continuum  # noqa: E402

theta = np.logspace(-2, np.log10(20), 80)
fig, ax = plt.subplots(figsize=(5, 3.4))
# the closed form loses digits for large theta, where the series is used instead
exact = [gamma_continuum(t) if t <= 5 else 1 - 3/(14*t) + 3/(80*t**2) - 1/(180*t**3)
         for t in theta]
ax.loglog(theta, np.sqrt(exact), "k", lw=2, label="continuum, closed form")
for n, col in ((10, "#d4571a"), (20, "#7a3fb0"), (40, "#1f5fa8")):
    w = cant_weights(n)
    ax.loglog(theta, [np.sqrt(w @ corr(n, t) @ w) for t in theta], "--", color=col,
              label=f"$N={n}$ elements")
small = theta[theta <= 0.1]
ax.loglog(small, np.sqrt(3.6 * small), ":", color="0.4", label=r"$\sqrt{3.6\,\theta}$")
ax.set_xlabel(r"$\theta=d_c/L$")
ax.set_ylabel(r"$\sqrt{\Gamma}$")
ax.legend(fontsize=7)
fig.savefig(os.path.join(here, "..", "figs", "fig_gamma.pdf"), bbox_inches="tight")
'''


# ==========================================================================================
# new/study.py
# ==========================================================================================
SOURCES['new/study.py'] = r'''#!/usr/bin/env python
"""
Numerical study for the paper
(sections on arbitrary structures and on cut sets).

    python study.py            # full run (about 5 minutes on one core)
    python study.py --quick    # small sample sizes, to check that it runs

Writes figures to figures/, LaTeX tables to tables/ and numbers to results.json.
"""
import argparse
import itertools
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import gammaincinv, ndtr

SEED = 20261227
RES = {}


# --------------------------------------------------------------------------
# Structures.  Every model is stored as a list of element matrices B_e
# (ndof x r_e) with K(y) = sum_e y_e B_e B_e^T, and a load vector f.
# --------------------------------------------------------------------------
class Model:
    def __init__(self, name, B, f, xy):
        self.name, self.B, self.f, self.xy = name, B, f, np.atleast_2d(xy)
        self.ne = len(B)
        self.Ke = np.array([b @ b.T for b in B])
        self.K1 = self.Ke.sum(0)
        L = np.linalg.cholesky(self.K1)
        g = solve_triangular(L, f, lower=True)
        self.C0 = g @ g                      # compliance of the uniform structure
        self.g = g / np.sqrt(self.C0)        # unit vector
        Li = solve_triangular(L, np.eye(len(f)), lower=True)
        self.Ae = np.array([Li @ k @ Li.T for k in self.Ke])

    def A(self, y):
        """L^-1 K(y) L^-T for a batch of moduli y (n x ne)."""
        return np.tensordot(y, self.Ae, axes=1)

    def D(self, y):
        """Dimensionless compliance C(y)/C(1) for a batch of moduli."""
        A = self.A(y)
        rhs = np.broadcast_to(self.g[:, None], (len(y), len(self.g), 1))
        return np.linalg.solve(A, rhs)[..., 0] @ self.g

    def energy_fractions(self):
        u = np.linalg.solve(self.K1, self.f)
        return np.array([u @ k @ u for k in self.Ke]) / (self.f @ u)


def eig_psd(k):
    w, v = np.linalg.eigh(k)
    keep = w > 1e-10 * w.max()
    return v[:, keep] * np.sqrt(w[keep])


def beam(name, ne, fixed, load):
    """Euler-Bernoulli beam, L = 1, EI = 1.  fixed: list of (node, dof)."""
    h = 1.0 / ne
    k = np.array([[12, 6*h, -12, 6*h], [6*h, 4*h*h, -6*h, 2*h*h],
                  [-12, -6*h, 12, -6*h], [6*h, 2*h*h, -6*h, 4*h*h]]) / h**3
    b = eig_psd(k)
    ndof = 2 * (ne + 1)
    free = np.setdiff1d(np.arange(ndof), [2*n + d for n, d in fixed])
    B = []
    for e in range(ne):
        full = np.zeros((ndof, 2))
        full[2*e:2*e + 4] = b
        B.append(full[free])
    f = np.zeros(ndof)
    f[2 * load] = 1.0
    xy = np.c_[(np.arange(ne) + 0.5) * h, np.zeros(ne)]
    return Model(name, B, f[free], xy)


def truss():
    """Two-bay cross-braced cantilever truss, unit bays, EA = 1."""
    nodes = np.array([[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1]], float)
    bars = [(0, 1), (1, 2), (3, 4), (4, 5), (1, 4), (2, 5),
            (0, 4), (3, 1), (1, 5), (4, 2)]
    free = np.setdiff1d(np.arange(12), [0, 1, 6, 7])
    B = []
    for i, j in bars:
        d = nodes[j] - nodes[i]
        length = np.linalg.norm(d)
        c = d / length
        full = np.zeros(12)
        full[[2*i, 2*i + 1]] = -c
        full[[2*j, 2*j + 1]] = c
        B.append((full / np.sqrt(length))[free, None])
    f = np.zeros(12)
    f[2*2 + 1] = -1.0
    # reference point 0.4 of the way along each bar (midpoints of crossing
    # diagonals coincide, which would make the correlation matrix singular)
    xy = np.array([0.6*nodes[i] + 0.4*nodes[j] for i, j in bars]) / 2.0
    return Model("Truss", B, f[free], xy)


def plate(nx=6, ny=3, lx=2.0, ly=1.0, nu=0.3):
    """Plane-stress cantilever plate, bilinear quads, tip load at mid-height."""
    hx, hy = lx / nx, ly / ny
    C = np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) / (1 - nu**2)
    gp = np.array([-1, 1]) / np.sqrt(3)
    k = np.zeros((8, 8))
    sx, sy = np.array([-1, 1, 1, -1]), np.array([-1, -1, 1, 1])
    for a, b in itertools.product(gp, gp):
        dx = sx * (1 + sy * b) / 4 * 2 / hx
        dy = sy * (1 + sx * a) / 4 * 2 / hy
        Bm = np.zeros((3, 8))
        Bm[0, 0::2], Bm[1, 1::2] = dx, dy
        Bm[2, 0::2], Bm[2, 1::2] = dy, dx
        k += Bm.T @ C @ Bm * hx * hy / 4
    b = eig_psd(k)
    nid = lambda i, j: j * (nx + 1) + i
    ndof = 2 * (nx + 1) * (ny + 1)
    fixed = [2 * nid(0, j) + d for j in range(ny + 1) for d in (0, 1)]
    free = np.setdiff1d(np.arange(ndof), fixed)
    B, xy = [], []
    for j in range(ny):
        for i in range(nx):
            con = [nid(i, j), nid(i+1, j), nid(i+1, j+1), nid(i, j+1)]
            dofs = [2*n + d for n in con for d in (0, 1)]
            full = np.zeros((ndof, b.shape[1]))
            full[dofs] = b
            B.append(full[free])
            xy.append([(i + 0.5) * hx / lx, (j + 0.5) * hy / lx])
    f = np.zeros(ndof)
    # load split over the two mid-height edge nodes (ny = 3)
    for j in (1, 2):
        f[2 * nid(nx, j) + 1] = -0.5
    return Model("Plate", B, f[free], np.array(xy))


def models():
    cl = lambda n: [(n, 0), (n, 1)]
    return {
        "cantilever": beam("Cantilever", 10, cl(0), 10),
        "propped": beam("Propped cantilever", 10, cl(0) + [(10, 0)], 5),
        "clamped": beam("Clamped-clamped", 10, cl(0) + cl(10), 5),
        "truss": truss(),
        "plate": plate(),
    }


def corr(xy, dc):
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    return np.exp(-d / dc)


# --------------------------------------------------------------------------
# Gaussian moduli: conditional estimators (Theorem 1 and Proposition 2)
# --------------------------------------------------------------------------
class Gaussian:
    """y ~ N(1, sigma^2 R), split as y = T*1 + Z with T independent of Z."""

    def __init__(self, model, sigma, dc):
        self.m = model
        self.S = sigma**2 * corr(model.xy, dc)
        self.L = np.linalg.cholesky(self.S)
        a = np.linalg.solve(self.S, np.ones(model.ne))
        self.tau = 1.0 / np.sqrt(a.sum())
        self.a = a / a.sum()

    def sample(self, n, rng):
        return 1.0 + rng.standard_normal((n, self.m.ne)) @ self.L.T

    def conditional(self, n, rng, xs, chunk=20000):
        """Per-sample values of the tail constant and of P(D>x|Z), P(D<-x|Z)."""
        g, tau = self.m.g, self.tau
        kap = np.empty(n)
        up, lo = np.empty((n, len(xs))), np.empty((n, len(xs)))
        for s in range(0, n, chunk):
            k = min(chunk, n - s)
            y = self.sample(k, rng)
            z = y - (y @ self.a)[:, None]
            A = self.m.A(z)
            mu, Q = np.linalg.eigh(A)
            r = np.einsum("nij,i->nj", Q, g)**2
            arg = (-mu - 1.0) / tau
            kap[s:s+k] = (r * np.exp(-0.5 * arg**2)).sum(1) / (tau*np.sqrt(2*np.pi))
            for i, x in enumerate(xs):
                nu = np.linalg.eigvalsh(A - np.outer(g, g) / x)
                b = (-nu - 1.0) / tau
                up[s:s+k, i] = interval_prob(arg, b).sum(1)
                nu = np.linalg.eigvalsh(A + np.outer(g, g) / x)
                b = (-nu - 1.0) / tau
                lo[s:s+k, i] = interval_prob(b, arg).sum(1)
        return kap, up, lo


def interval_prob(a, b):
    """Phi(b) - Phi(a) for a <= b, without cancellation in the right tail."""
    flip = a > 0
    return np.where(flip, ndtr(-a) - ndtr(-b), ndtr(b) - ndtr(a))


def mean_se(v):
    return v.mean(0), v.std(0, ddof=1) / np.sqrt(len(v))


# --------------------------------------------------------------------------
# Positive moduli: minimal cut sets and the exponent gamma (Theorem 2)
# --------------------------------------------------------------------------
def carries(model, keep):
    """Can the elements in `keep` equilibrate the load?"""
    if not keep:
        return False
    B = np.hstack([model.B[e] for e in keep])
    q = np.linalg.lstsq(B, model.f, rcond=1e-10)[0]
    return np.linalg.norm(B @ q - model.f) < 1e-7 * np.linalg.norm(model.f)


def min_cuts(model, max_size):
    cuts = []
    for k in range(1, max_size + 1):
        for c in itertools.combinations(range(model.ne), k):
            if any(set(d) <= set(c) for d in cuts):
                continue
            if not carries(model, [e for e in range(model.ne) if e not in c]):
                cuts.append(c)
    return cuts


def quad_min(R):
    """min z^T R^-1 z subject to z >= 1."""
    P = np.linalg.inv(R)
    res = minimize(lambda z: z @ P @ z, np.ones(len(R)), jac=lambda z: 2*P @ z,
                   bounds=[(1, None)] * len(R), method="L-BFGS-B")
    return res.fun, res.x


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------
def write_table(name, head, rows, spec):
    with open(f"tables/{name}.tex", "w") as fh:
        fh.write("\\begin{tabular}{%s}\n\\toprule\n" % spec)
        fh.write(" & ".join(head) + " \\\\\n\\midrule\n")
        for row in rows:
            fh.write(" & ".join(row) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")


def exp_determinate(M, n, rng):
    """kappa must equal phi(1/sigma)/sigma for a determinate structure."""
    rows = []
    for sigma in (0.3, 0.4, 0.5):
        for dc in (0.2, 1.0):
            kap, _, _ = Gaussian(M["cantilever"], sigma, dc).conditional(n, rng, [])
            m, se = mean_se(kap)
            exact = np.exp(-0.5 / sigma**2) / np.sqrt(2*np.pi) / sigma
            rows.append([sigma, dc, exact, m, se])
    RES["determinate"] = rows
    write_table("determinate",
                ["$\\sigma$", "$d_c/L$", "$\\phi(1/\\sigma)/\\sigma$",
                 "estimate", "std. error"],
                [[f"{r[0]}", f"{r[1]}", f"{r[2]:.5f}", f"{r[3]:.5f}",
                  f"{r[4]:.5f}"] for r in rows], "ccccc")


def exp_kappa(M, n, rng):
    rows = []
    for key, m in M.items():
        for sigma in (0.3, 0.5):
            gs = [Gaussian(m, sigma, dc) for dc in (0.2, 1.0, 5.0)]
            vals = []
            for G in gs:
                k, _, _ = G.conditional(n, rng, [])
                vals.append(mean_se(k))
            rows.append((m.name, sigma, vals))
    RES["kappa"] = [(a, b, [(float(x), float(s)) for x, s in v]) for a, b, v in rows]
    write_table("kappa",
                ["structure", "$\\sigma$", "$d_c/L=0.2$", "$d_c/L=1$", "$d_c/L=5$"],
                [[a, f"{b}"] + [f"{x:.4f} ({s:.4f})" for x, s in v]
                 for a, b, v in rows], "lcccc")


def exp_validate(M, n_mc, n_cond, rng):
    """Conditional estimator against brute-force finite element sampling."""
    xs = [3.0, 10.0, 30.0, 100.0, 300.0]
    rows, out = [], {}
    for key in ("clamped", "truss", "plate"):
        G = Gaussian(M[key], 0.5, 1.0)
        t = time.time()
        cu, cl = np.zeros(len(xs)), np.zeros(len(xs))
        chunk = 50000
        for s in range(0, n_mc, chunk):
            d = G.m.D(G.sample(min(chunk, n_mc - s), rng))
            cu += [(d > x).sum() for x in xs]
            cl += [(d < -x).sum() for x in xs]
        t_mc = time.time() - t
        t = time.time()
        kap, up, lo = G.conditional(n_cond, rng, xs)
        t_c = time.time() - t
        um, ue = mean_se(up)
        lm, le = mean_se(lo)
        pm = cu / n_mc
        pe = np.sqrt(pm * (1 - pm) / n_mc)
        for i, x in enumerate(xs):
            rows.append([G.m.name, f"{x:g}", f"{x*pm[i]:.4f} ({x*pe[i]:.4f})",
                         f"{x*um[i]:.4f} ({x*ue[i]:.4f})",
                         f"{x*cl[i]/n_mc:.4f}", f"{x*lm[i]:.4f}"])
        k, se = mean_se(kap)
        # work-normalised variance ratio at the largest x
        eff = (pe[-1]**2 * t_mc) / (ue[-1]**2 * t_c)
        out[key] = dict(xs=xs, mc=list(pm), mc_se=list(pe), cond=list(um),
                        cond_se=list(ue), lower=list(lm), kappa=float(k),
                        kappa_se=float(se), bound=float(1/(G.tau*np.sqrt(2*np.pi))),
                        efficiency=float(eff),
                        z_max=float(np.max(np.abs(pm - um)/np.hypot(pe, ue))))
    RES["validate"] = out
    write_table("validate",
                ["structure", "$x$", "$x\\hat P(D>x)$, direct",
                 "$x\\hat P(D>x)$, cond.", "$x\\hat P(D<-x)$, direct", "cond."],
                rows, "lccccc")
    fig, ax = plt.subplots(1, 3, figsize=(10, 3), sharey=False)
    for a, (key, v) in zip(ax, out.items()):
        x = np.array(v["xs"])
        a.errorbar(x, x*v["mc"], 1.96*x*v["mc_se"], fmt="o", ms=4, label="direct FE sampling")
        a.plot(x, x*v["cond"], "k-", lw=1, label="conditional, upper")
        a.plot(x, x*v["lower"], "k--", lw=1, label="conditional, lower")
        a.axhline(v["kappa"], color="0.5", ls=":", label=r"$\kappa$")
        a.set_xscale("log")
        a.set_title(M[key].name, fontsize=10)
        a.set_xlabel("$x$")
    ax[0].set_ylabel(r"$x\,P(\pm D>x)$")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("figures/validate.pdf")
    plt.close(fig)


def positive_tail(model, kind, k, dc, cuts, n, rng, xs):
    """Importance sampling for P(D>x) with positive moduli.

    kind = "indep"  : independent gamma(k) moduli, mean 1
           "cond"   : N(1, sigma^2 R) conditioned on all moduli positive
           "copula" : gamma(k) marginals joined by a Gaussian copula
    """
    ne = model.ne
    hits, w_all = [], []
    chunk = 100000
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        if kind == "indep":
            # per-element defensive mixture, weights bounded by 1/0.8 each
            y = rng.gamma(k, 1.0/k, (m, ne))
            small = rng.random((m, ne)) < 0.2
            lo, hi = np.log(1e-10), 0.0
            y = np.where(small, np.exp(rng.uniform(lo, hi, (m, ne))), y)
            logp = (k-1)*np.log(y) - k*y + k*np.log(k) - np.log(
                np.prod(np.arange(1, k)) if k > 1 else 1.0)
            p = np.exp(logp)
            u = np.where((y >= 1e-10) & (y <= 1), 1.0/(y*(hi-lo)), 0.0)
            w = np.prod(p / (0.8*p + 0.2*u), axis=1)
        elif kind == "cond":
            sigma = 0.3
            S = sigma**2 * corr(model.xy, dc)
            L = np.linalg.cholesky(S)
            y = 1.0 + rng.standard_normal((m, ne)) @ L.T
            comp = rng.integers(0, len(cuts), m)
            comp[rng.random(m) < 0.5] = -1
            lo = np.log(1e-10)
            for j, c in enumerate(cuts):
                idx = np.where(comp == j)[0]
                if not len(idx):
                    continue
                c = list(c)
                new = np.exp(rng.uniform(lo, 0, (len(idx), len(c))))
                # conditional Gaussian update of the other elements
                G = S[:, c] @ np.linalg.inv(S[np.ix_(c, c)])
                y[idx] += (new - y[np.ix_(idx, c)]) @ G.T
            ratio = np.zeros(m)
            for c in cuts:
                c = list(c)
                Sc = S[np.ix_(c, c)]
                dev = y[:, c] - 1
                pc = np.exp(-0.5*np.einsum("ni,ij,nj->n", dev, np.linalg.inv(Sc), dev)) \
                    / np.sqrt((2*np.pi)**len(c) * np.linalg.det(Sc))
                inside = np.all((y[:, c] >= 1e-10) & (y[:, c] <= 1), axis=1)
                safe = np.where(inside[:, None], y[:, c], 1.0)
                q = np.where(inside, np.prod(1/(safe*(-lo)), axis=1), 0.0)
                ratio += q / np.maximum(pc, 1e-300)
            w = 1.0 / (0.5 + 0.5*ratio/len(cuts))
            w *= np.all(y > 0, axis=1)
        else:
            R = corr(model.xy, dc)
            L = np.linalg.cholesky(R)
            shifts = []
            for c in cuts:
                c = list(c)
                z = quad_min(R[np.ix_(c, c)])[1]
                d = R[:, c] @ np.linalg.solve(R[np.ix_(c, c)], z)
                shifts += [-t*d for t in (1.5, 2.5, 3.5, 4.5, 5.0)]
            shifts = np.array(shifts)
            gg = rng.standard_normal((m, ne)) @ L.T
            comp = rng.integers(0, len(shifts), m)
            comp[rng.random(m) < 0.3] = -1
            gg += np.where(comp[:, None] >= 0, shifts[comp], 0.0)
            V = np.linalg.solve(R, shifts.T).T
            ex = gg @ V.T - 0.5*np.sum(shifts*V, axis=1)
            w = 1.0 / (0.3 + 0.7*np.exp(ex).mean(1))
            y = gammaincinv(k, np.clip(ndtr(gg), 1e-300, 1-1e-16)) / k
        d = np.full(m, -np.inf)
        ok = w > 0
        d[ok] = model.D(np.maximum(y[ok], 1e-12))
        hits.append(np.array([w * (d > x) for x in xs]).T)
        w_all.append(w)
    hits, w = np.vstack(hits), np.concatenate(w_all)
    p = hits.sum(0) / w.sum()                     # self-normalised estimate
    se = np.sqrt(((hits - p*w[:, None])**2).sum(0)) / w.sum()
    return p, se


def slope(xs, p, se):
    s = -np.diff(np.log(p)) / np.diff(np.log(xs))
    e = np.hypot(se[1:]/p[1:], se[:-1]/p[:-1]) / np.diff(np.log(xs))
    return s, e          # (standard error ignores positive correlation)


def exp_cuts(M):
    rows, store = [], {}
    for key, m in M.items():
        cuts = min_cuts(m, 4)
        size = min(len(c) for c in cuts)
        gam = []
        for dc in (0.2, 1.0, 5.0):
            R = corr(m.xy, dc)
            best = min(quad_min(R[np.ix_(list(c), list(c))])[0] for c in cuts)
            # A cut with more than four elements contains a 4-element set, and
            # gamma cannot decrease when elements are added.  So if every
            # 4-element set has gamma >= best, larger cuts need not be searched.
            four = min(quad_min(R[np.ix_(list(c), list(c))])[0]
                       for c in itertools.combinations(range(m.ne), 4))
            print(f"   {m.name} dc={dc}: gamma={best:.4f}, 4-sets min={four:.4f}")
            gam.append(best)
        store[key] = cuts
        rows.append([m.name, str(m.ne), str(size),
                     str(sum(len(c) == size for c in cuts))] +
                    [f"{g:.3f}" for g in gam])
    RES["cuts"] = rows
    write_table("cuts", ["structure", "elements", "$m^\\star$", "no. of such cuts",
                         "$\\gamma$, $d_c/L=0.2$", "$d_c/L=1$", "$d_c/L=5$"],
                rows, "lcccccc")
    return store


def exp_positive(M, cuts, n, rng):
    xs = np.array([10.0, 1e2, 1e3, 1e4, 1e5])
    cases = [("propped", "indep", 1, None), ("clamped", "indep", 1, None),
             ("clamped", "indep", 2, None), ("truss", "indep", 1, None),
             ("propped", "cond", 1, 1.0), ("clamped", "cond", 1, 1.0),
             ("clamped", "copula", 1, 0.2), ("clamped", "copula", 1, 1.0),
             ("clamped", "copula", 1, 5.0)]
    rows, data = [], []
    for key, kind, k, dc in cases:
        m = M[key]
        mc = [c for c in cuts[key] if len(c) == min(map(len, cuts[key]))]
        if kind == "copula":
            R = corr(m.xy, dc)
            vals = [quad_min(R[np.ix_(list(c), list(c))])[0] for c in cuts[key]]
            pred = k*min(vals)
            order = np.argsort(vals)[:6]
            use = [cuts[key][i] for i in order]
        else:
            pred = k*len(mc[0])
            use = mc
        p, se = positive_tail(m, kind, k, dc, use, n, rng, xs)
        s, e = slope(xs, p, se)
        label = {"indep": f"independent gamma, $k={k}$",
                 "cond": "conditioned Gaussian",
                 "copula": f"gamma copula, $d_c/L={dc}$"}[kind]
        rows.append([m.name, label, f"{pred:.2f}"] + [f"{v:.2f}" for v in s]
                    + [f"{100*se[-1]/p[-1]:.1f}"])
        data.append(dict(name=m.name, kind=kind, k=k, dc=dc, pred=float(pred),
                         p=p.tolist(), se=se.tolist(), slope=s.tolist()))
        print("  ", m.name, kind, k, dc, pred, np.round(s, 2), flush=True)
    RES["positive"] = data
    write_table("positive",
                ["structure", "moduli", "predicted", "$10$--$10^2$", "$10^2$--$10^3$",
                 "$10^3$--$10^4$", "$10^4$--$10^5$", "rel. s.e. (\\%)"],
                rows, "llcccccc")


def exp_lognormal(M, n, rng):
    """Closed-form moments (determinate) and the energy bound (all models)."""
    sigma, dc = 0.3, 1.0
    rows = []
    for key, m in M.items():
        R = corr(m.xy, dc)
        s2 = np.log1p(sigma**2)
        Rg = np.log1p(sigma**2 * R) / s2
        g = rng.standard_normal((n, m.ne)) @ np.linalg.cholesky(Rg).T * np.sqrt(s2)
        y = np.exp(g - s2/2)
        d = np.concatenate([m.D(c) for c in np.array_split(y, max(1, n//20000))])
        s = m.energy_fractions()
        ub = (1/y) @ s
        lb = 1/(y @ s)
        viol = int(np.sum((d > ub*(1+1e-9)) | (d < lb*(1-1e-9))))
        rows.append([m.name, f"{d.mean():.4f}", f"{ub.mean():.4f}",
                     f"{d.std()/d.mean():.4f}", f"{100*np.mean(ub/d-1) + 0.0:.2f}".replace("-0.00", "0.00"), str(viol)])
        if key == "cantilever":
            w = s
            mean = 1 + sigma**2
            cov = sigma*np.sqrt(w @ R @ w)
            Q = 1 + sigma**2 * R
            third = mean**3 * np.einsum("i,j,k,ij,ik,jk->", w, w, w, Q, Q, Q)
            RES["moments"] = dict(exact=[mean, cov, third],
                                  mc=[float(d.mean()), float(d.std()/d.mean()),
                                      float(np.mean(d**3))])
    RES["lognormal"] = rows
    write_table("lognormal",
                ["structure", "$E[D]$", "$E[D_{\\rm ub}]$", "CoV$(D)$",
                 "mean excess (\\%)", "violations"], rows, "lccccc")


def exp_extras(M, n, rng):
    """Cost and relative error, kappa against d_c, and reference slopes."""
    # --- relative standard error of P(D>x) against x, and time per sample ---
    xs = np.logspace(0.5, 5, 10)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    cost = []
    for (key, col) in (("clamped", "C0"), ("truss", "C1"), ("plate", "C2")):
        G = Gaussian(M[key], 0.5, 1.0)
        kap, up, _ = G.conditional(n, rng, xs)
        rel = up.std(0, ddof=1) / up.mean(0)            # per sample
        p = up.mean(0)
        ax.loglog(xs, rel, color=col, label=f"{G.m.name}, conditional")
        ax.loglog(xs, np.sqrt((1 - p) / p), "--", color=col,
                  label=f"{G.m.name}, direct")
        y = G.sample(20000, rng)
        t = time.perf_counter()
        G.m.D(y)
        t_direct = (time.perf_counter() - t) / len(y)
        A = G.m.A(y - (y @ G.a)[:, None])
        gg = np.outer(G.m.g, G.m.g) / 100.0
        A0 = y - (y @ G.a)[:, None]
        t = time.perf_counter()
        A = G.m.A(A0)
        np.linalg.eigvalsh(A)
        np.linalg.eigvalsh(A - gg)
        t_cond = (time.perf_counter() - t) / len(y)
        cost.append([G.m.name, str(len(G.m.g)), f"{1e6*t_direct:.0f}",
                     f"{1e6*t_cond:.0f}", f"{rel.max():.2f}"])
    ax.set_xlabel("$x$")
    ax.set_ylabel("standard deviation / mean, one sample")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("figures/relerr.pdf")
    plt.close(fig)
    write_table("cost", ["structure", "dof", "direct ($\\mu$s)",
                         "conditional ($\\mu$s)", "max. rel. s.d."],
                cost, "lcccc")

    # --- tail constant against correlation length ---
    dcs = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    store = {}
    for m in M.values():
        res = [mean_se(Gaussian(m, 0.5, dc).conditional(n, rng, [])[0]) for dc in dcs]
        v = np.array([r[0] for r in res])
        e = np.array([r[1] for r in res])
        ax.errorbar(dcs, v, 1.96*e, marker="o", ms=3, label=m.name)
        store[m.name] = v.tolist()
    ax.axhline(np.exp(-2.0) / np.sqrt(2*np.pi) / 0.5, color="0.5", ls=":",
               label=r"$\phi(1/\sigma)/\sigma$")
    ax.set_xscale("log")
    ax.set_xlabel("$d_c/L$")
    ax.set_ylabel(r"$\kappa$")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("figures/kappa_dc.pdf")
    plt.close(fig)
    RES["kappa_dc"] = dict(dc=dcs, values=store)


def plot_positive():
    """Positive-moduli tails with the predicted slope drawn through the last point."""
    xs = np.array([10.0, 1e2, 1e3, 1e4, 1e5])
    data = RES["positive"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i in (0, 1, 2, 6, 8):
        d = data[i]
        lab = f"{d['name']}, {d['kind']}, k={d['k']}" + (f", dc={d['dc']}" if d['dc'] else "")
        line, = ax.loglog(xs, d["p"], "o-", ms=3, label=lab)
        ax.loglog(xs[2:], d["p"][-1] * (xs[2:] / xs[-1])**(-d["pred"]), ":",
                  color=line.get_color(), lw=1.5)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$P(D>x)$")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("figures/positive.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stage", type=int, choices=[1, 2, 3, 4],
                    help="run one part of the study (results are merged)")
    args = ap.parse_args()
    q = args.quick
    os.makedirs("figures", exist_ok=True)
    os.makedirs("tables", exist_ok=True)
    M = models()
    f = 0.02 if q else 1.0
    t0 = time.time()
    if os.path.exists("results.json") and args.stage:
        with open("results.json") as fh:
            RES.update(json.load(fh))

    def step(name):
        print(f"[{time.time()-t0:7.1f}s] {name}", flush=True)

    def rng(k):
        # each experiment has its own stream, so stages can be run separately
        return np.random.default_rng([SEED, k])

    stages = [args.stage] if args.stage else [1, 2, 3, 4]
    if 1 in stages:
        step("minimal cuts")
        exp_cuts(M)
        step("determinate check")
        exp_determinate(M, int(100000*f), rng(1))
        step("tail constants")
        exp_kappa(M, int(20000*f), rng(2))
    if 2 in stages:
        step("validation against direct sampling")
        exp_validate(M, int(2000000*f), int(100000*f), rng(3))
    if 3 in stages:
        step("positive moduli")
        cuts = {key: min_cuts(m, 4) for key, m in M.items()}
        exp_positive(M, cuts, int(1000000*f), rng(4))
        step("lognormal checks")
        exp_lognormal(M, int(100000*f), rng(5))
    if 4 in stages:
        step("cost, correlation length, figures")
        exp_extras(M, int(20000*f), rng(6))
        plot_positive()
    step("done")
    with open("results.json", "w") as fh:
        json.dump(RES, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
'''


RUNS = [("rev", ["study_rev.py", "A", "B", "J", "I", "K", "L", "M"]),
        ("rev", ["study_rev.py", "C", "D"]),
        ("rev", ["study_rev.py", "E", "F"]),
        ("rev", ["study_rev.py", "G", "H"]),
        ("rev", ["make_tables_post.py"]),
        ("ext", ["study_ext.py"]),
        ("ext", ["fig_gamma.py"]),
        ("new", ["study.py"])]


def main():
    for path, code in SOURCES.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(code)
    for folder in ("rev/figs", "ext/figs", "figs"):
        os.makedirs(folder, exist_ok=True)
    if "--extract" in sys.argv:
        return
    env = dict(os.environ, OMP_NUM_THREADS="1")
    for folder, args in RUNS:
        print(">>", folder, *args, flush=True)
        subprocess.run([sys.executable] + args, cwd=folder, env=env, check=True)


if __name__ == "__main__":
    main()
