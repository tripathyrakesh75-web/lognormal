#!/usr/bin/env python3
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
