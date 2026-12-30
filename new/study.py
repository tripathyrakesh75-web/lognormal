#!/usr/bin/env python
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
