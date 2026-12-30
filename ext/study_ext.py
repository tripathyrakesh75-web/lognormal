#!/usr/bin/env python3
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
