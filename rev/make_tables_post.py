#!/usr/bin/env python3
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
