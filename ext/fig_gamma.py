#!/usr/bin/env python3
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
