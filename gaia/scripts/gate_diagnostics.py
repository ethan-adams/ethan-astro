"""Follow-up diagnostics for the gate (run after it; not part of the pre-registered criteria).

1. a0 uncertainty: Monte-Carlo (what fit_orbit reports) vs linear propagation from the
   Thiele-Innes covariance, which is how a published covariance would propagate.
2. For each source, chi2 of our best orbit vs chi2 with (P, e, T) fixed at Gaia's values
   (linear parameters and jitter refitted): is Gaia's solution a worse fit to the same data,
   or is ours a different local minimum?
Writes results/gate_diagnostics.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from parallax import astrometry as am

ROOT = Path(__file__).resolve().parents[1]


def a0_linear_err(theta, cov):
    g = np.zeros(4)
    for k in range(4):
        h = np.zeros(4); h[k] = 1e-7
        g[k] = (am.ti_to_campbell(*(theta[5:9] + h))[0] - am.ti_to_campbell(*(theta[5:9] - h))[0]) / 2e-7
    return float(np.sqrt(g @ cov[5:9, 5:9] @ g))


if __name__ == "__main__":
    s = pd.read_csv(ROOT / "results" / "gate_sample.csv")
    rows = []
    for _, r in s.iterrows():
        ep, _ = am.load_epochs(int(r.source_id), "nss+agis")
        mu_r = am.radial_proper_motion(r.rv_used_in_astrometry, r.parallax) if (r.parallax > 5 and np.isfinite(r.rv_used_in_astrometry)) else 0.0
        f = am.fit_orbit(ep, pmin=10, pmax=4000, mu_r=mu_r)
        theta = np.array([f.params[k] for k in am.PARAMS5 + am.PARAMS_TI] + [f.params["P"], f.params["e"], f.params["T"]])
        X = np.column_stack([am.design_5p(ep, mu_r), am.design_orbit(ep, r.period, r.eccentricity, r.t_periastron)])
        g = am.fit_linear(X, ep.w, ep.sigma, "reml")
        rows.append({"source_id": r.source_id, "label": r.label, "e_ours": f.params["e"], "e_gaia": r.eccentricity,
                     "a0_ours": f.params["a0"], "a0_err_mc": f.errors["a0"], "a0_err_lin": a0_linear_err(theta, f.cov),
                     "a0_err_gaia": r.semi_major_axis_error,
                     "a0_at_gaia_PeT": float(am.ti_to_campbell(*g["p"][5:9])[0]),
                     "lnl_ours": f.lnl, "lnl_at_gaia_PeT": g["lnl"], "dlnl2_ours_minus_gaia": 2 * (f.lnl - g["lnl"])})
    d = pd.DataFrame(rows)
    d["lin_ratio_to_gaia"] = d.a0_err_lin / d.a0_err_gaia
    d["mc_ratio_to_gaia"] = d.a0_err_mc / d.a0_err_gaia
    d.to_csv(ROOT / "results" / "gate_diagnostics.csv", index=False)
    print(d.round(4).to_string())
    print("median a0 err ratio  MC:", round(d.mc_ratio_to_gaia.median(), 3), " linear:", round(d.lin_ratio_to_gaia.median(), 3))
