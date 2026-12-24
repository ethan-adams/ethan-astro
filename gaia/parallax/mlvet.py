"""Second look at a fitted candidate: is the bump carried by many points, or by one or two?

For the G band, with the fitted (t0, u0, tE):
  n_bump      points the model lifts by more than 3 sigma (left/right of the peak counted apart)
  n_days      distinct visits (points closer than 1.5 days are one visit) among those lifted points;
              Gaia sees a star several times within hours, so one visit can give many points
  top1, top2  share of the event's delta chi2 owed to the best one and two points
  skew        mean normalised residual on the fall minus on the rise, inside the bump; a fast-rise,
              slow-fade outburst (common for flaring binaries) leaves a large value here
"""
import numpy as np
from . import microlens


def features(lc: dict, t0: float, u0: float, tE: float) -> dict:
    t, f, e = lc["g"]
    if len(t) < 5:
        return dict(n_bump=0, n_left=0, n_right=0, n_days=0, days_left=0, days_right=0, top1=1.0, top2=1.0, skew=np.nan)
    A = microlens.magnification(np.hypot(u0, (t - t0) / tE))
    old, microlens.BLEND = microlens.BLEND, True
    Fs, Fb, _ = microlens._linear(A, f, e)
    microlens.BLEND = old
    model = Fs * A + Fb
    w = 1 / e**2
    d = w * (f - (w * f).sum() / w.sum()) ** 2 - w * (f - model) ** 2
    tot = d.sum()
    srt = np.sort(d)[::-1]
    lift = Fs * (A - 1) > 3 * e
    r = (f - model) / e
    left, right = lift & (t < t0), lift & (t >= t0)
    skew = (r[right].mean() if right.any() else 0.0) - (r[left].mean() if left.any() else 0.0)
    visits = lambda m: int((np.diff(np.sort(t[m])) > 1.5).sum() + 1) if m.any() else 0
    return dict(n_bump=int(lift.sum()), n_left=int(left.sum()), n_right=int(right.sum()),
                n_days=visits(lift), days_left=visits(left), days_right=visits(right),
                top1=float(srt[0] / tot) if tot > 0 else 1.0, top2=float(srt[:2].sum() / tot) if tot > 0 else 1.0,
                skew=float(skew))


# Vetting cut chosen on the tune half of Gaia's events that pass the search's final cut: at least
# 3 distinct visits on the bump keeps 85% of them (Gaia's own events have a median of only 4).
MIN_DAYS = 3

# Catalogue veto (scripts/ml_context.py): drop anything Gaia DR4 already places in its quasar, galaxy,
# AGN or variable-star tables, or whose classifier best class is one of these. None of Gaia's own
# microlensing events is vetoed; about half of the unknown candidates are.
VETO_TABLES = ["in_qso_candidates", "in_galaxy_candidates", "in_vari_agn", "in_vari_yso",
               "in_vari_long_period_variable", "in_vari_eclipsing_binary", "in_vari_compact_companion",
               "in_vari_cepheid", "in_vari_rrlyrae", "in_vari_flaring_star"]
VETO_CLASSES = {"AGN", "BLAZAR", "CV", "GALAXY", "SN", "BE|GCAS", "YSO", "LPV"}


# Hot-star veto: Be stars (hot, with gas discs) make slow one-off bumps that pass every photometric
# test; LAMOST showed one survivor is a Be star. Only 2.7% of Gaia's own events are hotter than
# 10,000 K (GSP-Phot), against 52% of survivors in the first 7% of the scan.
MAX_TEFF = 10000.0


def veto(c):
    v = c[VETO_TABLES].any(axis=1) | c.classifier_best_class_name.isin(VETO_CLASSES)
    if "teff_gspphot" in c:
        v |= c.teff_gspphot.fillna(0) > MAX_TEFF
    if "classlabel_espels" in c:
        v |= c.classlabel_espels.fillna("").astype(str).str.strip().ne("")
    return v
