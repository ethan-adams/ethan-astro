"""Build the data behind the 'peel the sky track' explainer for TZ Ari (Gaia DR4 76868614540049408).

Every number shown on the page comes from here. Components (mas, relative to the 2017.5 position):
proper motion, parallax (Earth barycentric orbit), and the DR4 Thiele-Innes photocentre orbit.
"""
import json
from pathlib import Path

import numpy as np
from astropy.coordinates import get_body_barycentric
from astropy.table import Table
from astropy.time import Time

from parallax import gaia

SID = 76868614540049408
src = gaia.query(f"SELECT ra, dec, parallax, pmra, pmdec, ref_epoch FROM gaiadr4.gaia_source WHERE source_id={SID}").iloc[0]
orb = gaia.query(
    "SELECT solution_type, period, eccentricity, semi_major_axis, a_thiele_innes, b_thiele_innes, "
    "f_thiele_innes, g_thiele_innes, t_periastron, inclination, parallax FROM gaiadr4.nss_two_body_orbit "
    f"WHERE source_id={SID} AND a_thiele_innes IS NOT NULL"
).iloc[0]

ra, dec = np.radians(src.ra), np.radians(src.dec)
t0 = Time(2017.5, format="jyear", scale="tcb")
# DR4 epoch span: 2014-07-25 to 2020-01-20 (66 months)
t = Time(np.arange(Time("2014-07-25").jd, Time("2020-01-20").jd, 4.0), format="jd", scale="tcb")
dt_yr = (t - t0).to_value("yr")

pm = np.c_[src.pmra * dt_yr, src.pmdec * dt_yr]
e = get_body_barycentric("earth", t).xyz.to_value("AU")  # 3 x N
X, Y, Z = e
plx = np.c_[
    src.parallax * (X * np.sin(ra) - Y * np.cos(ra)),
    src.parallax * (X * np.cos(ra) * np.sin(dec) + Y * np.sin(ra) * np.sin(dec) - Z * np.cos(dec)),
]


def kepler_E(M, ecc):
    E = M.copy()
    for _ in range(50):
        E -= (E - ecc * np.sin(E) - M) / (1 - ecc * np.cos(E))
    return E


def orbit(days_from_ref):
    M = 2 * np.pi * (days_from_ref - orb.t_periastron) / orb.period
    E = kepler_E(np.mod(M, 2 * np.pi), orb.eccentricity)
    Xo = np.cos(E) - orb.eccentricity
    Yo = np.sqrt(1 - orb.eccentricity**2) * np.sin(E)
    A, B, F, G = orb.a_thiele_innes, orb.b_thiele_innes, orb.f_thiele_innes, orb.g_thiele_innes
    return np.c_[B * Xo + G * Yo, A * Xo + F * Yo]


days = (t - t0).to_value("day")
orbxy = orbit(days)

# Real Gaia visit times from DR4 epoch astrometry (obs_time_tcb: ns since J2010.0 TCB)
ROOT = Path(__file__).resolve().parents[1]
ep = Table.read(ROOT / "data/cache/tzari_epoch.vot", format="votable")
visits = []
for row in ep:
    tt = np.ma.compressed(np.atleast_1d(row["obs_time_tcb"]))
    th = np.ma.compressed(np.atleast_1d(row["scan_pos_angle"]))
    if len(tt):
        jyr = 2010.0 + np.median(tt) / 1e9 / (365.25 * 86400)
        visits.append(((jyr - 2017.5) * 365.25, float(np.median(th)) if len(th) else np.nan))
visits.sort()
visit_days = np.array([v[0] for v in visits])
visit_scan = np.array([v[1] for v in visits])
vorb = orbit(visit_days)

# Mass estimate from astrometry alone (dark companion: photocentre orbit = star orbit)
MSTAR = 0.15  # Msun, Quirrenbach et al. 2022
P_yr = orb.period / 365.25
a_star_au = orb.semi_major_axis / orb.parallax
a_rel_au = (MSTAR * P_yr**2) ** (1 / 3)
q = a_star_au / a_rel_au
m_p_mjup = MSTAR * q / (1 - q) / 9.546e-4
msini_rv = 0.21  # MJup, Quirrenbach et al. 2022
sin_i = abs(np.sin(np.radians(orb.inclination)))

r = lambda a, n=3: np.round(np.asarray(a, float), n).tolist()
out = dict(
    source_id=str(SID), ra=float(src.ra), dec=float(src.dec), ref_epoch=float(src.ref_epoch),
    parallax=float(src.parallax), pmra=float(src.pmra), pmdec=float(src.pmdec),
    period=float(orb.period), ecc=float(orb.eccentricity), a0=float(orb.semi_major_axis),
    inc=float(orb.inclination), solution=str(orb.solution_type),
    yr=r(2017.5 + dt_yr, 4), pm=r(pm, 2), plx=r(plx, 3), orb=r(orbxy, 4),
    visits_yr=r(2017.5 + visit_days / 365.25, 4), visits_orb=r(vorb, 4), visits_scan=r(visit_scan, 1), n_visits=len(visit_days),
    n_ccd=int(sum(len(np.ma.compressed(np.atleast_1d(x))) for x in ep["obs_time_tcb"])),
    a_star_au=float(a_star_au), a_rel_au=float(a_rel_au), m_p_astrometry_mjup=float(m_p_mjup),
    msini_rv=msini_rv, sin_i=float(sin_i), m_p_from_rv_mjup=float(msini_rv / sin_i), mstar=MSTAR,
    hair_km=float(80e-6 / (orb.semi_major_axis / 1000 / 206265) / 1000),
)
Path("site/data").mkdir(parents=True, exist_ok=True)
Path("site/data/tzari.json").write_text(json.dumps(out, separators=(",", ":")))
for k, v in out.items():
    if not isinstance(v, list):
        print(f"{k:22s} {v}")
print("points", len(out["yr"]), "bytes", len(json.dumps(out)))
