"""Known asteroids in a Roman exposure: JPL small-body identification with Roman as the observer.

Roman sits near the Sun-Earth L2 point, about 1.5 million km from Earth, so an asteroid's
position seen from Roman differs from Earth's by up to a fraction of a degree. We ask JPL
Horizons for Roman's geocentric state vector (spacecraft -211) at the exposure time, then
pass it to the small-body identification API as the observer.
"""
import json
import urllib.parse

import numpy as np
import requests

HORIZONS = "https://ssd.jpl.nasa.gov/api/horizons.api"
SBIDENT = "https://ssd-api.jpl.nasa.gov/sb_ident.api"


def roman_state(jd):
    """Roman's position (km) and velocity (km/s) relative to Earth's centre, ICRF."""
    p = {"format": "json", "COMMAND": "'-211'", "EPHEM_TYPE": "VECTORS", "CENTER": "'500@399'",
         "TLIST": f"'{jd:.6f}'", "OUT_UNITS": "KM-S", "REF_PLANE": "FRAME", "VEC_TABLE": "2", "CSV_FORMAT": "YES"}
    r = requests.get(HORIZONS, params=p, timeout=60).json()["result"]
    body = r.split("$$SOE")[1].split("$$EOE")[0].strip().split(",")
    vals = [float(v) for v in body[2:8]]
    return vals[:3], vals[3:]


def _sexa(deg, ra):
    if ra:
        h = deg / 15.0
        hh, mm = int(h), int((h % 1) * 60)
        ss = ((h * 60) % 1) * 60
        return f"{hh:02d}-{mm:02d}-{ss:05.2f}"
    s = "M" if deg < 0 else ""
    d = abs(deg)
    dd, mm = int(d), int((d % 1) * 60)
    ss = ((d * 60) % 1) * 60
    return f"{s}{dd:02d}-{mm:02d}-{ss:05.2f}"


def known_in_field(mjd, ra, dec, half_width_deg=0.15, vmag_lim=30):
    jd = mjd + 2400000.5
    pos, vel = roman_state(jd)
    p = {"xobs": ",".join(f"{v:.6f}" for v in pos + vel), "obs-time": f"{jd:.6f}",
         "fov-ra-center": _sexa(ra, True), "fov-dec-center": _sexa(dec, False),
         "fov-ra-hwidth": half_width_deg, "fov-dec-hwidth": half_width_deg,
         "vmag-lim": vmag_lim, "two-pass": "true", "suppress-first-pass": "true", "mag-required": "false"}
    r = requests.get(SBIDENT + "?" + urllib.parse.urlencode(p, safe=",-"), timeout=180).json()
    return r


def parse(result):
    """Rows of the second (high-fidelity) pass: name, RA, Dec (deg), V, rates."""
    data = result.get("data_second_pass") or result.get("data_first_pass") or []
    fields = result.get("fields_second") or result.get("fields_first") or []
    rows = []
    for d in data:
        row = dict(zip(fields, d))
        ra_s = row.get("Astrometric RA (hh:mm:ss)")
        dec_s = row.get("Astrometric Dec (dd mm'ss\")")
        if ra_s is None or dec_s is None:
            continue
        h, m, s = [float(x) for x in ra_s.split(":")]
        sign = -1 if dec_s.strip().startswith("-") else 1
        dd, dm, ds = [abs(float(x)) for x in dec_s.replace("'", " ").replace('"', " ").split()[:3]]
        rows.append(dict(name=row.get("Object name"), ra=15 * (h + m / 60 + s / 3600),
                         dec=sign * (dd + dm / 60 + ds / 3600), vmag=row.get("Visual magnitude (V)"),
                         rate_ra=row.get("RA rate (\"/h)"), rate_dec=row.get("Dec rate (\"/h)"), raw=row))
    return rows


if __name__ == "__main__":
    import sys
    mjd, ra, dec = map(float, sys.argv[1:4])
    res = known_in_field(mjd, ra, dec)
    rows = parse(res)
    print(json.dumps(res.get("fields_second") or res.get("fields_first"), indent=0)[:600])
    print(len(rows), "known objects")
    for r in rows[:20]:
        print(r["name"], round(r["ra"], 5), round(r["dec"], 5), r["vmag"], r["rate_ra"], r["rate_dec"])
