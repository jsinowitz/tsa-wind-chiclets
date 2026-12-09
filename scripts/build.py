"""Fetch NDFD 10-m wind/gust grids, compute 12z-12z daily max, write site/data.json."""
import json, os, sys, tempfile, datetime as dt
from pathlib import Path
import numpy as np, pygrib, requests
from scipy.spatial import cKDTree
from shapely.geometry import shape, box, mapping, LineString
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://tgftp.nws.noaa.gov/SL.us008001/ST.opnl/DF.gr2/DC.ndfd/AR.conus/"
# Bounding box. TODO: swap for a true CWA polygon mask so the chiclet max is CWA-only.
LAT0, LAT1, LON0, LON1, STEP = 33.5, 37.5, -97.5, -92.5, 0.05
MPH = 2.23694  # NDFD speeds are m/s
DAY = dt.timedelta(days=1)
T = json.loads((ROOT / "config/thresholds.json").read_text())
G = {}
HDR = {"User-Agent": "tsa-wind-chiclets (github.com/jsinowitz/tsa-wind-chiclets)"}

def rnd(o):
    return [rnd(i) for i in o] if isinstance(o[0], (list, tuple)) else [round(x, 3) for x in o]

def feat(g):
    m = mapping(g.simplify(0.002))
    return {"type": "Feature", "properties": {}, "geometry": {"type": m["type"], "coordinates": rnd(m["coordinates"])}}

def interstates(view_bbox):
    """Interstate highways from OpenStreetMap (Overpass). Returns a FeatureCollection or None."""
    s, w, n, e = view_bbox
    q = f'[out:json][timeout:90];way["highway"="motorway"]["ref"~"(^|;)I[ -][0-9]"]({s},{w},{n},{e});out geom qt;'
    for url in ("https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"):
        try:
            r = requests.post(url, data={"data": q}, headers=HDR, timeout=120)
            r.raise_for_status()
            feats = []
            for el in r.json().get("elements", []):
                pts = [(p["lon"], p["lat"]) for p in el.get("geometry", [])]
                if len(pts) < 2: continue
                f = feat(LineString(pts))
                f["properties"] = {"ref": el.get("tags", {}).get("ref", "")}
                feats.append(f)
            if feats:
                return {"type": "FeatureCollection", "features": feats}
        except Exception as ex:
            print("interstates via", url, "failed:", ex)
    return None

def boundaries():
    """County lines + CWA outline + state lines from api.weather.gov. Non-fatal if it fails."""
    view = box(LON0 - .3, LAT0 - .3, LON1 + .3, LAT1 + .3)
    allc = []
    for st in ("OK", "AR", "KS", "MO", "TX"):
        r = requests.get("https://api.weather.gov/zones/county", params={"area": st, "include_geometry": "true"}, headers=HDR, timeout=180)
        r.raise_for_status()
        for f in r.json()["features"]:
            if not f.get("geometry"): continue
            g = shape(f["geometry"])
            if g.intersects(view):
                p = f["properties"]
                allc.append((st, "TSA" in (p.get("cwa") or []), g))
    tsa = [g for _, t, g in allc if t]
    if not tsa: raise RuntimeError("no TSA counties found")
    states = [unary_union([g for s, _, g in allc if s == st]) for st in sorted({s for s, _, _ in allc})]
    out = {"counties": {"type": "FeatureCollection", "features": [feat(g) for _, _, g in allc]},
           "cwa": feat(unary_union(tsa)),
           "states": {"type": "FeatureCollection", "features": [feat(g) for g in states]}}
    try:
        ints = interstates((LAT0 - .3, LON0 - .3, LAT1 + .3, LON1 + .3))
        if ints: out["interstates"] = ints
        else: print("WARNING: no interstates found")
    except Exception as ex:
        print("WARNING: interstates skipped:", ex)
    (ROOT / "site/boundaries.json").write_text(json.dumps(out, separators=(",", ":")))

def level(v):
    r = T[0]
    for t in T:
        if v >= t["min"]: r = t
    return r["name"]

def fetch(vp, name):
    r = requests.get(f"{BASE}{vp}/ds.{name}.bin", timeout=180)
    r.raise_for_status()
    p = os.path.join(tempfile.gettempdir(), f"{vp}_{name}.bin")
    open(p, "wb").write(r.content)
    return p

def setup(m):
    lats, lons = m.latlons()
    lons = ((lons + 180) % 360) - 180
    mk = (lats > LAT0 - .3) & (lats < LAT1 + .3) & (lons > LON0 - .3) & (lons < LON1 + .3)
    ys, xs = np.where(mk)
    G["sl"] = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    la, lo = lats[G["sl"]], lons[G["sl"]]
    G["lat"] = np.arange(LAT0, LAT1 + 1e-9, STEP)
    G["lon"] = np.arange(LON0, LON1 + 1e-9, STEP)
    tl, tn = np.meshgrid(G["lat"], G["lon"], indexing="ij")
    c = 0.81  # ~cos(36N) so distances are roughly isotropic
    G["idx"] = cKDTree(np.c_[la.ravel(), lo.ravel() * c]).query(np.c_[tl.ravel(), tn.ravel() * c])[1]
    G["shape"] = tl.shape

def read(path):
    out = {}
    for m in pygrib.open(path):
        if "sl" not in G: setup(m)
        a = np.ma.filled(m.values, np.nan)[G["sl"]]
        out[m.validDate] = a.ravel()[G["idx"]].reshape(G["shape"]).astype("float32")
    return out

def load(name):
    d = {}
    for vp in ("VP.001-003", "VP.004-007"):
        d.update(read(fetch(vp, name)))
    return d

def nearest(d, t):
    return d[min(d, key=lambda x: abs(x - t))]

def period(spd, wdir, t0):
    ts = sorted(t for t in spd if t0 <= t < t0 + DAY)
    if not ts: return None
    S = np.stack([spd[t] for t in ts]); D = np.stack([nearest(wdir, t) for t in ts])
    k = np.nanargmax(np.where(np.isnan(S), -1, S), axis=0)[None]
    s = np.rint(np.take_along_axis(S, k, 0)[0]); d = np.rint(np.take_along_axis(D, k, 0)[0])
    mx = int(np.nanmax(s))
    return {"max": mx, "level": level(mx),
            "spd": np.nan_to_num(s, nan=-1).astype(int).ravel().tolist(),
            "dir": (np.nan_to_num(d, nan=-1).astype(int) % 360).ravel().tolist()}

ws = {t: a * MPH for t, a in load("wspd").items()}
wg = {t: a * MPH for t, a in load("wgust").items()}
wd = load("wdir")
now = dt.datetime.utcnow()
start = now.replace(hour=12, minute=0, second=0, microsecond=0)
if now.hour < 12: start -= DAY
days = []
for i in range(7):
    t0 = start + i * DAY
    days.append({"start": t0.isoformat() + "Z", "wind": period(ws, wd, t0), "gust": period(wg, wd, t0)})
if sum(d["wind"] is not None and d["gust"] is not None for d in days) < 5:
    sys.exit("Too few valid days; keeping previous deployment")
cities = json.loads((ROOT / "config/cities.json").read_text())
colors = json.loads((ROOT / "config/colortable.json").read_text())
out = {"updated": now.isoformat() + "Z", "thresholds": T, "colors": colors, "cities": cities,
       "grid": {"lat0": LAT0, "lon0": LON0, "d": STEP, "ny": G["shape"][0], "nx": G["shape"][1]}, "days": days}
(ROOT / "site/data.json").write_text(json.dumps(out, separators=(",", ":")))
try:
    boundaries()
except Exception as e:
    print("WARNING: boundaries skipped:", e)
print("ok", len(days), "days")
