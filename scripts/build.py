"""Build the wind data: (1) Max Wind Magnitude = highest NDFD forecast gust in each 12z-12z period, days 1-7;
(2) Current Gusts = latest hourly RTMA analysis (observation-based). Writes site/data.json + site/grids/*.json.
Map lines (counties, states, CWA, interstates) are static: site/boundaries.json, built once by make_boundaries.py."""
import json, os, sys, tempfile, datetime as dt
from pathlib import Path
import numpy as np, pygrib, requests
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://tgftp.nws.noaa.gov/SL.us008001/ST.opnl/DF.gr2/DC.ndfd/AR.conus/"
# Bounding box. TODO: swap for a true CWA polygon mask so the chiclet max is CWA-only.
LAT0, LAT1, LON0, LON1, STEP = 33.5, 37.5, -97.5, -92.5, 0.02  # 0.02 deg is finer than the 2.5 km NDFD grid, so no native cell is skipped
MPH = 2.23694  # NDFD speeds are m/s
DAY = dt.timedelta(days=1)
T = json.loads((ROOT / "config/thresholds.json").read_text())
G = {}
HDR = {"User-Agent": "tsa-wind-chiclets (github.com/jsinowitz/tsa-wind-chiclets)"}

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
    G["full"] = m.values.shape

def resample(m):
    a = np.ma.filled(m.values, np.nan)[G["sl"]]
    return a.ravel()[G["idx"]].reshape(G["shape"]).astype("float32")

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

def load_rtma():
    """Latest hourly RTMA analysis (gust + 10 m wind direction) on the same 2.5 km NDFD grid. None if unavailable."""
    h0 = dt.datetime.utcnow().replace(minute=0, second=0, microsecond=0)
    for back in range(0, 5):                      # newest hour first; fall back if it isn't posted yet
        t = h0 - dt.timedelta(hours=back)
        ymd, hh = t.strftime("%Y%m%d"), t.strftime("%H")
        for url in (f"https://noaa-rtma-pds.s3.amazonaws.com/rtma2p5.{ymd}/rtma2p5.t{hh}z.2dvaranl_ndfd.grb2",
                    f"https://nomads.ncep.noaa.gov/pub/data/nccf/com/rtma/prod/rtma2p5.{ymd}/rtma2p5.t{hh}z.2dvaranl_ndfd.grb2"):
            try:
                r = requests.get(url, timeout=240)
                if r.status_code == 404: continue
                r.raise_for_status()
            except Exception as ex:
                print("  RTMA fetch failed:", url, ex); continue
            path = os.path.join(tempfile.gettempdir(), "rtma.grb2")
            open(path, "wb").write(r.content)
            gust = wdir = None
            for m in pygrib.open(path):
                nm = (m.name or "").lower()
                if gust is None and ("gust" in nm or m.shortName == "gust"):
                    if m.values.shape != G["full"]: raise RuntimeError("RTMA grid differs from NDFD grid")
                    gust, valid = resample(m) * MPH, m.validDate
                elif wdir is None and "wind direction" in nm:
                    wdir = resample(m)
            if gust is None or wdir is None:
                print("  RTMA file missing gust or wind direction:", url); continue
            print("RTMA valid", valid, "from", url)
            s_ = np.rint(gust)
            return {"valid": valid, "max": int(np.nanmax(s_)),
                    "spd": np.nan_to_num(s_, nan=-1).astype(int).ravel().tolist(),
                    "dir": (np.nan_to_num(np.rint(wdir), nan=-1).astype(int) % 360).ravel().tolist()}
    return None

wg = {t: a * MPH for t, a in load("wgust").items()}      # forecast gusts (NDFD), m/s -> mph
wd = load("wdir")
now = dt.datetime.utcnow()
start = now.replace(hour=12, minute=0, second=0, microsecond=0)
if now.hour < 12: start -= DAY
days = []
for i in range(7):
    t0 = start + i * DAY
    days.append({"start": t0.isoformat() + "Z", "max": period(wg, wd, t0)})
if sum(d["max"] is not None for d in days) < 5:
    sys.exit("Too few valid days; keeping previous deployment")
# Big per-day grids go in their own files so the map page only downloads the one day/variable being viewed
(ROOT / "site/grids").mkdir(parents=True, exist_ok=True)
summary = []
for i, d in enumerate(days):
    row = {"start": d["start"]}
    p = d["max"]
    if p is None:
        row["max"] = None
    else:
        row["max"] = {"max": p["max"], "level": p["level"]}
        (ROOT / f"site/grids/max_{i}.json").write_text(json.dumps({"spd": p["spd"], "dir": p["dir"]}, separators=(",", ":")))
    summary.append(row)
current = None
try:
    c = load_rtma()
    if c:
        (ROOT / "site/grids/cur.json").write_text(json.dumps({"spd": c["spd"], "dir": c["dir"]}, separators=(",", ":")))
        current = {"valid": c["valid"].isoformat() + "Z", "max": c["max"], "level": level(c["max"])}
    else:
        print("WARNING: no current-gust (RTMA) data found")
except Exception as e:
    print("WARNING: current gusts skipped:", e)
cities = json.loads((ROOT / "config/cities.json").read_text())
colors = json.loads((ROOT / "config/colortable.json").read_text())
out = {"updated": now.isoformat() + "Z", "thresholds": T, "colors": colors, "cities": cities,
       "grid": {"lat0": LAT0, "lon0": LON0, "d": STEP, "ny": G["shape"][0], "nx": G["shape"][1]}, "current": current, "days": summary}
(ROOT / "site/data.json").write_text(json.dumps(out, separators=(",", ":")))
print("ok", len(days), "days")
