"""Build the wind data: (1) Max Wind Magnitude = highest NDFD forecast gust in each 12z-12z period, days 1-7;
(2) Current Gusts = latest hourly RTMA analysis (observation-based). Writes site/data.json + site/grids/*.json.
Map lines (counties, states, CWA, interstates) are static: site/boundaries.json, built once by make_boundaries.py."""
import json, os, sys, tempfile, time, datetime as dt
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

def fetch(vp, name, tries=5):
    """Download one NDFD file, retrying if the connection drops or the file is cut short (NWS rewrites these in place)."""
    url = f"{BASE}{vp}/ds.{name}.bin"
    p = os.path.join(tempfile.gettempdir(), f"{vp}_{name}.bin")
    for k in range(tries):
        try:
            with requests.get(url, stream=True, timeout=(30, 120)) as r:
                r.raise_for_status()
                want = int(r.headers.get("Content-Length") or 0)
                data = b"".join(r.iter_content(1 << 20))
            if want and len(data) != want:
                raise IOError(f"short read: got {len(data)} of {want} bytes")
            open(p, "wb").write(data)
            return p
        except Exception as ex:
            print(f"  download problem ({k + 1}/{tries}) {url}: {ex}")
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"could not download {url}")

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

RK = {}   # RTMA grid -> our output grid (the RTMA "wexp" grid is larger than the NDFD grid, so it needs its own index)
def rtma_index(m):
    lats, lons = m.latlons()
    lons = ((lons + 180) % 360) - 180
    mk = (lats > LAT0 - .3) & (lats < LAT1 + .3) & (lons > LON0 - .3) & (lons < LON1 + .3)
    ys, xs = np.where(mk)
    RK["sl"] = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    la, lo = lats[RK["sl"]], lons[RK["sl"]]
    tl, tn = np.meshgrid(G["lat"], G["lon"], indexing="ij")
    c = 0.81
    RK["idx"] = cKDTree(np.c_[la.ravel(), lo.ravel() * c]).query(np.c_[tl.ravel(), tn.ravel() * c])[1]
    RK["full"] = m.values.shape

def resample_rtma(m):
    if "sl" not in RK or RK["full"] != m.values.shape: rtma_index(m)
    a = np.ma.filled(m.values, np.nan)[RK["sl"]]
    return a.ravel()[RK["idx"]].reshape(G["shape"]).astype("float32")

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

def period(spd, wdir, t0, obs=None):
    """Highest gust at each grid point over [t0, t0+24h): forecast steps plus, if given, observed (RTMA) hours."""
    ts = sorted(t for t in spd if t0 <= t < t0 + DAY)
    arrs = [spd[t] for t in ts]; dirs = [nearest(wdir, t) for t in ts]
    for t, (g, d) in sorted((obs or {}).items()):
        if t0 <= t < t0 + DAY:
            arrs.append(g); dirs.append(d)
    if not arrs: return None
    S = np.stack(arrs); D = np.stack(dirs)
    k = np.nanargmax(np.where(np.isnan(S), -1, S), axis=0)[None]
    s = np.rint(np.take_along_axis(S, k, 0)[0]); d = np.rint(np.take_along_axis(D, k, 0)[0])
    mx = int(np.nanmax(s))
    return {"max": mx, "level": level(mx),
            "spd": np.nan_to_num(s, nan=-1).astype(int).ravel().tolist(),
            "dir": (np.nan_to_num(d, nan=-1).astype(int) % 360).ravel().tolist()}

def rtma_bytes(t):
    """Download only the GUST and WDIR messages of one hourly RTMA file (uses the .idx file); whole file as fallback."""
    ymd, hh = t.strftime("%Y%m%d"), t.strftime("%H")
    for url in (f"https://noaa-rtma-pds.s3.amazonaws.com/rtma2p5.{ymd}/rtma2p5.t{hh}z.2dvaranl_ndfd.grb2_wexp",
                f"https://nomads.ncep.noaa.gov/pub/data/nccf/com/rtma/prod/rtma2p5.{ymd}/rtma2p5.t{hh}z.2dvaranl_ndfd.grb2_wexp"):
        try:
            ir = requests.get(url + ".idx", timeout=60)
            if ir.status_code == 200:
                rows = [l.split(":") for l in ir.text.strip().splitlines()]
                parts, seen = [], set()
                for n, r_ in enumerate(rows):
                    if len(r_) > 3 and r_[3] in ("GUST", "WDIR") and r_[3] not in seen:
                        seen.add(r_[3])
                        end = int(rows[n + 1][1]) - 1 if n + 1 < len(rows) else ""
                        rr = requests.get(url, headers={"Range": f"bytes={r_[1]}-{end}"}, timeout=120)
                        rr.raise_for_status()
                        parts.append(rr.content)
                if len(parts) == 2:
                    return b"".join(parts)
            elif ir.status_code != 404:
                print("  RTMA idx", ir.status_code, url)
        except Exception as ex:
            print("  RTMA range fetch failed:", url, ex)
        try:
            r = requests.get(url, timeout=240)
            if r.status_code == 404:
                print("  404:", url); continue
            r.raise_for_status()
            return r.content
        except Exception as ex:
            print("  RTMA full fetch failed:", url, ex)
    return None

def rtma_parse(data):
    """-> (valid datetime, gust m/s on our grid, wind direction on our grid) or None."""
    fd, path = tempfile.mkstemp(suffix=".grb2"); os.close(fd)
    open(path, "wb").write(data)
    gust = wdir = None; valid = None
    for m in pygrib.open(path):
        nm = (m.name or "").lower()
        if gust is None and ("gust" in nm or m.shortName == "gust"):
            gust, valid = resample_rtma(m), m.validDate
        elif wdir is None and "wind direction" in nm:
            wdir = resample_rtma(m)
    os.remove(path)
    return (valid, gust, wdir) if gust is not None and wdir is not None else None

wg = {t: a * MPH for t, a in load("wgust").items()}      # forecast gusts (NDFD), m/s -> mph
wd = load("wdir")
now = dt.datetime.utcnow()
start = now.replace(hour=12, minute=0, second=0, microsecond=0)
if now.hour < 12: start -= DAY

# Observed gusts (RTMA analyses) from the start of the current 12z-12z period through the latest available hour
obs = {}
try:
    from concurrent.futures import ThreadPoolExecutor
    hours, t = [], start
    while t <= now.replace(minute=0, second=0, microsecond=0):
        hours.append(t); t += dt.timedelta(hours=1)
    with ThreadPoolExecutor(6) as ex:
        blobs = list(ex.map(rtma_bytes, hours))
    for t, blob in zip(hours, blobs):
        if blob is None:
            print("  no RTMA for", t); continue
        r = rtma_parse(blob)
        if r: obs[r[0]] = (r[1] * MPH, r[2])
    print("RTMA hours loaded:", len(obs), "of", len(hours), "- latest:", max(obs) if obs else None)
except Exception as e:
    print("WARNING: RTMA observations skipped:", e)

# --- DIAGNOSTIC (log only): compare RTMA vs the NDFD forecast grid at the cities, to see which one matches the office map
try:
    cl = dict(json.loads((ROOT / "config/cities.json").read_text())); cl["Miami"] = [36.875, -94.877]
    kt_ = lambda a: a / MPH * 1.94384
    print("NDFD gust steps:", min(wg).isoformat(), "->", max(wg).isoformat(), "(%d steps)" % len(wg))
    tl_ = max(obs) if obs else None
    print("%-18s %8s %8s %8s" % ("city", "RTMA kt", "RTMA-1h", "NDFD kt"))
    for nm, (la_, lo_) in cl.items():
        r_ = int(round((la_ - LAT0) / STEP)); k_ = int(round((lo_ - LON0) / STEP))
        f = lambda a: ("%.0f" % kt_(a[r_, k_])) if a is not None and np.isfinite(a[r_, k_]) else "-"
        rt = obs[tl_][0] if tl_ else None
        rp = obs.get(tl_ - dt.timedelta(hours=1), (None,))[0] if tl_ else None
        nd = nearest(wg, tl_) if tl_ else None
        print("%-18s %8s %8s %8s" % (nm, f(rt), f(rp), f(nd)))
except Exception as e:
    print("diagnostic skipped:", e)

days = []
for i in range(7):
    t0 = start + i * DAY
    days.append({"start": t0.isoformat() + "Z", "max": period(wg, wd, t0, obs if i == 0 else None)})
if sum(d["max"] is not None for d in days) < 5:
    sys.exit("Too few valid days; keeping previous deployment")
# Big per-day grids go in their own files so the map page only downloads the one day being viewed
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
# Current gusts = latest RTMA hour, in KNOTS (thresholds are defined in mph, so the level is judged on the mph equivalent)
current = None
if obs:
    tl = max(obs); g, d_ = obs[tl]
    kt = np.rint(g / MPH * 1.94384)
    mxk = int(np.nanmax(kt))
    (ROOT / "site/grids/cur.json").write_text(json.dumps({
        "spd": np.nan_to_num(kt, nan=-1).astype(int).ravel().tolist(),
        "dir": (np.nan_to_num(np.rint(d_), nan=-1).astype(int) % 360).ravel().tolist()}, separators=(",", ":")))
    current = {"valid": tl.isoformat() + "Z", "max": mxk, "level": level(mxk * 1.15078), "units": "kts"}
else:
    print("WARNING: no current-gust (RTMA) data found")
cities = json.loads((ROOT / "config/cities.json").read_text())
colors = json.loads((ROOT / "config/colortable.json").read_text())
cur_path = ROOT / "config/colortable_cur.json"
colors_cur = json.loads(cur_path.read_text()) if cur_path.exists() else None
out = {"updated": now.isoformat() + "Z", "thresholds": T, "colors": colors, "colors_cur": colors_cur, "cities": cities,
       "grid": {"lat0": LAT0, "lon0": LON0, "d": STEP, "ny": G["shape"][0], "nx": G["shape"][1]}, "current": current, "obs_through": (max(obs).isoformat() + "Z") if obs else None, "days": summary}
(ROOT / "site/data.json").write_text(json.dumps(out, separators=(",", ":")))
print("ok", len(days), "days")
