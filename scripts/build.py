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
CUR_SMOOTH = 1.5  # smoothing of the Current Gusts field, in grid cells (0 = none, 1 = light, 2-3 = heavy)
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
now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)   # naive UTC, to match the naive times from the GRIB files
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

# --- DIAGNOSTIC (log only, never affects the site): compare RTMA, HRRR hour-0 and NDFD against station observations (IEM)
def diagnostics():
    import csv, io
    KT = 1.94384
    tl = max(obs); rt = obs[tl][0] / MPH * KT
    pts = dict(json.loads((ROOT / "config/cities.json").read_text())); pts["Miami"] = [36.875, -94.877]
    # --- HRRR analysis-hour gust (public AWS bucket); falls back to the previous cycle's 1-hour forecast
    hr = hv = None; hlabel = "none"
    for cyc, fh in ((tl, 0), (tl - dt.timedelta(hours=1), 1)):
        url = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{cyc:%Y%m%d}/conus/hrrr.t{cyc:%H}z.wrfsfcf{fh:02d}.grib2"
        try:
            ir = requests.get(url + ".idx", timeout=60)
            if ir.status_code != 200: print("  HRRR idx", ir.status_code, url); continue
            rows = [l.split(":") for l in ir.text.strip().splitlines()]
            n = next(i for i, r_ in enumerate(rows) if len(r_) > 4 and r_[3] == "GUST" and r_[4] == "surface")
            end = int(rows[n + 1][1]) - 1
            blob = requests.get(url, headers={"Range": f"bytes={rows[n][1]}-{end}"}, timeout=120).content
            fd, path = tempfile.mkstemp(suffix=".grb2"); os.close(fd); open(path, "wb").write(blob)
            m = next(iter(pygrib.open(path))); la, lo = m.latlons()
            sel = (la > 32) & (la < 39) & (lo > -100) & (lo < -90)
            hv = np.ma.filled(m.values, np.nan)[sel] * KT
            hr = cKDTree(np.c_[la[sel], lo[sel] * 0.81]); hlabel = f"HRRR t{cyc:%H}z f{fh:02d} (valid {m.validDate:%Y-%m-%d %HZ})"
            break
        except Exception as ex:
            print("  HRRR failed:", url, ex)
    print("RTMA valid:", tl, "| ", hlabel, "| NDFD steps start:", min(wg))
    def pt(la, lo):
        r_ = int(round((la - LAT0) / STEP)); k_ = int(round((lo - LON0) / STEP))
        if not (0 <= r_ < G["shape"][0] and 0 <= k_ < G["shape"][1]): return None, None, None
        h = hv[hr.query([la, lo * 0.81])[1]] if hr is not None else None
        n_ = nearest(wg, tl)[r_, k_] / MPH * KT
        return rt[r_, k_], h, n_
    f = lambda v: "-" if v is None or not np.isfinite(v) else "%.0f" % v
    print("%-18s %6s %6s %6s" % ("city (kt)", "RTMA", "HRRR", "NDFD1"))
    for nm, (la, lo) in pts.items():
        r_, h_, n_ = pt(la, lo); print("%-18s %6s %6s %6s" % (nm, f(r_), f(h_), f(n_)))
    # --- Station observations: every ASOS/AWOS in the IEM state networks (the max of gust and sustained wind within +/-30 min of the RTMA hour)
    q = [("network", n) for n in ("OK_ASOS", "AR_ASOS", "MO_ASOS", "KS_ASOS", "TX_ASOS")] + [("data", "sknt"), ("data", "gust"),
         ("latlon", "yes"), ("format", "onlycomma"), ("tz", "UTC"),
         ("sts", (tl - dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%MZ")), ("ets", (tl + dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%MZ"))]
    r = requests.get("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py", params=q, headers=HDR, timeout=120)
    print("IEM asos.py status", r.status_code, "bytes", len(r.content))
    r.raise_for_status()
    rows = [l for l in r.text.splitlines() if l and not l.startswith("#")]
    st = {}
    for d in csv.DictReader(rows):
        try:
            t_ = dt.datetime.strptime(d["valid"], "%Y-%m-%d %H:%M"); la, lo = float(d["lat"]), float(d["lon"])
        except Exception: continue
        if abs((t_ - tl).total_seconds()) > 1800 or not (LAT0 <= la <= LAT1 and LON0 <= lo <= LON1): continue
        v = [float(d[k]) for k in ("gust", "sknt") if d.get(k) not in (None, "", "M")]
        if v: st[d["station"]] = max(st.get(d["station"], (0, la, lo))[0], max(v)), la, lo
    print("stations reporting in area: %d" % len(st))
    print("%-6s %6s %6s | %5s %5s %5s" % ("stn", "lat", "lon", "OBS", "RTMA", "HRRR"))
    er, eh = [], []
    for sid, (v, la, lo) in sorted(st.items(), key=lambda kv: -kv[1][1]):
        r_, h_, n_ = pt(la, lo)
        if r_ is not None and np.isfinite(r_): er.append(r_ - v)
        if h_ is not None and np.isfinite(h_): eh.append(h_ - v)
        print("%-6s %6.2f %7.2f | %5.0f %5s %5s" % (sid, la, lo, v, f(r_), f(h_)))
    for nm, e in (("RTMA", er), ("HRRR", eh)):
        if e: print("%s minus obs: mean %+.1f kt, mean abs %.1f kt, n=%d" % (nm, np.mean(e), np.mean(np.abs(e)), len(e)))
    # --- Synoptic Data (optional): needs the SYNOPTIC_TOKEN secret. Prints only per-network summaries (the Actions log of a public repo is public).
    tok = os.environ.get("SYNOPTIC_TOKEN")
    if not tok:
        print("Synoptic: SYNOPTIC_TOKEN not set, skipped"); return
    prm = {"token": tok, "bbox": f"{LON0},{LAT0},{LON1},{LAT1}", "vars": "wind_speed,wind_gust", "units": "speed|kts",
           "start": (tl - dt.timedelta(minutes=30)).strftime("%Y%m%d%H%M"), "end": (tl + dt.timedelta(minutes=30)).strftime("%Y%m%d%H%M")}
    if os.environ.get("SYNOPTIC_NETWORK"): prm["network"] = os.environ["SYNOPTIC_NETWORK"]   # comma-separated Synoptic network ids
    try:
        resp = requests.get("https://api.synopticdata.com/v2/stations/timeseries", params=prm, timeout=180)
        try: j = resp.json()
        except Exception: j = {}
    except Exception as ex:
        print("Synoptic request failed:", type(ex).__name__); return
    print("Synoptic: http", resp.status_code, "|", j.get("SUMMARY", {}).get("RESPONSE_MESSAGE") or resp.text[:300].replace(tok, "***"))
    nets = {}
    for stn in j.get("STATION", []):
        vals = []
        for k, arr in (stn.get("OBSERVATIONS") or {}).items():
            if k.startswith(("wind_speed_set", "wind_gust_set")) and isinstance(arr, list):
                vals += [x for x in arr if isinstance(x, (int, float))]
        if not vals: continue
        try: r_, h_, n_ = pt(float(stn["LATITUDE"]), float(stn["LONGITUDE"]))
        except Exception: continue
        if r_ is None or not np.isfinite(r_): continue
        nets.setdefault(str(stn.get("MNET_ID")), []).append((r_ - max(vals), h_ - max(vals) if h_ is not None else np.nan))
    print("%-8s %4s %12s %12s   (model minus obs, kt)" % ("network", "n", "RTMA mean/MAE", "HRRR mean/MAE"))
    for k, v in sorted(nets.items(), key=lambda kv: -len(kv[1])):
        a = np.array(v)
        print("%-8s %4d %6.1f/%-5.1f %6.1f/%-5.1f" % (k, len(a), np.nanmean(a[:, 0]), np.nanmean(np.abs(a[:, 0])), np.nanmean(a[:, 1]), np.nanmean(np.abs(a[:, 1]))))
    try:   # network names, so the ids above can be read
        nr = requests.get("https://api.synopticdata.com/v2/networks", params={"token": tok, "id": ",".join(k for k in nets if k != "None")}, timeout=60).json()
        for n_ in nr.get("MNET", []): print("  network %s = %s (%s)" % (n_.get("ID"), n_.get("SHORTNAME"), n_.get("LONGNAME")))
    except Exception as ex:
        print("network names unavailable:", type(ex).__name__)
try:
    diagnostics()
except Exception as e:
    print("diagnostic skipped:", repr(e))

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
    kt = g / MPH * 1.94384
    if CUR_SMOOTH > 0:   # light smoothing (NaN-aware Gaussian, sigma in grid cells of 0.02 deg) so the field looks like the office map
        from scipy.ndimage import gaussian_filter
        ok = np.isfinite(kt); num = gaussian_filter(np.where(ok, kt, 0.0), CUR_SMOOTH); den = gaussian_filter(ok.astype(float), CUR_SMOOTH)
        kt = np.where(ok & (den > 0.01), num / np.maximum(den, 1e-6), np.nan)
    kt = np.rint(kt)
    mxk = int(np.nanmax(kt))
    (ROOT / "site/grids/cur.json").write_text(json.dumps({
        "spd": np.nan_to_num(kt, nan=-1).astype(int).ravel().tolist(),
        "dir": (np.nan_to_num(np.rint(d_), nan=-1).astype(int) % 360).ravel().tolist()}, separators=(",", ":")))
    current = {"valid": tl.isoformat() + "Z", "max": mxk, "level": level(mxk * 1.15078), "units": "kts"}
else:
    print("WARNING: no current-gust (RTMA) data found")
# ---------------- Snow: forecast per 12z-12z day + 7-day total (NDFD 6-hour snowfall), and observed 24-hour snowfall ----------------
snow_out = None
SNOW_COLORS_DEFAULT = json.loads('''{"sn24":[[0.0,"#009900"],[0.099,"#009900"],[0.147,"#c8e900"],[0.289,"#fff100"],[0.432,"#ffdd00"],[0.574,"#ffc900"],[0.716,"#ffb600"],[0.858,"#ff9000"],[1.0,"#ff3900"],[1.129,"#ff0003"],[1.257,"#fd000c"],[1.386,"#fc0015"],[1.514,"#fa0023"],[1.643,"#f8002c"],[1.771,"#f70035"],[1.9,"#f5003e"],[2.029,"#f40048"],[2.157,"#f30051"],[2.286,"#f1005a"],[2.414,"#f00063"],[2.543,"#ee006c"],[2.671,"#ed0075"],[2.8,"#eb0083"],[2.929,"#e9008c"],[3.057,"#e80095"],[3.186,"#e7009e"],[3.314,"#e500a7"],[3.443,"#e400b1"],[3.571,"#e200ba"],[3.7,"#e100c3"],[3.829,"#e000cc"],[3.957,"#de00d5"],[4.087,"#dc00dc"],[4.217,"#d200d6"],[4.348,"#cb00d1"],[4.478,"#c400cd"],[4.609,"#bd01c8"],[4.739,"#b601c4"],[4.87,"#af01bf"],[5.0,"#a801bb"],[5.13,"#a101b6"],[5.261,"#9a01b2"],[5.391,"#9301ad"],[5.522,"#8902a6"],[5.652,"#8202a2"],[5.783,"#7b029d"],[5.913,"#740299"],[6.043,"#6d0294"],[6.174,"#660290"],[6.304,"#5f028b"],[6.435,"#580287"],[6.565,"#510382"],[6.696,"#4b037e"],[6.826,"#400377"],[6.957,"#390372"],[7.087,"#32036e"],[7.217,"#2b0369"],[7.348,"#240365"],[7.478,"#1d0360"],[7.609,"#17045c"],[7.739,"#100457"],[7.87,"#090453"],[8.0,"#02044e"],[8.132,"#050950"],[8.264,"#090d53"],[8.396,"#0d1156"],[8.527,"#111559"],[8.659,"#15195c"],[8.791,"#191d5e"],[8.923,"#1d2161"],[9.055,"#212464"],[9.187,"#252867"],[9.319,"#292c6a"],[9.451,"#2f326e"],[9.582,"#333671"],[9.714,"#373a73"],[9.846,"#3b3e76"],[9.978,"#3f4279"],[10.11,"#43467c"],[10.242,"#474a7f"],[10.374,"#4b4e81"],[10.505,"#4f5284"],[10.637,"#535687"],[10.769,"#595c8b"],[10.901,"#5d608e"],[11.033,"#616391"],[11.165,"#656794"],[11.297,"#696b96"],[11.429,"#6d6f99"],[11.56,"#71739c"],[11.692,"#75779f"],[11.824,"#797ba1"],[11.956,"#7d7fa4"],[12.088,"#8385a8"],[12.22,"#8789ab"],[12.352,"#8b8dae"],[12.484,"#8f91b1"],[12.615,"#9395b4"],[12.747,"#9799b6"],[12.879,"#9b9db9"],[13.011,"#9fa1bc"],[13.143,"#a3a4bf"],[13.275,"#a7a8c2"],[13.407,"#adaec6"],[13.538,"#b1b2c9"],[13.67,"#b5b6cb"],[13.802,"#b9bace"],[13.934,"#bdbed1"],[14.066,"#c1c2d4"],[14.198,"#c5c6d7"],[14.33,"#c9cad9"],[14.462,"#cdcedc"],[14.593,"#d1d2df"],[14.725,"#d7d8e3"],[14.857,"#dbdce6"],[14.989,"#dfe0e9"],[15.121,"#e3e3eb"],[15.253,"#e7e7ee"],[15.385,"#ebebf1"],[15.516,"#efeff4"],[15.648,"#f3f3f7"],[15.78,"#f7f7f9"],[15.912,"#fbfbfc"],[16.0,"#fbfbfc"],[20.0,"#fbfbfc"]],"sn7":[[0.0,"#003d04"],[0.05,"#003d04"],[0.2,"#003d04"],[0.35,"#003d04"],[0.49,"#003d04"],[0.64,"#003c03"],[0.79,"#0f4c13"],[0.94,"#4f8015"],[1.08,"#517f03"],[1.23,"#517f03"],[1.38,"#4e7c00"],[1.53,"#4e7c00"],[1.68,"#4f7b00"],[1.82,"#abd33e"],[1.97,"#a4ca13"],[2.12,"#a9c80a"],[2.27,"#a9c711"],[2.42,"#a9c612"],[2.56,"#a8cc0a"],[2.71,"#f2ff2f"],[2.86,"#edef05"],[3.01,"#f3f307"],[3.16,"#edf412"],[3.3,"#ecf717"],[3.45,"#f4f418"],[3.6,"#f0dc1d"],[3.75,"#c9a209"],[3.9,"#cd9e14"],[4.04,"#d09d0e"],[4.19,"#d49b03"],[4.34,"#d69805"],[4.49,"#dc8e1f"],[4.64,"#aa4600"],[4.78,"#b94708"],[4.93,"#af450b"],[5.08,"#b14602"],[5.23,"#b44402"],[5.38,"#a82803"],[5.52,"#980808"],[5.67,"#980309"],[5.82,"#960404"],[5.97,"#960404"],[6.12,"#9e0b11"],[6.26,"#a91523"],[6.41,"#930012"],[6.56,"#98021b"],[6.71,"#98021b"],[6.85,"#9d0720"],[7.0,"#940017"],[7.15,"#960019"],[7.3,"#9b0336"],[7.45,"#9c0437"],[7.59,"#9b0336"],[7.74,"#990134"],[7.89,"#990134"],[8.04,"#9b063d"],[8.19,"#a10d49"],[8.33,"#930044"],[8.48,"#99034d"],[8.63,"#99034d"],[8.78,"#99034b"],[8.93,"#95014b"],[9.07,"#980355"],[9.22,"#98015e"],[9.37,"#980160"],[9.52,"#980160"],[9.67,"#92005d"],[9.81,"#9f096c"],[9.96,"#9f0871"],[10.11,"#9a0173"],[10.26,"#9a0176"],[10.41,"#9a027b"],[10.55,"#9b027e"],[10.7,"#9a0180"],[10.85,"#9d028a"],[11.0,"#99008c"],[11.15,"#a00698"],[11.29,"#980299"],[11.44,"#980299"],[11.59,"#930097"],[11.74,"#ad15b6"],[11.88,"#a40bb3"],[12.03,"#9802a9"],[12.18,"#9802a9"],[12.33,"#9603a9"],[12.48,"#9704aa"],[12.62,"#820096"],[12.77,"#85009a"],[12.92,"#830199"],[13.07,"#830199"],[13.22,"#810097"],[13.36,"#7c0092"],[13.51,"#78008c"],[13.66,"#630073"],[13.81,"#640074"],[13.96,"#640074"],[14.1,"#640074"],[14.25,"#640074"],[14.4,"#470056"],[14.55,"#460050"],[14.7,"#4a004d"],[14.84,"#4a024c"],[14.99,"#49024e"],[15.14,"#44004b"],[15.29,"#4f0d54"],[15.44,"#370039"],[15.58,"#310131"],[15.73,"#310230"],[15.88,"#320130"],[16.03,"#390835"],[16.18,"#370b2f"],[16.32,"#23001d"],[16.47,"#1f0216"],[16.62,"#1c0414"],[16.77,"#1e0117"],[16.92,"#1b0215"],[17.06,"#190713"],[17.21,"#160d10"],[17.36,"#030000"],[17.51,"#070304"],[17.65,"#080204"],[17.8,"#080204"],[18.0,"#080204"]],"obs":[[0.0,"#009900"],[0.099,"#009900"],[0.147,"#c8e900"],[0.289,"#fff100"],[0.432,"#ffdd00"],[0.574,"#ffc900"],[0.716,"#ffb600"],[0.858,"#ff9000"],[1.0,"#ff3900"],[1.129,"#ff0003"],[1.257,"#fd000c"],[1.386,"#fc0015"],[1.514,"#fa0023"],[1.643,"#f8002c"],[1.771,"#f70035"],[1.9,"#f5003e"],[2.029,"#f40048"],[2.157,"#f30051"],[2.286,"#f1005a"],[2.414,"#f00063"],[2.543,"#ee006c"],[2.671,"#ed0075"],[2.8,"#eb0083"],[2.929,"#e9008c"],[3.057,"#e80095"],[3.186,"#e7009e"],[3.314,"#e500a7"],[3.443,"#e400b1"],[3.571,"#e200ba"],[3.7,"#e100c3"],[3.829,"#e000cc"],[3.957,"#de00d5"],[4.087,"#dc00dc"],[4.217,"#d200d6"],[4.348,"#cb00d1"],[4.478,"#c400cd"],[4.609,"#bd01c8"],[4.739,"#b601c4"],[4.87,"#af01bf"],[5.0,"#a801bb"],[5.13,"#a101b6"],[5.261,"#9a01b2"],[5.391,"#9301ad"],[5.522,"#8902a6"],[5.652,"#8202a2"],[5.783,"#7b029d"],[5.913,"#740299"],[6.043,"#6d0294"],[6.174,"#660290"],[6.304,"#5f028b"],[6.435,"#580287"],[6.565,"#510382"],[6.696,"#4b037e"],[6.826,"#400377"],[6.957,"#390372"],[7.087,"#32036e"],[7.217,"#2b0369"],[7.348,"#240365"],[7.478,"#1d0360"],[7.609,"#17045c"],[7.739,"#100457"],[7.87,"#090453"],[8.0,"#02044e"],[8.132,"#050950"],[8.264,"#090d53"],[8.396,"#0d1156"],[8.527,"#111559"],[8.659,"#15195c"],[8.791,"#191d5e"],[8.923,"#1d2161"],[9.055,"#212464"],[9.187,"#252867"],[9.319,"#292c6a"],[9.451,"#2f326e"],[9.582,"#333671"],[9.714,"#373a73"],[9.846,"#3b3e76"],[9.978,"#3f4279"],[10.11,"#43467c"],[10.242,"#474a7f"],[10.374,"#4b4e81"],[10.505,"#4f5284"],[10.637,"#535687"],[10.769,"#595c8b"],[10.901,"#5d608e"],[11.033,"#616391"],[11.165,"#656794"],[11.297,"#696b96"],[11.429,"#6d6f99"],[11.56,"#71739c"],[11.692,"#75779f"],[11.824,"#797ba1"],[11.956,"#7d7fa4"],[12.088,"#8385a8"],[12.22,"#8789ab"],[12.352,"#8b8dae"],[12.484,"#8f91b1"],[12.615,"#9395b4"],[12.747,"#9799b6"],[12.879,"#9b9db9"],[13.011,"#9fa1bc"],[13.143,"#a3a4bf"],[13.275,"#a7a8c2"],[13.407,"#adaec6"],[13.538,"#b1b2c9"],[13.67,"#b5b6cb"],[13.802,"#b9bace"],[13.934,"#bdbed1"],[14.066,"#c1c2d4"],[14.198,"#c5c6d7"],[14.33,"#c9cad9"],[14.462,"#cdcedc"],[14.593,"#d1d2df"],[14.725,"#d7d8e3"],[14.857,"#dbdce6"],[14.989,"#dfe0e9"],[15.121,"#e3e3eb"],[15.253,"#e7e7ee"],[15.385,"#ebebf1"],[15.516,"#efeff4"],[15.648,"#f3f3f7"],[15.78,"#f7f7f9"],[15.912,"#fbfbfc"],[16.0,"#fbfbfc"],[20.0,"#fbfbfc"]]}''')
def snow_factor(m):
    u = str(getattr(m, "units", "m")).strip().lower()
    return {"m": 39.3701, "mm": 1 / 25.4, "cm": 1 / 2.54, "in": 1.0, "inch": 1.0, "inches": 1.0}.get(u, 39.3701), u

def read_snow(path):
    out = []
    for m in pygrib.open(path):
        if "sl" not in G: setup(m)
        f, u = snow_factor(m)
        a = np.ma.filled(m.values, np.nan)[G["sl"]]
        arr = np.nan_to_num(a.ravel()[G["idx"]].reshape(G["shape"]), nan=0.0).astype("float32") * f
        try: end = dt.datetime.strptime(f"{m.validityDate:08d}{m.validityTime:04d}", "%Y%m%d%H%M")   # end of the accumulation interval
        except Exception: end = m.validDate + dt.timedelta(hours=6)
        out.append((end, arr, u))
    return out

def resample_any(m):
    """Any grid -> our grid (nearest point); used for the observed-snow file, whose grid I could not check ahead of time."""
    la, lo = m.latlons(); lo = ((lo + 180) % 360) - 180
    mk = (la > LAT0 - .5) & (la < LAT1 + .5) & (lo > LON0 - .5) & (lo < LON1 + .5)
    vals = np.ma.filled(m.values, np.nan)[mk]
    tl, tn = np.meshgrid(G["lat"], G["lon"], indexing="ij")
    idx = cKDTree(np.c_[la[mk], lo[mk] * 0.81]).query(np.c_[tl.ravel(), tn.ravel() * 0.81])[1]
    return vals[idx].reshape(G["shape"]).astype("float32")

def observed_snow():
    """Latest 24-hour snowfall analysis (ends 12Z). Tries the NOHRSC snowfall analysis, then the NCEP URMA copy of it."""
    t = now.replace(minute=0, second=0, microsecond=0)
    last12 = t.replace(hour=12) if t.hour >= 14 else (t - DAY).replace(hour=12)
    for end in (last12, last12 - DAY):
        ymd, ym = end.strftime("%Y%m%d"), end.strftime("%Y%m")
        for url in (f"https://www.nohrsc.noaa.gov/snowfall/data/{ym}/sfav2_CONUS_24h_{ymd}12_grid184.grb2",
                    f"https://noaa-urma-pds.s3.amazonaws.com/pcpurma.{ymd}/snowfall_wexp.{ymd}12.24h.grb2",
                    f"https://nomads.ncep.noaa.gov/pub/data/nccf/com/urma/prod/pcpurma.{ymd}/snowfall_wexp.{ymd}12.24h.grb2"):
            try:
                r = requests.get(url, headers=HDR, timeout=120)
                if r.status_code != 200 or len(r.content) < 500:
                    print("  snow obs", r.status_code, url); continue
                fd, path = tempfile.mkstemp(suffix=".grb2"); os.close(fd); open(path, "wb").write(r.content)
                m = next(iter(pygrib.open(path))); f, u = snow_factor(m)
                print("  snow obs OK:", url, "| name:", m.name, "| units:", u, "| shape:", m.values.shape)
                return end, np.nan_to_num(resample_any(m), nan=0.0) * f, url
            except Exception as ex:
                print("  snow obs failed:", url, type(ex).__name__, ex)
    return None

_cty = dict(json.loads((ROOT / "config/cities.json").read_text()))
def show(label, a):
    """log: area max and the value at each city, in inches (to check units and compare with the office graphics)"""
    v = {n: float(a[int(round((la - LAT0) / STEP)), int(round((lo - LON0) / STEP))]) for n, (la, lo) in _cty.items()}
    print("  snow %-13s max %.2f in | " % (label, float(np.nanmax(a))) + ", ".join("%s %.2f" % (n.split(",")[0], x) for n, x in v.items()))

try:
    sn = {}
    for vp in ("VP.001-003", "VP.004-007"):
        try:
            for end, arr, u in read_snow(fetch(vp, "snow")): sn[end] = arr
            print("snow", vp, "ok; units:", u)
        except Exception as ex:
            print("snow", vp, "skipped:", ex)
    store = lambda name, a: (ROOT / f"site/grids/{name}.json").write_text(json.dumps({"v": np.clip(np.rint(a * 100), 0, 3000).astype(int).ravel().tolist()}, separators=(",", ":")))
    if sn:
        print("snow 6-hour blocks:", len(sn), "from", min(sn), "to", max(sn))
        sdays = []
        for i in range(7):
            t0 = start + i * DAY
            blk = [sn[e] for e in sn if t0 < e <= t0 + DAY]
            if blk:
                a = np.sum(blk, axis=0); store(f"sn24_{i}", a); show(f"day {i + 1}", a); sdays.append({"start": t0.isoformat() + "Z", "max": round(float(np.nanmax(a)), 2)})
            else:
                sdays.append({"start": t0.isoformat() + "Z", "max": None})
        ends = [e for e in sn if start < e <= start + 7 * DAY]
        tot = None
        if ends:
            a = np.sum([sn[e] for e in ends], axis=0); store("sn7", a)
            tot = {"start": (min(ends) - dt.timedelta(hours=6)).isoformat() + "Z", "end": max(ends).isoformat() + "Z", "max": round(float(np.nanmax(a)), 2),
                   "days": sum(d["max"] is not None for d in sdays)}   # NDFD publishes snow for days 1-3 only
            show("TOTAL", a)
        ob = None
        res = observed_snow()
        if res:
            end, a, url = res; store("snobs", a); show("OBSERVED 24h", a)
            ob = {"start": (end - DAY).isoformat() + "Z", "end": end.isoformat() + "Z", "max": round(float(np.nanmax(a)), 2), "source": url}
        else:
            print("WARNING: no observed snowfall file found")
        cp = ROOT / "config/colortable_snow.json"
        snow_out = {"colors": json.loads(cp.read_text()) if cp.exists() else SNOW_COLORS_DEFAULT, "days": sdays, "total": tot, "obs": ob}
    else:
        print("WARNING: no NDFD snow data")
except Exception as ex:
    print("snow section failed:", repr(ex))
cities = json.loads((ROOT / "config/cities.json").read_text())
colors = json.loads((ROOT / "config/colortable.json").read_text())
cur_path = ROOT / "config/colortable_cur.json"
colors_cur = json.loads(cur_path.read_text()) if cur_path.exists() else None
out = {"updated": now.isoformat() + "Z", "thresholds": T, "colors": colors, "colors_cur": colors_cur, "cities": cities,
       "grid": {"lat0": LAT0, "lon0": LON0, "d": STEP, "ny": G["shape"][0], "nx": G["shape"][1]}, "current": current, "obs_through": (max(obs).isoformat() + "Z") if obs else None, "days": summary}
out["snow"] = snow_out
(ROOT / "site/data.json").write_text(json.dumps(out, separators=(",", ":")))
print("ok", len(days), "days")
