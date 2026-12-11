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

def pick_asnow(rows, f):
    """index of the NBM idx line for the plain (non-probability, non-percentile) 6-hour snowfall ending at forecast hour f, or None"""
    for n, r_ in enumerate(rows):
        if len(r_) > 5 and r_[3] == "ASNOW" and r_[4] == "surface" and r_[5].startswith(f"{f - 6}-{f} hour acc") and not any(x.strip() for x in r_[6:]):
            return n
    return None

NBC = {}
def resample_cached(m, c):
    if c.get("shape") != m.values.shape:
        la, lo = m.latlons(); lo = ((lo + 180) % 360) - 180
        mk = (la > LAT0 - .5) & (la < LAT1 + .5) & (lo > LON0 - .5) & (lo < LON1 + .5)
        tl, tn = np.meshgrid(G["lat"], G["lon"], indexing="ij")
        c.update(mk=mk, shape=m.values.shape, idx=cKDTree(np.c_[la[mk], lo[mk] * 0.81]).query(np.c_[tl.ravel(), tn.ravel() * 0.81])[1])
    return np.ma.filled(m.values, np.nan)[c["mk"]][c["idx"]].reshape(G["shape"]).astype("float32")

def nbm_snow(t_lo, t_hi):
    """6-hour snowfall (inches) from the National Blend of Models for intervals ending in (t_lo, t_hi]. Used for days 4-7, where the published forecast grids have no snow."""
    H6 = dt.timedelta(hours=6)
    c0 = (now - dt.timedelta(hours=3)).replace(minute=0, second=0, microsecond=0)
    c0 -= dt.timedelta(hours=c0.hour % 6)          # the long-range runs are 00/06/12/18Z
    ends = []; e = t_lo + H6
    while e <= t_hi: ends.append(e); e += H6
    for k in range(4):
        cyc = c0 - k * H6
        fh = {e: int((e - cyc).total_seconds() // 3600) for e in ends}
        fh = {e: f for e, f in fh.items() if 6 <= f <= 264}
        if not fh: continue
        def url(f, host):
            if host == 0: return f"https://noaa-nbm-grib2-pds.s3.amazonaws.com/blend.{cyc:%Y%m%d}/{cyc:%H}/core/blend.t{cyc:%H}z.core.f{f:03d}.co.grib2"
            return f"https://nomads.ncep.noaa.gov/pub/data/nccf/com/blend/prod/blend.{cyc:%Y%m%d}/{cyc:%H}/core/blend.t{cyc:%H}z.core.f{f:03d}.co.grib2"
        out = {}; fmax = max(fh.values())
        host = next((h for h in (0, 1) if requests.get(url(fmax, h) + ".idx", headers=HDR, timeout=60).status_code == 200), None)
        if host is None:
            print("  NBM cycle", f"{cyc:%Y%m%d %HZ}", "not complete yet; trying an earlier one"); continue
        for e, f in sorted(fh.items()):
            try:
                rows = [l.split(":") for l in requests.get(url(f, host) + ".idx", headers=HDR, timeout=60).text.strip().splitlines()]
                n = pick_asnow(rows, f)
                if n is None: print("  NBM f%03d: no 6-hour snowfall field" % f); continue
                end = int(rows[n + 1][1]) - 1 if n + 1 < len(rows) else ""
                blob = requests.get(url(f, host), headers={**HDR, "Range": f"bytes={rows[n][1]}-{end}"}, timeout=120).content
                fd, path = tempfile.mkstemp(suffix=".grb2"); os.close(fd); open(path, "wb").write(blob)
                m = next(iter(pygrib.open(path))); fac, u = snow_factor(m); os.remove(path)
                out[e] = np.nan_to_num(resample_cached(m, NBC), nan=0.0) * fac
            except Exception as ex:
                print("  NBM f%03d failed:" % f, type(ex).__name__, ex)
        print("NBM snow: cycle %s, %d of %d six-hour blocks" % (f"{cyc:%Y-%m-%d %HZ}", len(out), len(fh)))
        if out: return out
    return {}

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
    nbm_ends = set()
    try:
        for e, a in nbm_snow(start + 3 * DAY, start + 7 * DAY).items():
            if e not in sn: sn[e] = a; nbm_ends.add(e)
    except Exception as ex:
        print("NBM snow skipped:", type(ex).__name__, ex)
    store = lambda name, a: (ROOT / f"site/grids/{name}.json").write_text(json.dumps({"v": np.clip(np.rint(a * 100), 0, 3000).astype(int).ravel().tolist()}, separators=(",", ":")))
    if sn:
        print("snow 6-hour blocks:", len(sn), "from", min(sn), "to", max(sn))
        sdays = []
        for i in range(7):
            t0 = start + i * DAY
            blk = [sn[e] for e in sn if t0 < e <= t0 + DAY]
            if blk:
                a = np.sum(blk, axis=0); store(f"sn24_{i}", a); show(f"day {i + 1}", a); sdays.append({"start": t0.isoformat() + "Z", "max": round(float(np.nanmax(a)), 2),
                           "src": "NBM" if any(e in nbm_ends for e in sn if t0 < e <= t0 + DAY) else "NDFD"})
            else:
                sdays.append({"start": t0.isoformat() + "Z", "max": None})
        ends = [e for e in sn if start < e <= start + 7 * DAY]
        tot = None
        if ends:
            a = np.sum([sn[e] for e in ends], axis=0); store("sn7", a)
            tot = {"start": (min(ends) - dt.timedelta(hours=6)).isoformat() + "Z", "end": max(ends).isoformat() + "Z", "max": round(float(np.nanmax(a)), 2),
                   "days": sum(d["max"] is not None for d in sdays), "nbm": bool(nbm_ends)}   # NDFD publishes snow for days 1-3 only; days 4-7 come from NBM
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
