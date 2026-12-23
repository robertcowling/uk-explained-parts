"""fetch.py: real imagery, elevation and city lights for the lighter-evenings globe, resampled to two lat/lon grids.

A: Britain and Ireland, lon -16..12, lat 47..62, 1/256 deg.   B: the wider view, lon -60..45, lat 25..80, 1/40 deg.
Sources (no keys): NASA GIBS MODIS Terra true colour, 31 May 2020 (its real cloud and sea) and 20 April 2020 (a cloudless Britain, still
winter brown), with a
real front to the west); NASA Black Marble 2016 city lights; AWS Terrain Tiles elevation; Natural Earth 10m coast."""
import io, math, os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from PIL import Image, ImageDraw
Image.MAX_IMAGE_PIXELS = None
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"); os.makedirs(D, exist_ok=True)
A = dict(k="A", lon0=-16, lon1=12, lat0=47, lat1=62, ppd=256, z=8)
B = dict(k="B", lon0=-60, lon1=45, lat0=25, lat1=80, ppd=40, z=6)
def get(u):
    for _ in range(6):
        try: return urllib.request.urlopen(u, timeout=90).read()
        except Exception as e: err = e
    raise err
def gibs(g, layer, day, name):
    """Fetched in blocks (the server caps a single picture's size)."""
    n = 7; w, h = (g["lon1"] - g["lon0"]) * g["ppd"], (g["lat1"] - g["lat0"]) * g["ppd"]
    dl, m = (g["lon1"] - g["lon0"]) / n, 5; dp = (g["lat1"] - g["lat0"]) / m; bw, bh = round(w / n), round(h / m)
    def one(a):
        i, j = a; x0, y1 = g["lon0"] + i * dl, g["lat1"] - j * dp
        u = ("https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi?SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0&CRS=EPSG:4326"
             f"&BBOX={y1 - dp},{x0},{y1},{x0 + dl}&WIDTH={bw}&HEIGHT={bh}&STYLES=&FORMAT=image/png&LAYERS={layer}&TIME={day}")
        return np.asarray(Image.open(io.BytesIO(get(u))).convert("RGB"))
    with ThreadPoolExecutor(3) as ex: t = list(ex.map(one, [(i, j) for j in range(m) for i in range(n)]))
    im = np.vstack([np.hstack(t[j * n:(j + 1) * n]) for j in range(m)]); print(name, im.shape, flush=True)
    Image.fromarray(im).save(os.path.join(D, name + g["k"] + ".jpg"), quality=95, subsampling=0)
def tile(a):
    z, x, y = a; r = np.asarray(Image.open(io.BytesIO(get(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"))).convert("RGB"), np.float32)
    return r[..., 0] * 256 + r[..., 1] + r[..., 2] / 256 - 32768
def dem(g):
    z, n = g["z"], 2 ** g["z"]; fx = lambda lo: (lo + 180) / 360 * n; fy = lambda la: (1 - np.arcsinh(np.tan(np.radians(la))) / math.pi) / 2 * n
    x0, x1, y0, y1 = int(fx(g["lon0"])), int(fx(g["lon1"] - 1e-6)), int(fy(g["lat1"])), int(fy(g["lat0"]))
    with ThreadPoolExecutor(12) as ex: t = list(ex.map(tile, [(z, x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]))
    m = x1 - x0 + 1; e = np.vstack([np.hstack(t[i:i + m]) for i in range(0, len(t), m)])
    w, h = (g["lon1"] - g["lon0"]) * g["ppd"], (g["lat1"] - g["lat0"]) * g["ppd"]
    lo = g["lon0"] + (np.arange(w) + .5) / g["ppd"]; la = g["lat1"] - (np.arange(h) + .5) / g["ppd"]
    X, Y = np.meshgrid((fx(lo) - x0) * 256 - .5, (fy(la) - y0) * 256 - .5)
    e = cv2.remap(e, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    Image.fromarray(np.clip(np.round(e * 4 + 32768 - 0) if False else np.round(np.maximum(e, 0) * 8), 0, 65535).astype(np.uint16)).save(os.path.join(D, f"hgt{g['k']}.png")); print("dem", g["k"], e.shape, e.max(), flush=True)
def land(g):
    import cartopy.io.shapereader as s
    w, h = (g["lon1"] - g["lon0"]) * g["ppd"], (g["lat1"] - g["lat0"]) * g["ppd"]; S = 2; im = Image.new("L", (w * S, h * S), 0); d = ImageDraw.Draw(im)
    f = lambda c: [((x - g["lon0"]) * g["ppd"] * S, (g["lat1"] - y) * g["ppd"] * S) for x, y in c]
    from shapely.geometry import box
    bb = box(g["lon0"] - 1, g["lat0"] - 1, g["lon1"] + 1, g["lat1"] + 1)
    for name, v in (("land", 255), ("minor_islands", 255), ("lakes", 0)):
        for geo in s.Reader(s.natural_earth(resolution="10m", category="physical", name=name)).geometries():
            for p in getattr(geo, "geoms", [geo]):
                if not p.intersects(bb): continue
                d.polygon(f([c[:2] for c in p.exterior.coords]), fill=v)
                for r in p.interiors: d.polygon(f([c[:2] for c in r.coords]), fill=255 - v)
    im.resize((w, h), Image.BOX).save(os.path.join(D, f"land{g['k']}.png")); print("land", g["k"], flush=True)
if __name__ == "__main__":
    for g in (A, B):
        gibs(g, "MODIS_Terra_CorrectedReflectance_TrueColor", "2020-05-31", "day"); gibs(g, "MODIS_Terra_CorrectedReflectance_TrueColor", "2020-04-20", "apr"); gibs(g, "VIIRS_Black_Marble", "2016-01-01", "night"); dem(g); land(g)
