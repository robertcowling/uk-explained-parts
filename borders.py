"""borders.py: the countries as masks on the renderer's close grid (Natural Earth 1:10m map units, public domain)."""
import json, os, urllib.request
import numpy as np
from PIL import Image, ImageDraw
from fetch import A, D, get
U = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_map_units.geojson"
KEY = {"England": "E", "Scotland": "S", "Wales": "W", "Northern Ireland": "N", "Ireland": "R", "Isle of Man": "M"}
def main():
    w, h = (A["lon1"] - A["lon0"]) * A["ppd"], (A["lat1"] - A["lat0"]) * A["ppd"]; Z = 2; seen = {}
    for f in json.loads(get(U))["features"]:
        p = f["properties"]; k = next((KEY[p[n]] for n in ("GEOUNIT", "NAME_LONG", "NAME") if p.get(n) in KEY), None)
        if not k: continue
        im = Image.new("L", (w * Z, h * Z), 0); d = ImageDraw.Draw(im); g = f["geometry"]
        for poly in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]):
            for i, r in enumerate(poly): d.polygon([((c[0] - A["lon0"]) * A["ppd"] * Z, (A["lat1"] - c[1]) * A["ppd"] * Z) for c in r], fill=0 if i else 255)
        im = im.resize((w, h), Image.BOX); im.save(os.path.join(D, f"m_{k}.png")); seen[k] = float((np.asarray(im) > 127).mean())
    assert set(seen) == set("ESWNRM"), seen
    print(seen)
main()
