"""earth.py: a real-perspective Earth at dusk. Real imagery, elevation, coast and city lights; NOAA's sun for every pixel.

shade(cam, day, minutes, T) returns a graded uint8 frame. cam comes from orbit() (look at a place) or eye() (stand
somewhere and look out). The sun altitude at every pixel uses the same equations as ../../county-maps/daylight/sun.py,
so London crosses -0.833 degrees at the minute the script says."""
import math, os
from datetime import date
import cv2
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "data")
W, H = 1080, 1920
r = math.radians
A3 = lambda *c: np.array(c, np.float32)

def sm(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def ramp(v, stops, cols):
    """Colour ramp by lookup: fast on big arrays."""
    lo, hi = stops[0], stops[-1]; n = 1024; q = np.linspace(lo, hi, n); c = np.array(cols, np.float32)
    lut = np.stack([np.interp(q, stops, c[:, i]) for i in range(3)], -1).astype(np.float32)
    return lut[np.clip((v - lo) / (hi - lo) * (n - 1), 0, n - 1).astype(np.int32)]

def sun_vec(day, m):
    """Unit vector to the sun (Earth-fixed) at a UTC minute of a date: NOAA, as sun.py."""
    jc = ((day - date(2000, 1, 1)).days + m / 1440 - .5) / 36525 if not isinstance(day, float) else (day + m / 1440 - .5) / 36525
    L0 = (280.46646 + jc * (36000.76983 + jc * .0003032)) % 360; M = 357.52911 + jc * (35999.05029 - .0001537 * jc)
    e = .016708634 - jc * (.000042037 + .0000001267 * jc)
    C = math.sin(r(M)) * (1.914602 - jc * (.004817 + .000014 * jc)) + math.sin(r(2 * M)) * (.019993 - .000101 * jc) + math.sin(r(3 * M)) * .000289
    om = 125.04 - 1934.136 * jc; lam = L0 + C - .00569 - .00478 * math.sin(r(om))
    eps = 23 + (26 + (21.448 - jc * (46.815 + jc * (.00059 - jc * .001813))) / 60) / 60 + .00256 * math.cos(r(om))
    dec = math.asin(math.sin(r(eps)) * math.sin(r(lam))); y = math.tan(r(eps / 2)) ** 2
    eq = 4 * math.degrees(y * math.sin(2 * r(L0)) - 2 * e * math.sin(r(M)) + 4 * e * y * math.sin(r(M)) * math.cos(2 * r(L0))
                          - .5 * y * y * math.sin(4 * r(L0)) - 1.25 * e * e * math.sin(2 * r(M)))
    lon = r(180 - (m + eq) / 4)
    return np.array([math.cos(dec) * math.cos(lon), math.cos(dec) * math.sin(lon), math.sin(dec)])
def daynum(d): return float((d - date(2000, 1, 1)).days)
def pt(lat, lon): return np.array([math.cos(r(lat)) * math.cos(r(lon)), math.cos(r(lat)) * math.sin(r(lon)), math.sin(r(lat))])
def enu(lat, lon):
    return (np.array([-math.sin(r(lon)), math.cos(r(lon)), 0]),
            np.array([-math.sin(r(lat)) * math.cos(r(lon)), -math.sin(r(lat)) * math.sin(r(lon)), math.cos(r(lat))]), pt(lat, lon))
def sun_alt(lat, lon, day, m): return math.degrees(math.asin(float(pt(lat, lon) @ sun_vec(day, m))))

# ---- cameras: (position, right, up, forward, focal px, principal y)
def orbit(lat, lon, head, tilt, dist, fov=34, cy=1000):
    """Look at a place from dist (Earth radii), tilt degrees off straight down, facing compass heading head."""
    e, n, u = enu(lat, lon); fw = e * math.sin(r(head)) + n * math.cos(r(head))
    c = u + dist * (math.cos(r(tilt)) * u - math.sin(r(tilt)) * fw); F = u - c; F /= np.linalg.norm(F)
    R = np.cross(F, u if tilt > 1 else fw); R /= np.linalg.norm(R)
    if tilt > 1 and tilt < 0: R = -R
    return c, R, np.cross(R, F), F, W / 2 / math.tan(r(fov / 2)), cy
def eye(lat, lon, alt, az, el, fov=40, cy=960):
    e, n, u = enu(lat, lon); fw = e * math.sin(r(az)) + n * math.cos(r(az)); c = u * (1 + alt)
    F = fw * math.cos(r(el)) + u * math.sin(r(el)); R = np.cross(F, u); R /= np.linalg.norm(R)
    return c, R, np.cross(R, F), F, W / 2 / math.tan(r(fov / 2)), cy
def project(cam, v, direction=False):
    c, R, U, F, f, cy = cam; q = v if direction else v - c; z = q @ F
    vis = z > 0 and (direction or (c - v) @ v > 0)
    return W / 2 + f * (q @ R) / z, cy - f * (q @ U) / z, bool(vis)

# ---- textures, with mip levels so distant ground never shimmers
class Grid:
    def __init__(s, k, lon0, lat1, ppd):
        s.lon0, s.lat1, s.ppd = lon0, lat1, ppd
        rd = lambda n: np.asarray(Image.open(os.path.join(D, n)))
        day = rd(f"day{k}.jpg").astype(np.float32) / 255; h = rd(f"hgt{k}.png").astype(np.float32) / 8
        land = rd(f"land{k}.png").astype(np.float32) / 255; ngt = rd(f"night{k}.jpg").astype(np.float32) / 255
        hgt, wid = h.shape
        if k == "A":       # the join between two satellite passes over Brittany: lift the darker western one to match
            yy, xx = np.mgrid[0:hgt, 0:wid].astype(np.float32); w = (4579.85 - .40612 * yy) - xx
            tp = np.clip(1 - w / 900, 0, 1) * np.clip((yy - 2400) / 300, 0, 1); ln = (land > .5)[..., None]
            day = np.clip(day + ln * (np.clip(w / 5 + .5, 0, 1) * tp)[..., None] * A3(23, 27, 20) / 255 + ~ln * (np.clip(w / 30 + .5, 0, 1) * tp)[..., None] * A3(-4, -3, 8) / 255, 0, 1)
        # land: the clearer of two real days, per place (April is browner, closer to midwinter)
        apr = rd(f"apr{k}.jpg").astype(np.float32) / 255; q = ppd / 40
        c0, c1 = (cv2.GaussianBlur(cv2.dilate(np.clip((z.min(-1) - .24) / .5, 0, 1), np.ones((3, 3))), (0, 0), 3 * q) for z in (day, apr))
        k1 = sm(c0 + .10 - c1 * 1.6, 0, .10) * cv2.GaussianBlur((land > .5).astype(np.float32), (0, 0), .6); day = day + (apr - day) * k1[..., None]; del apr
        if k == "A": h = cv2.GaussianBlur(h, (0, 0), .8)
        w = day.min(-1); cl = np.clip((w - .24) / .62, 0, 1) ** 1.15 * (1 - sm(h, 450, 800) * (land > .5))     # cloud; high white ground is snow
        lum = ngt.max(-1); L = np.clip((lum - .30) / .7, 0, 1) ** 1.6 * np.clip(land * 1.5, 0, 1)
        lin = day ** 2.0
        lat = lat1 - (np.arange(hgt) + .5) / ppd; my = 111200 / ppd; mx = my * np.cos(np.radians(lat))[:, None].astype(np.float32)
        s.lv = []
        for i in range(5):
            gx = np.zeros_like(h); gy = np.zeros_like(h); gx[:, 1:-1] = (h[:, 2:] - h[:, :-2]) / (2 * mx); gy[1:-1] = (h[:-2] - h[2:]) / (2 * my)
            cx = np.zeros_like(h); c2 = np.zeros_like(h); cb = cv2.GaussianBlur(cl, (0, 0), 1.0) if i == 0 else cl
            cx[:, 1:-1] = (cb[:, 2:] - cb[:, :-2]); c2[1:-1] = (cb[:-2] - cb[2:])
            s.lv.append(dict(rgb=lin.astype(np.float32), a=np.dstack([h, land, cl, L]).astype(np.float32), g=np.dstack([gx, gy, cx, c2]).astype(np.float32),
                             glow=cv2.GaussianBlur(L, (0, 0), max(.6, 5.0 / 2 ** i * ppd / 256 + .3))))
            sz = (h.shape[1] // 2, h.shape[0] // 2); f = lambda a: cv2.resize(a, sz, interpolation=cv2.INTER_AREA)
            h, land, cl, L, lin = f(h), f(land), f(cl), f(L), f(lin); my *= 2; mx = cv2.resize(mx, (1, sz[1]), interpolation=cv2.INTER_AREA)[:, None] * 2 if mx.ndim == 1 else cv2.resize(mx, (1, sz[1]), interpolation=cv2.INTER_AREA).reshape(-1, 1) * 2
    def get(s, name, lon, lat, lod):
        out = None; L = np.clip(lod, 0, 4)
        for i in range(5):
            w = np.clip(1 - np.abs(L - i), 0, 1)
            if w.max() <= 0: continue
            q = s.ppd / 2 ** i; t = s.lv[i][name]
            v = cv2.remap(t, ((lon - s.lon0) * q - .5).astype(np.float32), ((s.lat1 - lat) * q - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            v = v * (w[..., None] if v.ndim == 3 else w); out = v if out is None else out + v
        return out
_G = {}
def grids():
    if not _G: _G["A"] = Grid("A", -16, 62, 256); _G["B"] = Grid("B", -60, 80, 40)
    return _G["A"], _G["B"]
def noise(s, seed):
    n = np.random.default_rng(seed).standard_normal((1024, 1024)).astype(np.float32); f = np.fft.rfft2(n)
    k = np.hypot(np.fft.fftfreq(1024)[:, None], np.fft.rfftfreq(1024)[None]); a = np.fft.irfft2(f * np.exp(-(k * s * 6.283) ** 2 / 2) * (1 - np.exp(-(k * s * 25) ** 2 / 2)))
    return (a / a.std()).astype(np.float32)
N1, N2 = noise(1.4, 1), noise(3.5, 2)
def nz(n, u, v): return cv2.remap(n, (u % 1024).astype(np.float32), (v % 1024).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

EX = 3.0                       # relief exaggeration, for the light only (nothing is moved)
# light by the sun's altitude, linear
S_DIR = ([-1.0, -.6, 0, 1, 3, 6, 12, 25], [(0, 0, 0), (.30, .07, .04), (1.05, .33, .17), (1.65, .66, .36), (1.8, .93, .57), (1.75, 1.12, .78), (1.6, 1.18, .92), (1.45, 1.22, 1.02)])
S_AMB = ([-18, -10, -6, -3, 0, 5, 15], [(.030, .021, .046), (.040, .027, .058), (.075, .045, .085), (.13, .072, .12), (.24, .15, .20), (.34, .27, .32), (.36, .33, .38)])
S_HAZE = ([-18, -10, -6, -3, -.5, 2, 6, 15], [(.045, .028, .062), (.085, .046, .095), (.25, .115, .17), (.62, .26, .25), (.95, .47, .33), (.95, .60, .46), (.80, .64, .58), (.66, .63, .66)])

def shade(cam, day, m, T=0.0, SS=2, scale=1.0, sun_disc=1.0, lights=1.0, tau=.062, expo=1.25, ghosts=None, wave=1.0, skyw=.30, skyk=1.0, glint=1.0, seaq=220.0, tint=None, grain=.010, lift=1.0, deep=0.0):
    """One frame. T is film time (moves the sea). ghosts: earlier sun directions to leave in the sky."""
    c, R, U, F, f, cy = cam; w, h = int(W * scale * SS), int(H * scale * SS); q = 1 / (scale * SS)
    A, B = grids(); S = sun_vec(day, m).astype(np.float32); f32 = np.float32
    x = ((np.arange(w) + .5) * q - W / 2) / f; y = (cy - (np.arange(h) + .5) * q) / f; X, Y = np.meshgrid(x.astype(f32), y.astype(f32))
    d = [F[i] + X * f32(R[i]) + Y * f32(U[i]) for i in range(3)]; nrm = np.sqrt(1 + X * X + Y * Y); d = [(a / nrm).astype(f32) for a in d]
    b = d[0] * f32(c[0]) + d[1] * f32(c[1]) + d[2] * f32(c[2]); cc = float(c @ c); disc = b * b - f32(cc - 1); hit = (disc > 0) & (b < 0)
    back = b >= 0; per = np.sqrt(np.maximum(cc - b * b, 1e-9))                                       # closest approach of the ray to Earth's centre
    t = np.where(hit, -b - np.sqrt(np.maximum(disc, 0)), -b).astype(f32)
    cn = math.sqrt(cc); P = [np.where(back, f32(c[i] / cn), (f32(c[i]) + t * d[i]) / np.where(hit, 1, per)) for i in range(3)]
    sa = np.clip(P[0] * S[0] + P[1] * S[1] + P[2] * S[2], -1, 1); alt = np.degrees(np.arcsin(sa)).astype(f32)
    cosang = d[0] * S[0] + d[1] * S[1] + d[2] * S[2]
    # ---- sky: the real limb glow, thickened, over a dusk gradient
    ga = np.arcsin(np.clip(per / cn, 0, 1)); ga = np.where(back, math.pi - ga, ga); th = np.maximum(ga - math.asin(1 / cn), 0)   # angle above the limb
    hg = th * max(math.sqrt(cc - 1), .18); fr = th / skyw; warm = np.exp(-(1 - cosang) * 5)[..., None]
    sky = ramp(fr, [0, .10, .28, .60, 1.0, 1.6], [(1.0, .56, .36), (.92, .43, .34), (.60, .27, .33), (.29, .15, .26), (.13, .078, .165), (.075, .048, .11)])
    dim = ramp(alt, [-16, -9, -4, 0, 6, 20], [(.34, .30, .42), (.48, .40, .50), (.82, .72, .74), (1, .95, .92), (1.0, 1.02, 1.04), (.96, 1.04, 1.12)])
    sky = sky * dim * (.86 + .5 * warm) * skyk
    sky += np.exp(-hg / .0055)[..., None] * ramp(alt, [-14, -7, -2, 3, 12], [(.05, .03, .07), (.30, .12, .12), (1.1, .55, .30), (1.2, .85, .60), (1.0, .92, .85)]) * .8
    out = sky
    if hit.any():
        z = np.clip(P[2], -1, 1); lat = np.degrees(np.arcsin(z)); lon = np.degrees(np.arctan2(P[1], P[0]))
        cosv = np.clip(-(d[0] * P[0] + d[1] * P[1] + d[2] * P[2]), .02, 1)
        fp = np.degrees(t * nrm / (f * scale * SS)) / np.maximum(cosv, .12) ** .7
        la, lb = np.log2(np.maximum(fp * A.ppd, 1e-3)), np.log2(np.maximum(fp * B.ppd, 1e-3))
        inA = sm(np.minimum(np.minimum(lon + 16, 12 - lon), np.minimum(lat - 47, 62 - lat)), .1, .9)
        def tex(n):
            v = None
            if inA.max() > 0: v = A.get(n, lon, lat, la)
            if inA.min() < 1:
                vb = B.get(n, lon, lat, lb); k = inA[..., None] if vb.ndim == 3 else inA; v = vb if v is None else v * k + vb * (1 - k)
            return v
        rgb, a4, g4, glow = tex("rgb"), tex("a"), tex("g"), tex("glow")
        hh, land, cl, L = a4[..., 0], a4[..., 1], a4[..., 2], a4[..., 3]
        # sun's direction in the local east/north plane
        cl_, sl_ = np.cos(np.radians(lat)), z; clo, slo = np.cos(np.radians(lon)), np.sin(np.radians(lon))
        se = -slo * S[0] + clo * S[1]; sn = -sl_ * clo * S[0] - sl_ * slo * S[1] + cl_ * S[2]; hm = np.maximum(np.hypot(se, sn), 1e-4); ue, un = se / hm, sn / hm
        slope = -(g4[..., 0] * ue + g4[..., 1] * un) * EX
        # long shadows: march towards the sun over the real terrain
        lit = np.ones_like(alt); tn = np.tan(np.radians(np.clip(alt + .5, .0, 60)))
        if ((alt > -1.5) & (alt < 14)).any():
            for km in (1.2, 2.6, 5, 9, 15, 24):
                dl = km / 111.2; lo2, la2 = lon + ue * dl / np.maximum(cl_, .1), lat + un * dl; lv = float(np.log2(max(km * .22 / 111.2 * 256, 1)))
                h2 = A.get("a", lo2, la2, np.maximum(la, lv))[..., 0] if inA.max() > .5 else hh * 0
                need = km * 1000 * tn + (km * 1000) ** 2 / 12.742e6 * 0; lit = np.minimum(lit, 1 - sm((h2 - hh) * EX * .8 - need, 0, 60 + 14 * km))
            lit = lit * inA + (1 - inA)
        edge = sm(alt, -.95, -.2)
        dirc = ramp(alt, *S_DIR); amb = ramp(alt, *S_AMB)
        G = np.clip((sa + .13 + slope * .95) / (np.maximum(sa, 0) + .13), .04, 2.6)
        # cloud shadow falls away from the sun
        km = np.clip(4 / np.maximum(tn, .13), 4, 30); csh = (B.get("a", lon + ue * km / 111 / np.maximum(cl_, .1), lat + un * km / 111, lb))[..., 2]
        lam = (G * lit * (1 - .6 * csh))[..., None]
        relief = np.clip(1 + (slope - .0) * .9, .5, 1.6)[..., None]                    # faint relief even in shade
        lum = rgb.mean(-1, keepdims=True); alb = np.clip(rgb * 1.8 + .012, 0, 1); alb = alb * A3(1.20, .91, .86)
        gl = alb * (dirc * lam + amb * relief * 1.15)
        # sea
        fres = (.02 + .98 * (1 - cosv) ** 5)[..., None]
        ca = np.clip(cosang * -1, -1, 1)
        refl = ramp(alt, [-14, -7, -3, 0, 4, 12, 25], [(.035, .024, .055), (.08, .045, .085), (.30, .14, .18), (.62, .33, .29), (.60, .44, .40), (.44, .42, .46), (.36, .40, .48)])
        q_ = seaq; u, v = lon * np.cos(r(54)) * q_, lat * q_
        n1 = nz(N1, u + T * 5, v - T * 3) + nz(N1, u * .73 - T * 4 + 300, v * .73 + T * 5 + 90); n2 = nz(N2, u * .31 + T * 2, v * .31 + T * 1.5)
        far = np.exp(-np.maximum(la, 0) * .55); wx = (n1 * .9 * far + n2 * .16) * .07 * wave
        hv = [S[i] - d[i] for i in range(3)]; hn = np.sqrt(hv[0] ** 2 + hv[1] ** 2 + hv[2] ** 2) + 1e-6
        nh = np.clip((hv[0] * P[0] + hv[1] * P[1] + hv[2] * P[2]) / hn, .02, 1); tt = np.sqrt(np.maximum(1 / nh ** 2 - 1, 0))
        def lobe(s2): return np.exp(-np.maximum(tt + wx, 0) ** 2 / s2)
        spec = (lobe(.022) * 1.6 + lobe(.10) * .42 + lobe(.55) * .40) * (1 + .55 * np.clip(n1 * far, -1, 3) + 2.4 * np.maximum(n1 * far - 1.5, 0)) * sm(alt, -1.2, 1.5) / np.maximum(cosv, .22) ** .8 * .8 * glint
        sea = (rgb * 1.7 + A3(.008, .014, .030)) * (dirc * .55 + amb * 1.5) + refl * (fres * 1.0 + .07) * (1 + .22 * np.clip(wx * 6, -1, 1.5))[..., None] + dirc * spec[..., None]
        lm = np.clip(land * 1.0, 0, 1)[..., None]; gnd = sea * (1 - lm) + gl * lm
        # city lights, each coming on as its own dusk falls
        jit = nz(N2, u * 1.3, v * 1.3) * .5; on = sm(-(alt + jit), 1.0, 5.0) * lights
        LC = np.clip(L ** 1.35 * 2.6, 0, 2.0) * on; GC = glow * on
        gnd = gnd + LC[..., None] * A3(1.35, .82, .40) + GC[..., None] * A3(.62, .27, .12) * .9
        # cloud: 5 km up, so it keeps the sun a couple of degrees longer
        calt = alt + 1.9; cs = (g4[..., 2] * -ue + g4[..., 3] * -un)
        cd = ramp(calt, *S_DIR) * np.clip(.62 + cs * 2.4, .05, 1.9)[..., None] * .82 + ramp(calt, *S_AMB) * 1.0
        ck = np.clip(cl * .96, 0, 1)[..., None]; gnd = gnd * (1 - ck) + (cd * .80 + GC[..., None] * A3(.4, .2, .1) * .5) * ck
        # air between us and the ground
        am = 1 - np.exp(-tau / np.maximum(cosv, .035)); fwd = .75 + .8 * np.exp(-(1 - cosang) * 4)
        hz = ramp(alt, *S_HAZE) * fwd[..., None]; k = am[..., None]
        gnd = gnd * (1 - k * .92) + hz * k
        if tint: gnd = gnd * A3(*tint)
        aa = np.clip((1 - per) * f / (nrm * 1.0) * scale * SS / max(math.sqrt(cc - 1), .05) + .5, 0, 1)[..., None] * ~back[..., None]
        out = gnd * aa + sky * (1 - aa)
    # the sun itself and its bloom
    def sun_glow(cs, k, core=1.0):
        an = np.degrees(np.arccos(np.clip(cs, -1, 1))); vis = np.where(hit, 0, 1)
        return ((1 - sm(an, .46, .56)) * vis * 5 * core)[..., None] * A3(1, .80, .55) * k + ((np.exp(-(an / 1.5) ** 1.3) * .9 + np.exp(-an / 5.0) * .42) * (.25 + .75 * vis))[..., None] * A3(1, .50, .26) * k
    if sun_disc > 0 and cosang.max() > .97:
        q0 = project(cam, S.astype(np.float64), True); rise = float(np.clip(((c @ S) + math.sqrt(cc - 1)) * 60 + .5, 0, 1)) if c @ S < 0 else 1.0
        out = out + sun_glow(cosang, sun_disc * rise)
    for g, k in (ghosts or []):
        g = g.astype(np.float32); cs = d[0] * g[0] + d[1] * g[1] + d[2] * g[2]; an = np.degrees(np.arccos(np.clip(cs, -1, 1)))
        out = out + ((1 - sm(an, .24, .30)) * np.where(hit, 0, 1))[..., None] * A3(1.0, .62, .36) * .8 * k + (np.exp(-(an / .7) ** 2) * k * .15)[..., None] * A3(1, .5, .3)
    im = cv2.resize(out.astype(np.float32), (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
    # lens bloom, soft filmic curve, warm grade
    s = scale; br = np.maximum(im - .85, 0); im = im + cv2.GaussianBlur(br, (0, 0), 10 * s) * .35 + cv2.GaussianBlur(br, (0, 0), 46 * s) * .30
    im = 1 - np.exp(-im * expo * 1.35); im = np.clip(im, 0, 1) ** (1 / 1.95)
    l = im.mean(-1, keepdims=True); im = im + (1 - sm(l, 0, .55)) * A3(.040, .012, .042) * lift; im = im + deep * (im * im * (3 - 2 * im) - im) if deep else im; l = im.mean(-1, keepdims=True); im = l + (im - l) * 1.08
    yy, xx = np.mgrid[0:im.shape[0], 0:im.shape[1]].astype(np.float32); vg = ((xx / im.shape[1] - .5) ** 2 + (yy / im.shape[0] - .5) ** 2 * .7)[..., None]; im = im * (1 - .30 * vg)
    im = im + np.random.default_rng(int(T * 30) + 1).normal(0, grain, im.shape[:2])[..., None].astype(np.float32)
    return np.clip(im * 255, 0, 255).astype(np.uint8)
