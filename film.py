"""film.py: the globe shots, as clean plates with the countries lit. No words here.
    python film.py --stills OUT SCALE SS t t t
    python film.py --chunk I N OUT.mp4"""
import json, os, subprocess, sys
from datetime import date
from functools import lru_cache
import cv2, numpy as np
from PIL import Image
from earth import orbit, project, pt, shade, daynum, W, H
HERE = os.path.dirname(os.path.abspath(__file__)); FPS = 30; X = .6
TM = json.load(open(os.path.join(HERE, "times.json"))); CUT = TM["cut"]; DUR = CUT[-1] + X; N = int(round(DUR * FPS))
DAY = daynum(date(2026, 5, 10))
def ez(x): x = min(max(x, 0.), 1.); return x * x * (3 - 2 * x)
def mix(a, b, u): return tuple(p + (q - p) * u for p, q in zip(a, b))
def clock(t): return 16 * 60 + 45 + 185 * (t / DUR) ** 1.3            # the light goes as the centuries do
#  lat lon heading tilt distance fov cy: one long move, eased through these at the film's own beats
KEYS = [(TM["key"][i], c) for i, c in enumerate([
    (54.6, -4.3, -10, 44, .33, 34, 1110), (54.7, -4.0, -4, 41, .285, 34, 1110), (54.8, -3.9, 2, 39, .275, 34, 1110),
    (54.7, -4.0, 6, 39, .285, 34, 1110), (52.55, -3.1, 14, 46, .135, 36, 1080), (52.7, -2.7, 6, 44, .165, 36, 1080),
    (55.0, -3.2, -6, 45, .235, 35, 1100), (55.4, -3.4, -12, 46, .225, 35, 1100), (54.5, -4.3, -4, 41, .275, 34, 1110),
    (54.3, -5.0, 4, 42, .275, 35, 1110), (54.3, -4.7, 10, 43, .245, 36, 1100), (54.25, -4.6, 2, 48, .070, 38, 1080),
    (54.5, -4.2, -4, 42, .26, 34, 1110), (54.6, -4.2, -8, 41, .33, 34, 1110)])]
@lru_cache(1)
def spline():
    from scipy.interpolate import PchipInterpolator
    k = np.array([a for a, _ in KEYS]); v = np.array([c for _, c in KEYS], float); v[:, 4] = np.log(v[:, 4]); return PchipInterpolator(k, v)
def camera(t):
    # averaged over most of a second, so the joins between moves are never felt
    q = np.linspace(-.55, .55, 23); w = np.cos(q / .55 * np.pi / 2) ** 2 + 1e-6; v = (spline()(np.clip(t + q, KEYS[0][0], KEYS[-1][0])) * w[:, None]).sum(0) / w.sum(); v[4] = np.exp(v[4]); return orbit(*v)
GOLD, CORAL, VIOLET, GREEN, ROSE = (255, 184, 92), (250, 112, 80), (136, 142, 250), (74, 200, 156), (244, 138, 186)
UK4 = {"E": CORAL, "S": VIOLET, "W": GREEN, "N": ROSE}
def grp(*g): return [(k, tuple(c)) for k, c in g]
FOUR = grp(*UK4.items())
#  time, groups (regions drawn as one, colour), where the colour spreads from
E = TM["ev"]
STATES = [(-9, grp(("ESWN", GOLD)), None), (E["four"], FOUR, (54.4, -4.0)), (E["gb"], grp(("ESW", GOLD)), (52.5, -1.6)), (E["how"], [], (54.5, -4)),
          (E["wales"], grp(("E", CORAL), ("W", GREEN)), (51.5, -.1)), (E["law"], grp(("EW", CORAL)), (51.5, -.1)), (E["crown"], grp(("EW", CORAL), ("S", VIOLET)), (55.95, -3.2)),
          (E["1707"], grp(("ESW", GOLD)), (55.0, -2.5)), (E["1801"], grp(("ESW", GOLD), ("NR", GOLD)), (54.2, -4.8)), (E["1922"], grp(("ESW", GOLD), ("N", GOLD)), (53.3, -6.3)),
          (E["man"], grp(("M", (255, 250, 236))), (54.25, -4.5)), (E["end"], FOUR, (54.3, -4.5))]
@lru_cache(None)
def tex(k, lv):
    a = np.asarray(Image.open(os.path.join(HERE, "data", f"m_{k}.png"))).astype(np.float32) / 255
    return a if lv == 0 else cv2.resize(tex(k, lv - 1), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
def ground(cam, w, h):
    c, R, U, F, f, cy = cam; q = W / w; X_, Y_ = np.meshgrid(((np.arange(w) + .5) * q - W / 2) / f, (cy - (np.arange(h) + .5) * q) / f)
    d = [F[i] + X_ * R[i] + Y_ * U[i] for i in range(3)]; n = np.sqrt(1 + X_ ** 2 + Y_ ** 2); d = [a / n for a in d]
    b = d[0] * c[0] + d[1] * c[1] + d[2] * c[2]; k = b * b - (c @ c - 1); hit = (k > 0) & (b < 0); t = -b - np.sqrt(np.maximum(k, 0)); P = [c[i] + t * d[i] for i in range(3)]
    return np.degrees(np.arcsin(np.clip(P[2], -1, 1))), np.degrees(np.arctan2(P[1], P[0])), hit
def mask(k, la, lo, hit, lod):
    o = 0; L = min(max(lod, 0), 3)
    for i in range(4):
        g = max(0, 1 - abs(L - i))
        if g: q = 256 / 2 ** i; o = o + g * cv2.remap(tex(k, i), ((lo + 16) * q - .5).astype(np.float32), ((62 - la) * q - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return o * hit
def light(im, cam, t):
    """The countries, lit: colour laid into the real ground, a fine bright edge, and the rest of the world stepped back."""
    h, w = im.shape[:2]; s = w / W; la, lo, hit = ground(cam, w, h); mid = float(np.abs(np.gradient(la[:, w // 2])[int(h * .55)])); lod = np.log2(max(mid * 256, 1e-3)) - .3
    M = {k: mask(k, la, lo, hit, lod) for k in "ESWNRM"}; f32 = np.float32
    def layer(gs):
        col = np.zeros((h, w, 3), f32); al = np.zeros((h, w), f32); ed = np.zeros((h, w), f32); ec = np.zeros((h, w, 3), f32)
        for ks, c in gs:
            m = np.clip(sum(M[k] for k in ks), 0, 1).astype(f32); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) if len(ks) > 1 else m; m3 = cv2.GaussianBlur(m, (0, 0), 1.5 * s + .3)
            e = np.clip(np.hypot(cv2.Sobel(m3, cv2.CV_32F, 1, 0), cv2.Sobel(m3, cv2.CV_32F, 0, 1)) * 1.2 * s ** .5, 0, 1); al = np.maximum(al, m); col += m[..., None] * np.array(c, f32); k = (e > ed)[..., None]; ec = np.where(k, np.array(c, f32), ec); ed = np.maximum(ed, e)
        return col / np.maximum(al, 1e-3)[..., None], al, ed, ec
    i = max(k for k in range(len(STATES)) if STATES[k][0] <= t); t0, gs, og = STATES[i]; now = layer(gs); im = im.astype(f32)
    if og and t < t0 + 2.4:
        d = np.hypot(la - og[0], (lo - og[1]) * .58); u = np.clip((t - t0) / 1.35 - d / 6.5 * .55, 0, 1).astype(f32) / .45; u = np.clip(u, 0, 1); u = u * u * (3 - 2 * u); was = layer(STATES[i - 1][1])
        A = was[1] * (1 - u) + now[1] * u; col = (was[0] * (was[1] * (1 - u))[..., None] + now[0] * (now[1] * u)[..., None]) / np.maximum(A, 1e-3)[..., None]
        ed = np.maximum(was[2] * (1 - u), now[2] * u); ec = np.where((now[2] * u > was[2] * (1 - u))[..., None], now[3], was[3]); front = 4 * u * (1 - u) * now[1]
    else: col, A, ed, ec = now; front = 0 * A
    dim = 1 - .5 * (ez((t - E['how']) / 1.2) - ez((t - E['wales']) / 1.2))
    out = (np.clip(1 - A, 0, 1) * cv2.GaussianBlur(hit.astype(f32), (0, 0), 7 * s) * dim)[..., None]; im = im * (1 - out * np.array((.50, .42, .24), f32))
    l = (im @ np.array([.3, .59, .11], f32)) / 255; l = l[..., None]; lit = np.array(col, f32) * np.clip(.40 + 1.25 * l, 0, 1.25); a = (A * .57)[..., None]; im = im * (1 - a) + lit * a
    im += (front * 60)[..., None] * np.array((1, .9, .75), f32)
    g = cv2.GaussianBlur(ed, (0, 0), 8 * s)[..., None]; e = ed[..., None] * .80; im = im * (1 - e) + (ec * .45 + 255 * .55) * e + g * ec * .34
    return np.clip(im, 0, 255)
KW = dict(skyw=.42, tau=.014, deep=.36, expo=1.42, glint=.10, wave=.08, grain=.003, lift=.25)
def plate(t, scale=1., SS=2):
    cam = camera(t); return light(shade(cam, DAY, clock(t), T=t, SS=SS, scale=scale, **KW), cam, t).astype(np.uint8)
def main():
    a = sys.argv
    if a[1] == "--stills":
        os.makedirs(a[2], exist_ok=True)
        for t in a[5:]: Image.fromarray(plate(float(t), float(a[3]), float(a[4]))).save(os.path.join(a[2], f"p{float(t):05.2f}.png")); print(t, flush=True)
    else:
        import imageio_ffmpeg, time
        i, n = int(a[2]), int(a[3]); f0, f1 = N * i // n, N * (i + 1) // n; t0 = time.time()
        p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "medium", "-crf", "12",
                              "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", a[4]], stdin=subprocess.PIPE)
        for f in range(f0, f1): p.stdin.write(plate(f / FPS).tobytes()); print(f, f1, round(time.time() - t0), flush=True) if f % 10 == 0 else 0
        p.stdin.close(); assert p.wait() == 0
if __name__ == "__main__": main()
