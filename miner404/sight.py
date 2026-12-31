from __future__ import annotations

import base64
import io
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from witness_client import RenderOptions, RenderRejected

BINS, SMALL, LARGE, MOST_VIEWS = 6, 64, 128, 16
COARSE_TURNS, COARSE_HEIGHTS = (-48, -36, -24, -12, 0, 12, 24, 36, 48), (-8, 4, 16, 30, 46)
GREY, EDGE, RED = (128, 128, 128), (38, 52, 64), (255, 60, 60)
KEYS = ((0, 255, 0), (255, 0, 255), (0, 255, 255), (255, 0, 0))
SIX = ((-67, 12), (105, -26), (166, 24), (-24, 67))
CORNER = RenderOptions(thetas=(24.0,), phis=(-15.0,), img_size=518, lighting="neutral")
RING = ("front", "side", "underside", "back", "top", "three-quarter")
PLATE = RenderOptions(thetas=(0.0,), phis=(0.0,), img_size=128, cam_radius=4.0, cam_fov_deg=14.0, gap=0, bg_color="808080", lighting="neutral")
EXPORT = "export default function generate(THREE) {\n"
CAMERA_JS = Path(__file__).with_name("camera.js").read_text(encoding="utf-8")
Paint = Callable[[str, RenderOptions], bytes]


@dataclass(frozen=True)
class Cam:
    az: float
    el: float
    roll: float = 0.0
    distance: float = 4.0


@dataclass(frozen=True)
class Found:
    cam: Cam
    score: float
    x: float
    y: float
    side: float


@dataclass(frozen=True)
class Shown:
    best: Image.Image
    six: tuple[Image.Image, ...]


def _blur(a: np.ndarray, r: float) -> np.ndarray:
    n = max(1, int(3 * r + 0.5))
    k = np.array([math.exp(-0.5 * (i / r) ** 2) for i in range(-n, n + 1)])
    k /= k.sum()
    a = np.pad(a, [(n, n)] + [(0, 0)] * (a.ndim - 1), mode="edge")
    a = sum(k[i] * a[i:a.shape[0] - 2 * n + i] for i in range(2 * n + 1))
    a = np.pad(a, [(0, 0), (n, n)] + [(0, 0)] * (a.ndim - 2), mode="edge")
    return sum(k[i] * a[:, i:a.shape[1] - 2 * n + i] for i in range(2 * n + 1))


def _tones(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float64) / 255
    y = 0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]
    return np.stack([y, 0.9 * (c[..., 0] - y), 0.9 * (c[..., 2] - y)], -1)


def _lines(tone: np.ndarray) -> np.ndarray:
    best, bins = np.zeros(tone.shape[:2]), np.zeros((*tone.shape[:2], BINS))
    for c in range(3):
        gy, gx = np.gradient(_blur(tone[..., c], 0.8))
        size = np.sqrt(gx * gx + gy * gy)
        won = size > best
        best = np.where(won, size, best)
        made = []
        for k in range(BINS):
            along = gx * math.cos(k * math.pi / BINS) + gy * math.sin(k * math.pi / BINS)
            made.append(np.maximum(0, 2 * along * along / (size * size + 1e-12) - 1) ** 3 * size)
        bins = np.where(won[..., None], np.stack(made, -1), bins)
    return _blur(bins / (_blur(best[..., None], 5.0)[..., 0] + 0.012)[..., None], 1.2)


def squared(image: bytes) -> Image.Image:
    with Image.open(io.BytesIO(image)) as opened:
        rgba = opened.convert("RGBA")
    side = max(rgba.size)
    out = Image.new("RGB", (side, side), "white")
    out.paste(rgba, ((side - rgba.width) // 2, (side - rgba.height) // 2), rgba.getchannel("A"))
    return out


class _Photo:
    def __init__(self, square: Image.Image, side: int) -> None:
        self.side = side
        self.tone = _tones(np.asarray(square.resize((side, side), Image.Resampling.BOX if square.width > 2 * side else Image.Resampling.LANCZOS)))
        self.back = self._back()
        apart = (self.tone - self.back) ** 2
        self.apart = np.sqrt(apart[..., 0] + 6.0 * apart[..., 1] + 6.0 * apart[..., 2])
        self.box = self._box()
        self.lined = _lines(self.tone)
        self.power = np.fft.rfft2(np.pad(self.lined, ((0, side), (0, side), (0, 0))), axes=(0, 1))

    def _back(self) -> np.ndarray:
        n = self.side
        rim = max(2, n // 21)
        left, right = np.median(self.tone[:, :rim], axis=1), np.median(self.tone[:, -rim:], axis=1)
        across = np.linspace(0, 1, n)[None, :, None]
        return _blur(left[:, None] * (1 - across) + right[:, None] * across, n / 16)

    def _box(self) -> tuple[float, float, float, float]:
        n = self.side
        gy, gx = np.gradient(_blur(self.tone[..., 0], 0.8))
        away = np.abs(self.tone - self.back)
        shade = (np.maximum(away[..., 1], away[..., 2]) < 0.02) & (gx * gx + gy * gy < 0.0004) & (self.tone[..., 0] < self.back[..., 0])
        for least in (0.10, 0.06, 0.035):
            mask = (self.apart > least) & ~shade
            mask[:2], mask[-2:], mask[:, :2], mask[:, -2:] = False, False, False, False
            if mask.sum() > 0.007 * n * n:
                ys, xs = np.nonzero(mask)
                x0, x1, y0, y1 = np.percentile(xs, 0.5), np.percentile(xs, 99.5) + 1, np.percentile(ys, 0.5), np.percentile(ys, 99.5) + 1
                if max(y1 - y0, x1 - x0) > 0.25 * n:
                    return float(x0), float(y0), float(x1), float(y1)
        return 0.1 * n, 0.1 * n, 0.9 * n, 0.9 * n

    @property
    def base(self) -> float:
        x0, y0, x1, y1 = self.box
        return max(x1 - x0, y1 - y0)


def _keyed(tile: Image.Image, key: tuple[int, int, int]) -> Image.Image:
    data = np.asarray(tile.convert("RGB")).astype(np.int32)
    solid = np.clip((np.abs(data - np.array(key)).max(-1) - 6) * 255 // 30, 0, 255)
    return Image.fromarray(np.dstack([data, solid]).astype(np.uint8), "RGBA")


def _outline(rgba: Image.Image) -> tuple[int, int, int, int] | None:
    return rgba.getchannel("A").point(lambda v: 255 if v > 100 else 0).getbbox()


def _rated(photo: _Photo, rgba: Image.Image, scales: Sequence[float]) -> tuple[float, tuple[float, float, float]]:
    n, (x0, y0, x1, y1), box = photo.side, photo.box, _outline(rgba)
    best = (-9.0, (0.5, 0.5, 0.8))
    if box is None:
        return best
    crop = rgba.crop(box)
    for scale in scales:
        k = photo.base * scale / max(crop.size)
        w, h = max(4, round(crop.width * k)), max(4, round(crop.height * k))
        if max(w, h) > n + 24:
            continue
        data = np.asarray(crop.resize((w, h), Image.Resampling.BOX if k < 0.6 else Image.Resampling.BILINEAR))
        cover, rgb = np.zeros((h + 8, w + 8)), np.zeros((h + 8, w + 8, 3), np.uint8)
        cover[4:-4, 4:-4], rgb[4:-4, 4:-4] = data[..., 3] / 255.0, data[..., :3]
        tone = _tones(rgb) * cover[..., None] + photo.back[n // 2, n // 2] * (1 - cover[..., None])
        ours = _lines(tone)
        full = np.zeros((2 * n, 2 * n, BINS))
        full[:h + 8, :w + 8] = ours
        cross = np.fft.irfft2((photo.power * np.conj(np.fft.rfft2(full, axes=(0, 1)))).sum(-1), s=(2 * n, 2 * n))
        cy, cx, reach = (y0 + y1) / 2 - h / 2 - 4, (x0 + x1) / 2 - w / 2 - 4, 0.16 * photo.base
        ys, xs = np.arange(math.floor(cy - reach), math.ceil(cy + reach) + 1), np.arange(math.floor(cx - reach), math.ceil(cx + reach) + 1)
        window = cross[np.ix_(ys % (2 * n), xs % (2 * n))]
        at = np.unravel_index(int(np.argmax(window)), window.shape)
        y, x = int(ys[at[0]]), int(xs[at[1]])
        ya, yb, xa, xb = max(0, y), min(n, y + h + 8), max(0, x), min(n, x + w + 8)
        if yb - ya < 8 or xb - xa < 8:
            continue
        part, mine, inside = photo.lined[ya:yb, xa:xb], ours[ya - y:yb - y, xa - x:xb - x], cover[ya - y:yb - y, xa - x:xb - x]
        near = float((part * mine).sum()) / (math.sqrt(float((part * part).sum()) * float((ours * ours).sum())) + 1e-6)
        core = np.where(inside > 0.5, inside, 0.0)[..., None]
        weight, total = _blur(core, 2.5) + 1e-3, float(core.sum()) + 1e-6
        a, b = _blur(photo.tone[ya:yb, xa:xb] * core, 2.5) / weight, _blur(tone[ya - y:yb - y, xa - x:xb - x] * core, 2.5) / weight
        k3 = np.array([0.6, 2.0, 2.0])
        da, db = (a - (a * core).sum((0, 1)) / total) * k3, (b - (b * core).sum((0, 1)) / total) * k3
        colour = float((da * db * core).sum()) / math.sqrt(float((da * da * core).sum()) * float((db * db * core).sum()) + 1e-6)
        seen, whole = np.clip((photo.apart[ya:yb, xa:xb] - 0.03) / 0.05, 0, 1), float(np.clip((photo.apart - 0.06) / 0.05, 0, 1).sum())
        held = float((seen * inside).sum())
        missed = max(0.0, 1 - held / whole) if whole > 0.003 * n * n else 0.0
        value = near + 0.25 * colour + 0.25 * held / (float(inside.sum()) + 1e-6) - 0.15 * missed
        if value > best[0]:
            best = (value, ((x + 4 + w / 2) / n, (y + 4 + h / 2) / n, max(w, h) / n))
    return best


def _axes(az: float, el: float, roll: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, e, r = math.radians(az), math.radians(el), math.radians(roll)
    z = np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])
    x = np.array([math.cos(a), 0.0, -math.sin(a)])
    y = np.array([z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]])
    return x * math.cos(r) + y * math.sin(r), y * math.cos(r) - x * math.sin(r), z


def _dot(one: np.ndarray, other: np.ndarray) -> float:
    return float(one[0] * other[0] + one[1] * other[1] + one[2] * other[2])


def orbit(cam: Cam, az: float, el: float) -> Cam:
    frame = _axes(cam.az, cam.el, cam.roll)
    _, up, toward = (sum(axis[k] * frame[k] for k in range(3)) for axis in _axes(az, el))
    el_w = math.degrees(math.asin(max(-1.0, min(1.0, float(toward[1])))))
    az_w = math.degrees(math.atan2(float(toward[0]), float(toward[2])))
    right, over, _ = _axes(az_w, el_w)
    return Cam(round(az_w, 3), round(el_w, 3), round(math.degrees(math.atan2(-_dot(up, right), _dot(up, over))), 3))


def _turned(tile: Image.Image, roll: float, fill: tuple[int, int, int]) -> Image.Image:
    return tile.rotate(-roll, Image.Resampling.BICUBIC, fillcolor=fill) if abs(roll) > 0.05 else tile


def _hex(colour: Sequence[int]) -> str:
    return "%02x%02x%02x" % tuple(int(v) for v in colour)


def goal(image: bytes) -> str:
    with Image.open(io.BytesIO(image)) as opened:
        rgba = opened.convert("RGBA")
    white = Image.new("RGB", rgba.size, "white")
    white.paste(rgba, mask=rgba.getchannel("A"))
    f, sixth = np.float32, np.float32(1) / np.float32(6)
    rgb = np.asarray(ImageOps.pad(white, (96, 96), method=Image.Resampling.LANCZOS, color="white")).astype(f) * (f(1) / f(255))
    back = np.zeros((96, 3), f)
    for x in range(3):
        back = back + (rgb[:, x] + rgb[:, 95 - x]) * sixth
    d = rgb - back[:, None]
    size = np.sqrt((d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1]) + d[..., 2] * d[..., 2]) + f(0.8) * (d.max(-1) - d.min(-1))
    mask = np.clip((size - f(0.11)) * f(6), f(0), f(1))
    ys, xs = np.nonzero(size[1:95, 1:95] > f(0.325))
    x0, y0, x1, y1 = (int(xs.min()) + 1, int(ys.min()) + 1, int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else (0, 0, 0, 0)
    if max(x1 - x0, y1 - y0) < 30:
        x0, y0, x1, y1 = 4, 4, 91, 91
    wide, cells = f(max(x1 - x0, y1 - y0)), np.arange(36, dtype=f)[:, None] + (np.arange(3, dtype=f) + f(0.5)) / f(3) - f(18)
    us, vs = (_nearest(f(middle) + cells * (wide + f(1)) / f(33)) for middle in ((x0 + x1) / 2, (y0 + y1) / 2))
    color, cover = np.zeros((36, 36, 3), f), np.zeros((36, 36), f)
    for j in range(3):
        for i in range(3):
            v, u = np.meshgrid(vs[:, j], us[:, i], indexing="ij")
            inside = (u >= 0) & (u < 96) & (v >= 0) & (v < 96)
            part = np.where(inside, mask[np.clip(v, 0, 95), np.clip(u, 0, 95)], f(0))
            color, cover = color + rgb[np.clip(v, 0, 95), np.clip(u, 0, 95)] * part[..., None], cover + part
    color = np.where((cover > f(0.001))[..., None], color * (f(1) / np.maximum(cover, f(0.001)))[..., None], color)
    table = np.concatenate([color, (cover / f(9))[..., None]], -1).reshape(-1, 4).astype("<f4")
    some = (table != 0).any(1)
    raw = np.packbits(some, bitorder="little").tobytes() + b"\0\0" + table[some].tobytes()
    return base64.b64encode(raw + b"\0" * (-len(raw) % 3)).decode("ascii")


def _nearest(values: np.ndarray) -> np.ndarray:
    return (np.sign(values) * np.floor(np.abs(values) + np.float32(0.5))).astype(int)


def _png(image: Image.Image) -> bytes:
    raw = io.BytesIO()
    image.save(raw, "PNG")
    return raw.getvalue()


class Sight:
    def __init__(self, image: bytes, paint: Paint) -> None:
        self.square, self.paint = squared(image), paint
        self.small, self.large = _Photo(self.square, SMALL), _Photo(self.square, LARGE)
        tiny = np.asarray(self.square.resize((64, 64), Image.Resampling.BOX)).astype(int)
        self.back = tuple(int(v) for v in np.median(np.concatenate([tiny[[0, 1, -2, -1]].reshape(-1, 3), tiny[:, [0, 1, -2, -1]].reshape(-1, 3)]), axis=0))
        self.key = max(KEYS, key=lambda one: float(np.percentile(np.abs(tiny.reshape(-1, 3) - np.array(one)).sum(1), 3)))
        self.goal = goal(image)

    def tiles(self, source: str, cams: Sequence[Cam], size: int, back: Sequence[int]) -> list[Image.Image]:
        out: dict[int, Image.Image] = {}
        for distance in dict.fromkeys(cam.distance for cam in cams):
            places = [k for k, cam in enumerate(cams) if cam.distance == distance]
            fov = math.degrees(2 * math.asin(1 / distance) * 1.02)
            for start in range(0, len(places), MOST_VIEWS):
                some = places[start:start + MOST_VIEWS]
                options = RenderOptions(thetas=tuple(round(cams[k].az % 360, 3) for k in some), phis=tuple(round(0.0 - cams[k].el, 3) for k in some), img_size=size,
                                        cam_radius=round(distance, 4), cam_fov_deg=round(fov, 4), gap=0, bg_color=_hex(back), lighting="neutral")
                sheet = Image.open(io.BytesIO(self.paint(source, options))).convert("RGB")
                wide = math.ceil(math.sqrt(len(some)))
                for at, k in enumerate(some):
                    x, y = at % wide * size, at // wide * size
                    out[k] = _turned(sheet.crop((x, y, x + size, y + size)), cams[k].roll, tuple(back))
        return [out[k] for k in range(len(cams))]

    def _best(self, photo: _Photo, source: str, cams: Sequence[Cam], scales: Sequence[float], size: int, rolls: Sequence[float] = (0.0,)) -> list[Found]:
        out = []
        for cam, tile in zip(cams, self.tiles(source, cams, size, self.key), strict=True):
            for roll in rolls:
                value, (x, y, side) = _rated(photo, _keyed(_turned(tile, roll, self.key), self.key), scales)
                out.append(Found(replace(cam, roll=cam.roll + roll), value, x, y, side))
        return sorted(out, key=lambda one: -one.score)

    def find(self, source: str) -> Found:
        wide = self._best(self.small, source, [Cam(az, el) for el in COARSE_HEIGHTS for az in COARSE_TURNS], (0.88, 1.0, 1.13), 144)
        seeds = [wide[0]]
        for one in wide[1:]:
            if max(abs(one.cam.az - seeds[0].cam.az), abs(one.cam.el - seeds[0].cam.el)) >= 20:
                seeds.append(one)
                break
        near = [Cam(seed.cam.az + a, seed.cam.el + e) for seed in seeds for a in (-6, 0, 6) for e in (-6, 0, 6)]
        head = self._best(self.large, source, near, (0.88, 0.94, 1.0, 1.07, 1.14), 256)[0]
        scales = tuple(head.side * LARGE / self.large.base * k for k in (0.96, 1.0, 1.04))
        far = [replace(head.cam, distance=distance) for distance in (2.4, 7.0)]
        head = max([head, *self._best(self.large, source, far, scales, 256)], key=lambda one: one.score)
        near = [replace(head.cam, az=head.cam.az + a, el=head.cam.el + e) for a in (-3, 0, 3) for e in (-3, 0, 3)]
        return max([head, *self._best(self.large, source, near, scales, 256, (-3.0, 0.0, 3.0))], key=lambda one: one.score)

    def pair(self, source: str, found: Found, side: int = 768) -> tuple[list[bytes], bool]:
        x0, y0, x1, y1 = (v / LARGE for v in self.large.box)
        half = found.side / 2
        reach = max(x1, found.x + half) - min(x0, found.x - half), max(y1, found.y + half) - min(y0, found.y - half)
        wide = min(1.25, max(x1 - x0, y1 - y0, 0.92 * max(reach)) * 1.12)
        left, top, n = (x0 + x1 - wide) / 2, (y0 + y1 - wide) / 2, self.square.width
        photo = self.square.transform((side, side), Image.Transform.EXTENT, (left * n, top * n, (left + wide) * n, (top + wide) * n), Image.Resampling.BICUBIC, fillcolor=self.back)
        mask, plain = (self.tiles(source, [found.cam], 1024, back)[0] for back in (self.key, self.back))
        box = _outline(_keyed(mask, self.key)) or (0, 0, 1024, 1024)
        k = found.side / max(box[2] - box[0], box[3] - box[1])
        ox, oy = found.x - (box[0] + box[2]) / 2 * k, found.y - (box[1] + box[3]) / 2 * k
        ours = plain.transform((side, side), Image.Transform.EXTENT, ((left - ox) / k, (top - oy) / k, (left + wide - ox) / k, (top + wide - oy) / k), Image.Resampling.BICUBIC, fillcolor=self.back)
        tall = y1 - y0 >= x1 - x0
        return [_beside(photo, ours), *_halves(photo, ours, tall)], tall

    def ring(self, source: str, found: Found, size: int = 320) -> Image.Image:
        az = found.cam.az
        cams = [Cam(0, 0), Cam(az - 67, 12), Cam(az + 105, -26), Cam(az + 166, 24), Cam(az - 24, 67), Cam(24, 15)]
        out, font = Image.new("RGB", (3 * size + 8, 2 * size + 4), EDGE), ImageFont.load_default(size=16)
        for at, (tile, name) in enumerate(zip(self.tiles(source, cams, 512, GREY), RING, strict=True)):
            shown = ImageOps.pad(_cut(tile), (size, size), method=Image.Resampling.LANCZOS, color=GREY)
            ImageDraw.Draw(shown).text((6, 4), name, fill="white", font=font)
            out.paste(shown, (at % 3 * (size + 4), at // 3 * (size + 4)))
        return out

    def judge(self, source: str) -> Cam | None:
        asked = (source.replace(EXPORT, "function __whole404(THREE) {\n", 1) + "\n" + CAMERA_JS + "\n" + EXPORT
                 + f"  return __plate404(THREE, __camera404(__probes404(THREE, __whole404(THREE)), __goal404('{self.goal}')));\n}}\n")
        try:
            plate = np.asarray(Image.open(io.BytesIO(self.paint(asked, PLATE))).convert("RGB"))
        except RenderRejected:
            return None
        if plate.shape != (PLATE.img_size, PLATE.img_size, 3):
            return None
        bits = (plate[8::16, 8::16][::-1] > 127).reshape(-1)[:160]
        words = np.frombuffer(np.packbits(bits, bitorder="little").tobytes(), "<u4")
        total = 7
        for word in words[:4]:
            total = (total * 31 + int(word)) % 2 ** 32
        if total != int(words[4]):
            return None
        az, el, roll, distance = (float(v) for v in words[:4].view("<f4"))
        return Cam(az, el, roll, distance)

    def shown(self, source: str, cam: Cam) -> Shown:
        best = self.tiles(source, [cam], 360, GREY)[0]
        six = self.tiles(source, [Cam(0.0, 0.0), *(orbit(cam, az, el) for az, el in SIX)], 360, GREY)
        corner = Image.open(io.BytesIO(self.paint(source, CORNER))).convert("RGB")
        return Shown(_cut(best), tuple(_cut(tile) for tile in (*six, corner)))

    def middle(self, size: int) -> Image.Image:
        return self.square.resize((size, size), Image.Resampling.LANCZOS)

    def alone(self, one: Shown) -> bytes:
        return _page([_grid(one, 97, 2), _fitted(one.best, 196), self.middle(196)], 2)

    def duel(self, left: Shown, right: Shown, large: int, small: int, gap: int) -> bytes:
        return _page([_grid(left, small, gap), _fitted(left.best, large), self.middle(large), _fitted(right.best, large), _grid(right, small, gap)], gap)


def _cut(tile: Image.Image) -> Image.Image:
    box = Image.fromarray((np.abs(np.asarray(tile).astype(np.int32) - 128).max(-1) > 9).astype(np.uint8) * 255).getbbox()
    return tile.crop(box) if box else tile


def _fitted(tile: Image.Image, size: int) -> Image.Image:
    return ImageOps.pad(tile, (size, size), method=Image.Resampling.LANCZOS, color=GREY)


def _grid(one: Shown, small: int, gap: int) -> Image.Image:
    out = Image.new("RGB", (3 * small + 2 * gap, 2 * small + gap), EDGE)
    for at, tile in enumerate(one.six):
        out.paste(_fitted(tile, small), (at % 3 * (small + gap), at // 3 * (small + gap)))
    return out


def _page(parts: Sequence[Image.Image], gap: int) -> bytes:
    page = Image.new("RGB", (sum(part.width for part in parts) + gap * (len(parts) + 1), max(part.height for part in parts) + 2 * gap), EDGE)
    at = gap
    for part in parts:
        page.paste(part, (at, gap))
        at += part.width + gap
    return _png(page)


def _beside(one: Image.Image, other: Image.Image, gap: int = 8) -> bytes:
    out = Image.new("RGB", (one.width + other.width + gap, one.height), RED)
    out.paste(one, (0, 0))
    out.paste(other, (one.width + gap, 0))
    raw = io.BytesIO()
    out.save(raw, "JPEG", quality=90, subsampling=0)
    return raw.getvalue()


def _halves(photo: Image.Image, ours: Image.Image, tall: bool) -> list[bytes]:
    n, part = photo.width, round(photo.width * 0.56)
    size = (round(n * 1.25), round(part * 1.25)) if tall else (round(part * 1.25), round(n * 1.25))
    boxes = [(0, a, n, a + part) if tall else (a, 0, a + part, n) for a in (0, n - part)]
    return [_beside(*(one.resize(size, Image.Resampling.BICUBIC, box=box) for one in (photo, ours))) for box in boxes]
