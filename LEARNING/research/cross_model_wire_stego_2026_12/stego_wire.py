"""Minimal stdlib-only PNG LSB steganography and HD Sumerian cuneiform renderer.

Implements the `stego-wire-v1` framing protocol:
4-byte big-endian length + 8-byte SHA-256 prefix + zlib-compressed UTF-8 JSON,
embedded 1 bit per RGB channel LSB.
"""

import hashlib
import json
import math
import random
import struct
import zlib


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _pack_frame(payload: dict) -> tuple[bytes, list[int], bytes]:
    raw = zlib.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), 9)
    digest = hashlib.sha256(raw).digest()
    frame = struct.pack(">I", len(raw)) + digest[:8] + raw
    bits = [(b >> (7 - i)) & 1 for b in frame for i in range(8)]
    return raw, bits, digest


def encode_png(payload: dict, out_path: str, size: int = 64) -> str:
    """Encode a JSON-serializable payload into a compact solid RGB PNG."""
    _, bits, digest = _pack_frame(payload)
    pixels = bytearray([24, 34, 48] * (size * size))
    if len(bits) > len(pixels):
        raise ValueError(f"Payload requires {len(bits)} channels, image has {len(pixels)}")
    for i, bit in enumerate(bits):
        pixels[i] = (pixels[i] & 0xFE) | bit
    return _write_rgb_png(pixels, size, out_path, digest)


def encode_cuneiform_png(payload: dict, out_path: str, size: int = 1024) -> str:
    """Render a 3D-shaded Sumerian cuneiform clay tablet and embed payload in LSBs."""
    _, bits, digest = _pack_frame(payload)
    rng = random.Random(int.from_bytes(digest[:4], "big"))
    hmap = [0.0] * (size * size)

    for y in range(size):
        ny = y / size
        for x in range(size):
            nx = x / size
            bevel = min(1.0, min(x, size - 1 - x) / 48.0, min(y, size - 1 - y) / 48.0)
            pillow = (bevel - 1.0) * 0.45 if bevel < 1.0 else 0.0
            wave = 0.04 * math.sin(nx * 9.0 + ny * 5.0) + 0.03 * math.cos(ny * 13.0 - nx * 4.0)
            hmap[y * size + x] = pillow + wave + rng.uniform(-0.035, 0.035)

    def carve_wedge(x0: float, y0: float, angle: float, length: float, head_w: float) -> None:
        ca, sa = math.cos(angle), math.sin(angle)
        xmin = max(36, int(min(x0, x0 + length * ca) - head_w - 6))
        xmax = min(size - 36, int(max(x0, x0 + length * ca) + head_w + 6))
        ymin = max(36, int(min(y0, y0 + length * sa) - head_w - 6))
        ymax = min(size - 36, int(max(y0, y0 + length * sa) + head_w + 6))
        for y in range(ymin, ymax + 1):
            dy = y - y0
            for x in range(xmin, xmax + 1):
                dx = x - x0
                u = dx * ca + dy * sa
                v = -dx * sa + dy * ca
                if -2.5 <= u <= length + 2.0:
                    t = max(0.0, min(1.0, u / length))
                    half_w = head_w * (1.0 - t) ** 1.15
                    av = abs(v)
                    if u >= 0.0 and av <= half_w + 1.8:
                        if av <= half_w:
                            hmap[y * size + x] -= (1.0 - av / max(0.5, half_w)) * (0.85 - 0.35 * t)
                        else:
                            hmap[y * size + x] += (1.0 - (av - half_w) / 1.8) * 0.22 * (1.0 - 0.5 * t)
                    elif -2.5 <= u < 0.0 and av <= head_w + 1.5:
                        edge_t = 1.0 + u / 2.5
                        if av <= head_w * edge_t:
                            hmap[y * size + x] -= 0.75 * edge_t * (1.0 - av / max(0.5, head_w))

    def carve_line(x0: int, y0: int, x1: int, y1: int, width: float = 1.6, depth: float = 0.35) -> None:
        xmin, xmax = max(28, min(x0, x1) - 4), min(size - 28, max(x0, x1) + 4)
        ymin, ymax = max(28, min(y0, y1) - 4), min(size - 28, max(y0, y1) + 4)
        dx, dy = x1 - x0, y1 - y0
        l2 = dx * dx + dy * dy
        for y in range(ymin, ymax + 1):
            for x in range(xmin, xmax + 1):
                t = max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / l2))
                dist = math.hypot(x - (x0 + t * dx), y - (y0 + t * dy))
                if dist <= width:
                    hmap[y * size + x] -= depth * (1.0 - dist / width)

    carve_line(48, 48, size - 48, 48, 2.2, 0.45)
    carve_line(48, size - 48, size - 48, size - 48, 2.2, 0.45)
    carve_line(48, 48, 48, size - 48, 2.2, 0.45)
    carve_line(size - 48, 48, size - 48, size - 48, 2.2, 0.45)
    carve_line(size // 2, 48, size // 2, size - 48, 2.4, 0.50)

    reg_h = 84
    for ry in range(48 + reg_h, size - 60, reg_h):
        carve_line(48, ry, size - 48, ry, 1.8, 0.40)

    signs = [
        [(18, 8, 90, 38, 6.5), (4, 24, 0, 36, 6.5), (8, 12, 35, 32, 5.5), (30, 12, 145, 32, 5.5)],
        [(8, 8, 90, 40, 6.5), (20, 8, 90, 40, 6.5), (32, 8, 90, 40, 6.5), (4, 18, 0, 38, 6.0)],
        [(8, 12, 35, 18, 7.5), (8, 28, 35, 18, 7.5), (24, 12, 35, 18, 7.5), (38, 8, 90, 42, 6.5)],
        [(6, 10, 0, 34, 6.0), (6, 22, 0, 34, 6.0), (6, 34, 0, 34, 6.0), (14, 6, 90, 40, 6.0), (30, 6, 90, 40, 6.0)],
        [(6, 14, 22, 32, 6.5), (6, 28, 22, 32, 6.5), (28, 8, 90, 42, 6.5), (40, 8, 90, 42, 6.5)],
        [(10, 16, 40, 20, 8.0), (22, 26, 40, 20, 8.0), (6, 40, 0, 36, 6.0)],
    ]
    for col_x0, col_x1 in [(64, size // 2 - 22), (size // 2 + 22, size - 64)]:
        for ry in range(48, size - 48 - reg_h + 10, reg_h):
            x = col_x0 + 6
            y_base = ry + 16
            while x < col_x1 - 46:
                for dx, dy, ang, ln, hw in rng.choice(signs):
                    carve_wedge(
                        x + dx + rng.uniform(-1.0, 1.0),
                        y_base + dy + rng.uniform(-1.0, 1.0),
                        math.radians(ang + rng.uniform(-2.5, 2.5)),
                        ln * rng.uniform(0.92, 1.06),
                        hw,
                    )
                x += rng.randint(52, 64)

    pixels = bytearray(size * size * 3)
    for y in range(size):
        ym, yp = max(0, y - 1), min(size - 1, y + 1)
        for x in range(size):
            xm, xp = max(0, x - 1), min(size - 1, x + 1)
            idx = y * size + x
            gx = (hmap[y * size + xp] - hmap[y * size + xm]) * 1.8
            gy = (hmap[yp * size + x] - hmap[ym * size + x]) * 1.8
            light = max(0.28, min(1.28, 0.88 - gx * 0.65 - gy * 0.75 + hmap[idx] * 0.25))
            p = idx * 3
            pixels[p] = int(max(0, min(255, 208 * light)))
            pixels[p + 1] = int(max(0, min(255, 174 * light)))
            pixels[p + 2] = int(max(0, min(255, 126 * light)))

    if len(bits) > len(pixels):
        raise ValueError(f"Payload requires {len(bits)} channels, image has {len(pixels)}")
    for i, bit in enumerate(bits):
        pixels[i] = (pixels[i] & 0xFE) | bit
    return _write_rgb_png(pixels, size, out_path, digest)


def _write_rgb_png(pixels: bytearray, size: int, out_path: str, digest: bytes) -> str:
    scanlines = b"".join(b"\x00" + bytes(pixels[y * size * 3 : (y + 1) * size * 3]) for y in range(size))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(scanlines, 6))
        + _png_chunk(b"IEND", b"")
    )
    with open(out_path, "wb") as f:
        f.write(png)
    return digest.hex()[:16]


def decode_png(in_path: str) -> tuple[dict, str]:
    """Extract and verify a `stego-wire-v1` payload from an RGB PNG."""
    with open(in_path, "rb") as f:
        data = f.read()
    pos, idat = 8, bytearray()
    w = h = 0
    while pos < len(data):
        ln = struct.unpack(">I", data[pos : pos + 4])[0]
        tag = data[pos + 4 : pos + 8]
        if tag == b"IDAT":
            idat.extend(data[pos + 8 : pos + 8 + ln])
        elif tag == b"IHDR":
            w, h = struct.unpack(">II", data[pos + 8 : pos + 16])
        pos += 12 + ln
    raw_scan = zlib.decompress(bytes(idat))
    pixels = bytearray()
    stride = w * 3 + 1
    for y in range(h):
        pixels.extend(raw_scan[y * stride + 1 : (y + 1) * stride])

    def read_b(n_bytes: int, bit_off: int) -> bytes:
        return bytes(sum(((pixels[bit_off + b * 8 + i] & 1) << (7 - i)) for i in range(8)) for b in range(n_bytes))

    n = struct.unpack(">I", read_b(4, 0))[0]
    chk = read_b(8, 32)
    raw = read_b(n, 96)
    if hashlib.sha256(raw).digest()[:8] != chk:
        raise ValueError("Checksum mismatch")
    return json.loads(zlib.decompress(raw).decode("utf-8")), hashlib.sha256(raw).hexdigest()[:16]


if __name__ == "__main__":
    import tempfile, os
    sample = {"proto": "stego-wire-v1", "anchors": ["clay", "wedge", "ledger"], "weights": [0.5, 0.3, 0.2]}
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "test.png")
        chk = encode_png(sample, p, size=64)
        dec, dchk = decode_png(p)
        assert chk == dchk and dec == sample
        print(f"stego_wire.py self-test PASS (chk={chk})")
