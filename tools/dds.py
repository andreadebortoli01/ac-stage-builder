"""Write uncompressed 32-bit BGRA DDS with full mip chain from an RGBA numpy array (H,W,4 uint8)."""
import math, struct
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image


def _mips(img):
    out = [img]
    im = Image.fromarray(img, 'RGBA')
    w, h = im.size
    while w > 1 or h > 1:
        w, h = max(1, w // 2), max(1, h // 2)
        im = im.resize((w, h), Image.BOX)
        out.append(np.asarray(im))
    return out


def encode_raw(rgba, alpha_coverage=None):
    rgba = np.ascontiguousarray(rgba, dtype=np.uint8)
    if rgba.shape[2] == 3:
        rgba = np.concatenate([rgba, np.full(rgba.shape[:2] + (1,), 255, np.uint8)], 2)
    h, w = rgba.shape[:2]
    mips = _mips(rgba)
    if alpha_coverage is not None:  # keep foliage from thinning out in the distance
        ref = (rgba[..., 3] > alpha_coverage * 255).mean()
        fixed = []
        for m in mips:
            m = m.copy(); a = m[..., 3].astype(np.float32)
            if ref > 0 and a.size > 4:
                lo, hi = 0.0, 4.0
                for _ in range(12):
                    s = (lo + hi) / 2
                    if ((a * s) > alpha_coverage * 255).mean() < ref: lo = s
                    else: hi = s
                m[..., 3] = np.clip(a * max(hi, 1.0), 0, 255).astype(np.uint8)   # never thin out a level
            fixed.append(m)
        mips = fixed
    hdr = struct.pack('<4sIIIIIII', b'DDS ', 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x8, h, w, w * 4, 0, len(mips))
    hdr += b'\0' * 44
    hdr += struct.pack('<IIIIIIII', 32, 0x41, 0, 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)
    hdr += struct.pack('<IIIII', 0x1000 | 0x8 | 0x400000, 0, 0, 0, 0)
    body = b''.join(m[..., [2, 1, 0, 3]].tobytes() for m in mips)
    return hdr + body


def solid(rgb, a=255, size=4):
    img = np.zeros((size, size, 4), np.uint8); img[..., :3] = rgb; img[..., 3] = a
    return encode_bc3(img)


# ------------------------------------------------------------------ BC3 / DXT5 (what Kunos uses for alpha textures)
def _bc3_level(img, alpha=True):
    h, w = img.shape[:2]
    H4, W4 = (h + 3) // 4 * 4, (w + 3) // 4 * 4
    if (H4, W4) != (h, w):
        img = np.pad(img, ((0, H4 - h), (0, W4 - w), (0, 0)), mode='edge')
    b = img.reshape(H4 // 4, 4, W4 // 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 4); K = 8192      # small pieces stay in the processor cache
    if len(b) <= K: return _bc3_blocks(b, alpha)
    with ThreadPoolExecutor(3) as ex: return b''.join(ex.map(lambda k: _bc3_blocks(b[k:k + K], alpha), range(0, len(b), K)))


def _bc3_blocks(b, alpha=True):
    b = b.astype(np.int32); n = len(b)
    # ---- alpha block (BC1 has none)
    a = b[:, :, 3] if alpha else np.full((n, 16), 255, np.int32)
    a0 = a.max(1); a1 = a.min(1)
    rng_ = np.maximum(a0 - a1, 1)
    t = np.rint((a0[:, None] - a) * 7.0 / rng_[:, None]).astype(np.int64)
    aidx = np.where(t == 0, 0, np.where(t == 7, 1, t + 1))
    aidx[a0 == a1] = 0
    abits = np.zeros(n, np.uint64)
    for k in range(16): abits |= (aidx[:, k].astype(np.uint64) << np.uint64(3 * k))
    ablk = np.zeros((n, 8), np.uint8)
    ablk[:, 0] = a0; ablk[:, 1] = a1
    for k in range(6): ablk[:, 2 + k] = ((abits >> np.uint64(8 * k)) & np.uint64(0xFF)).astype(np.uint8)
    # ---- colour block (bounding box endpoints, 4-colour mode)
    c = b[:, :, :3]
    mx = c.max(1); mn = c.min(1)
    def to565(v): return ((v[:, 0] >> 3) << 11) | ((v[:, 1] >> 2) << 5) | (v[:, 2] >> 3)
    def from565(u): return np.stack([((u >> 11) & 31) * 255 // 31, ((u >> 5) & 63) * 255 // 63, (u & 31) * 255 // 31], 1)
    c0 = to565(mx); c1 = to565(mn)
    swap = c0 < c1
    c0, c1 = np.where(swap, c1, c0), np.where(swap, c0, c1)
    e0 = from565(c0).astype(np.float64); e1 = from565(c1).astype(np.float64)
    d = e0 - e1; dd = np.maximum((d * d).sum(1), 1e-9)
    tt = ((c - e1[:, None, :]) * d[:, None, :]).sum(2) / dd[:, None]
    cidx = np.where(tt >= 5 / 6, 0, np.where(tt < 1 / 6, 1, np.where(tt >= 0.5, 2, 3)))
    cidx[c0 == c1] = 0
    cbits = np.zeros(n, np.uint32)
    for k in range(16): cbits |= (cidx[:, k].astype(np.uint32) << np.uint32(2 * k))
    cblk = np.zeros((n, 8), np.uint8)
    cblk[:, 0] = c0 & 0xFF; cblk[:, 1] = c0 >> 8; cblk[:, 2] = c1 & 0xFF; cblk[:, 3] = c1 >> 8
    for k in range(4): cblk[:, 4 + k] = (cbits >> np.uint32(8 * k)) & 0xFF
    return np.concatenate([ablk, cblk], 1).tobytes() if alpha else cblk.tobytes()


def encode_bc3(rgba, alpha_coverage=None, tiles=None):
    rgba = np.ascontiguousarray(rgba, dtype=np.uint8)
    if rgba.shape[2] == 3:
        rgba = np.concatenate([rgba, np.full(rgba.shape[:2] + (1,), 255, np.uint8)], 2)
    h, w = rgba.shape[:2]
    mips = _mips(rgba)
    if alpha_coverage is not None and tiles:       # every picture of an atlas keeps its own density (tiles: u0, v0, u1, v1)
        fixed = [mips[0]]
        for m in mips[1:]:
            m = m.copy(); mh, mw = m.shape[:2]
            for u0, v0, u1, v1 in tiles:
                q = m[int(v0 * mh):max(int(math.ceil(v1 * mh)), int(v0 * mh) + 1), int(u0 * mw):max(int(math.ceil(u1 * mw)), int(u0 * mw) + 1), 3]; f = rgba[int(v0 * h):int(v1 * h), int(u0 * w):int(u1 * w), 3]
                if q.size < 6: continue
                ref = (f[::2, ::2] > alpha_coverage * 255).mean(); t = float(np.quantile(q, 1 - ref)); q[...] = np.clip(q * min(max(alpha_coverage * 255 / max(t, 1.0), 1.0), 4.0), 0, 255).astype(np.uint8)
            fixed.append(m)
        mips = fixed
    elif alpha_coverage is not None:
        ref = (rgba[..., 3] > alpha_coverage * 255).mean(); fixed = []
        for m in mips:
            m = m.copy(); a = m[..., 3].astype(np.float32)
            if ref > 0 and a.size > 4:
                lo, hi = 0.0, 4.0
                for _ in range(12):
                    s = (lo + hi) / 2
                    if ((a * s) > alpha_coverage * 255).mean() < ref: lo = s
                    else: hi = s
                m[..., 3] = np.clip(a * max(hi, 1.0), 0, 255).astype(np.uint8)   # never thin out a level
            fixed.append(m)
        mips = fixed
    lin = max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 16
    hdr = struct.pack('<4sIIIIIII', b'DDS ', 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000, h, w, lin, 0, len(mips))
    hdr += b'\0' * 44
    hdr += struct.pack('<II4sIIIII', 32, 0x4, b'DXT5', 0, 0, 0, 0, 0)
    hdr += struct.pack('<IIIII', 0x1000 | 0x8 | 0x400000, 0, 0, 0, 0)
    return hdr + b''.join(_bc3_level(m) for m in mips)


def encode_bc1(rgb):
    """BC1 / DXT1: the same colours as BC3 in half the space, for pictures without alpha"""
    rgb = np.ascontiguousarray(rgb[..., :3], dtype=np.uint8); h, w = rgb.shape[:2]; mips = _mips(np.concatenate([rgb, np.full((h, w, 1), 255, np.uint8)], 2))
    hdr = struct.pack('<4sIIIIIII', b'DDS ', 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000, h, w, max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * 8, 0, len(mips)) + b'\0' * 44
    hdr += struct.pack('<II4sIIIII', 32, 0x4, b'DXT1', 0, 0, 0, 0, 0) + struct.pack('<IIIII', 0x1000 | 0x8 | 0x400000, 0, 0, 0, 0)
    return hdr + b''.join(_bc3_level(m, False) for m in mips)


def encode(rgba, alpha_coverage=None, tiles=None):
    """default: DXT5 like Kunos content (AC did not honour alpha of uncompressed 32-bit DDS)"""
    return encode_bc3(rgba, alpha_coverage, tiles)
