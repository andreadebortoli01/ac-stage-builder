"""Minimal KN5 (Assetto Corsa model) reader / writer."""
import struct, mmap
import numpy as np


# ---------------------------------------------------------------- reader
class R:
    def __init__(self, b): self.b = b; self.p = 0
    def i(self): v = struct.unpack_from('<i', self.b, self.p)[0]; self.p += 4; return v
    def u8(self): v = self.b[self.p]; self.p += 1; return v
    def f(self, n=1):
        v = struct.unpack_from('<%df' % n, self.b, self.p); self.p += 4 * n
        return v if n > 1 else v[0]
    def s(self):
        n = self.i(); v = self.b[self.p:self.p + n].decode('utf8', 'replace'); self.p += n; return v
    def raw(self, n): v = self.b[self.p:self.p + n]; self.p += n; return v


def read(path, with_tex=False, with_geo=False):
    with open(path, 'rb') as f: b = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) if with_geo == 'map' else f.read()          # 'map': the vertices stay on disk until they are used (files of some GB)
    r = R(b)
    assert r.raw(6) == b'sc6969'
    ver = r.i()
    if ver > 5: r.i()
    tex = []
    for _ in range(r.i()):
        act = r.i(); name = r.s(); size = r.i(); data = r.raw(size)
        tex.append((name, data if with_tex else size))
    mats = []
    for _ in range(r.i()):
        m = {'name': r.s(), 'shader': r.s(), 'blend': r.u8(), 'at': r.u8(), 'depth': r.i(), 'props': {}, 'tex': {}}
        for _ in range(r.i()):
            n = r.s(); v = r.f(); r.f(2); r.f(3); r.f(4); m['props'][n] = v
        for _ in range(r.i()):
            n = r.s(); slot = r.i(); t = r.s(); m['tex'][n] = t
        mats.append(m)

    def node():
        cls = r.i(); name = r.s(); nch = r.i(); act = r.u8()
        n = {'cls': cls, 'name': name, 'ch': []}
        if cls == 1:
            n['m'] = np.array(r.f(16)).reshape(4, 4)
        elif cls == 2:
            n['shadow'] = r.u8(); r.u8(); r.u8()
            nv = r.i(); vo = r.p; r.p += nv * 44
            ni = r.i(); io_ = r.p; r.p += ni * 2
            n['mat'] = r.i(); n['layer'] = r.i(); n['lod_in'], n['lod_out'] = r.f(2); r.f(4); n['renderable'] = r.u8()
            n['nv'] = nv; n['ni'] = ni
            if with_geo:
                n['v'] = np.frombuffer(b, '<f4', nv * 11, vo).reshape(nv, 11); n['idx'] = np.frombuffer(b, '<u2', ni, io_)
        elif cls == 3:
            r.u8(); r.u8(); r.u8()
            for _ in range(r.i()):
                r.s(); r.f(16)
            nv = r.i(); r.raw(nv * 76); ni = r.i(); r.raw(ni * 2)
            n['mat'] = r.i(); r.i(); r.f(2); n['nv'] = nv
        for _ in range(nch): n['ch'].append(node())
        return n
    root = node()
    return {'ver': ver, 'tex': tex, 'mats': mats, 'root': root}


def walk(n, M=None, depth=0):
    M = np.eye(4) if M is None else M
    L = n.get('m', np.eye(4))
    W = L @ M  # row-vector convention (DirectX)
    yield n, W, depth
    for c in n['ch']:
        yield from walk(c, W, depth + 1)


# ---------------------------------------------------------------- writer
def _s(b, s):
    e = s.encode('utf8'); b.write(struct.pack('<i', len(e))); b.write(e)


class Material:
    def __init__(self, name, shader='ksPerPixel', props=None, tex=None, blend=0, alphatest=False, depth=0):
        self.name, self.shader = name, shader
        self.props = props or {}
        self.tex = tex or {}     # sampler -> texture name
        self.blend, self.alphatest, self.depth = blend, alphatest, depth


class Node:
    """cls 1 dummy (matrix), cls 2 mesh."""
    def __init__(self, name, children=None, matrix=None, mesh=None, active=True):
        self.name = name; self.children = children or []
        self.matrix = np.eye(4) if matrix is None else matrix
        self.mesh = mesh; self.active = active


class Mesh:
    def __init__(self, pos, nrm, uv, idx, mat, cast_shadows=True, visible=True, transparent=False, layer=0, lod_out=0.0, renderable=True):
        self.pos = np.asarray(pos, np.float32); self.nrm = np.asarray(nrm, np.float32)
        self.uv = np.asarray(uv, np.float32); self.idx = np.asarray(idx, np.uint32)
        assert len(self.pos) <= 65535, 'too many verts %d' % len(self.pos)
        self.mat = mat; self.cast_shadows = cast_shadows; self.visible = visible
        self.transparent = transparent; self.layer = layer; self.lod_out = lod_out; self.renderable = renderable


def tangents(pos, nrm, uv, idx):
    t = np.zeros_like(pos)
    tri = idx.reshape(-1, 3)
    p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
    u0, u1, u2 = uv[tri[:, 0]], uv[tri[:, 1]], uv[tri[:, 2]]
    e1, e2 = p1 - p0, p2 - p0; d1, d2 = u1 - u0, u2 - u0
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) < 1e-12, 1e-12, r)
    T = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]
    for k in range(3): np.add.at(t, tri[:, k], T)
    t = t - nrm * np.sum(t * nrm, 1, keepdims=True)
    ln = np.linalg.norm(t, axis=1, keepdims=True)
    bad = ln[:, 0] < 1e-8
    t = t / np.where(ln < 1e-8, 1, ln)
    t[bad] = (1, 0, 0)
    return t.astype(np.float32)


def write(path, textures, materials, root):
    """textures: list of (name, bytes); materials: list of Material; root: Node. Straight to the file: an open world does not fit twice in memory"""
    with open(path, 'wb', 1 << 20) as b: _write(b, textures, materials, root)


def _write(b, textures, materials, root):
    b.write(b'sc6969'); b.write(struct.pack('<i', 5))
    b.write(struct.pack('<i', len(textures)))
    for name, data in textures:
        b.write(struct.pack('<i', 1)); _s(b, name); b.write(struct.pack('<i', len(data))); b.write(data)
    b.write(struct.pack('<i', len(materials)))
    mid = {}
    for i, m in enumerate(materials):
        mid[m.name] = i
        _s(b, m.name); _s(b, m.shader)
        b.write(struct.pack('<BB', m.blend, 1 if m.alphatest else 0)); b.write(struct.pack('<i', m.depth))
        b.write(struct.pack('<i', len(m.props)))
        for k, v in m.props.items():
            _s(b, k)
            if isinstance(v, (tuple, list)):
                vv = list(v) + [0] * (4 - len(v))
                b.write(struct.pack('<f', vv[0])); b.write(struct.pack('<2f', *vv[:2]))
                b.write(struct.pack('<3f', *vv[:3])); b.write(struct.pack('<4f', *vv[:4]))
            else:
                b.write(struct.pack('<f', v)); b.write(struct.pack('<2f', v, v)); b.write(struct.pack('<3f', v, v, v)); b.write(struct.pack('<4f', v, v, v, v))
        b.write(struct.pack('<i', len(m.tex)))
        for slot, (k, t) in enumerate(m.tex.items()):
            _s(b, k); b.write(struct.pack('<i', slot)); _s(b, t)

    def wn(n):
        if n.mesh is None:
            b.write(struct.pack('<i', 1)); _s(b, n.name); b.write(struct.pack('<i', len(n.children)))
            b.write(struct.pack('<B', 1 if n.active else 0))
            b.write(np.asarray(n.matrix, '<f4').tobytes())
        else:
            m = n.mesh
            tri_ = m.idx.reshape(-1, 3)
            ar = np.linalg.norm(np.cross(m.pos[tri_[:, 1]] - m.pos[tri_[:, 0]], m.pos[tri_[:, 2]] - m.pos[tri_[:, 0]]), axis=1)
            keep_ = (ar > 1e-8) & (tri_[:, 0] != tri_[:, 1]) & (tri_[:, 1] != tri_[:, 2]) & (tri_[:, 0] != tri_[:, 2])
            if not keep_.all() and keep_.any(): m.idx = tri_[keep_].reshape(-1).astype(np.uint32)
            ln_ = np.linalg.norm(m.nrm, axis=1, keepdims=True)
            m.nrm = np.where(ln_ < 1e-6, np.array([0, 1.0, 0], np.float32), m.nrm / np.maximum(ln_, 1e-6)).astype(np.float32)
            b.write(struct.pack('<i', 2)); _s(b, n.name); b.write(struct.pack('<i', len(n.children)))
            b.write(struct.pack('<B', 1 if n.active else 0))
            b.write(struct.pack('<BBB', int(m.cast_shadows), int(m.visible), int(m.transparent)))
            tg = tangents(m.pos, m.nrm, m.uv, m.idx)
            vb = np.concatenate([m.pos, m.nrm, m.uv, tg], 1).astype('<f4')
            b.write(struct.pack('<i', len(vb))); b.write(vb.tobytes())
            b.write(struct.pack('<i', len(m.idx))); b.write(m.idx.astype('<u2').tobytes())
            b.write(struct.pack('<i', mid[m.mat])); b.write(struct.pack('<i', m.layer))
            b.write(struct.pack('<ff', 0.0, m.lod_out))
            c = (m.pos.min(0) + m.pos.max(0)) / 2; rad = float(np.linalg.norm(m.pos - c, axis=1).max()) if len(m.pos) else 0
            b.write(struct.pack('<3f', *c)); b.write(struct.pack('<f', rad))
            b.write(struct.pack('<B', 1 if m.renderable else 0))
        for c in n.children: wn(c)
    wn(root)


def translate(x, y, z):
    M = np.eye(4, dtype=np.float32); M[3, :3] = (x, y, z); return M
