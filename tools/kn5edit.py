"""Lossless KN5 editor: hide nodes, retarget material textures, add/replace embedded textures."""
import struct


class KN5:
    def __init__(self, path):
        b = open(path, 'rb').read(); self.b = b; p = 6
        self.ver = struct.unpack_from('<i', b, p)[0]; p += 4
        self.extra = b''
        if self.ver > 5: self.extra = b[p:p + 4]; p += 4
        def i():
            nonlocal p; v = struct.unpack_from('<i', b, p)[0]; p += 4; return v
        def s():
            nonlocal p; n = i(); v = b[p:p + n].decode('utf8', 'replace'); p += n; return v
        self.tex = []
        for _ in range(i()):
            act = i(); name = s(); size = i(); self.tex.append([act, name, b[p:p + size]]); p += size
        self.mats = []
        for _ in range(i()):
            m = {'name': s(), 'shader': s()}
            m['blend'] = b[p]; m['at'] = b[p + 1]; p += 2; m['depth'] = i()
            props = []
            for _ in range(i()):
                n = s(); raw = b[p:p + 40]; p += 40; props.append([n, raw])
            m['props'] = props
            samp = []
            for _ in range(i()):
                n = s(); slot = i(); t = s(); samp.append([n, slot, t])
            m['samp'] = samp
            self.mats.append(m)
        self.node_start = p
        self.nodes = []      # (name, active_offset, cls, depth)
        def node(depth):
            nonlocal p
            cls = i(); name = s(); nch = i(); act_off = p; p += 1
            if cls == 1: p += 64
            elif cls == 2:
                p += 3; nv = i(); p += nv * 44; ni = i(); p += ni * 2; p += 4 + 4 + 8 + 16 + 1
            elif cls == 3:
                p += 3
                for _ in range(i()): s(); p += 64
                nv = i(); p += nv * 76; ni = i(); p += ni * 2; p += 4 + 4 + 8
            self.nodes.append((name, act_off, cls, depth))
            for _ in range(nch): node(depth + 1)
        node(0)
        self.node_bytes = bytearray(b[self.node_start:p])
        assert p == len(b), (p, len(b))

    def hide(self, pred):
        n = 0
        for name, off, cls, d in self.nodes:
            if pred(name):
                self.node_bytes[off - self.node_start] = 0; n += 1
        return n

    def set_tex(self, name, data):
        for t in self.tex:
            if t[1] == name: t[2] = data; return
        self.tex.append([1, name, data])

    def retarget(self, mat_name, sampler, tex_name):
        for m in self.mats:
            if m['name'] == mat_name:
                for sm in m['samp']:
                    if sm[0] == sampler: sm[2] = tex_name

    def save(self, path):
        out = bytearray(b'sc6969'); out += struct.pack('<i', self.ver) + self.extra
        def s(v):
            e = v.encode('utf8'); out.extend(struct.pack('<i', len(e)) + e)
        out += struct.pack('<i', len(self.tex))
        for act, name, data in self.tex:
            out += struct.pack('<i', act); s(name); out += struct.pack('<i', len(data)); out += data
        out += struct.pack('<i', len(self.mats))
        for m in self.mats:
            s(m['name']); s(m['shader']); out += bytes([m['blend'], m['at']]); out += struct.pack('<i', m['depth'])
            out += struct.pack('<i', len(m['props']))
            for n, raw in m['props']: s(n); out += raw
            out += struct.pack('<i', len(m['samp']))
            for n, slot, t in m['samp']: s(n); out += struct.pack('<i', slot); s(t)
        out += self.node_bytes
        open(path, 'wb').write(bytes(out))
