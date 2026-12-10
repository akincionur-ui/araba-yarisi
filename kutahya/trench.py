"""Underpasses (alt geçit): OSM car roads tagged tunnel=* run in an open cut below the streets crossing them.
carve(H, xs, ys, osm) lowers the terrain grid (build_web frame: x = east, y = north metres) along each tunnel chain:
DEPTH under the tunnel part, ramping to 0 over RAMP m along the road on both sides, with steep 2-3 m side banks."""
import math, xml.etree.ElementTree as ET
import numpy as np, shapely
from shapely.geometry import LineString
DEPTH, RAMP = 6.5, 80.0
CAR = {'motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'motorway_link', 'trunk_link',
       'primary_link', 'secondary_link', 'tertiary_link', 'living_street', 'service'}
RW = {'motorway': 12, 'trunk': 11, 'primary': 10, 'secondary': 9, 'tertiary': 8, 'primary_link': 7, 'secondary_link': 7, 'trunk_link': 7}
def chains(osm, LAT0, LON0, KX, KY):
    root = ET.parse(osm).getroot()
    nodes = {n.get('id'): ((float(n.get('lon')) - LON0) * KX, (float(n.get('lat')) - LAT0) * KY) for n in root.iter('node')}
    ways = {}
    for w in root.iter('way'):
        t = {x.get('k'): x.get('v') for x in w.findall('tag')}
        if t.get('highway') not in CAR or t.get('area') == 'yes': continue
        ids = [nd.get('ref') for nd in w.findall('nd') if nd.get('ref') in nodes]
        if len(ids) < 2: continue
        wd = RW.get(t['highway'], 6.5)
        try: wd = max(wd, int(t.get('lanes', '0')) * 3.3)
        except ValueError: pass
        ways[w.get('id')] = (ids, wd, t.get('tunnel') not in (None, 'no'))
    nw = {}
    for k, (ids, _, _) in ways.items():
        for i in ids: nw.setdefault(i, set()).add(k)
    def follow(cur, pv, left):
        out = []
        while left > 0:
            d0 = np.subtract(nodes[cur], nodes[pv]); d0 /= (np.linalg.norm(d0) or 1); best, ba = None, 1e9
            for o in nw.get(cur, ()):
                ids = ways[o][0]
                for k, i in enumerate(ids):
                    if i != cur: continue
                    for nb in (ids[k - 1] if k else None, ids[k + 1] if k + 1 < len(ids) else None):
                        if nb is None or nb == pv: continue
                        d1 = np.subtract(nodes[nb], nodes[cur]); d1 /= (np.linalg.norm(d1) or 1)
                        a = math.acos(max(-1, min(1, float(d0 @ d1))))
                        if a < ba: ba, best = a, nb
            if best is None or ba > 0.6: break
            L = math.dist(nodes[cur], nodes[best])
            if L >= left: f = left / L; out.append(tuple(np.add(nodes[cur], np.subtract(nodes[best], nodes[cur]) * f))); break
            out.append(nodes[best]); left -= L; pv, cur = cur, best
        return out
    tun = {k for k, v in ways.items() if v[2]}; seen = set(); res = []
    for k in tun:
        if k in seen: continue
        seen.add(k); ids = list(ways[k][0]); grown = True
        while grown:
            grown = False
            for end in (0, -1):
                for o in nw.get(ids[end], ()):
                    if o in tun and o not in seen:
                        oi = ways[o][0]
                        if oi[0] == ids[end]: seg = oi
                        elif oi[-1] == ids[end]: seg = oi[::-1]
                        else: continue
                        ids = ids + seg[1:] if end == -1 else seg[::-1][:-1] + ids
                        seen.add(o); grown = True; break
        core = [nodes[i] for i in ids]
        pre = follow(ids[0], ids[1], RAMP)[::-1]; post = follow(ids[-1], ids[-2], RAMP)
        pts = pre + core + post
        cl = LineString(pts); c0 = LineString(pre + core[:1]).length if pre else 0.0; c1 = c0 + LineString(core).length
        res.append((cl, c0, c1, ways[k][1]))
    return res
def depth_at(s, c0, c1, L):
    return np.where(s < c0, DEPTH * np.clip(s / max(c0, 1), 0, 1), np.where(s > c1, DEPTH * np.clip((L - s) / max(L - c1, 1), 0, 1), DEPTH))
def carve(H, xs, ys, osm, LAT0, LON0, KX, KY):
    GX, GY = np.meshgrid(xs, ys); out = []; D = np.zeros_like(H)
    for cl, c0, c1, wd in chains(osm, LAT0, LON0, KX, KY):
        x0, y0, x1, y1 = cl.bounds; m = wd / 2 + 10
        sel = (GX > x0 - m) & (GX < x1 + m) & (GY > y0 - m) & (GY < y1 + m)
        px, py = GX[sel], GY[sel]; P = shapely.points(px, py)
        dist = shapely.distance(cl, P); s = shapely.line_locate_point(cl, P)
        dep = depth_at(s, c0, c1, cl.length)
        half = wd / 2 + 5.0
        k = np.clip(1 - (dist - half) / 3.0, 0, 1)   # full depth well past the retaining walls (game draws walls + a cap strip), then a 3 m bank
        D[sel] = np.maximum(D[sel], dep * k)   # overlapping cuts (divided roads) share one trench, never deeper
        out.append({'p': [round(v, 2) for q in cl.coords for v in (q[0], -q[1])], 'w': wd, 'c': [round(c0, 1), round(c1, 1)]})
    H -= D
    return out
