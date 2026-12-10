"""Grade-separated crossings for the browser game: elevated decks (bridges + their approach ramps) as polylines with heights.
Bridge ways that have a car road passing underneath are lifted; for tunnels, the road crossing over the tunnel is lifted."""
import xml.etree.ElementTree as ET, math, json, sys
import numpy as np
from shapely.geometry import LineString, Point
S0, W0, N0, E0 = 39.4140, 29.9700, 39.4265, 29.9930
LAT0, LON0 = (S0 + N0) / 2, (W0 + E0) / 2
KX = 111320.0 * math.cos(math.radians(LAT0)); KY = 110574.0
CAR = {'motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'motorway_link', 'trunk_link',
       'primary_link', 'secondary_link', 'tertiary_link', 'living_street', 'service'}
ROAD_W = {'motorway': 12, 'trunk': 11, 'primary': 10, 'secondary': 9, 'tertiary': 8, 'unclassified': 6.5, 'residential': 6.5,
          'primary_link': 7, 'secondary_link': 7, 'tertiary_link': 6.5, 'trunk_link': 7, 'motorway_link': 7, 'living_street': 5, 'service': 4.5}
root = ET.parse(sys.argv[1]).getroot()
nodes = {n.get('id'): ((float(n.get('lon')) - LON0) * KX, -(float(n.get('lat')) - LAT0) * KY) for n in root.iter('node')}
ways = {}
for w in root.iter('way'):
    t = {x.get('k'): x.get('v') for x in w.findall('tag')}
    if t.get('highway') not in CAR or t.get('area') == 'yes': continue
    ids = [nd.get('ref') for nd in w.findall('nd') if nd.get('ref') in nodes]
    if len(ids) < 2: continue
    wd = ROAD_W[t['highway']]
    try:
        ln = int(t.get('lanes', '0'))
        if ln >= 2: wd = max(wd, ln * 3.3)
    except ValueError: pass
    ways[w.get('id')] = {'ids': ids, 't': t, 'w': wd, 'br': t.get('bridge') not in (None, 'no'), 'tu': t.get('tunnel') not in (None, 'no')}
node_ways = {}
for wid, w in ways.items():
    for i in w['ids']: node_ways.setdefault(i, set()).add(wid)
line = lambda ids: LineString([nodes[i] for i in ids])
ground = {wid: w for wid, w in ways.items() if not w['br'] and not w['tu']}
# 1) chains of consecutive bridge ways
bri = {wid for wid, w in ways.items() if w['br']}
seen, chains = set(), []
for wid in bri:
    if wid in seen: continue
    seen.add(wid); ids = list(ways[wid]['ids'])
    grown = True
    while grown:
        grown = False
        for end in (0, -1):
            for o in node_ways.get(ids[end], ()):
                if o in bri and o not in seen:
                    oi = ways[o]['ids']
                    if oi[0] == ids[end]: seg = oi
                    elif oi[-1] == ids[end]: seg = oi[::-1]
                    else: continue
                    ids = ids + seg[1:] if end == -1 else seg[::-1][:-1] + ids
                    seen.add(o); grown = True; break
    chains.append((ids, ways[wid]['w']))
# 2) for tunnels: the ground road crossing over them gets a short deck
tun = [(line(w['ids']), w) for w in ways.values() if w['tu']]
for tl, tw in tun:
    for wid, w in ground.items():
        gl = line(w['ids'])
        if not gl.crosses(tl) or set(w['ids']) & set(tw['ids']): continue
        x = gl.intersection(tl)
        x = x if x.geom_type == 'Point' else x.centroid
        s = gl.project(x)
        # cut the ground way from s-14 to s+14 (deck over the tunnel mouth)
        pts = [nodes[i] for i in w['ids']]
        cum = [0]; [cum.append(cum[-1] + math.dist(pts[k], pts[k + 1])) for k in range(len(pts) - 1)]
        a, b = max(0, s - 14), min(cum[-1], s + 14)
        seg = [gl.interpolate(a).coords[0]] + [p for p, c in zip(pts, cum) if a < c < b] + [gl.interpolate(b).coords[0]]
        chains.append((('PTS', seg, w['ids'], a, b), w['w']))
H = 6.2      # clearance under the deck
RAMP = 75.0  # approach length on each side
def follow(start, prev, length):
    """walk `length` m along the straightest ground car road leaving node `start` (coming from node `prev`)"""
    out = [nodes[start]]; cur, pv, left = start, prev, length
    while left > 0:
        best, ba = None, 1e9
        d0 = np.subtract(nodes[cur], nodes[pv]); d0 = d0 / (np.linalg.norm(d0) or 1)
        for o in node_ways.get(cur, ()):
            if ways[o]['br']: continue
            ids = ways[o]['ids']
            for k, i in enumerate(ids):
                if i != cur: continue
                for nb in (ids[k - 1] if k > 0 else None, ids[k + 1] if k + 1 < len(ids) else None):
                    if nb is None or nb == pv: continue
                    d1 = np.subtract(nodes[nb], nodes[cur]); d1 = d1 / (np.linalg.norm(d1) or 1)
                    ang = math.acos(max(-1, min(1, float(d0 @ d1))))
                    if ang < ba: ba, best = ang, nb
        if best is None or ba > 0.6: break
        L = math.dist(nodes[cur], nodes[best])
        if L >= left:
            f = left / L; out.append(tuple(np.add(nodes[cur], np.subtract(nodes[best], nodes[cur]) * f))); break
        out.append(nodes[best]); left -= L; pv, cur = cur, best
    return out
decks = []
for item, wd in chains:
    if isinstance(item, tuple) and item[0] == 'PTS':
        _, core, wids, a, b = item; core = [tuple(p) for p in core]
        pre = follow(wids[0], wids[1], 0) if False else None
        # approaches: continue along the same way beyond the cut, then onwards
        gl = LineString([nodes[i] for i in wids]); L = gl.length
        before = [gl.interpolate(max(0, a - d)).coords[0] for d in np.arange(RAMP, 0, -5.0)]
        after = [gl.interpolate(min(L, b + d)).coords[0] for d in np.arange(5.0, RAMP + 0.1, 5.0)]
        pts = before + core + after; flat0, flat1 = len(before), len(before) + len(core) - 1
    else:
        ids = item
        cl = line(ids)
        crossed = any(cl.crosses(line(w['ids'])) for w in ground.values() if line(w['ids']).distance(cl) < 1)
        if not crossed: continue
        pre = follow(ids[0], ids[1], RAMP)[::-1]
        post = follow(ids[-1], ids[-2], RAMP)
        core = [nodes[i] for i in ids]
        pts = pre[:-1] + core + post[1:]; flat0, flat1 = len(pre) - 1, len(pre) - 1 + len(core) - 1
    # densify to <= 5 m and build the height offset profile
    P = [pts[0]]; flags = [0 if flat0 > 0 else 1]
    idx_map = [0]
    for k in range(1, len(pts)):
        a_, b_ = pts[k - 1], pts[k]; L = math.dist(a_, b_); n = max(1, int(math.ceil(L / 5.0)))
        for j in range(1, n + 1): P.append((a_[0] + (b_[0] - a_[0]) * j / n, a_[1] + (b_[1] - a_[1]) * j / n)); idx_map.append(k)
    cum = [0]; [cum.append(cum[-1] + math.dist(P[k], P[k + 1])) for k in range(len(P) - 1)]
    s0 = cum[next(i for i, k in enumerate(idx_map) if k >= flat0)]; s1 = cum[max(i for i, k in enumerate(idx_map) if k <= flat1)]
    sA, sB = cum[0], cum[-1]
    off = []
    for s in cum:
        if s < s0: o = H * (s - sA) / max(1, s0 - sA)
        elif s > s1: o = H * (sB - s) / max(1, sB - s1)
        else: o = H
        off.append(round(max(0.0, o), 2))
    decks.append({'w': round(wd, 1), 'p': [round(v, 2) for q in P for v in q], 'o': off, 'f': [round(s0, 1), round(s1, 1)]})
d = json.load(open(sys.argv[2])); d['decks'] = decks
json.dump(d, open(sys.argv[2], 'w'), separators=(',', ':'))
print('decks', len(decks), 'chains', len(chains), [round(x['f'][1] - x['f'][0]) for x in decks])
