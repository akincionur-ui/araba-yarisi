"""Kütahya OSM + SRTM -> Unreal-ready FBX/GLB pieces (headless Blender via bpy)."""
import json, math, sys, os, random, struct
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from shapely.geometry import LineString, Polygon, MultiPolygon, Point
from shapely.ops import unary_union, polygonize
import shapely
import triangle as tr
import bpy, bmesh

OSM, HGT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
S, W, N, E = 39.4140, 29.9700, 39.4265, 29.9930
LAT0, LON0 = (S + N) / 2, (W + E) / 2          # origin stays the centre of the first map
BIG = os.environ.get('KT_BIG', '1') == '1'
KX = 111320.0 * math.cos(math.radians(LAT0)); KY = 110574.0
def proj(lat, lon): return ((lon - LON0) * KX, (lat - LAT0) * KY)
HX, HY = (E - W) / 2 * KX, (N - S) / 2 * KY      # old half extents (used for the old/new split)
X0, Y0 = -HX, -HY                                 # SW corner of the old map (same for the big map)
X1 = ((30.0120 - LON0) * KX) if BIG else HX
Y1 = ((39.4450 - LAT0) * KY) if BIG else HY
MARGIN = 250.0
random.seed(7)

# ---------------- terrain field ----------------
def _tile(p):
    r_ = np.frombuffer(open(p, 'rb').read(), '>i2').astype(np.float64); n_ = int(math.sqrt(r_.size)); r_ = r_.reshape(n_, n_)
    r_[r_ < -1000] = np.nan
    if np.isnan(r_).any(): r_ = np.where(np.isnan(r_), np.nanmean(r_), r_)
    return r_
raw = np.hstack([_tile(HGT), _tile(HGT.replace('E029', 'E030'))[:, 1:]])   # 29..31 E side by side
n = raw.shape[0]
STEP = 5.0
xs = np.arange(X0 - MARGIN, X1 + MARGIN + 0.1, STEP)
ys = np.arange(Y0 - MARGIN, Y1 + MARGIN + 0.1, STEP)
GX, GY = np.meshgrid(xs, ys)
lat = LAT0 + GY / KY; lon = LON0 + GX / KX
rows = (math.floor(LAT0) + 1 - lat) * (n - 1); cols = (lon - math.floor(LON0)) * (n - 1)
H = map_coordinates(raw, [rows, cols], order=3, mode='nearest')
H = gaussian_filter(H, sigma=3.0)
# old map grid (exact heights of the existing KT_Zemin): paste into the big grid so the seam matches
_xo = np.arange(-HX - MARGIN, HX + MARGIN + 0.1, STEP); _yo = np.arange(-HY - MARGIN, HY + MARGIN + 0.1, STEP)
_r1 = _tile(HGT); _n1 = _r1.shape[0]
_GXo, _GYo = np.meshgrid(_xo, _yo)
_Ho = gaussian_filter(map_coordinates(_r1, [(math.floor(LAT0) + 1 - (LAT0 + _GYo / KY)) * (_n1 - 1), ((LON0 + _GXo / KX) - math.floor(LON0)) * (_n1 - 1)], order=3, mode='nearest'), sigma=3.0)
NXO, NYO = len(_xo), len(_yo)
H[:NYO, :NXO] = _Ho
BASE = 926.4434746812524   # fixed: base of the first Unreal map, so old and new pieces share heights
H = H - BASE
def hz(x, y):
    """bilinear height at local metres (arrays ok)"""
    sc_ = np.ndim(x) == 0
    fx = (np.atleast_1d(np.asarray(x, float)) - xs[0]) / STEP; fy = (np.atleast_1d(np.asarray(y, float)) - ys[0]) / STEP
    r_ = map_coordinates(H, [fy, fx], order=1, mode='nearest')
    return r_[0] if sc_ else r_

# ---------------- OSM parse ----------------
def load_osm(path):
    raw_ = open(path, 'rb').read()
    if raw_.lstrip()[:1] != b'<':
        return json.loads(raw_.decode('utf-8'))
    import xml.etree.ElementTree as ET
    root = ET.fromstring(raw_)
    nd = {}; out = []
    for e in root.iter('node'):
        nid = int(e.get('id')); la, lo = float(e.get('lat')), float(e.get('lon'))
        nd[nid] = (la, lo)
        tg = {t.get('k'): t.get('v') for t in e.findall('tag')}
        o = {'type': 'node', 'id': nid, 'lat': la, 'lon': lo}
        if tg: o['tags'] = tg
        out.append(o)
    wg = {}
    for e in root.iter('way'):
        wid = int(e.get('id'))
        g = [{'lat': nd[int(r.get('ref'))][0], 'lon': nd[int(r.get('ref'))][1]} for r in e.findall('nd') if int(r.get('ref')) in nd]
        wg[wid] = g
        out.append({'type': 'way', 'id': wid, 'tags': {t.get('k'): t.get('v') for t in e.findall('tag')}, 'geometry': g})
    for e in root.iter('relation'):
        mem = []
        for m in e.findall('member'):
            mm = {'type': m.get('type'), 'ref': int(m.get('ref')), 'role': m.get('role')}
            if mm['type'] == 'way' and mm['ref'] in wg: mm['geometry'] = wg[mm['ref']]
            mem.append(mm)
        out.append({'type': 'relation', 'id': int(e.get('id')), 'tags': {t.get('k'): t.get('v') for t in e.findall('tag')}, 'members': mem})
    return {'elements': out}
d = load_osm(OSM)
els = d['elements']
nodes = {e['id']: e for e in els if e['type'] == 'node'}
def geom_xy(e):
    return [proj(p['lat'], p['lon']) for p in e.get('geometry', []) if p]
ways = [e for e in els if e['type'] == 'way']
rels = [e for e in els if e['type'] == 'relation']

ROAD_W = {'motorway': 12, 'trunk': 11, 'primary': 10, 'secondary': 9, 'tertiary': 8,
          'unclassified': 6.5, 'residential': 6.5, 'living_street': 5.5, 'service': 4.5,
          'pedestrian': 6, 'motorway_link': 7, 'trunk_link': 7, 'primary_link': 7,
          'secondary_link': 7, 'tertiary_link': 6, 'track': 4}
SIDEWALK = {'primary', 'secondary', 'tertiary', 'residential', 'unclassified', 'living_street',
            'primary_link', 'secondary_link', 'tertiary_link', 'trunk'}
roads, walks, bldgs, greens, waters, walls, paved = [], [], [], [], [], [], []
landmarks = []
for w in ways:
    t = w.get('tags', {}); g = geom_xy(w)
    if len(g) < 2: continue
    hw = t.get('highway')
    if hw in ROAD_W and t.get('area') != 'yes' and t.get('tunnel') not in ('yes',):
        wd = ROAD_W[hw]
        try:
            lanes = int(t.get('lanes', '0'))
            if lanes >= 2: wd = max(wd, lanes * 3.3)
        except ValueError: pass
        roads.append((LineString(g), wd, hw))
    elif hw in ('footway', 'steps', 'path', 'cycleway') or (hw == 'pedestrian'):
        walks.append(LineString(g))
    closed = len(g) >= 4 and g[0] == g[-1]
    if 'building' in t and closed:
        bldgs.append((Polygon(g), t, w['id']))
    elif closed and (t.get('leisure') in ('park', 'garden', 'pitch', 'playground') or
                     t.get('landuse') in ('grass', 'recreation_ground', 'cemetery', 'meadow', 'forest', 'orchard', 'farmland', 'village_green')
                     or t.get('natural') in ('wood', 'scrub', 'grassland')):
        greens.append(Polygon(g))
    elif closed and (t.get('natural') == 'water' or t.get('leisure') == 'swimming_pool' or t.get('water')):
        waters.append(Polygon(g))
    elif closed and (t.get('amenity') == 'parking' or t.get('place') == 'square' or t.get('highway') == 'pedestrian' or t.get('area:highway')):
        paved.append(Polygon(g))
    if t.get('barrier') in ('city_wall', 'wall') and t.get('historic') or t.get('barrier') == 'city_wall' or t.get('historic') in ('city_walls', 'citywalls'):
        walls.append(LineString(g))
for r in rels:
    t = r.get('tags', {})
    if r.get('type') == 'multipolygon' or t.get('type') == 'multipolygon' or 'building' in t:
        outers = [geom_xy(m) for m in r.get('members', []) if m.get('role') == 'outer' and m.get('type') == 'way']
        lines = [LineString(o) for o in outers if len(o) >= 2]
        polys = list(polygonize(lines)) if lines else []
        for p in polys:
            if 'building' in t: bldgs.append((p, t, r['id']))
            elif t.get('leisure') in ('park', 'garden') or t.get('landuse') in ('grass', 'cemetery', 'forest'): greens.append(p)
            elif t.get('natural') == 'water': waters.append(p)
            elif t.get('amenity') == 'parking' or t.get('place') == 'square': paved.append(p)
# named landmarks (nodes + ways)
for e in els:
    t = e.get('tags', {})
    nm = t.get('name')
    if not nm: continue
    if t.get('amenity') == 'place_of_worship' or t.get('historic') or t.get('tourism') in ('attraction', 'museum') or \
       t.get('man_made') in ('tower', 'clock') or t.get('amenity') == 'clock' or t.get('place') == 'square' or \
       'meydan' in nm.lower() or 'kule' in nm.lower():
        if e['type'] == 'node': x, y = proj(e['lat'], e['lon'])
        elif e.get('bounds'):
            b = e['bounds']; x, y = proj((b['minlat'] + b['maxlat']) / 2, (b['minlon'] + b['maxlon']) / 2)
        elif e.get('geometry'):
            g = geom_xy(e); x = sum(p[0] for p in g) / len(g); y = sum(p[1] for p in g) / len(g)
        else: continue
        if abs(x) > HX + 50 or abs(y) > HY + 50: continue
        landmarks.append({'ad': nm, 'x': round(x, 1), 'y': round(y, 1), 'z': round(float(hz(x, y)), 1),
                          'tur': t.get('amenity') or t.get('historic') or t.get('tourism') or t.get('man_made') or t.get('place') or ''})
minarets = [e for e in els if e['type'] == 'node' and e.get('tags', {}).get('tower:type') == 'minaret']
print(f'roads {len(roads)} bldgs {len(bldgs)} greens {len(greens)} water {len(waters)} walls {len(walls)} paved {len(paved)} minarets {len(minarets)} landmarks {len(landmarks)}')

OLD_R = Polygon([(_xo[0], _yo[0]), (_xo[-1], _yo[0]), (_xo[-1], _yo[-1]), (_xo[0], _yo[-1])])   # area the first map already covers
BIG_R = Polygon([(xs[0], ys[0]), (xs[-1], ys[0]), (xs[-1], ys[-1]), (xs[0], ys[-1])])
clip = BIG_R
clip_in = BIG_R.buffer(-2, join_style='mitre').difference(OLD_R.buffer(-2, join_style='mitre')) if BIG else OLD_R.buffer(-2, join_style='mitre')
def in_new(x, y):   # street furniture: big map minus the old bbox (old furniture stopped at the bbox)
    return (X0 < x < X1 and Y0 < y < Y1) and not (abs(x) < HX and abs(y) < HY)
def clean(geom):
    geom = shapely.make_valid(geom).intersection(clip_in)
    if geom.is_empty: return []
    if isinstance(geom, Polygon): return [geom]
    return [g for g in getattr(geom, 'geoms', []) if isinstance(g, Polygon) and g.area > 1]

# road + sidewalk polygons (unioned => no overlaps / z-fighting at junctions)
road_poly = unary_union([l.buffer(wd / 2, cap_style='round', join_style='round', quad_segs=4) for l, wd, hw in roads])
walk_src = [l.buffer(wd / 2 + 2.2, cap_style='flat', join_style='round', quad_segs=3) for l, wd, hw in roads if hw in SIDEWALK]
bpoly_all = unary_union([shapely.make_valid(p) for p, t, i in bldgs]) if bldgs else Polygon()
walk_poly = unary_union(walk_src).difference(road_poly).difference(bpoly_all.buffer(0.2)) if walk_src else Polygon()
road_poly = shapely.simplify(road_poly, 0.15); walk_poly = shapely.simplify(walk_poly, 0.15)
# ================= traffic routes + start point + light subset (data for kurulum.py) =================
import xml.etree.ElementTree as ET
root = ET.parse(OSM).getroot()
NDP = {e.get('id'): proj(float(e.get('lat')), float(e.get('lon'))) for e in root.iter('node')}
DRIVE = {'primary', 'secondary', 'tertiary', 'primary_link', 'secondary_link', 'tertiary_link', 'residential', 'unclassified', 'trunk'}
MAJOR = {'primary', 'secondary', 'tertiary', 'trunk'}
adj = {}
for w in root.iter('way'):
    t = {x.get('k'): x.get('v') for x in w.findall('tag')}
    if t.get('highway') not in DRIVE or t.get('area') == 'yes': continue
    ids = [x.get('ref') for x in w.findall('nd') if x.get('ref') in NDP]
    for a, b in zip(ids, ids[1:]):
        adj.setdefault(a, []).append((b, t['highway'])); adj.setdefault(b, []).append((a, t['highway']))
def inside(p): return X0 + 20 < p[0] < X1 - 20 and Y0 + 20 < p[1] < Y1 - 20
rnd_ = random.Random(3)
starts = [n for n, e in adj.items() if any(h in MAJOR for _, h in e) and inside(NDP[n])]
routes = []
tries = 0
while len(routes) < 36 and tries < 2000:
    tries += 1
    n0 = rnd_.choice(starts); path = [n0]; prev = None; L = 0
    while L < 1800:
        cur = path[-1]; opts = [(b, h) for b, h in adj.get(cur, []) if b != prev and inside(NDP[b])]
        if not opts: break
        if prev is not None:
            px, py = NDP[prev]; cx, cy = NDP[cur]; a0 = math.atan2(cy - py, cx - px)
            def turn(o): bx, by = NDP[o[0]]; return abs((math.atan2(by - cy, bx - cx) - a0 + math.pi) % (2 * math.pi) - math.pi)
            opts.sort(key=lambda o: turn(o) - (0.6 if o[1] in MAJOR else 0))
            ch = opts[0] if (rnd_.random() < 0.75 or len(opts) == 1) else rnd_.choice(opts[1:])
            if turn(ch) > 2.4: break
        else: ch = rnd_.choice(opts)
        prev = cur; path.append(ch[0]); L += math.dist(NDP[cur], NDP[ch[0]])
    if L < 600: continue
    line = LineString([NDP[n] for n in path]).simplify(0.5)
    if not line.is_simple: continue
    fw = line.offset_curve(-1.7); bw = LineString(list(line.coords)[::-1]).offset_curve(-1.7)
    if fw.geom_type != 'LineString' or bw.geom_type != 'LineString': continue
    pts = []
    for ln in (fw, bw):
        n_ = max(2, int(ln.length / 8.0))
        for k in range(n_ + 1):
            p = ln.interpolate(ln.length * k / n_); pts.append((round(p.x, 2), round(p.y, 2), round(float(hz(p.x, p.y)) + 0.12, 2)))
    if any(math.dist(r['p'][0][:2], pts[0][:2]) < 50 for r in routes): continue
    routes.append({'p': pts, 'v': round(rnd_.uniform(30, 50) / 3.6, 2)})
print('routes', len(routes), 'avg km', round(sum(LineString([p[:2] for p in r['p']]).length for r in routes) / len(routes) / 1000, 2))
# start point: on a road ~60 m south of the vase (away from the pool wall)
vz = (326.8, -118.3)
best = None
for line, wd, hw in roads:
    if hw not in MAJOR: continue
    p = line.interpolate(line.project(Point(vz[0], vz[1] - 60)))
    d_ = math.hypot(p.x - vz[0], p.y - vz[1])
    if d_ > 35 and (best is None or abs(d_ - 60) < best[0]):
        q = line.interpolate(min(line.length, line.project(p) + 3)); best = (abs(d_ - 60), p.x, p.y, math.atan2(q.y - p.y, q.x - p.x))
_, sx, sy, sa = best
start = {'x': round(sx, 2), 'y': round(sy, 2), 'z': round(float(hz(sx, sy)) + 1.5, 2), 'yaw_deg_ue': round(math.degrees(math.atan2(-math.sin(sa), math.cos(sa))), 1)}
print('start', start)
# light subset: lamps on main roads, >= 40 m apart
L_all = json.load(open(sys.argv[4])) + json.load(open(sys.argv[5]))
sel = []
for x, y, z, hw in L_all:
    if hw not in MAJOR and hw not in ('primary_link', 'secondary_link', 'tertiary_link'): continue
    if any((x - a) ** 2 + (y - b) ** 2 < 40 ** 2 for a, b, _ in sel[-400:]): continue
    sel.append((x, y, z))
print('lights', len(sel), 'of', len(L_all))
json.dump({'routes': routes, 'start': start, 'lights': sel, 'note': 'local metres: UE cm = (x*100, -y*100, z*100)'}, open(os.path.join(OUT, 'kt_veri.json'), 'w'))
