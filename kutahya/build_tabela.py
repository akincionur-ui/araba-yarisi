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
S, W, N, E = 39.4140, 29.9700, 39.4265, 29.9930   # origin box (keeps old coordinates)
LAT0, LON0 = (S + N) / 2, (W + E) / 2
KX = 111320.0 * math.cos(math.radians(LAT0)); KY = 110574.0
S, W, N, E = 39.3830, 29.9700, 39.4450, 30.0460   # map extent (otogar + south-east, Dec 10)
XMIN, XMAX, YMIN, YMAX = (W - LON0) * KX, (E - LON0) * KX, (S - LAT0) * KY, (N - LAT0) * KY
def INB(x, y, m=0.0): return XMIN - m < x < XMAX + m and YMIN - m < y < YMAX + m
def proj(lat, lon): return ((lon - LON0) * KX, (lat - LAT0) * KY)
MARGIN = 250.0
random.seed(7)

# ---------------- terrain field ----------------
def _ldh(p):
    r_ = np.frombuffer(open(p, 'rb').read(), '>i2').astype(np.float64); k_ = int(math.sqrt(r_.size)); return r_.reshape(k_, k_)
raw = _ldh(HGT); n = raw.shape[0]
if os.path.exists(HGT.replace('E029', 'E030')): raw = np.hstack([raw, _ldh(HGT.replace('E029', 'E030'))[:, 1:]])
raw[raw < -1000] = np.nan
if np.isnan(raw).any():
    m = np.nanmean(raw); raw = np.where(np.isnan(raw), m, raw)
STEP = 5.0
xs = np.arange(XMIN - MARGIN, XMAX + MARGIN + 0.1, STEP)
ys = np.arange(YMIN - MARGIN, YMAX + MARGIN + 0.1, STEP)
GX, GY = np.meshgrid(xs, ys)
lat = LAT0 + GY / KY; lon = LON0 + GX / KX
rows = (math.floor(LAT0) + 1 - lat) * (n - 1); cols = (lon - math.floor(LON0)) * (n - 1)
H = map_coordinates(raw, [rows, cols], order=3, mode='nearest')
H = gaussian_filter(H, sigma=3.0)  # 15 m smoothing, removes SRTM stair noise
BASE = float(H.min()) - 1.0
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
        if not INB(x, y, 50): continue
        landmarks.append({'ad': nm, 'x': round(x, 1), 'y': round(y, 1), 'z': round(float(hz(x, y)), 1),
                          'tur': t.get('amenity') or t.get('historic') or t.get('tourism') or t.get('man_made') or t.get('place') or ''})
minarets = [e for e in els if e['type'] == 'node' and e.get('tags', {}).get('tower:type') == 'minaret']
print(f'roads {len(roads)} bldgs {len(bldgs)} greens {len(greens)} water {len(waters)} walls {len(walls)} paved {len(paved)} minarets {len(minarets)} landmarks {len(landmarks)}')

clip = Polygon([(XMIN - MARGIN, YMIN - MARGIN), (XMAX + MARGIN, YMIN - MARGIN), (XMAX + MARGIN, YMAX + MARGIN), (XMIN - MARGIN, YMAX + MARGIN)])
clip_in = clip.buffer(-2)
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

# ================= street name signs (cadde/sokak tabelaları) =================
from PIL import Image, ImageDraw, ImageFont
import xml.etree.ElementTree as ET
FIX = {'Sultab Bağı Caddesi': 'Sultan Bağı Caddesi', 'Gediz Cd.': 'Gediz Caddesi'}
root = ET.parse(OSM).getroot()
NDP = {int(e.get('id')): proj(float(e.get('lat')), float(e.get('lon'))) for e in root.iter('node')}
RW = []  # (wid, name, hw, [nids])
for w in root.iter('way'):
    t = {x.get('k'): x.get('v') for x in w.findall('tag')}
    hw = t.get('highway')
    if hw not in ROAD_W or t.get('area') == 'yes': continue
    ids = [int(r.get('ref')) for r in w.findall('nd') if int(r.get('ref')) in NDP]
    if len(ids) < 2: continue
    nm = t.get('name'); nm = FIX.get(nm, nm)
    RW.append((int(w.get('id')), nm, hw, ids))
node_ways = {}
for k, (wid, nm, hw, ids) in enumerate(RW):
    for n_ in ids: node_ways.setdefault(n_, []).append(k)
MAJOR = set(ROAD_W) - {'service', 'track'}
cands = []  # (name, x, y, ang_of_street)
for k, (wid, nm, hw, ids) in enumerate(RW):
    if not nm or hw in ('service', 'track'): continue
    for idx, n_ in enumerate(ids):
        others = [RW[j] for j in node_ways[n_] if j != k]
        # entrance: meets a road with another name (or unnamed), which is a real road
        if not any(o[2] in MAJOR and o[1] != nm for o in others): continue
        nb = ids[idx + 1] if idx + 1 < len(ids) else ids[idx - 1]
        x0, y0 = NDP[n_]; x1, y1 = NDP[nb]
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1: continue
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        wo = max(ROAD_W.get(o[2], 6) for o in others if o[2] in MAJOR)
        along = min(wo / 2 + 2.5, L * 0.6)
        wd = ROAD_W.get(hw, 6)
        for side in (1, -1):  # right side first (driver turning in sees it)
            px = x0 + ux * along + side * uy * (wd / 2 + 1.2)
            py = y0 + uy * along - side * ux * (wd / 2 + 1.2)
            P_ = Point(px, py)
            if not INB(px, py, -5): continue
            if bpoly_all.buffer(0.8).contains(P_) or road_poly.contains(P_): continue
            cands.append((nm, px, py, math.atan2(uy, ux))); break
# dedupe: same name >= 70 m apart, any sign >= 8 m apart
signs = []
for c in cands:
    if any(s[0] == c[0] and math.hypot(s[1] - c[1], s[2] - c[2]) < 70 for s in signs): continue
    if any(math.hypot(s[1] - c[1], s[2] - c[2]) < 8 for s in signs): continue
    signs.append(c)
names = sorted({s[0] for s in signs})
print('signs', len(signs), 'names', len(names))

# ---- texture atlases ----
FB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
FS = '/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf'
def TRUP(t): return t.replace('i', 'İ').upper()
sokak_n = [n for n in names if n.endswith('Sokak')]
cadde_n = [n for n in names if not n.endswith('Sokak')]
# A: red street plaques 1024x256, 4 cols
TW_, TH_, COLS_ = 1024, 256, 4
ROWS_ = max(8, -(-len(sokak_n) // COLS_))
print('SOKAK', len(sokak_n), 'CADDE', len(cadde_n))
imgA = Image.new('RGB', (TW_ * COLS_, TH_ * ROWS_), (196, 20, 32)); dr = ImageDraw.Draw(imgA)
def fit(dr_, lines, maxw, maxh, font=FB, top=150, gap=14):
    for sz in range(top, 14, -2):
        f = ImageFont.truetype(font, sz)
        ws = [dr_.textbbox((0, 0), l, font=f) for l in lines]
        if max(b[2] - b[0] for b in ws) <= maxw and sum(b[3] - b[1] for b in ws) + gap * (len(lines) - 1) <= maxh: return f
    return ImageFont.truetype(font, 14)
def draw_lines(dr_, lines, f, cx, top, gap, fill):
    yy = top
    for l in lines:
        b = dr_.textbbox((0, 0), l, font=f)
        dr_.text((cx - (b[2] - b[0]) / 2 - b[0], yy - b[1]), l, font=f, fill=fill); yy += b[3] - b[1] + gap
    return yy
TILE = {}
for i, nm in enumerate(sokak_n):
    cx_, cy_ = (i % COLS_) * TW_, (i // COLS_) * TH_
    TILE[nm] = ('A', i % COLS_, i // COLS_)
    dr.rounded_rectangle([cx_ + 12, cy_ + 12, cx_ + TW_ - 13, cy_ + TH_ - 13], radius=18, outline=(255, 255, 255), width=9)
    up = TRUP(nm); parts = up.split(' ')
    lines = [' '.join(parts[:-1]), parts[-1]] if len(up) > 16 and len(parts) > 1 else [up]
    f = fit(dr, lines, TW_ - 90, TH_ - 70)
    hs = [dr.textbbox((0, 0), l, font=f) for l in lines]
    tot = sum(b[3] - b[1] for b in hs) + 14 * (len(lines) - 1)
    draw_lines(dr, lines, f, cx_ + TW_ / 2, cy_ + (TH_ - tot) / 2, 14, (255, 255, 255))
texA = os.path.join(OUT, 'T_Tabela_Sokak.png'); imgA.save(texA)
# B: çini totems for caddeler/bulvarlar, 512x1024 tiles, 8 cols x 2 rows
BW, BH, BC = 512, 1024, 8
BR = max(2, -(-len(cadde_n) // BC))
assert len(cadde_n) <= BC * BR
imgB = Image.new('RGB', (BW * BC, BH * BR), (246, 246, 242)); db = ImageDraw.Draw(imgB)
BLUE, TURQ, DBLUE, RED, WH = (28, 58, 150), (40, 150, 170), (14, 30, 92), (186, 36, 40), (246, 246, 242)
def cini(x0, y0, x1, y1):
    db.rectangle([x0, y0, x1, y1], fill=WH)
    st = 64
    for gy in range(int(y0), int(y1), st):
        for gx in range(int(x0), int(x1), st):
            k = (gx // st + gy // st) % 2
            cx, cy = gx + st / 2, gy + st / 2
            if k == 0:
                for a in range(8):
                    ax, ay = cx + 17 * math.cos(a * math.pi / 4), cy + 17 * math.sin(a * math.pi / 4)
                    db.ellipse([ax - 9, ay - 9, ax + 9, ay + 9], fill=BLUE)
                db.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], fill=RED); db.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=WH)
            else:
                db.line([cx, cy + 26, cx, cy - 2], fill=TURQ, width=4)
                db.ellipse([cx - 16, cy + 6, cx - 2, cy + 14], fill=TURQ); db.ellipse([cx + 2, cy + 6, cx + 16, cy + 14], fill=TURQ)
                db.polygon([(cx - 11, cy), (cx + 11, cy), (cx + 9, cy - 22), (cx + 3, cy - 12), (cx, cy - 26), (cx - 3, cy - 12), (cx - 9, cy - 22)], fill=RED)
    db.rectangle([x0, y0, x1, y1], outline=DBLUE, width=6)
for i, nm in enumerate(cadde_n):
    cx_, cy_ = (i % BC) * BW, (i // BC) * BH
    TILE[nm] = ('B', i % BC, i // BC)
    cini(cx_, cy_, cx_ + BW - 1, cy_ + BH - 1)
    px0, py0, px1, py1 = cx_ + 128, cy_ + 110, cx_ + BW - 22, cy_ + BH - 150
    db.rectangle([px0 + 6, py0 + 6, px1 + 6, py1 + 6], fill=(170, 170, 170))
    db.rectangle([px0, py0, px1, py1], fill=(250, 250, 250))
    words = TRUP(nm).split(' ')
    lines = []
    for w_ in words:
        if lines and len(lines[-1]) + 1 + len(w_) <= 10: lines[-1] += ' ' + w_
        else: lines.append(w_)
    pw = px1 - px0
    f = fit(db, lines, pw - 50, 360, font=FS, top=70, gap=10)
    draw_lines(db, lines, f, (px0 + px1) / 2, py0 + 70, 10, (20, 20, 20))
    ccx, ccy = (px0 + px1) / 2, py1 - 190
    for a in range(12):
        ax, ay = ccx + 52 * math.cos(a * math.pi / 6 - math.pi / 2), ccy + 52 * math.sin(a * math.pi / 6 - math.pi / 2)
        db.regular_polygon((ax, ay, 7), 5, fill=(20, 20, 20))
    db.ellipse([ccx - 16, ccy - 22, ccx + 16, ccy + 22], fill=(20, 20, 20))
    fk = ImageFont.truetype(FS, 34)
    db.text((ccx, py1 - 95), 'KÜTAHYA', font=fk, fill=(20, 20, 20), anchor='mm')
texB = os.path.join(OUT, 'T_Tabela_Cadde.png'); imgB.save(texB)

# ---- geometry ----
V, F, M, UV = [], [], [], []
def tile_uv(nm, u, v, flip):
    at, c, r = TILE[nm]
    if flip: u = 1 - u
    if at == 'A': return ((c + u) / COLS_, 1 - (r + 1 - v) / ROWS_)
    return ((c + u) / BC, 1 - (r + 1 - v) / BR)
CUR_C = [None]
def quad(vs, m, uvs):
    C = CUR_C[0]
    if C is not None:
        a_, b_, c_ = (mathutils.Vector(v) for v in vs[:3])
        n_ = (b_ - a_).cross(c_ - a_)
        fc = sum((mathutils.Vector(v) for v in vs), mathutils.Vector()) / 4
        if n_.dot(fc - mathutils.Vector(C)) < 0: vs = vs[::-1]; uvs = uvs[::-1]
    b = len(V); V.extend(vs); F.append((b, b + 1, b + 2, b + 3)); M.append(m); UV.extend(uvs)
import mathutils
from shapely.strtree import STRtree
BPOLYS = [shapely.make_valid(p) for p, t, i in bldgs]
BTREE = STRtree(BPOLYS)
def panel(x, y, zb, ang, w, h, th, nm, back, fm, em):
    ca, sa = math.cos(ang), math.sin(ang)
    def P(a, b_, c): return (x + a * ca - b_ * sa, y + a * sa + b_ * ca, zb + c)
    hx, ht = w / 2, th / 2
    CUR_C[0] = (x, y, zb + h / 2)
    quad([P(-hx, ht, 0), P(-hx, ht, h), P(hx, ht, h), P(hx, ht, 0)][::-1], fm,
         [tile_uv(nm, u, v, True) for u, v in [(0, 0), (0, 1), (1, 1), (1, 0)][::-1]])
    if back:
        quad([P(-hx, -ht, 0), P(hx, -ht, 0), P(hx, -ht, h), P(-hx, -ht, h)][::-1], fm,
             [tile_uv(nm, u, v, False) for u, v in [(0, 0), (1, 0), (1, 1), (0, 1)][::-1]])
    for a_, b2 in [((-hx, -ht), (-hx, ht)), ((hx, ht), (hx, -ht))]:
        quad([P(a_[0], a_[1], 0), P(b2[0], b2[1], 0), P(b2[0], b2[1], h), P(a_[0], a_[1], h)], em, [(0, 0)] * 4)
    quad([P(-hx, -ht, h), P(-hx, ht, h), P(hx, ht, h), P(hx, -ht, h)][::-1], em, [(0, 0)] * 4)
    quad([P(-hx, -ht, 0), P(hx, -ht, 0), P(hx, ht, 0), P(-hx, ht, 0)][::-1], em, [(0, 0)] * 4)
def wall_spot(x, y, maxd=12.0):
    p = Point(x, y); best = None
    for i in BTREE.query(p.buffer(maxd)):
        g = BPOLYS[int(i)]
        for poly in (g.geoms if hasattr(g, 'geoms') else [g]):
            if poly.geom_type != 'Polygon': continue
            ring = list(poly.exterior.coords)
            for k in range(len(ring) - 1):
                seg = LineString([ring[k], ring[k + 1]])
                if seg.length < 1.8: continue
                d_ = seg.distance(p)
                if d_ < maxd and (best is None or d_ < best[0]):
                    t_ = seg.project(p); t_ = min(max(t_, 0.9), seg.length - 0.9)
                    q = seg.interpolate(t_); (ax, ay), (bx, by) = ring[k], ring[k + 1]
                    L = seg.length; ux, uy = (bx - ax) / L, (by - ay) / L
                    nx, ny = -uy, ux
                    if poly.contains(Point(q.x + nx * 0.5, q.y + ny * 0.5)): nx, ny = -nx, -ny
                    best = (d_, q.x, q.y, nx, ny)
    return best
nwall = npole = ntot = 0
for nm, x, y, ang in signs:
    z = float(hz(x, y)) - 0.3
    if nm.endswith('Sokak'):
        ws = wall_spot(x, y)
        if ws:
            _, qx, qy, nx, ny = ws
            zq = float(hz(qx, qy)) - 0.3
            panel(qx + nx * 0.03, qy + ny * 0.03, zq + 2.6, math.atan2(-nx, ny), 1.4, 0.36, 0.04, nm, False, 0, 1)
            nwall += 1; continue
        CUR_C[0] = (x, y, z + 1.7)
        for k in range(8):
            a0, a1 = 2 * math.pi * k / 8, 2 * math.pi * (k + 1) / 8
            p0 = (x + 0.05 * math.cos(a0), y + 0.05 * math.sin(a0)); p1 = (x + 0.05 * math.cos(a1), y + 0.05 * math.sin(a1))
            quad([(p0[0], p0[1], z), (p1[0], p1[1], z), (p1[0], p1[1], z + 3.45), (p0[0], p0[1], z + 3.45)], 1, [(0, 0)] * 4)
        panel(x, y, z + 2.75, ang, 2.0, 0.5, 0.17, nm, True, 0, 1); npole += 1
    else:
        panel(x, y, z, ang + math.pi / 2, 1.25, 2.5, 0.24, nm, True, 2, 3); ntot += 1
print('wall', nwall, 'pole', npole, 'totem', ntot)
me = bpy.data.meshes.new('KT_Tabela'); me.from_pydata(V, [], F)
def texmat(name, path):
    m = bpy.data.materials.new(name); m.use_nodes = True
    bs_ = m.node_tree.nodes['Principled BSDF']; tn = m.node_tree.nodes.new('ShaderNodeTexImage'); tn.image = bpy.data.images.load(path)
    m.node_tree.links.new(tn.outputs['Color'], bs_.inputs['Base Color']); bs_.inputs['Roughness'].default_value = 0.45
    return m
def colmat(name, c):
    m = bpy.data.materials.new(name); m.use_nodes = True
    m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = c + (1,); m.diffuse_color = c + (1,); return m
for m in (texmat('M_TabelaSokak', texA), colmat('M_TabelaDirek', (0.45, 0.47, 0.5)), texmat('M_TabelaCadde', texB), colmat('M_TabelaCini', (0.06, 0.12, 0.42))):
    me.materials.append(m)
me.polygons.foreach_set('material_index', np.asarray(M, np.int32))
uvl = me.uv_layers.new(name='UVMap'); uvl.data.foreach_set('uv', np.asarray(UV, np.float32).ravel())
me.validate(); me.update()
ob = bpy.data.objects.new('KT_Tabela', me); bpy.context.scene.collection.objects.link(ob)
bpy.ops.object.select_all(action='DESELECT')
for o in list(bpy.data.objects):
    if o.name != 'KT_Tabela': bpy.data.objects.remove(o)
ob.select_set(True)
bpy.ops.export_scene.fbx(filepath=os.path.join(OUT, 'KT_Tabela.fbx'), use_selection=True, apply_scale_options='FBX_SCALE_ALL',
                         axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE', add_leaf_bones=False, bake_anim=False,
                         use_triangles=True, path_mode='COPY', embed_textures=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'tabela.blend'))
json.dump([{'ad': s[0], 'x': round(s[1], 1), 'y': round(s[2], 1)} for s in signs], open(os.path.join(OUT, 'tabelalar.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
