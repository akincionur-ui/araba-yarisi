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
LAT0, LON0 = (S + N) / 2, (W + E) / 2
KX = 111320.0 * math.cos(math.radians(LAT0)); KY = 110574.0
def proj(lat, lon): return ((lon - LON0) * KX, (lat - LAT0) * KY)
HX, HY = (E - W) / 2 * KX, (N - S) / 2 * KY
MARGIN = 250.0
random.seed(7)

# ---------------- terrain field ----------------
raw = np.frombuffer(open(HGT, 'rb').read(), '>i2').astype(np.float64)
n = int(math.sqrt(raw.size)); raw = raw.reshape(n, n)
raw[raw < -1000] = np.nan
if np.isnan(raw).any():
    m = np.nanmean(raw); raw = np.where(np.isnan(raw), m, raw)
STEP = 5.0
xs = np.arange(-HX - MARGIN, HX + MARGIN + 0.1, STEP)
ys = np.arange(-HY - MARGIN, HY + MARGIN + 0.1, STEP)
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
        if abs(x) > HX + 50 or abs(y) > HY + 50: continue
        landmarks.append({'ad': nm, 'x': round(x, 1), 'y': round(y, 1), 'z': round(float(hz(x, y)), 1),
                          'tur': t.get('amenity') or t.get('historic') or t.get('tourism') or t.get('man_made') or t.get('place') or ''})
minarets = [e for e in els if e['type'] == 'node' and e.get('tags', {}).get('tower:type') == 'minaret']
print(f'roads {len(roads)} bldgs {len(bldgs)} greens {len(greens)} water {len(waters)} walls {len(walls)} paved {len(paved)} minarets {len(minarets)} landmarks {len(landmarks)}')

clip = Polygon([(-HX - MARGIN, -HY - MARGIN), (HX + MARGIN, -HY - MARGIN), (HX + MARGIN, HY + MARGIN), (-HX - MARGIN, HY + MARGIN)])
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

# ================= KT_Simgeler: Kütahya Kalesi, Ulu Camii, Saat Kulesi, minareler =================
from PIL import Image, ImageDraw, ImageFont
import bmesh, mathutils
rnd = random.Random(5)
# ---------- textures ----------
def tex_stone(path, base, var, bw, bh, mortar, rows=8, size=512):
    img = Image.new('RGB', (size, size), mortar); d = ImageDraw.Draw(img)
    h = size // rows
    for r in range(rows):
        off = (r % 2) * bw // 2; x = -off
        while x < size:
            w = bw + rnd.randint(-bw // 4, bw // 4)
            c = tuple(max(0, min(255, base[i] + rnd.randint(-var, var))) for i in range(3))
            d.rectangle([x + 3, r * h + 3, x + w - 3, r * h + h - 3], fill=c)
            x += w
    img.save(path); return path
def tex_solid(path, c):
    img = Image.new('RGB', (16, 16), c)
    d = ImageDraw.Draw(img)
    for i in range(0, 16, 4): d.line([0, i, 16, i], fill=tuple(max(0, v - 8) for v in c))
    img.save(path); return path
def tex_clock(path):
    S_ = 512; img = Image.new('RGB', (S_, S_), (60, 55, 50)); d = ImageDraw.Draw(img)
    d.ellipse([20, 20, S_ - 20, S_ - 20], fill=(245, 240, 225), outline=(40, 36, 30), width=14)
    f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf', 46)
    rom = ['XII', 'I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI']
    for k in range(12):
        a = k * math.pi / 6; r = 180
        d.text((S_ / 2 + r * math.sin(a), S_ / 2 - r * math.cos(a)), rom[k], font=f, fill=(30, 26, 22), anchor='mm')
    # hands: 10:10
    for a, L, w in [(-60, 110, 14), (60, 165, 9)]:
        ar = math.radians(a); d.line([S_ / 2, S_ / 2, S_ / 2 + L * math.sin(ar), S_ / 2 - L * math.cos(ar)], fill=(20, 18, 15), width=w)
    d.ellipse([S_ / 2 - 14, S_ / 2 - 14, S_ / 2 + 14, S_ / 2 + 14], fill=(20, 18, 15))
    img.save(path); return path
TEX = {
    'M_KaleTas': (tex_stone(os.path.join(OUT, 'T_KaleTas.png'), (150, 132, 108), 22, 90, 64, (95, 85, 72)), 3.0),
    'M_CamiTas': (tex_stone(os.path.join(OUT, 'T_CamiTas.png'), (214, 200, 172), 12, 120, 64, (175, 165, 145)), 2.5),
    'M_Kursun': (tex_solid(os.path.join(OUT, 'T_Kursun.png'), (128, 134, 140)), 2.0),
    'M_CamiPencere': (tex_solid(os.path.join(OUT, 'T_CamiPencere.png'), (38, 44, 52)), 2.0),
    'M_Saat': (tex_clock(os.path.join(OUT, 'T_Saat.png')), 1.0),
    'M_SaatTas': (tex_stone(os.path.join(OUT, 'T_SaatTas.png'), (198, 178, 150), 14, 110, 64, (160, 145, 120)), 2.0),
}
MATS = list(TEX.keys())
MI = {n: i for i, n in enumerate(MATS)}
# ---------- geometry with shared verts per primitive ----------
V, F, FM = [], [], []
def addp(verts, faces, m):
    b = len(V); V.extend(verts)
    for f in faces: F.append(tuple(b + k for k in f)); FM.append(MI[m] if isinstance(m, str) else [MI[x] for x in m][0])
def prism_poly(pts, z0s, z1s, m, mtop=None, cap_bottom=True):
    """closed prism over polygon pts (list of xy), per-vertex bottom/top z"""
    n = len(pts)
    verts = [(x, y, z) for (x, y), z in zip(pts, z0s)] + [(x, y, z) for (x, y), z in zip(pts, z1s)]
    faces = [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)]
    b = len(V); V.extend(verts)
    for f in faces: F.append(tuple(b + k for k in f)); FM.append(MI[m])
    F.append(tuple(b + n + k for k in range(n))); FM.append(MI[mtop or m])
    if cap_bottom: F.append(tuple(b + k for k in range(n - 1, -1, -1))); FM.append(MI[m])
def box(cx, cy, z0, sx, sy, sz, ang, m, mtop=None):
    ca, sa = math.cos(ang), math.sin(ang)
    pts = [(cx + a * ca - b_ * sa, cy + a * sa + b_ * ca) for a, b_ in [(-sx / 2, -sy / 2), (sx / 2, -sy / 2), (sx / 2, sy / 2), (-sx / 2, sy / 2)]]
    prism_poly(pts, [z0] * 4, [z0 + sz] * 4, m, mtop)
def cyl(x, y, z0, h, r, seg, m, mtop=None, rtop=None):
    rtop = r if rtop is None else rtop
    n = seg; b = len(V)
    V.extend([(x + r * math.cos(2 * math.pi * k / n), y + r * math.sin(2 * math.pi * k / n), z0) for k in range(n)])
    V.extend([(x + rtop * math.cos(2 * math.pi * k / n), y + rtop * math.sin(2 * math.pi * k / n), z0 + h) for k in range(n)])
    for k in range(n): F.append((b + k, b + (k + 1) % n, b + n + (k + 1) % n, b + n + k)); FM.append(MI[m])
    F.append(tuple(b + n + k for k in range(n))); FM.append(MI[mtop or m])
    F.append(tuple(b + k for k in range(n - 1, -1, -1))); FM.append(MI[m])
def cone(x, y, z0, h, r, seg, m):
    b = len(V)
    V.extend([(x + r * math.cos(2 * math.pi * k / seg), y + r * math.sin(2 * math.pi * k / seg), z0) for k in range(seg)]); V.append((x, y, z0 + h))
    for k in range(seg): F.append((b + k, b + (k + 1) % seg, b + seg)); FM.append(MI[m])
    F.append(tuple(b + k for k in range(seg - 1, -1, -1))); FM.append(MI[m])
def dome(x, y, z0, r, m, seg=24, rings=8, drum=0.0, mdrum=None, wins=0):
    if drum > 0:
        cyl(x, y, z0, drum, r * 1.02, seg, mdrum or 'M_CamiTas')
        if wins:
            for k in range(wins):
                a = 2 * math.pi * (k + 0.5) / wins
                box(x + r * 1.02 * math.cos(a), y + r * 1.02 * math.sin(a), z0 + drum * 0.25, 0.22, 0.9, drum * 0.5, a, 'M_CamiPencere')
        z0 += drum
    b = len(V)
    for i in range(rings + 1):
        phi = (math.pi / 2) * i / rings
        if i == rings: V.append((x, y, z0 + r)); break
        for k in range(seg):
            th = 2 * math.pi * k / seg
            V.append((x + r * math.cos(phi) * math.cos(th), y + r * math.cos(phi) * math.sin(th), z0 + r * math.sin(phi)))
    top = len(V) - 1
    for i in range(rings - 1):
        for k in range(seg):
            a_ = b + i * seg + k; b2 = b + i * seg + (k + 1) % seg
            F.append((a_, b2, b2 + seg, a_ + seg)); FM.append(MI[m])
    for k in range(seg):
        a_ = b + (rings - 1) * seg + k; b2 = b + (rings - 1) * seg + (k + 1) % seg
        F.append((a_, b2, top)); FM.append(MI[m])
    F.append(tuple(b + k for k in range(seg - 1, -1, -1))); FM.append(MI[m])
    # finial
    cyl(x, y, z0 + r, 1.2, 0.08, 6, 'M_Kursun'); cone(x, y, z0 + r + 1.2, 0.6, 0.18, 6, 'M_Kursun')
def minaret(x, y, zg, h=38.0, r=1.4, mat='M_CamiTas'):
    cyl(x, y, zg - 0.5, 3.0, r * 1.35, 12, mat)                      # base
    cyl(x, y, zg + 2.5, h * 0.72, r, 12, mat)                        # shaft
    zs = zg + 2.5 + h * 0.72
    cyl(x, y, zs, 0.5, r * 1.9, 16, mat)                              # şerefe balcony
    cyl(x, y, zs + 0.5, 1.0, r * 1.85, 16, mat, rtop=r * 1.85)        # parapet
    cyl(x, y, zs + 0.5, h * 0.14, r * 0.85, 12, mat)                 # upper shaft
    cone(x, y, zs + 0.5 + h * 0.14, h * 0.2, r * 1.0, 12, 'M_Kursun')
    cyl(x, y, zs + 0.5 + h * 0.34, 1.6, 0.06, 6, 'M_Kursun')

# ---------- 1) Kütahya Kalesi ----------
osm_way = {}
import xml.etree.ElementTree as ET
root = ET.parse(OSM).getroot()
NDP = {e.get('id'): proj(float(e.get('lat')), float(e.get('lon'))) for e in root.iter('node')}
for w in root.iter('way'):
    osm_way[w.get('id')] = [NDP[x.get('ref')] for x in w.findall('nd') if x.get('ref') in NDP]
kale = LineString(osm_way['192214684'])
WALL_T, WALL_H, TOW_R, TOW_H = 2.4, 8.0, 4.2, 11.5
L = kale.length; nseg = int(L / 6.0)
ntow = 0
GATES = []
pts = [kale.interpolate(L * i / nseg) for i in range(nseg + 1)]
for i in range(nseg):
    a, b2 = pts[i], pts[i + 1]
    ang = math.atan2(b2.y - a.y, b2.x - a.x); sl = math.hypot(b2.x - a.x, b2.y - a.y)
    cx, cy = (a.x + b2.x) / 2, (a.y + b2.y) / 2
    nx, ny = -math.sin(ang), math.cos(ang)
    if road_poly.buffer(2.0).intersects(LineString([(a.x, a.y), (b2.x, b2.y)])): GATES.append((cx, cy)); continue
    hw = WALL_T / 2; ex = 0.15
    ca, sa = math.cos(ang), math.sin(ang)
    corners = [(cx - (sl / 2 + ex) * ca - hw * nx, cy - (sl / 2 + ex) * sa - hw * ny), (cx + (sl / 2 + ex) * ca - hw * nx, cy + (sl / 2 + ex) * sa - hw * ny),
               (cx + (sl / 2 + ex) * ca + hw * nx, cy + (sl / 2 + ex) * sa + hw * ny), (cx - (sl / 2 + ex) * ca + hw * nx, cy - (sl / 2 + ex) * sa + hw * ny)]
    zz = [float(hz(px, py)) for px, py in corners]
    prism_poly(corners, [z - 3.0 for z in zz], [z + WALL_H for z in zz], 'M_KaleTas')
    # merlons on both edges
    for side in (-1, 1):
        for k in range(3):
            t = (k + 0.5) / 3 - 0.5
            mx, my = cx + t * sl * ca + side * (hw - 0.3) * nx, cy + t * sl * sa + side * (hw - 0.3) * ny
            box(mx, my, float(hz(mx, my)) + WALL_H - 0.05, 1.0, 0.6, 1.2, ang, 'M_KaleTas')
# towers: at vertices of the OSM ring + every ~45 m
ring = osm_way['192214684'][:-1]
tpos = []
for k in range(len(ring)):
    (x1, y1), (x2, y2) = ring[k], ring[(k + 1) % len(ring)]
    tpos.append((x1, y1)); sl = math.hypot(x2 - x1, y2 - y1)
    for j in range(1, int(sl / 45.0) + 1):
        f = j / (int(sl / 45.0) + 1); tpos.append((x1 + (x2 - x1) * f, y1 + (y2 - y1) * f))
for x, y in tpos:
    if road_poly.buffer(TOW_R + 1.5).contains(Point(x, y)) or road_poly.intersects(Point(x, y).buffer(TOW_R + 0.5)): continue
    zg = float(hz(x, y)) - 0.0
    cyl(x, y, zg - 3.0, TOW_H + 3.0, TOW_R, 20, 'M_KaleTas')
    for k in range(10):
        a = 2 * math.pi * k / 10
        box(x + (TOW_R - 0.35) * math.cos(a), y + (TOW_R - 0.35) * math.sin(a), zg + TOW_H - 0.05, 1.1, 0.6, 1.3, a + math.pi / 2, 'M_KaleTas')
    ntow += 1
print('kale towers', ntow, 'wall segs', nseg, 'gate gaps', len(GATES))

# ---------- 2) Ulu Camii ----------
fp = Polygon(osm_way['192214685']).buffer(0.3, join_style='mitre')
rect = fp.minimum_rotated_rectangle
rc = list(rect.exterior.coords)[:4]
e1 = (rc[1][0] - rc[0][0], rc[1][1] - rc[0][1]); e2 = (rc[2][0] - rc[1][0], rc[2][1] - rc[1][1])
l1, l2 = math.hypot(*e1), math.hypot(*e2)
if l1 >= l2: ax_ = (e1[0] / l1, e1[1] / l1); LONG, SHORT = l1, l2
else: ax_ = (e2[0] / l2, e2[1] / l2); LONG, SHORT = l2, l1
if ax_[1] < 0: ax_ = (-ax_[0], -ax_[1])     # ax_ points north (towards the entrance / portico)
cmx, cmy = rect.centroid.x, rect.centroid.y
ang_m = math.atan2(ax_[1], ax_[0])
zg_m = float(min(hz(x, y) for x, y in rc)); zt_m = float(max(hz(x, y) for x, y in rc))
WALLH = 12.5
def M(a, b_):  # local (along axis a, across b_) -> world
    return (cmx + a * ax_[0] - b_ * ax_[1], cmy + a * ax_[1] + b_ * ax_[0])
PORT = 6.5
body_len = LONG - PORT
bc = -PORT / 2  # body centre along axis (body is the southern part)
box(*M(bc, 0), zg_m - 1.0, body_len, SHORT, (zt_m - zg_m) + WALLH + 1.0, ang_m, 'M_CamiTas')
# cornice
box(*M(bc, 0), zt_m + WALLH - 0.1, body_len + 0.8, SHORT + 0.8, 0.5, ang_m, 'M_CamiTas')
# windows on long sides (2 rows) and short south side
for row, zw in ((0, 2.2), (1, 7.0)):
    n = int(body_len / 5.0)
    for k in range(n):
        a = bc - body_len / 2 + (k + 0.5) * body_len / n
        for side in (-1, 1):
            box(*M(a, side * (SHORT / 2 + 0.02)), zt_m + zw, 1.4, 0.2, 2.6 if row == 0 else 2.0, ang_m, 'M_CamiPencere')
# main dome over the southern half + second dome over the north half of the prayer hall
rD = SHORT * 0.36
dome(*M(bc - body_len * 0.2, 0), zt_m + WALLH + 0.4, rD, 'M_Kursun', drum=2.6, mdrum='M_CamiTas', wins=12)
dome(*M(bc + body_len * 0.28, 0), zt_m + WALLH + 0.4, rD * 0.72, 'M_Kursun', drum=1.6, mdrum='M_CamiTas', wins=8)
# corner buttresses
for sa_, sb_ in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
    box(*M(bc + sa_ * (body_len / 2 - 0.6), sb_ * (SHORT / 2 + 0.3)), zg_m - 1.0, 1.6, 1.2, (zt_m - zg_m) + WALLH, ang_m, 'M_CamiTas')
# portico (son cemaat yeri): columns + 5 small domes
pa = LONG / 2 - PORT / 2
box(*M(pa, 0), zt_m + 6.2, PORT, SHORT, 0.8, ang_m, 'M_CamiTas')
for k in range(6):
    b_ = -SHORT / 2 + 0.5 + k * (SHORT - 1.0) / 5
    cyl(*M(LONG / 2 - 0.5, b_), zg_m - 0.5, (zt_m - zg_m) + 6.8, 0.38, 10, 'M_CamiTas')
for k in range(5):
    b_ = -SHORT / 2 + (k + 0.5) * SHORT / 5
    dome(*M(pa, b_), zt_m + 7.0, min(PORT, SHORT / 5) * 0.42, 'M_Kursun', seg=16, rings=5)
box(*M(pa - PORT / 2 + 0.3, 0), zg_m - 0.5, 0.6, SHORT, (zt_m - zg_m) + 7.0, ang_m, 'M_CamiTas')  # back wall of portico
# minaret: north-east corner
mx, my = M(LONG / 2 - PORT - 1.8, SHORT / 2 + 1.8)
if (M(0, 1)[0] - cmx) < 0: mx, my = M(LONG / 2 - PORT - 1.8, -SHORT / 2 - 1.8)   # pick the eastern side
minaret(mx, my, float(hz(mx, my)), h=40.0, r=1.5)
print('ulu camii', round(LONG, 1), 'x', round(SHORT, 1), 'axis', round(math.degrees(ang_m)))

# ---------- other OSM minarets (replace KT_Tarihi cylinders) ----------
for m in minarets:
    x, y = proj(m['lat'], m['lon'])
    minaret(x, y, float(hz(x, y)), h=32.0, r=1.2)

# ---------- 3) Saat Kulesi ----------
sx_, sy_ = proj(39.4193741, 29.9863585)
zs_ = float(hz(sx_, sy_))
# orient to nearest road
from shapely.ops import nearest_points
q = nearest_points(road_poly.boundary, Point(sx_, sy_))[0]
ang_s = math.atan2(q.y - sy_, q.x - sx_)
box(sx_, sy_, zs_ - 1.0, 5.6, 5.6, 2.0, ang_s, 'M_SaatTas')                 # stepped base
box(sx_, sy_, zs_ + 1.0, 4.8, 4.8, 1.2, ang_s, 'M_SaatTas')
box(sx_, sy_, zs_ + 2.2, 3.8, 3.8, 12.5, ang_s, 'M_SaatTas')                # shaft
for z_ in (6.5, 10.5):
    box(sx_, sy_, zs_ + z_, 4.1, 4.1, 0.35, ang_s, 'M_SaatTas')             # bands
box(sx_, sy_, zs_ + 14.7, 4.4, 4.4, 0.5, ang_s, 'M_SaatTas')                # clock storey base
box(sx_, sy_, zs_ + 15.2, 4.0, 4.0, 3.6, ang_s, 'M_SaatTas')                # clock storey
CLOCK = []
for k in range(4):
    a = ang_s + k * math.pi / 2
    cx_, cy_ = sx_ + 2.03 * math.cos(a), sy_ + 2.03 * math.sin(a)
    CLOCK.append(len(F))
    box(cx_, cy_, zs_ + 15.55, 0.08, 2.9, 2.9, a, 'M_Saat')
box(sx_, sy_, zs_ + 18.8, 4.6, 4.6, 0.45, ang_s, 'M_SaatTas')                # cornice
# open belfry with 4 corner posts + lead pyramid roof
for k in range(4):
    a = ang_s + math.pi / 4 + k * math.pi / 2
    box(sx_ + 1.55 * math.cos(a), sy_ + 1.55 * math.sin(a), zs_ + 19.25, 0.5, 0.5, 2.6, ang_s, 'M_SaatTas')
box(sx_, sy_, zs_ + 21.85, 4.2, 4.2, 0.35, ang_s, 'M_SaatTas')
b = len(V); ca, sa = math.cos(ang_s + math.pi / 4), math.sin(ang_s + math.pi / 4)
cone(sx_, sy_, zs_ + 22.2, 4.2, 2.95, 4, 'M_Kursun')
# rotate that 4-sided cone to align with tower
for i in range(b, len(V) - 1):
    x, y, z = V[i]; dx, dy = x - sx_, y - sy_
    V[i] = (sx_ + dx * math.cos(ang_s) - dy * math.sin(ang_s), sy_ + dx * math.sin(ang_s) + dy * math.cos(ang_s), z)
cyl(sx_, sy_, zs_ + 26.4, 1.5, 0.07, 6, 'M_Kursun')
print('saat kulesi', round(sx_, 1), round(sy_, 1), 'z', round(zs_, 1))

# ---------- 4) other mosques: dome + minaret on top of the v6 block ----------
osm_tags = {}
for w in root.iter('way'): osm_tags[w.get('id')] = {x.get('k'): x.get('v') for x in w.findall('tag')}
mins_xy = [proj(m['lat'], m['lon']) for m in minarets]
nmos = 0
for wid, t in osm_tags.items():
    if t.get('building') != 'mosque' or wid == '192214685': continue
    g = osm_way.get(wid, [])
    if len(g) < 4: continue
    poly = Polygon(g).buffer(0)
    if poly.area < 25: continue
    cxm, cym = poly.centroid.x, poly.centroid.y
    if abs(cxm) > HX + 50 or abs(cym) > HY + 50: continue
    ext = np.array(poly.exterior.coords)
    zf = float(hz(ext[:, 0], ext[:, 1]).max()) + 0.15
    ztop = zf + 3.1 * 3 + 0.3
    rr_ = poly.minimum_rotated_rectangle; rc_ = list(rr_.exterior.coords)[:4]
    sides = sorted([math.hypot(rc_[1][0] - rc_[0][0], rc_[1][1] - rc_[0][1]), math.hypot(rc_[2][0] - rc_[1][0], rc_[2][1] - rc_[1][1])])
    r = max(2.0, min(sides[0] * 0.38, 11.0))
    # dome sits over the inner part of the footprint
    ip = poly.buffer(-r * 0.6)
    dx, dy = (ip.centroid.x, ip.centroid.y) if not ip.is_empty else (cxm, cym)
    dome(dx, dy, ztop, r, 'M_Kursun', seg=20, rings=7, drum=max(0.8, r * 0.18), mdrum='M_CamiTas', wins=8 if r > 4 else 0)
    # minaret: skip if an OSM minaret is already close; else at the corner farthest from the road
    if not any(math.hypot(mx_ - cxm, my_ - cym) < 30 for mx_, my_ in mins_xy):
        best = max(rc_, key=lambda p: road_poly.distance(Point(p)))
        vx, vy = best[0] - cxm, best[1] - cym; vl = math.hypot(vx, vy) or 1
        mx_, my_ = best[0] + vx / vl * 1.4, best[1] + vy / vl * 1.4
        hgt = 22.0 + min(14.0, poly.area / 40.0)
        minaret(mx_, my_, float(hz(mx_, my_)), h=hgt, r=0.9 + min(0.5, poly.area / 1500.0))
    nmos += 1
print('other mosques', nmos)

# ---------- build mesh, fix normals, box-project UVs ----------
me = bpy.data.meshes.new('KT_Simgeler'); me.from_pydata([tuple(map(float, v)) for v in V], [], F)
me.polygons.foreach_set('material_index', np.asarray(FM, np.int32))
me.update()
bm = bmesh.new(); bm.from_mesh(me)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
uvl = bm.loops.layers.uv.new('UVMap')
for f in bm.faces:
    mname = MATS[f.material_index]; sc_ = TEX[mname][1]
    n = f.normal
    if mname == 'M_Saat':
        if abs(n.z) > 0.5:
            for lp in f.loops: lp[uvl].uv = (0.02, 0.02)
            continue
        c = f.calc_center_median(); t = mathutils.Vector((0, 0, 1)).cross(n).normalized()
        # thin side faces get a corner of the texture
        if f.calc_area() < 1.0:
            for lp in f.loops: lp[uvl].uv = (0.02, 0.02)
            continue
        for lp in f.loops:
            d = lp.vert.co - c
            lp[uvl].uv = (0.5 + d.dot(t) / 2.9, 0.5 + d.z / 2.9)
        continue
    ax = max(range(3), key=lambda i: abs(n[i]))
    for lp in f.loops:
        co = lp.vert.co
        if ax == 2: u, v = co.x, co.y
        else:
            t = mathutils.Vector((-n.y, n.x, 0)).normalized() if (n.x or n.y) else mathutils.Vector((1, 0, 0))
            u, v = co.x * t.x + co.y * t.y, co.z
        lp[uvl].uv = (u / sc_, v / sc_)
bm.to_mesh(me); bm.free()
for n_ in MATS:
    m = bpy.data.materials.new(n_); m.use_nodes = True
    bs_ = m.node_tree.nodes['Principled BSDF']; tn = m.node_tree.nodes.new('ShaderNodeTexImage'); tn.image = bpy.data.images.load(TEX[n_][0])
    m.node_tree.links.new(tn.outputs['Color'], bs_.inputs['Base Color']); bs_.inputs['Roughness'].default_value = 0.35 if n_ == 'M_Kursun' else 0.8
    if n_ == 'M_Kursun': bs_.inputs['Metallic'].default_value = 0.6
    me.materials.append(m)
me.validate(); me.update()
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
ob = bpy.data.objects.new('KT_Simgeler', me); bpy.context.scene.collection.objects.link(ob)
ob.select_set(True)
print('faces', len(me.polygons), 'verts', len(me.vertices))
bpy.ops.export_scene.fbx(filepath=os.path.join(OUT, 'KT_Simgeler.fbx'), use_selection=True, apply_scale_options='FBX_SCALE_ALL',
                         axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE', add_leaf_bones=False, bake_anim=False,
                         use_triangles=True, path_mode='COPY', embed_textures=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'simgeler.blend'))
json.dump({'kale_merkez': [round(kale.centroid.x, 1), round(kale.centroid.y, 1)], 'ulu_camii': [round(cmx, 1), round(cmy, 1)],
           'saat_kulesi': [round(sx_, 1), round(sy_, 1)]}, open(os.path.join(OUT, 'simgeler.json'), 'w'))
