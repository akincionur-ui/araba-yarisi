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

# ---------------- helpers ----------------
def tri_poly(poly, max_area=30.0):
    """constrained triangulation of a polygon with holes; returns verts(2d), tris"""
    V, S_, holes = [], [], []
    def ring(coords):
        c = list(coords)[:-1]
        if len(c) < 3: return
        base = len(V)
        V.extend(c)
        for i in range(len(c)): S_.append((base + i, base + (i + 1) % len(c)))
    ring(poly.exterior.coords)
    for h in poly.interiors:
        if len(h.coords) < 4: continue
        ring(h.coords)
        hp = Polygon(h)
        holes.append(hp.representative_point().coords[0])
    A = {'vertices': np.array(V), 'segments': np.array(S_)}
    if holes: A['holes'] = np.array(holes)
    try:
        B = tr.triangulate(A, f'pqa{max_area}')
    except Exception:
        return None, None
    if 'triangles' not in B: return None, None
    return B['vertices'], B['triangles']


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

import xml.etree.ElementTree as ET
root = ET.parse(OSM).getroot()
NDP = {e.get('id'): proj(float(e.get('lat')), float(e.get('lon'))) for e in root.iter('node')}
osm_way = {w.get('id'): [NDP[x.get('ref')] for x in w.findall('nd') if x.get('ref') in NDP] for w in root.iter('way')}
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
    if not (X0 < cxm < X1 and Y0 < cym < Y1) or (abs(cxm) <= HX + 50 and abs(cym) <= HY + 50): continue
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

for m in minarets:
    x, y = proj(m['lat'], m['lon'])
    if in_new(x, y) and not (abs(x) <= HX + 50 and abs(y) <= HY + 50): minaret(x, y, float(hz(x, y)), h=32.0, r=1.2)
# ---------- build mesh, fix normals, box-project UVs ----------
me = bpy.data.meshes.new('KT_Ek_Camiler'); me.from_pydata([tuple(map(float, v)) for v in V], [], F)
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
ob = bpy.data.objects.new('KT_Ek_Camiler', me); bpy.context.scene.collection.objects.link(ob)
ob.select_set(True)
print('faces', len(me.polygons), 'verts', len(me.vertices))
bpy.ops.export_scene.fbx(filepath=os.path.join(OUT, 'KT_Ek_Camiler.fbx'), use_selection=True, apply_scale_options='FBX_SCALE_ALL',
                         axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE', add_leaf_bones=False, bake_anim=False,
                         use_triangles=True, path_mode='COPY', embed_textures=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'ek_camiler.blend'))
