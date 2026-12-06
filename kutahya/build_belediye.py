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


# ================= KT_Belediye: Kütahya Belediyesi (OSM way 984942724) after Onur's drone photo =================
from PIL import Image, ImageDraw, ImageFont
import mathutils
from shapely.geometry.polygon import orient
import xml.etree.ElementTree as ET
EXTRA_OSM = sys.argv[4]
NDP = {}; g_ids = None
for f_ in (OSM, EXTRA_OSM):
    r_ = ET.parse(f_).getroot()
    for e in r_.iter('node'): NDP[e.get('id')] = proj(float(e.get('lat')), float(e.get('lon')))
    for w in r_.iter('way'):
        if w.get('id') == '984942724': g_ids = [x.get('ref') for x in w.findall('nd')]
fp = orient(Polygon([NDP[i] for i in g_ids]).buffer(0).simplify(0.3).buffer(0.4, join_style='mitre'), 1.0)
# Atatürk Bulvarı (front street)
atb = unary_union([LineString(geom_xy(w)) for w in ways if w.get('tags', {}).get('name') == 'Atatürk Bulvarı' and len(geom_xy(w)) > 1])
def save(img, n): p = os.path.join(OUT, n); img.save(p); return p
def podium():
    W_, H_ = 256, 512; img = Image.new('RGB', (W_, H_), (216, 205, 182)); d = ImageDraw.Draw(img)
    for y in range(0, H_, 24): d.rectangle([0, y, W_, y + 1], fill=(190, 178, 152))
    d.rectangle([48, 40, 208, 480], fill=(60, 70, 80))
    for y in range(40, 480, 110): d.rectangle([48, y, 208, y + 4], fill=(91, 104, 116))
    d.rectangle([126, 40, 130, 480], fill=(135, 150, 163)); return img
def upper():
    W_, H_ = 256, 512; img = Image.new('RGB', (W_, H_), (61, 64, 69)); d = ImageDraw.Draw(img); fh = H_ // 4
    for f in range(4):
        y = f * fh
        d.rectangle([44, y + 14, 212, y + fh - 14], fill=(233, 231, 226))
        for yy in range(y + 18, y + fh - 18, 12):
            for xx in range(48, 204, 12): d.polygon([(xx, yy + 5), (xx + 5, yy), (xx + 10, yy + 5), (xx + 5, yy + 10)], outline=(125, 129, 134))
        d.rectangle([68, y + 26, 188, y + fh - 26], fill=(38, 49, 60))
        d.rectangle([126, y + 26, 130, y + fh - 26], fill=(185, 192, 199)); d.rectangle([68, y + fh // 2 - 2, 188, y + fh // 2 + 1], fill=(185, 192, 199))
    return img
def sign():
    img = Image.new('RGB', (1024, 96), (22, 24, 27)); d = ImageDraw.Draw(img)
    f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 52)
    d.text((512, 50), 'T.C. KÜTAHYA BELEDİYESİ', font=f, fill=(217, 180, 90), anchor='mm'); return img
def flag():
    W_, H_ = 256, 384; img = Image.new('RGB', (W_, H_), (227, 10, 23)); d = ImageDraw.Draw(img)
    cx, cy, R = W_ * 0.42, H_ * 0.45, W_ * 0.27
    d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=(255, 255, 255))
    d.ellipse([cx + R * 0.25 - R * 0.8, cy - R * 0.8, cx + R * 0.25 + R * 0.8, cy + R * 0.8], fill=(227, 10, 23))
    sx, sr = cx + R * 0.95, R * 0.33
    d.polygon([(sx + math.cos(-math.pi / 2 + k * math.pi / 5) * (sr * 0.4 if k % 2 else sr), cy + math.sin(-math.pi / 2 + k * math.pi / 5) * (sr * 0.4 if k % 2 else sr)) for k in range(10)], fill=(255, 255, 255))
    return img
def solid(c): return Image.new('RGB', (16, 16), c)
TEXP = {'M_BelPodyum': save(podium(), 'T_BelPodyum.png'), 'M_BelUst': save(upper(), 'T_BelUst.png'), 'M_BelYazi': save(sign(), 'T_BelYazi.png'),
        'M_BelBayrak': save(flag(), 'T_BelBayrak.png'), 'M_BelCati': save(solid((75, 78, 83)), 'T_BelCati.png'),
        'M_BelTraverten': save(solid((220, 210, 189)), 'T_BelTraverten.png'), 'M_BelSiyah': save(solid((22, 24, 27)), 'T_BelSiyah.png'),
        'M_BelSu': save(solid((63, 127, 154)), 'T_BelSu.png'), 'M_BelZemin': save(solid((142, 140, 136)), 'T_BelZemin.png')}
MATS = list(TEXP); MI = {n: i for i, n in enumerate(MATS)}
V, F, FM, UV = [], [], [], []
def quad(p, m, uv):
    b = len(V); V.extend(p); F.append((b, b + 1, b + 2, b + 3)); FM.append(MI[m]); UV.extend(uv)
def poly_cap(poly, z, m, down=False):
    v, tri = tri_poly(poly, 1e9)
    if v is None: return
    b = len(V); V.extend([(x, y, z) for x, y in v])
    for f in tri:
        f = [int(k) + b for k in f]
        a_, b_, c_ = (mathutils.Vector(V[k]) for k in f)
        if ((b_ - a_).cross(c_ - a_).z > 0) == down: f = f[::-1]
        F.append(tuple(f)); FM.append(MI[m]); UV.extend([(V[k][0] / 4, V[k][1] / 4) for k in f])
def obox(cx, cy, z0, sx, sy, sz, ang, m, mfront=None, rtop=1.0):
    """box (or frustum when rtop<1) with outward faces; +y local face uses mfront with full 0..1 UV"""
    ca, sa = math.cos(ang), math.sin(ang)
    def P(a, b_, c, k=1.0): return (cx + a * k * ca - b_ * k * sa, cy + a * k * sa + b_ * k * ca, z0 + c)
    hx, hy = sx / 2, sy / 2
    B = [P(-hx, -hy, 0), P(hx, -hy, 0), P(hx, hy, 0), P(-hx, hy, 0)]
    T = [P(-hx, -hy, sz, rtop), P(hx, -hy, sz, rtop), P(hx, hy, sz, rtop), P(-hx, hy, sz, rtop)]
    u4 = [(0, 0), (1, 0), (1, 1), (0, 1)]
    quad([B[0], B[1], T[1], T[0]], m, u4); quad([B[1], B[2], T[2], T[1]], m, u4)
    quad([B[2], B[3], T[3], T[2]], mfront or m, u4)   # +y face, seen from outside: B2 -> B3 goes right-to-left... fixed below
    quad([B[3], B[0], T[0], T[3]], m, u4)
    quad([T[0], T[1], T[2], T[3]], m, u4); quad([B[3], B[2], B[1], B[0]], m, u4)
ext = np.array(fp.exterior.coords)
_hh = hz(ext[:, 0], ext[:, 1]); ymin = float(_hh.min()) - 0.5
y0 = float(_hh.max()) + 4.7          # Unreal zemininde 5 m yukarıda oturuyor (Onur denedi: Z=500)
print('arazi min/max', float(_hh.min()), float(_hh.max()))
yP, yT = y0 + 9.5, y0 + 25.0
rg = list(fp.exterior.coords)
for (za, zb, m) in ((ymin - 1.0, yP, 'M_BelPodyum'), (yP, yT, 'M_BelUst')):
    for i in range(len(rg) - 1):
        (x1, y1), (x2, y2) = rg[i], rg[i + 1]; L = math.hypot(x2 - x1, y2 - y1); nb = max(1, round(L / 5.0))
        quad([(x1, y1, za), (x2, y2, za), (x2, y2, zb), (x1, y1, zb)], m, [(0, 0), (nb, 0), (nb, 1), (0, 1)])
# roof: flat cap + wide sloped eave (2.6 m) with fascia and soffit, brackets underneath
poly_cap(fp, yT + 2.2, 'M_BelCati')
eave = orient(fp.buffer(2.6, join_style='mitre', mitre_limit=3.0), 1.0)
er = list(eave.exterior.coords)
if len(er) == len(rg):
    for i in range(len(rg) - 1):
        a, b2, oa, ob = rg[i], rg[i + 1], er[i], er[i + 1]
        quad([(oa[0], oa[1], yT + 0.9), (ob[0], ob[1], yT + 0.9), (b2[0], b2[1], yT + 2.2), (a[0], a[1], yT + 2.2)], 'M_BelCati', [(0, 0), (1, 0), (1, 1), (0, 1)])
        quad([(oa[0], oa[1], yT + 0.3), (ob[0], ob[1], yT + 0.3), (ob[0], ob[1], yT + 0.9), (oa[0], oa[1], yT + 0.9)], 'M_BelSiyah', [(0, 0), (1, 0), (1, 1), (0, 1)])
        quad([(b2[0], b2[1], yT), (ob[0], ob[1], yT + 0.3), (oa[0], oa[1], yT + 0.3), (a[0], a[1], yT)], 'M_BelCati', [(0, 0), (1, 0), (1, 1), (0, 1)])
else:
    print('eave ring mismatch, flat eave'); poly_cap(eave, yT + 0.3, 'M_BelCati', down=True); poly_cap(eave, yT + 0.9, 'M_BelCati')
nbr = 0
for i in range(len(rg) - 1):
    (x1, y1), (x2, y2) = rg[i], rg[i + 1]; L = math.hypot(x2 - x1, y2 - y1)
    ux, uy = (x2 - x1) / L, (y2 - y1) / L; nx, ny = uy, -ux
    s_ = 1.2
    while s_ < L - 0.6:
        bx, by = x1 + ux * s_ + nx * 1.1, y1 + uy * s_ + ny * 1.1
        obox(bx, by, yT - 0.9, 0.35, 2.2, 1.0, math.atan2(uy, ux), 'M_BelCati'); nbr += 1; s_ += 2.5
# front run: merge collinear edges, pick the long run closest to Atatürk Bulvarı
runs = []
for i in range(len(rg) - 1):
    (x1, y1), (x2, y2) = rg[i], rg[i + 1]; a_ = math.atan2(y2 - y1, x2 - x1)
    if runs and abs(((a_ - runs[-1][2]) + math.pi) % (2 * math.pi) - math.pi) < math.radians(8): runs[-1][1] = (x2, y2)
    else: runs.append([(x1, y1), (x2, y2), a_])
best = max(runs, key=lambda r: math.dist(r[0], r[1]) - 0.5 * LineString([r[0], r[1]]).distance(atb))
(x1, y1), (x2, y2), _ = best; L = math.dist((x1, y1), (x2, y2))
ux, uy = (x2 - x1) / L, (y2 - y1) / L; nx, ny = uy, -ux
mx, my = (x1 + x2) / 2, (y1 + y2) / 2
def at(cu, cn): return (mx + ux * cu + nx * cn, my + uy * cu + ny * cn)
yg = float(hz(*at(0, 4))) - 0.2; colH = yP + 3 - yg
fang = math.atan2(uy, ux)
for k in range(6):
    cx, cy = at(-12.5 + k * 5, 4.5)
    obox(cx, cy, yg, 1.3, 1.3, colH, fang, 'M_BelTraverten', rtop=0.5)
sx, sy = at(0, 4.5)
obox(sx, sy, yg + colH, 31, 2.4, 2.6, fang, 'M_BelSiyah')
# sign plate on the outward face of the band
hx = 15.5
p0 = (sx + nx * 1.21 - ux * hx, sy + ny * 1.21 - uy * hx); p1 = (sx + nx * 1.21 + ux * hx, sy + ny * 1.21 + uy * hx)
quad([(p1[0], p1[1], yg + colH + 0.1), (p0[0], p0[1], yg + colH + 0.1), (p0[0], p0[1], yg + colH + 2.5), (p1[0], p1[1], yg + colH + 2.5)][::-1], 'M_BelYazi', [(1, 0), (0, 0), (0, 1), (1, 1)][::-1])
px, py = at(0, 3.5); obox(px, py, yg - 0.2, 32, 8, 0.45, fang, 'M_BelZemin')
# flag on the facade left of the entrance (double sided thin box)
fx, fy = at(-22, 0.45)
for side in (1, -1):
    o = 0.06 * side
    a_ = (fx + nx * o - ux * 3.5, fy + ny * o - uy * 3.5); b_ = (fx + nx * o + ux * 3.5, fy + ny * o + uy * 3.5)
    zb, zt = yP - 9.0, yP + 1.5
    if side == 1: quad([(b_[0], b_[1], zb), (a_[0], a_[1], zb), (a_[0], a_[1], zt), (b_[0], b_[1], zt)][::-1], 'M_BelBayrak', [(1, 0), (0, 0), (0, 1), (1, 1)][::-1])
# fountains
for cu in (-11, 11):
    x, y = at(cu, 17); yy = float(hz(x, y))
    obox(x, y, yy - 0.3, 14, 6, 0.9, fang, 'M_BelSiyah')
    obox(x, y, yy + 0.5, 13.2, 5.2, 0.12, fang, 'M_BelSu')
    for k in range(-2, 3):
        jx, jy = at(cu + k * 2.4, 17); obox(jx, jy, yy + 0.6, 0.3, 0.3, 1.6, fang, 'M_BelSu', rtop=0.2)
print('belediye run', round(L, 1), 'brackets', nbr, 'y0', round(y0, 1))
me = bpy.data.meshes.new('KT_Belediye'); me.from_pydata([tuple(map(float, v)) for v in V], [], F)
me.polygons.foreach_set('material_index', np.asarray(FM, np.int32))
uvl = me.uv_layers.new(name='UVMap'); uvl.data.foreach_set('uv', np.asarray(UV, np.float32).ravel())
for n_ in MATS:
    m = bpy.data.materials.new(n_); m.use_nodes = True
    bs_ = m.node_tree.nodes['Principled BSDF']; tn = m.node_tree.nodes.new('ShaderNodeTexImage'); tn.image = bpy.data.images.load(TEXP[n_])
    m.node_tree.links.new(tn.outputs['Color'], bs_.inputs['Base Color']); bs_.inputs['Roughness'].default_value = 0.2 if n_ == 'M_BelSu' else 0.7
    me.materials.append(m)
me.validate(); me.update()
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
ob = bpy.data.objects.new('KT_Belediye', me); bpy.context.scene.collection.objects.link(ob); ob.select_set(True)
print('faces', len(me.polygons))
bpy.ops.export_scene.fbx(filepath=os.path.join(OUT, 'KT_Belediye.fbx'), use_selection=True, apply_scale_options='FBX_SCALE_ALL',
                         axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE', add_leaf_bones=False, bake_anim=False,
                         use_triangles=True, path_mode='COPY', embed_textures=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'belediye.blend'))
json.dump({'giris': [round(mx, 1), round(my, 1)], 'normal': [round(nx, 3), round(ny, 3)], 'y0': round(y0, 2)}, open(os.path.join(OUT, 'belediye.json'), 'w'))
