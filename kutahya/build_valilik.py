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


# ================= KT_Valilik: Kütahya Valiliği (OSM way 852409707) =================
from PIL import Image, ImageDraw
import bmesh, mathutils
from shapely.geometry.polygon import orient
import xml.etree.ElementTree as ET
root = ET.parse(OSM).getroot()
NDP = {e.get('id'): proj(float(e.get('lat')), float(e.get('lon'))) for e in root.iter('node')}
g = None
for w in root.iter('way'):
    if w.get('id') == '852409707': g = [NDP[x.get('ref')] for x in w.findall('nd') if x.get('ref') in NDP]
fp = orient(Polygon(g).buffer(0).simplify(0.4).buffer(0.5, join_style='mitre'), 1.0)
YEL, YEL2, BRN, CRM, GLS = (232, 200, 40), (214, 182, 30), (92, 52, 34), (238, 222, 150), (40, 56, 80)
BAYW, FLH, GFH = 3.6, 3.5, 4.2
def save(img, n): p = os.path.join(OUT, n); img.save(p); return p
def facade(kind):
    W_, H_ = 256, 256; img = Image.new('RGB', (W_, H_), YEL); d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 14, H_], fill=BRN); d.rectangle([W_ - 14, 0, W_, H_], fill=BRN)   # pilasters
    wx0, wx1 = 78, 178
    if kind == 'ust':
        d.rectangle([wx0 - 10, 70, wx1 + 10, 220], fill=CRM); d.ellipse([wx0 - 10, 20, wx1 + 10, 120], fill=CRM)
        d.rectangle([wx0, 70, wx1, 210], fill=GLS); d.ellipse([wx0, 30, wx1, 110], fill=GLS)
        d.line([128, 30, 128, 210], fill=CRM, width=6)
    else:
        top = 40 if kind == 'kat' else 70
        d.rectangle([wx0 - 10, top - 10, wx1 + 10, 220], fill=CRM); d.rectangle([wx0, top, wx1, 210], fill=GLS)
        d.line([128, top, 128, 210], fill=CRM, width=6); d.line([wx0, (top + 210) // 2, wx1, (top + 210) // 2], fill=CRM, width=5)
        d.rectangle([wx0 - 16, 220, wx1 + 16, 232], fill=CRM)   # sill
    if kind == 'zemin': d.rectangle([0, 0, W_, 22], fill=BRN)   # brown belt between ground floor and first floor
    return img
def kule():
    W_, H_ = 512, 1024; img = Image.new('RGB', (W_, H_), YEL); d = ImageDraw.Draw(img)
    CB, CT, CW = (30, 70, 150), (40, 150, 160), (240, 240, 230)
    d.rectangle([40, 60, W_ - 40, H_ - 40], fill=CB)                          # çini frame
    for y in range(60, H_ - 40, 32):
        for x in (40, W_ - 72):
            d.ellipse([x + 6, y + 6, x + 26, y + 26], fill=CW); d.ellipse([x + 12, y + 12, x + 20, y + 20], fill=(190, 40, 40))
    d.rectangle([80, 100, W_ - 80, H_ - 40], fill=YEL2)
    d.rectangle([110, 120, W_ - 110, 330], fill=CB)                            # çini panel above the arch
    for y in range(130, 320, 40):
        for x in range(120, W_ - 120, 40):
            d.ellipse([x + 4, y + 4, x + 34, y + 34], fill=CT); d.ellipse([x + 13, y + 13, x + 25, y + 25], fill=CW)
    # pointed arch glass + wooden door
    ax0, ax1, atop, abot = 140, W_ - 140, 300, H_ - 40
    d.polygon([(ax0, 520), (ax0 + 20, 420), (W_ // 2, atop), (ax1 - 20, 420), (ax1, 520), (ax1, abot), (ax0, abot)], fill=(30, 50, 110))
    d.polygon([(ax0 + 40, 700), (ax0 + 50, 640), (W_ // 2, 590), (ax1 - 50, 640), (ax1 - 40, 700), (ax1 - 40, abot), (ax0 + 40, abot)], fill=(96, 54, 36))
    d.line([W_ // 2, 600, W_ // 2, abot], fill=(70, 40, 26), width=6)
    return img
TEXP = {'M_ValKat': save(facade('kat'), 'T_ValKat.png'), 'M_ValUst': save(facade('ust'), 'T_ValUst.png'),
        'M_ValZemin': save(facade('zemin'), 'T_ValZemin.png'), 'M_ValKule': save(kule(), 'T_ValKule.png'),
        'M_ValSari': save(Image.new('RGB', (16, 16), YEL), 'T_ValSari.png'), 'M_ValKahve': save(Image.new('RGB', (16, 16), BRN), 'T_ValKahve.png'),
        'M_ValCati': save(Image.new('RGB', (16, 16), (70, 40, 30)), 'T_ValCati.png')}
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
        up = (b_ - a_).cross(c_ - a_).z > 0
        if up == down: f = f[::-1]
        F.append(tuple(f)); FM.append(MI[m]); UV.extend([(V[k][0] / 4, V[k][1] / 4) for k in f])
def ring_wall(poly, z0, z1, m, uscale=1.0):
    rg = list(poly.exterior.coords)
    for i in range(len(rg) - 1):
        (x1, y1), (x2, y2) = rg[i], rg[i + 1]
        L = math.hypot(x2 - x1, y2 - y1)
        quad([(x1, y1, z0), (x2, y2, z0), (x2, y2, z1), (x1, y1, z1)], m, [(0, 0), (L / uscale, 0), (L / uscale, (z1 - z0) / uscale), (0, (z1 - z0) / uscale)])
ext = np.array(fp.exterior.coords)
zg = hz(ext[:, 0], ext[:, 1]); z0 = float(zg.min()) - 1.0; zf = float(zg.max()) + 0.15
# plinth up to floor level
ring_wall(fp, z0, zf, 'M_ValSari', 2.0)
# floors: ground + 3 normal + top floor with arched windows
levels = [('M_ValZemin', GFH)] + [('M_ValKat', FLH)] * 3 + [('M_ValUst', FLH)]
rg = list(fp.exterior.coords)
z = zf
for m, h in levels:
    for i in range(len(rg) - 1):
        (x1, y1), (x2, y2) = rg[i], rg[i + 1]
        L = math.hypot(x2 - x1, y2 - y1)
        nb = max(1, round(L / BAYW))
        if L < 2.0:
            quad([(x1, y1, z), (x2, y2, z), (x2, y2, z + h), (x1, y1, z + h)], 'M_ValSari', [(0, 0), (L / 2, 0), (L / 2, h / 2), (0, h / 2)])
        else:
            quad([(x1, y1, z), (x2, y2, z), (x2, y2, z + h), (x1, y1, z + h)], m, [(0, 0), (nb, 0), (nb, 1), (0, 1)])
    z += h
ztop = z
# brown belt above ground floor (thin ring)
belt = orient(fp.buffer(0.18, join_style='mitre'), 1.0)
ring_wall(belt, zf + GFH - 0.05, zf + GFH + 0.3, 'M_ValKahve', 2.0)
poly_cap(belt.difference(fp) if belt.difference(fp).geom_type == 'Polygon' else belt, zf + GFH + 0.3, 'M_ValKahve')
# wide brown eaves + stepped dark roof
eave = orient(fp.buffer(1.3, join_style='mitre'), 1.0)
ring_wall(eave, ztop, ztop + 0.45, 'M_ValKahve', 2.0)
poly_cap(eave, ztop, 'M_ValKahve', down=True)
poly_cap(eave, ztop + 0.45, 'M_ValCati')
zr = ztop + 0.45
for k, inset in enumerate((2.5, 5.5, 9.0)):
    ip = fp.buffer(-inset + 1.3, join_style='mitre')
    if ip.is_empty: break
    ips = [ip] if ip.geom_type == 'Polygon' else [p for p in ip.geoms if p.area > 10]
    for p_ in ips:
        p_ = orient(p_, 1.0)
        ring_wall(p_, zr, zr + 1.1, 'M_ValCati', 2.0); poly_cap(p_, zr + 1.1, 'M_ValCati')
    zr += 1.1
# entrance tower: on the longest wall facing the nearest main road (towards Zafer Meydanı / Vazo side)
best = None
for i in range(len(rg) - 1):
    (x1, y1), (x2, y2) = rg[i], rg[i + 1]; L = math.hypot(x2 - x1, y2 - y1)
    if L < 10: continue
    mid = Point((x1 + x2) / 2, (y1 + y2) / 2); ux_, uy_ = (x2 - x1) / L, (y2 - y1) / L; vx_, vy_ = 326.8 - mid.x, -118.3 - mid.y; vl_ = math.hypot(vx_, vy_)
    sc_ = (uy_ * vx_ - ux_ * vy_) / vl_ * 30 + L * 0.5
    if best is None or sc_ > best[0]: best = (sc_, x1, y1, x2, y2, L)
_, x1, y1, x2, y2, L = best
ux, uy = (x2 - x1) / L, (y2 - y1) / L; nx, ny = uy, -ux       # outward (ccw ring)
cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
TW, TD, TH = 8.5, 1.8, (ztop - zf) + 3.5
def T(a, b_, c): return (cx + a * ux + b_ * nx, cy + a * uy + b_ * ny, zf + c)
hw = TW / 2
# front (textured) and sides/top (yellow)
quad([T(-hw, TD, -1.2), T(hw, TD, -1.2), T(hw, TD, TH), T(-hw, TD, TH)], 'M_ValKule', [(0, 0), (1, 0), (1, 1), (0, 1)])
quad([T(hw, TD, -1.2), T(hw, -0.3, -1.2), T(hw, -0.3, TH), T(hw, TD, TH)], 'M_ValSari', [(0, 0), (1, 0), (1, 4), (0, 4)])
quad([T(-hw, -0.3, -1.2), T(-hw, TD, -1.2), T(-hw, TD, TH), T(-hw, -0.3, TH)], 'M_ValSari', [(0, 0), (1, 0), (1, 4), (0, 4)])
quad([T(-hw, TD, TH), T(hw, TD, TH), T(hw, -0.3, TH), T(-hw, -0.3, TH)], 'M_ValSari', [(0, 0), (1, 0), (1, 1), (0, 1)])
# tower cap cornice
ccx, ccy = cx + nx * (TD / 2 - 0.15), cy + ny * (TD / 2 - 0.15)
cap = [(-hw - 0.3, -0.3 - TD / 2), (hw + 0.3, -0.3 - TD / 2), (hw + 0.3, TD / 2 + 0.3), (-hw - 0.3, TD / 2 + 0.3)]
capw = [(ccx + a * ux + b_ * nx, ccy + a * uy + b_ * ny) for a, b_ in cap]
cp = orient(Polygon(capw), 1.0)
ring_wall(cp, zf + TH, zf + TH + 0.5, 'M_ValSari', 2.0); poly_cap(cp, zf + TH + 0.5, 'M_ValSari'); poly_cap(cp, zf + TH, 'M_ValSari', down=True)
print('valilik floors', len(levels), 'top', round(ztop - zf, 1), 'tower on wall', round(L, 1))

me = bpy.data.meshes.new('KT_Valilik'); me.from_pydata([tuple(map(float, v)) for v in V], [], F)
me.polygons.foreach_set('material_index', np.asarray(FM, np.int32))
uvl = me.uv_layers.new(name='UVMap')
# loops are in face order -> UV list matches
uvs = []
for f, poly in zip(F, me.polygons): pass
uvl.data.foreach_set('uv', np.asarray(UV, np.float32).ravel())
for n_ in MATS:
    m = bpy.data.materials.new(n_); m.use_nodes = True
    bs_ = m.node_tree.nodes['Principled BSDF']; tn = m.node_tree.nodes.new('ShaderNodeTexImage'); tn.image = bpy.data.images.load(TEXP[n_])
    m.node_tree.links.new(tn.outputs['Color'], bs_.inputs['Base Color']); bs_.inputs['Roughness'].default_value = 0.7
    me.materials.append(m)
me.validate(); me.update()
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
ob = bpy.data.objects.new('KT_Valilik', me); bpy.context.scene.collection.objects.link(ob); ob.select_set(True)
print('faces', len(me.polygons))
bpy.ops.export_scene.fbx(filepath=os.path.join(OUT, 'KT_Valilik.fbx'), use_selection=True, apply_scale_options='FBX_SCALE_ALL',
                         axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE', add_leaf_bones=False, bake_anim=False,
                         use_triangles=True, path_mode='COPY', embed_textures=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'valilik.blend'))
json.dump({'merkez': [round(fp.centroid.x, 1), round(fp.centroid.y, 1)], 'kule': [round(cx, 1), round(cy, 1)], 'normal': [round(nx, 3), round(ny, 3)], 'zf': round(zf, 2)}, open(os.path.join(OUT, 'valilik.json'), 'w'))
