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

def new_obj(name, verts, faces, mat_names, face_mats=None, uvs=None, cols=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, f)) for f in faces])
    for mn in mat_names:
        m = bpy.data.materials.get(mn) or bpy.data.materials.new(mn)
        me.materials.append(m)
    if face_mats is not None:
        me.polygons.foreach_set('material_index', np.asarray(face_mats, dtype=np.int32))
    if uvs is not None:
        uv = me.uv_layers.new(name='UVMap')
        uv.data.foreach_set('uv', np.asarray(uvs, dtype=np.float32).ravel())
    if cols is not None:
        ca = me.color_attributes.new('Col', 'BYTE_COLOR', 'CORNER')
        ca.data.foreach_set('color', np.asarray(cols, dtype=np.float32).ravel())
    me.validate(); me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob

def surface_mesh(polys, lift, name, mat, uv_scale=4.0, max_area=20.0):
    V3, F, UV = [], [], []
    for p in polys:
        v, t = tri_poly(p, max_area)
        if v is None: continue
        base = len(V3)
        z = hz(v[:, 0], v[:, 1]) + lift
        V3.extend(np.column_stack([v, z]).tolist())
        F.extend((t + base).tolist())
    if not F: return None
    V3 = np.array(V3)
    uvs = [(V3[i, 0] / uv_scale, V3[i, 1] / uv_scale) for f in F for i in f]
    return new_obj(name, V3, F, [mat], uvs=uvs)

# ---------------- scene reset ----------------
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene; sc.unit_settings.system = 'METRIC'; sc.unit_settings.scale_length = 1.0

# ---------------- roads, sidewalks, plazas, water, green ----------------
road_polys = clean(road_poly)
walk_polys = clean(walk_poly)
o_road = surface_mesh(road_polys, 0.12, 'KT_Ek_Yollar', 'M_Asfalt', uv_scale=6.0)
o_walk = surface_mesh(walk_polys, 0.27, 'KT_Ek_Kaldirim', 'M_Kaldirim', uv_scale=2.0)
paved_polys = clean(unary_union([shapely.make_valid(p) for p in paved]).difference(road_poly).difference(bpoly_all)) if paved else []
o_paved = surface_mesh(paved_polys, 0.10, 'KT_Ek_Meydan', 'M_TasZemin', uv_scale=3.0)
wat_polys = clean(unary_union([shapely.make_valid(p) for p in waters])) if waters else []
o_wat = surface_mesh(wat_polys, 0.05, 'KT_Ek_Su', 'M_Su', uv_scale=8.0)

# ---------------- terrain grid (carved under roads, vertex colour for green) ----------------

Hc = H.copy()
pts = np.column_stack([GX.ravel(), GY.ravel()])
road_mask = shapely.contains_xy(road_poly.buffer(1.0), pts[:, 0], pts[:, 1]).reshape(H.shape) if road_polys else np.zeros(H.shape, bool)
Hc[road_mask] -= 0.35
green_u = unary_union([shapely.make_valid(p) for p in greens]) if greens else Polygon()
green_mask = shapely.contains_xy(green_u, pts[:, 0], pts[:, 1]).reshape(H.shape) if greens else np.zeros(H.shape, bool)
ny_, nx_ = H.shape
V = np.column_stack([GX.ravel(), GY.ravel(), Hc.ravel()])
idx = np.arange(ny_ * nx_).reshape(ny_, nx_)
a = idx[:-1, :-1].ravel(); b = idx[:-1, 1:].ravel(); c = idx[1:, 1:].ravel(); dd = idx[1:, :-1].ravel()
F = np.column_stack([a, b, c, dd])
_ii, _jj = np.meshgrid(np.arange(ny_ - 1), np.arange(nx_ - 1), indexing='ij')
_keep = ~((_ii.ravel() < NYO - 1) & (_jj.ravel() < NXO - 1))
F = F[_keep]
col_v = np.where(green_mask.ravel()[:, None], [0.25, 0.55, 0.2, 1.0], [0.62, 0.55, 0.42, 1.0])
loops = F.ravel()
uvs = V[loops, :2] / 8.0
o_ter = new_obj('KT_Ek_Zemin', V, F, ['M_Zemin'], uvs=uvs, cols=col_v[loops])
# ================= v6 realistic buildings =================
from PIL import Image, ImageDraw
TEX = os.path.join(OUT, 'tex'); os.makedirs(TEX, exist_ok=True)
WALLC = [(0.93, 0.86, 0.70), (0.87, 0.72, 0.48), (0.91, 0.75, 0.70), (0.74, 0.79, 0.84), (0.80, 0.57, 0.45), (0.94, 0.92, 0.86)]
TS = 256
def c8(c): return tuple(int(255 * x) for x in c)
def glass(d, x0, y0, x1, y1):
    for yy in range(int(y0), int(y1)):
        f = (yy - y0) / max(1, y1 - y0)
        d.line([x0, yy, x1, yy], fill=(int(40 + 50 * (1 - f)), int(55 + 55 * (1 - f)), int(75 + 60 * (1 - f))))
    d.line([x0 + (x1 - x0) * 0.15, y1 - 4, x0 + (x1 - x0) * 0.6, y0 + 4], fill=(150, 170, 190), width=3)
def wall_tex(kind, col):
    im = Image.new('RGB', (TS, TS), c8(col)); d = ImageDraw.Draw(im)
    rng = np.random.default_rng(kind * 10 + int(col[0] * 100))
    a = np.asarray(im).astype(np.int16) + rng.integers(-6, 7, (TS, TS, 1)); im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    dark = c8(tuple(x * 0.82 for x in col))
    d.rectangle([0, TS - 10, TS, TS], fill=dark)  # floor band at bottom
    sx = lambda m: m / 3.0 * TS; sy = lambda m: TS - m / 3.1 * TS
    if kind == 0:   # PVC window
        x0, x1, y0, y1 = sx(0.8), sx(2.2), sy(2.45), sy(0.95)
        d.rectangle([x0 - 7, y0 - 7, x1 + 7, y1 + 7], fill=(245, 245, 245)); glass(d, x0, y0, x1, y1)
        d.rectangle([(x0 + x1) / 2 - 3, y0, (x0 + x1) / 2 + 3, y1], fill=(245, 245, 245))
        d.rectangle([x0 - 12, y1 + 7, x1 + 12, y1 + 16], fill=(205, 200, 190))
    elif kind == 1:  # window with wooden shutters
        x0, x1, y0, y1 = sx(1.0), sx(2.0), sy(2.5), sy(0.9)
        d.rectangle([x0 - 5, y0 - 5, x1 + 5, y1 + 5], fill=(240, 236, 228)); glass(d, x0, y0, x1, y1)
        sh = (110, 70, 40)
        for xa, xb in ((x0 - 5 - (x1 - x0) / 2, x0 - 5), (x1 + 5, x1 + 5 + (x1 - x0) / 2)):
            d.rectangle([xa, y0 - 5, xb, y1 + 5], fill=sh)
            for yy in range(int(y0), int(y1), 7): d.line([xa + 2, yy, xb - 2, yy], fill=(80, 50, 28))
        d.rectangle([x0 - 10, y0 - 16, x1 + 10, y0 - 8], fill=dark)
    else:           # twin narrow windows
        for cxm in (0.95, 2.05):
            x0, x1, y0, y1 = sx(cxm - 0.38), sx(cxm + 0.38), sy(2.5), sy(0.85)
            d.rectangle([x0 - 6, y0 - 6, x1 + 6, y1 + 6], fill=(235, 235, 232)); glass(d, x0, y0, x1, y1)
            d.rectangle([x0 - 9, y1 + 6, x1 + 9, y1 + 13], fill=(200, 195, 185))
    return im
SIGNC = [(180, 30, 35), (25, 70, 150), (30, 120, 60), (230, 160, 20)]
def shop_tex(k):
    W_, H_ = TS, int(TS * 3.6 / 3.0)
    im = Image.new('RGB', (W_, H_), (70, 70, 72)); d = ImageDraw.Draw(im)
    sh = H_ * 0.6 / 3.6
    d.rectangle([0, 0, W_, sh], fill=SIGNC[k])
    rng = random.Random(k)
    for i in range(5):
        x = 30 + i * 40 + rng.randint(-4, 4); d.rectangle([x, sh * 0.3, x + 24, sh * 0.72], fill=(250, 250, 245))
    d.rectangle([0, sh, W_, sh + 8], fill=(40, 40, 40))
    glass(d, 12, sh + 14, W_ - 12, H_ - 22)
    d.rectangle([W_ / 2 - 4, sh + 14, W_ / 2 + 4, H_ - 22], fill=(60, 60, 62))
    d.rectangle([0, H_ - 22, W_, H_], fill=(120, 118, 112))
    # awning stripes
    for i in range(0, W_, 32): d.rectangle([i, sh + 8, i + 16, sh + 22], fill=(240, 240, 235))
    return im
def tile_tex():
    im = Image.new('RGB', (TS, TS), (150, 55, 35)); d = ImageDraw.Draw(im)
    for r in range(8):
        y = r * TS / 8; off = (r % 2) * 16
        d.line([0, y, TS, y], fill=(95, 32, 20), width=4)
        for x in range(-32 + off, TS, 32):
            d.arc([x, y - 10, x + 32, y + 22], 0, 180, fill=(120, 42, 26), width=3)
    a = np.asarray(im).astype(np.int16) + np.random.default_rng(3).integers(-10, 11, (TS, TS, 1))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
def flat_tex():
    a = np.full((TS, TS, 3), 118, np.int16) + np.random.default_rng(5).integers(-14, 15, (TS, TS, 1))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

MATS = []  # (name, texpath or color)
def addmat(name, img=None, col=None):
    if img is not None:
        p = os.path.join(TEX, f'T_{name[2:]}.png'); img.save(p); MATS.append((name, p, None))
    else: MATS.append((name, None, col))
    return len(MATS) - 1
WM = {}
for k in range(3):
    for ci, c in enumerate(WALLC): WM[(k, ci)] = addmat(f'M_Cephe_{k+1}_{ci+1}', wall_tex(k, c))
SM = [addmat(f'M_Dukkan_{k+1}', shop_tex(k)) for k in range(4)]
M_TILE = addmat('M_Kiremit', tile_tex()); M_FLAT = addmat('M_DuzCati', flat_tex())
M_CORN = addmat('M_Silme', col=(0.92, 0.91, 0.88)); M_BALC = addmat('M_Balkon', col=(0.85, 0.84, 0.80))
M_RAIL = addmat('M_Korkuluk', col=(0.18, 0.18, 0.2)); M_TANK = addmat('M_Depo', col=(0.75, 0.77, 0.8))
M_BASE = addmat('M_Subasman', col=(0.45, 0.43, 0.40))

BV, BF, BM, BUV = [], [], [], []
def quad(p0, p1, p2, p3, m, uv=((0, 0), (1, 0), (1, 1), (0, 1))):
    b = len(BV); BV.extend([p0, p1, p2, p3]); BF.append((b, b + 1, b + 2, b + 3)); BM.append(m); BUV.extend(uv)
def box(cx_, cy_, z0_, sx_, sy_, sz_, ang, m):
    ca_, sa_ = math.cos(ang), math.sin(ang)
    def P(a, b_, c): return (cx_ + a * ca_ - b_ * sa_, cy_ + a * sa_ + b_ * ca_, z0_ + c)
    hx, hy = sx_ / 2, sy_ / 2
    c = [P(-hx, -hy, 0), P(hx, -hy, 0), P(hx, hy, 0), P(-hx, hy, 0), P(-hx, -hy, sz_), P(hx, -hy, sz_), P(hx, hy, sz_), P(-hx, hy, sz_)]
    for f in ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7), (3, 2, 1, 0)):
        quad(*[c[i] for i in f], m)
def poly_cap(poly, z, m, uvs=4.0, flip=False):
    v, tri = tri_poly(poly, 1e9)
    if v is None: return
    b = len(BV); BV.extend([(x, y, z) for x, y in v])
    for f in tri:
        f = (f[0], f[2], f[1]) if flip else f
        BF.append(tuple(b + int(k) for k in f)); BM.append(m); BUV.extend([(v[k][0] / uvs, v[k][1] / uvs) for k in f])
def ring_wall(ring, za, zb, m, uscale=1.0, vscale=1.0):
    for i in range(len(ring) - 1):
        (x1, y1), (x2, y2) = ring[i][:2], ring[i + 1][:2]
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 0.05: continue
        quad((x1, y1, za), (x2, y2, za), (x2, y2, zb), (x1, y1, zb), m, ((0, 0), (L / uscale, 0), (L / uscale, (zb - za) / vscale), (0, (zb - za) / vscale)))

FLOOR, SHOPH = 3.1, 3.6
def bfloors(t, rr):
    h = None
    for k in ('height', 'building:height'):
        if k in t:
            try: h = float(t[k].replace('m', '').replace(',', '.').strip())
            except ValueError: pass
    lv = t.get('building:levels')
    if lv:
        try: return max(1, int(round(float(lv.replace(',', '.')))))
        except ValueError: pass
    if h: return max(1, int(round(h / FLOOR)))
    bt = t.get('building')
    if bt in ('garage', 'shed', 'hut', 'kiosk', 'garages'): return 1
    if bt in ('house', 'detached'): return rr.choice([1, 2, 2, 3])
    return rr.choice([2, 3, 3, 4, 4, 5, 5, 6])
BINFO = {}
road_near = road_poly.buffer(9.0)
nb = 0
for p, t, oid in bldgs:
    for pi, poly in enumerate(clean(p)):
        poly = shapely.simplify(poly, 0.2).buffer(0)
        if not isinstance(poly, Polygon) or poly.area < 6: continue
        poly = shapely.geometry.polygon.orient(poly, 1.0)
        rr = random.Random(f'{oid}-{pi}')
        ext = np.array(poly.exterior.coords)[:-1]
        zg = hz(ext[:, 0], ext[:, 1]); z0 = float(zg.min()) - 0.6; zf = float(zg.max()) + 0.15
        nf = bfloors(t, rr)
        relig = t.get('amenity') == 'place_of_worship' or t.get('building') in ('mosque', 'religious')
        if relig: nf = 3
        shop = (not relig) and nf >= 3 and poly.area > 60 and poly.intersects(road_near) and rr.random() < 0.8 and t.get('building') not in ('house', 'detached')
        zs = zf + (SHOPH if shop else FLOOR)
        ztop = zs + (nf - 1) * FLOOR + 0.3
        if t.get('building') == 'roof': continue
        BINFO[(oid, pi)] = (z0, ztop + 0.5)
        ci = rr.randrange(len(WALLC)) if not relig else 5
        kind = rr.choice([0, 0, 1, 2]) if not relig else 2
        wm = WM[(kind, ci)]; smat = SM[rr.randrange(4)]
        balc = (not relig) and nf >= 3 and rr.random() < 0.6
        rings = [np.array(poly.exterior.coords)] + [np.array(h.coords) for h in poly.interiors]
        for ri, rg in enumerate(rings):
            dist = 0.0
            for i in range(len(rg) - 1):
                (x1, y1), (x2, y2) = rg[i][:2], rg[i + 1][:2]
                L = math.hypot(x2 - x1, y2 - y1)
                if L < 0.05: continue
                u0, u1 = dist / 3.0, (dist + L) / 3.0; dist += L
                mid = Point((x1 + x2) / 2, (y1 + y2) / 2)
                front = ri == 0 and L > 3 and mid.distance(road_poly) < 9.0
                # plinth
                quad((x1, y1, z0), (x2, y2, z0), (x2, y2, zf), (x1, y1, zf), M_BASE, ((u0, 0), (u1, 0), (u1, 0.3), (u0, 0.3)))
                if shop and front:
                    n_ = max(1, round(L / 3.0))
                    quad((x1, y1, zf), (x2, y2, zf), (x2, y2, zs), (x1, y1, zs), smat, ((0, 0), (n_, 0), (n_, 1), (0, 1)))
                    zw = zs
                else: zw = zf
                n_ = max(1, round(L / 3.0))
                quad((x1, y1, zw), (x2, y2, zw), (x2, y2, ztop), (x1, y1, ztop), wm,
                     ((0, (zw - zs) / FLOOR), (n_, (zw - zs) / FLOOR), (n_, (ztop - zs) / FLOOR), (0, (ztop - zs) / FLOOR)))
                # balconies on road-facing long walls
                if balc and front and L > 5.5 and nf >= 2:
                    ang = math.atan2(y2 - y1, x2 - x1); nx, ny = math.sin(ang), -math.cos(ang)  # outward (ccw ring)
                    bw = min(L * 0.55, 7.0); cxm, cym = (x1 + x2) / 2 + nx * 0.6, (y1 + y2) / 2 + ny * 0.6
                    for f in range(1, nf):
                        zb_ = zs + (f - 1) * FLOOR - 0.05
                        box(cxm, cym, zb_, bw, 1.2, 0.16, ang, M_BALC)
                        fx, fy = cxm + nx * 0.58, cym + ny * 0.58
                        box(fx, fy, zb_ + 0.16, bw, 0.05, 0.9, ang, M_RAIL)
        # cornice
        try:
            cpoly = poly.buffer(0.35, join_style='mitre', mitre_limit=2.0)
            if isinstance(cpoly, Polygon):
                cpoly = shapely.geometry.polygon.orient(cpoly, 1.0)
                cr = np.array(cpoly.exterior.coords)
                ring_wall(cr, ztop - 0.35, ztop, M_CORN)
                poly_cap(cpoly.difference(poly) if not cpoly.difference(poly).is_empty and isinstance(cpoly.difference(poly), Polygon) else cpoly, ztop - 0.35, M_CORN, flip=True)
        except Exception: cpoly = None
        # roof
        hull = poly.convex_hull
        convexish = poly.area / max(hull.area, 1e-6) > 0.9 and len(poly.interiors) == 0
        if convexish and (nf <= 5 or rr.random() < 0.5) and poly.area < 900 and not relig and isinstance(cpoly, Polygon):
            ov = shapely.geometry.polygon.orient(poly.buffer(0.45, join_style='mitre', mitre_limit=2.0), 1.0)
            oc = np.array(ov.exterior.coords)[:-1]; c0 = np.array(ov.centroid.coords[0])
            mr = ov.minimum_rotated_rectangle; mrc = np.array(mr.exterior.coords)
            short = min(math.hypot(*(mrc[1] - mrc[0])), math.hypot(*(mrc[2] - mrc[1])))
            rh = min(3.5, max(1.2, short * 0.32)); s = 0.15
            top = c0 + (oc - c0) * s
            for i in range(len(oc)):
                j = (i + 1) % len(oc)
                a, b2 = oc[i], oc[j]; L = math.hypot(*(b2 - a))
                quad((a[0], a[1], ztop), (b2[0], b2[1], ztop), (top[j][0], top[j][1], ztop + rh), (top[i][0], top[i][1], ztop + rh), M_TILE,
                     ((0, 0), (L / 2.5, 0), (L * s / 2.5 + L * (1 - s) / 5, (short / 2) / 2.5), (L * (1 - s) / 5, (short / 2) / 2.5)))
            tp = Polygon(top)
            if tp.is_valid and tp.area > 0.05: poly_cap(shapely.geometry.polygon.orient(tp, 1.0), ztop + rh, M_TILE)
            # underside of eaves
            ring_wall(np.vstack([oc, oc[:1]]), ztop - 0.05, ztop, M_CORN)
        else:
            poly_cap(poly, ztop - 0.05, M_FLAT)
            # rooftop water tanks / solar heaters
            if not relig:
                for _ in range(rr.randint(0, 3)):
                    pt = poly.representative_point() if _ == 0 else Point(rr.uniform(*poly.bounds[0::2]), rr.uniform(*poly.bounds[1::2]))
                    if poly.buffer(-1.5).contains(pt):
                        box(pt.x, pt.y, ztop - 0.05, 2.0, 1.0, 1.1, rr.uniform(0, 3.14), M_TANK)
        nb += 1
print('v6 buildings', nb, 'faces', len(BF))
me = bpy.data.meshes.new('KT_Ek_Binalar'); me.from_pydata([tuple(map(float, v)) for v in BV], [], [tuple(map(int, f)) for f in BF])
for name, pth, col in MATS:
    m = bpy.data.materials.new(name); m.use_nodes = True; bs = m.node_tree.nodes['Principled BSDF']
    if pth:
        tn = m.node_tree.nodes.new('ShaderNodeTexImage'); tn.image = bpy.data.images.load(pth); m.node_tree.links.new(tn.outputs['Color'], bs.inputs['Base Color'])
    else: bs.inputs['Base Color'].default_value = tuple(col) + (1,)
    me.materials.append(m)
me.polygons.foreach_set('material_index', np.asarray(BM, np.int32))
uv = me.uv_layers.new(name='UVMap'); uv.data.foreach_set('uv', np.asarray(BUV, np.float32).ravel())
me.validate(); me.update()
ob6 = bpy.data.objects.new('KT_Ek_Binalar', me); bpy.context.scene.collection.objects.link(ob6)

# UCX
def convex_groups(poly):
    hull = poly.convex_hull
    if poly.area / max(hull.area, 1e-6) >= 0.8: return [hull]
    v, t_ = tri_poly(poly, 1e9)
    if v is None: return [hull]
    groups, cur = [], None
    for f in t_:
        tg = Polygon(v[f])
        if cur is None: cur = tg; continue
        u = cur.union(tg)
        if u.convex_hull.area <= u.area * 1.12: cur = u
        else: groups.append(cur.convex_hull); cur = tg
    if cur is not None: groups.append(cur.convex_hull)
    return groups
nucx = 0
for p, t, oid in bldgs:
    for pi, poly in enumerate(clean(p)):
        if (oid, pi) not in BINFO: continue
        poly = shapely.simplify(poly, 0.2).buffer(0)
        z0, ztop = BINFO[(oid, pi)]
        for g in convex_groups(poly):
            if not isinstance(g, Polygon) or g.area < 1: continue
            ring = np.array(shapely.geometry.polygon.orient(g, 1.0).exterior.coords)[:-1]; n_ = len(ring)
            if n_ < 3: continue
            V_ = [(x, y, z0) for x, y in ring] + [(x, y, ztop) for x, y in ring]
            F_ = [tuple(range(n_ - 1, -1, -1)), tuple(range(n_, 2 * n_))] + [(i, (i + 1) % n_, n_ + (i + 1) % n_, n_ + i) for i in range(n_)]
            m_ = bpy.data.meshes.new(f'UCX_KT_Ek_Binalar_{nucx:04d}'); m_.from_pydata(V_, [], F_); m_.update()
            o_ = bpy.data.objects.new(f'UCX_KT_Ek_Binalar_{nucx:04d}', m_); bpy.context.scene.collection.objects.link(o_); nucx += 1
print('ucx', nucx)
bpy.ops.object.select_all(action='DESELECT')
ob6.select_set(True)
for o in bpy.data.objects:
    if o.name.startswith('UCX_KT_Ek_Binalar'): o.select_set(True)
bpy.ops.export_scene.fbx(filepath=os.path.join(OUT, 'KT_Ek_Binalar.fbx'), use_selection=True, apply_scale_options='FBX_SCALE_ALL',
                         axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE', add_leaf_bones=False, bake_anim=False, path_mode='COPY', embed_textures=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'ek.blend'))


# ---- export the ground pieces (embedded solid textures, same material names as the first map) ----
from PIL import Image as _I
GCOL = {'M_Asfalt': (58, 60, 64), 'M_Kaldirim': (170, 168, 162), 'M_TasZemin': (150, 140, 125), 'M_Su': (60, 110, 140), 'M_Zemin': (120, 112, 80)}
for mn, c in GCOL.items():
    m = bpy.data.materials.get(mn)
    if not m: continue
    p_ = os.path.join(OUT, 'T_' + mn[2:] + '.png'); _I.new('RGB', (16, 16), c).save(p_)
    m.use_nodes = True; bs_ = m.node_tree.nodes['Principled BSDF']; tn = m.node_tree.nodes.new('ShaderNodeTexImage'); tn.image = bpy.data.images.load(p_)
    m.node_tree.links.new(tn.outputs['Color'], bs_.inputs['Base Color'])
for nm in ('KT_Ek_Zemin', 'KT_Ek_Yollar', 'KT_Ek_Kaldirim', 'KT_Ek_Meydan', 'KT_Ek_Su'):
    o = bpy.data.objects.get(nm)
    if not o: continue
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True)
    bpy.ops.export_scene.fbx(filepath=os.path.join(OUT, nm + '.fbx'), use_selection=True, apply_scale_options='FBX_SCALE_ALL',
                             axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE', add_leaf_bones=False, bake_anim=False, use_triangles=True, path_mode='COPY', embed_textures=True)
    print('exported', nm, len(o.data.polygons))
