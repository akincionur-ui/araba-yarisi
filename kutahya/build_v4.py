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
o_road = surface_mesh(road_polys, 0.12, 'KT_Yollar', 'M_Asfalt', uv_scale=6.0)
o_walk = surface_mesh(walk_polys, 0.27, 'KT_Kaldirim', 'M_Kaldirim', uv_scale=2.0)
paved_polys = clean(unary_union([shapely.make_valid(p) for p in paved]).difference(road_poly).difference(bpoly_all)) if paved else []
o_paved = surface_mesh(paved_polys, 0.10, 'KT_Meydan', 'M_TasZemin', uv_scale=3.0)
wat_polys = clean(unary_union([shapely.make_valid(p) for p in waters])) if waters else []
o_wat = surface_mesh(wat_polys, 0.05, 'KT_Su', 'M_Su', uv_scale=8.0)

# ---------------- terrain grid (carved under roads, vertex colour for green) ----------------
from matplotlib.path import Path as MPath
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
col_v = np.where(green_mask.ravel()[:, None], [0.25, 0.55, 0.2, 1.0], [0.62, 0.55, 0.42, 1.0])
loops = F.ravel()
uvs = V[loops, :2] / 8.0
o_ter = new_obj('KT_Zemin', V, F, ['M_Zemin'], uvs=uvs, cols=col_v[loops])

# ---------------- buildings ----------------
BV, BF, BM, BUV, BC = [], [], [], [], []
PALETTE = [(0.92, 0.84, 0.66), (0.86, 0.70, 0.45), (0.90, 0.72, 0.68), (0.70, 0.76, 0.82), (0.78, 0.52, 0.40),
           (0.93, 0.90, 0.82), (0.80, 0.80, 0.76), (0.88, 0.80, 0.55), (0.74, 0.82, 0.70), (0.95, 0.93, 0.88)]
def bheight(t):
    for k in ('height', 'building:height'):
        if k in t:
            try: return float(t[k].replace('m', '').replace(',', '.').strip())
            except ValueError: pass
    lv = t.get('building:levels')
    if lv:
        try: return float(lv.replace(',', '.')) * 3.1 + 0.8
        except ValueError: pass
    bt = t.get('building')
    if bt in ('house', 'detached', 'garage', 'shed', 'hut', 'kiosk', 'roof', 'garages'): return 4.0 if bt != 'house' else 7.0
    if bt in ('mosque',): return 12.0
    return 3 * 3.1 + 0.8
nb = 0
for p, t, oid in bldgs:
    for poly in clean(p):
        poly = shapely.simplify(poly, 0.2).buffer(0)
        if not isinstance(poly, Polygon) or poly.area < 6: continue
        poly = shapely.geometry.polygon.orient(poly, 1.0)
        ext = np.array(poly.exterior.coords)[:-1]
        zg = hz(ext[:, 0], ext[:, 1])
        z0 = float(zg.min()) - 0.6
        bh = bheight(t)
        try: mh = float(t.get('min_height', 0))
        except ValueError: mh = 0
        if t.get('building') == 'roof': z0 = float(zg.max()) + 2.6
        ztop = float(zg.max()) + bh
        col = list(random.choice(PALETTE)) + [1.0]
        if t.get('amenity') == 'place_of_worship' or t.get('building') in ('mosque', 'religious'): col = [0.92, 0.90, 0.86, 1.0]
        # walls (each ring incl. holes)
        rings = [np.array(poly.exterior.coords)] + [np.array(h.coords) for h in poly.interiors]
        for rg in rings:
            dist = 0.0
            for i in range(len(rg) - 1):
                x1, y1 = rg[i][:2]; x2, y2 = rg[i + 1][:2]
                L = math.hypot(x2 - x1, y2 - y1)
                if L < 0.05: continue
                base = len(BV)
                BV += [(x1, y1, z0), (x2, y2, z0), (x2, y2, ztop), (x1, y1, ztop)]
                BF.append((base, base + 1, base + 2, base + 3)); BM.append(0)
                u0, u1 = dist / 3.0, (dist + L) / 3.0
                BUV += [(u0, z0 / 3.1), (u1, z0 / 3.1), (u1, ztop / 3.1), (u0, ztop / 3.1)]
                BC += [col] * 4
                dist += L
        v, tri = tri_poly(poly, 1e9)
        if v is None: continue
        base = len(BV)
        BV += [(x, y, ztop) for x, y in v]
        for f in tri:
            BF.append((base + int(f[0]), base + int(f[1]), base + int(f[2]))); BM.append(1)
            BUV += [(v[k][0] / 4, v[k][1] / 4) for k in f]; BC += [col] * 3
        nb += 1
o_b = new_obj('KT_Binalar', BV, BF, ['M_Bina_Duvar', 'M_Bina_Cati'], face_mats=BM, uvs=BUV, cols=BC)
print('buildings built', nb)

# ---------------- minarets + city walls ----------------
MV, MF, MUV = [], [], []
def add_cyl(x, y, z0, h, r, seg=12, cone=4.0):
    base = len(MV)
    for k in range(seg):
        a_ = 2 * math.pi * k / seg
        MV.append((x + r * math.cos(a_), y + r * math.sin(a_), z0)); MV.append((x + r * math.cos(a_), y + r * math.sin(a_), z0 + h))
    tip = len(MV); MV.append((x, y, z0 + h + cone))
    for k in range(seg):
        i0, i1 = base + 2 * k, base + 2 * ((k + 1) % seg)
        MF.append((i0, i1, i1 + 1, i0 + 1)); MUV.extend([(k / seg * 3, 0), ((k + 1) / seg * 3, 0), ((k + 1) / seg * 3, h / 3), (k / seg * 3, h / 3)])
        MF.append((i0 + 1, i1 + 1, tip)); MUV.extend([(0, 0), (1, 0), (0.5, 1)])
for m in minarets:
    x, y = proj(m['lat'], m['lon'])
    if abs(x) > HX + MARGIN or abs(y) > HY + MARGIN: continue
    try: h = float(m['tags'].get('height', 30))
    except ValueError: h = 30
    add_cyl(x, y, float(hz(x, y)) - 0.5, h, 1.4)
for wl in walls:
    wl = wl.intersection(clip_in)
    for seg in (getattr(wl, 'geoms', [wl])):
        if seg.is_empty or seg.length < 2: continue
        poly = seg.buffer(1.0, cap_style='flat')
        if not isinstance(poly, Polygon): continue
        ext = np.array(poly.exterior.coords)
        zz = hz(ext[:, 0], ext[:, 1])
        for i in range(len(ext) - 1):
            x1, y1 = ext[i]; x2, y2 = ext[i + 1]
            b_ = len(MV)
            MV += [(x1, y1, zz[i] - 1), (x2, y2, zz[i + 1] - 1), (x2, y2, zz[i + 1] + 7), (x1, y1, zz[i] + 7)]
            MF.append((b_, b_ + 1, b_ + 2, b_ + 3)); L = math.hypot(x2 - x1, y2 - y1)
            MUV += [(0, 0), (L / 3, 0), (L / 3, 8 / 3), (0, 8 / 3)]
        v, tri = tri_poly(poly, 1e9)
        if v is not None:
            b_ = len(MV); MV += [(x, y, float(hz(x, y)) + 7) for x, y in v]
            for f in tri: MF.append(tuple(int(k) + b_ for k in f)); MUV += [(v[k][0] / 3, v[k][1] / 3) for k in f]
o_m = new_obj('KT_Tarihi', MV, MF, ['M_Tas'], uvs=MUV) if MF else None

# ---------------- start marker ----------------
start = None
for lm in landmarks:
    if 'zafer' in lm['ad'].lower() and 'meydan' in lm['ad'].lower(): start = lm; break
if start is None: start = {'ad': 'merkez', 'x': 0.0, 'y': 0.0}
# snap start to nearest road point
if road_polys:
    rp = shapely.ops.nearest_points(road_poly, Point(start['x'], start['y']))[0]
    sx, sy = rp.x, rp.y
else: sx, sy = start['x'], start['y']
sz = float(hz(sx, sy)) + 0.12
MV2, MF2 = [], []
for k in range(8):
    a_ = 2 * math.pi * k / 8
    MV2 += [(sx + 0.3 * math.cos(a_), sy + 0.3 * math.sin(a_), sz), (sx + 0.3 * math.cos(a_), sy + 0.3 * math.sin(a_), sz + 6)]
for k in range(8):
    i0, i1 = 2 * k, 2 * ((k + 1) % 8); MF2.append((i0, i1, i1 + 1, i0 + 1))
o_s = new_obj('KT_Baslangic', MV2, MF2, ['M_Isaret'])

# ---------------- materials (simple preview colours) ----------------
COLS = {'M_Asfalt': (0.08, 0.08, 0.09), 'M_Kaldirim': (0.55, 0.53, 0.5), 'M_TasZemin': (0.6, 0.56, 0.5), 'M_Su': (0.1, 0.3, 0.45),
        'M_Zemin': (0.45, 0.42, 0.3), 'M_Bina_Duvar': (0.85, 0.82, 0.76), 'M_Bina_Cati': (0.55, 0.3, 0.25), 'M_Tas': (0.6, 0.55, 0.45), 'M_Isaret': (1, 0.1, 0.1)}
for m in bpy.data.materials:
    m.diffuse_color = COLS.get(m.name, (0.7, 0.7, 0.7)) + (1,)

# ---------------- export ----------------
def export(obj_names, fname):
    bpy.ops.object.select_all(action='DESELECT')
    any_ = False
    for nmn in obj_names:
        ob = bpy.data.objects.get(nmn)
        if ob: ob.select_set(True); any_ = True
    if not any_: return
    bpy.ops.export_scene.fbx(filepath=os.path.join(OUT, fname), use_selection=True, apply_scale_options='FBX_SCALE_ALL',
                             axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE', use_mesh_modifiers=True,
                             add_leaf_bones=False, bake_anim=False, colors_type='SRGB')
export(['KT_Zemin'], 'KT_Zemin.fbx')
export(['KT_Yollar'], 'KT_Yollar.fbx')
export(['KT_Kaldirim', 'KT_Meydan'], 'KT_Kaldirim_Meydan.fbx')
export(['KT_Binalar'], 'KT_Binalar.fbx')
export(['KT_Tarihi'], 'KT_Tarihi.fbx')
export(['KT_Su'], 'KT_Su.fbx')
export(['KT_Baslangic'], 'KT_Baslangic.fbx')
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'kutahya.blend'))
# Unreal coordinates: FBX -Y forward/Z up imports as UE (X, -Y, Z) in cm
info = {'baslangic_unreal_cm': [round(sx * 100), round(-sy * 100), round((sz + 1.5) * 100)],
        'taban_rakim_m': round(BASE, 1),
        'yerler': [{**lm, 'unreal_cm': [round(lm['x'] * 100), round(-lm['y'] * 100), round((lm['z'] + 2) * 100)]} for lm in landmarks]}
json.dump(info, open(os.path.join(OUT, 'yerler.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('START', info['baslangic_unreal_cm'], 'BASE', BASE)
for ob in bpy.data.objects: print(ob.name, len(ob.data.vertices), len(ob.data.polygons))

# ======================= V2: Landscape heightmap + UCX building collision =======================
import zlib
def write_png16(path, arr):
    h_, w_ = arr.shape
    raw_ = b''.join(b'\x00' + arr[r].astype('>u2').tobytes() for r in range(h_))
    def chunk(t, dat): return struct.pack('>I', len(dat)) + t + dat + struct.pack('>I', zlib.crc32(t + dat) & 0xffffffff)
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w_, h_, 16, 0, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw_, 6)) + chunk(b'IEND', b'')
    open(path, 'wb').write(png)
LN = 2017; LS = 1.5  # vertices, metres per quad
half = (LN - 1) * LS / 2
cc = np.arange(LN)
LX = -half + cc * LS                      # column -> blender x
LY = half - cc * LS                       # row -> blender y (UE Y = -blender y)
MX, MY = np.meshgrid(LX, LY)
LH = hz(MX.ravel(), MY.ravel()).reshape(MX.shape)
if road_polys:
    rm = shapely.contains_xy(road_poly.buffer(0.8), MX.ravel(), MY.ravel()).reshape(MX.shape)
    LH[rm] -= 0.30
if walk_polys:
    wm = shapely.contains_xy(walk_poly, MX.ravel(), MY.ravel()).reshape(MX.shape)
    LH[wm] -= 0.10
v16 = np.clip(np.round(32768 + LH * 100 * 1.28), 0, 65535).astype(np.uint16)
write_png16(os.path.join(OUT, 'KT_Arazi_2017.png'), v16)
print('heightmap', LH.min(), LH.max(), v16.min(), v16.max())

# UCX convex collision pieces for buildings
def convex_groups(poly):
    hull = poly.convex_hull
    if poly.area / max(hull.area, 1e-6) >= 0.8: return [hull]
    v, t = tri_poly(poly, 1e9)
    if v is None: return [hull]
    tris = [Polygon(v[f]) for f in t]
    groups, cur = [], None
    for tg in tris:
        if cur is None: cur = tg; continue
        u = cur.union(tg)
        if u.convex_hull.area <= u.area * 1.12: cur = u
        else: groups.append(cur.convex_hull); cur = tg
    if cur is not None: groups.append(cur.convex_hull)
    return groups
nucx = 0
for p, t, oid in bldgs:
    for poly in clean(p):
        poly = shapely.simplify(poly, 0.2).buffer(0)
        if not isinstance(poly, Polygon) or poly.area < 6: continue
        ext = np.array(poly.exterior.coords)[:-1]
        zg = hz(ext[:, 0], ext[:, 1])
        z0 = float(zg.min()) - 0.6; ztop = float(zg.max()) + bheight(t)
        if t.get('building') == 'roof': continue
        for g in convex_groups(poly):
            if not isinstance(g, Polygon) or g.area < 1: continue
            ring = np.array(shapely.geometry.polygon.orient(g, 1.0).exterior.coords)[:-1]
            n_ = len(ring)
            if n_ < 3: continue
            V_ = [(x, y, z0) for x, y in ring] + [(x, y, ztop) for x, y in ring]
            F_ = [tuple(range(n_ - 1, -1, -1)), tuple(range(n_, 2 * n_))]
            F_ += [(i, (i + 1) % n_, n_ + (i + 1) % n_, n_ + i) for i in range(n_)]
            me = bpy.data.meshes.new(f'UCX_KT_Binalar_{nucx:04d}')
            me.from_pydata(V_, [], F_); me.update()
            ob = bpy.data.objects.new(f'UCX_KT_Binalar_{nucx:04d}', me)
            bpy.context.scene.collection.objects.link(ob)
            nucx += 1
print('ucx', nucx)
bpy.ops.object.select_all(action='DESELECT')
bpy.data.objects['KT_Binalar'].select_set(True)
for ob in bpy.data.objects:
    if ob.name.startswith('UCX_'): ob.select_set(True)
bpy.ops.export_scene.fbx(filepath=os.path.join(OUT, 'KT_Binalar_v2.fbx'), use_selection=True, apply_scale_options='FBX_SCALE_ALL',
                         axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE', add_leaf_bones=False, bake_anim=False, colors_type='SRGB')
