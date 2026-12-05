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
o_road = surface_mesh(road_polys, 0.12, 'KT_Yollar', 'M_Asfalt', uv_scale=6.0)
o_walk = surface_mesh(walk_polys, 0.27, 'KT_Kaldirim', 'M_Kaldirim', uv_scale=2.0)
paved_polys = clean(unary_union([shapely.make_valid(p) for p in paved]).difference(road_poly).difference(bpoly_all)) if paved else []
o_paved = surface_mesh(paved_polys, 0.10, 'KT_Meydan', 'M_TasZemin', uv_scale=3.0)
wat_polys = clean(unary_union([shapely.make_valid(p) for p in waters])) if waters else []
o_wat = surface_mesh(wat_polys, 0.05, 'KT_Su', 'M_Su', uv_scale=8.0)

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
col_v = np.where(green_mask.ravel()[:, None], [0.25, 0.55, 0.2, 1.0], [0.62, 0.55, 0.42, 1.0])
loops = F.ravel()
uvs = V[loops, :2] / 8.0
o_ter = new_obj('KT_Zemin', V, F, ['M_Zemin'], uvs=uvs, cols=col_v[loops])
# ================= street furniture: lane lines, trees, lamps =================
OUT2 = OUT
SV, SF, SM_, SUV = [], [], [], []
UCX = []
MATN = ['M_Serit', 'M_Govde', 'M_Yaprak1', 'M_Yaprak2', 'M_Direk', 'M_Lamba']
MCOL = [(0.95, 0.95, 0.92), (0.32, 0.22, 0.14), (0.16, 0.36, 0.12), (0.28, 0.48, 0.16), (0.22, 0.24, 0.26), (1.0, 0.95, 0.75)]
def addf(vs, faces, m):
    b = len(SV); SV.extend(vs)
    for f in faces:
        SF.append(tuple(b + k for k in f)); SM_.append(m); SUV.extend([((vs[k][0] + vs[k][2] * 0.3) / 2.0, (vs[k][1] + vs[k][2] * 0.7) / 2.0) for k in f])
def prism(x, y, z0, h, r, n, m, rtop=None):
    rtop = r if rtop is None else rtop
    vs = [(x + r * math.cos(2 * math.pi * k / n), y + r * math.sin(2 * math.pi * k / n), z0) for k in range(n)] + \
         [(x + rtop * math.cos(2 * math.pi * k / n), y + rtop * math.sin(2 * math.pi * k / n), z0 + h) for k in range(n)]
    fs = [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)] + [tuple(range(2 * n - 1, n - 1, -1))[::-1]]
    addf(vs, fs, m)
def boxs(cx_, cy_, z0_, sx_, sy_, sz_, ang, m):
    ca_, sa_ = math.cos(ang), math.sin(ang)
    def P(a, b_, c): return (cx_ + a * ca_ - b_ * sa_, cy_ + a * sa_ + b_ * ca_, z0_ + c)
    hx, hy = sx_ / 2, sy_ / 2
    c = [P(-hx, -hy, 0), P(hx, -hy, 0), P(hx, hy, 0), P(-hx, hy, 0), P(-hx, -hy, sz_), P(hx, -hy, sz_), P(hx, hy, sz_), P(-hx, hy, sz_)]
    addf(c, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7), (3, 2, 1, 0)], m)
# icosphere template
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=1.0)
ico = bpy.context.active_object; IV = [tuple(v.co) for v in ico.data.vertices]; IF = [tuple(p.vertices) for p in ico.data.polygons]
bpy.data.objects.remove(ico)
def crown(x, y, z, r, m, rr):
    addf([(x + vx * r * rr.uniform(0.9, 1.1), y + vy * r * rr.uniform(0.9, 1.1), z + vz * r * 0.85) for vx, vy, vz in IV], IF, m)
def ucx_box(x, y, z0, s, h):
    UCX.append([(x - s, y - s, z0), (x + s, y - s, z0), (x + s, y + s, z0), (x - s, y + s, z0),
                (x - s, y - s, z0 + h), (x + s, y - s, z0 + h), (x + s, y + s, z0 + h), (x - s, y + s, z0 + h)])

blocked = bpoly_all.buffer(1.2).union(Point(326.3, -118.06).buffer(10.0))
roadb = road_poly.buffer(0.4)
taken = {}
def free(x, y, cell, tag):
    k = (tag, int(x // cell), int(y // cell))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            q = taken.get((tag, k[1] + dx, k[2] + dy))
            if q and math.hypot(q[0] - x, q[1] - y) < cell: return False
    taken[k] = (x, y); return True
rr = random.Random(11)
ntree = nlamp = ndash = 0
BIG = ('primary', 'secondary', 'tertiary', 'trunk', 'primary_link', 'secondary_link', 'tertiary_link', 'residential', 'unclassified')
for line, wd, hw in roads:
    L = line.length
    if L < 4: continue
    # centre dashes
    if wd >= 6.0 and hw in BIG:
        s = 2.0
        while s + 3.0 < L:
            a = line.interpolate(s); b = line.interpolate(s + 3.0)
            mid = Point((a.x + b.x) / 2, (a.y + b.y) / 2)
            if not in_new(mid.x, mid.y): s += 7.0; continue
            # skip near junction (where other roads overlap): require point well inside this road only
            if road_poly.contains(mid.buffer(wd / 2 - 0.3)) or True:
                ang = math.atan2(b.y - a.y, b.x - a.x); dx, dy = -math.sin(ang) * 0.07, math.cos(ang) * 0.07
                za, zb = float(hz(a.x, a.y)) + 0.135, float(hz(b.x, b.y)) + 0.135
                addf([(a.x - dx, a.y - dy, za), (b.x - dx, b.y - dy, zb), (b.x + dx, b.y + dy, zb), (a.x + dx, a.y + dy, za)], [(0, 1, 2, 3)], 0); ndash += 1
            s += 7.0
    if hw not in BIG: continue
    for side in (-1, 1):
        off = side * (wd / 2 + 1.3)
        try: ol = line.offset_curve(off)
        except Exception: continue
        if ol.is_empty or ol.geom_type != 'LineString': continue
        s = rr.uniform(3, 8)
        while s < ol.length:
            p_ = ol.interpolate(s)
            if not blocked.contains(p_) and not roadb.contains(p_) and in_new(p_.x, p_.y):
                z = float(hz(p_.x, p_.y)) - 0.3
                lamp_here = side == 1 and int(s // 30) != int((s - 13) // 30)
                if lamp_here and free(p_.x, p_.y, 18.0, 'L'):
                    prism(p_.x, p_.y, z, 7.3, 0.09, 8, 4, rtop=0.06)
                    # arm toward road
                    q = line.interpolate(line.project(p_)); ang = math.atan2(q.y - p_.y, q.x - p_.x)
                    boxs(p_.x + math.cos(ang) * 0.8, p_.y + math.sin(ang) * 0.8, z + 7.1, 1.6, 0.08, 0.08, ang, 4)
                    boxs(p_.x + math.cos(ang) * 1.6, p_.y + math.sin(ang) * 1.6, z + 6.95, 0.65, 0.28, 0.16, ang, 5)
                    ucx_box(p_.x, p_.y, z, 0.12, 4.0); nlamp += 1
                elif free(p_.x, p_.y, 10.0, 'T') and rr.random() < 0.7:
                    th = rr.uniform(2.2, 3.0); r = rr.uniform(1.6, 2.4)
                    prism(p_.x, p_.y, z, th + 0.5, 0.16, 6, 1, rtop=0.11)
                    crown(p_.x, p_.y, z + th + r * 0.6, r, rr.choice([2, 3]), rr)
                    if rr.random() < 0.5: crown(p_.x + rr.uniform(-0.6, 0.6), p_.y + rr.uniform(-0.6, 0.6), z + th + r * 1.3, r * 0.65, 3, rr)
                    ucx_box(p_.x, p_.y, z, 0.2, 3.0); ntree += 1
            s += 13.0 if side == 1 else 11.0
# park trees
for g in greens:
    try: g = shapely.make_valid(g)
    except Exception: continue
    if g.area < 80: continue
    gi = g.difference(road_poly.buffer(1.5)).difference(blocked)
    minx, miny, maxx, maxy = g.bounds
    for _ in range(int(min(g.area / 90, 60))):
        p_ = Point(rr.uniform(minx, maxx), rr.uniform(miny, maxy))
        if gi.contains(p_) and in_new(p_.x, p_.y) and free(p_.x, p_.y, 6.0, 'T'):
            z = float(hz(p_.x, p_.y)) - 0.3; th = rr.uniform(2.0, 3.5); r = rr.uniform(1.8, 3.0)
            prism(p_.x, p_.y, z, th + 0.5, 0.18, 6, 1, rtop=0.12)
            crown(p_.x, p_.y, z + th + r * 0.6, r, rr.choice([2, 3]), rr)
            ucx_box(p_.x, p_.y, z, 0.22, 3.0); ntree += 1
print('trees', ntree, 'lamps', nlamp, 'dashes', ndash, 'faces', len(SF), 'ucx', len(UCX))
me = bpy.data.meshes.new('KT_Ek_Sokak'); me.from_pydata([tuple(map(float, v)) for v in SV], [], SF)
for n_, c_ in zip(MATN, MCOL):
    m = bpy.data.materials.new(n_); m.diffuse_color = c_ + (1,); m.use_nodes = True
    m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = c_ + (1,)
    me.materials.append(m)
me.polygons.foreach_set('material_index', np.asarray(SM_, np.int32))
uv = me.uv_layers.new(name='UVMap'); uv.data.foreach_set('uv', np.asarray(SUV, np.float32).ravel())
me.validate(); me.update()
obS = bpy.data.objects.new('KT_Ek_Sokak', me); bpy.context.scene.collection.objects.link(obS)
for i, vs in enumerate([]):
    m_ = bpy.data.meshes.new(f'UCX_KT_Sokak_{i:04d}')
    m_.from_pydata(vs, [], [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]); m_.update()
    o_ = bpy.data.objects.new(f'UCX_KT_Sokak_{i:04d}', m_); bpy.context.scene.collection.objects.link(o_)
bpy.ops.object.select_all(action='DESELECT')
for o in bpy.data.objects:
    if o.name == 'KT_Ek_Sokak': o.select_set(True)
bpy.ops.export_scene.fbx(filepath=os.path.join(OUT, 'KT_Ek_Sokak.fbx'), use_selection=True, apply_scale_options='FBX_SCALE_ALL',
                         axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE', add_leaf_bones=False, bake_anim=False, use_triangles=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'ek_sokak.blend'))

