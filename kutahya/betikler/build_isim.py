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


# ================= KT_Isimler: name plates on mosque / school / office walls =================
from PIL import Image, ImageDraw, ImageFont
import mathutils, re
from shapely.strtree import STRtree
import xml.etree.ElementTree as ET
root = ET.parse(OSM).getroot()
NDP = {e.get('id'): (float(e.get('lat')), float(e.get('lon'))) for e in root.iter('node')}
def cen(e):
    if e.tag == 'node': return proj(float(e.get('lat')), float(e.get('lon')))
    p = [proj(*NDP[n.get('ref')]) for n in e.findall('nd') if n.get('ref') in NDP]
    return (sum(q[0] for q in p) / len(p), sum(q[1] for q in p) / len(p)) if p else None
def nice(n):
    n = re.sub(r'\s+', ' ', n.replace('(', ' (').replace(')', ') ')).strip()
    w = []
    for x in n.split(' '):
        if x.startswith('('): w.append('(' + x[1:2].replace('i', 'İ').upper() + x[2:])
        else: w.append(x[:1].replace('i', 'İ').upper() + x[1:])
    n = ' '.join(w)
    if n.endswith(' Cami'): n += 'i'
    return re.sub(r'Camii \((.+)\)$', r'(\1)', n)
FIXS = {'Yıldırım Beyazıt İÖO': 'Yıldırım Beyazıt İlk-Ortaokulu', 'T.C. Halk Eğitim Merkezi': 'Halk Eğitim Merkezi',
        'Prof.Dr.Necmettin Erbakan Mesleki ve Teknik Anadolu Lisesi': 'Prof. Dr. Necmettin Erbakan MTAL'}
items = []   # (name, kind, x, y, osm_way_id or None)
for e in list(root.iter('node')) + list(root.iter('way')):
    t = {x.get('k'): x.get('v') for x in e.findall('tag')}
    nm = t.get('name')
    if not nm: continue
    c = cen(e)
    if not c or not (X0 - 50 < c[0] < X1 + 50 and Y0 - 50 < c[1] < Y1 + 50): continue
    if t.get('building') == 'mosque' or (t.get('amenity') == 'place_of_worship' and t.get('religion', 'muslim') == 'muslim' and e.tag == 'way'):
        items.append((nice(nm), 'cami', c[0], c[1], e.get('id') if e.tag == 'way' else None))
    elif t.get('amenity') in ('school', 'kindergarten', 'college', 'university') or t.get('building') in ('school', 'university', 'college'):
        if 'Salonu' in nm: continue
        nm = FIXS.get(nm, re.sub(r'\s+', ' ', nm).strip())
        if any(o[0] == nm and math.hypot(o[2] - c[0], o[3] - c[1]) < 150 for o in items): continue
        items.append((nm, 'okul', c[0], c[1], e.get('id') if e.tag == 'way' else None))
KURUM = {'754169585': 'İl Milli Eğitim Müdürlüğü', '1089049530': 'İl Müftülüğü', '852409707': 'Kütahya Valiliği'}
for e in root.iter('way'):
    if e.get('id') in KURUM:
        c = cen(e); items.append((KURUM[e.get('id')], 'kurum', c[0], c[1], e.get('id')))
# dedupe same name close together
uniq = []
for it in items:
    if any(u[0] == it[0] and math.hypot(u[2] - it[2], u[3] - it[3]) < 80 for u in uniq): continue
    uniq.append(it)
items = uniq
print('names', len(items), sum(1 for i in items if i[1] == 'cami'), 'cami', sum(1 for i in items if i[1] == 'okul'), 'okul')
# building lookup
BP = []
for p, t, oid in bldgs:
    g = shapely.make_valid(p)
    for q in (g.geoms if hasattr(g, 'geoms') else [g]):
        if q.geom_type == 'Polygon' and q.area > 20: BP.append((shapely.simplify(q, 0.2).buffer(0), str(oid)))
TREE = STRtree([b[0] for b in BP])
OFFSET = {'852409707': 0.75}   # Valilik model is 0.5 m wider than the footprint
# atlas: 1024 x 64 strips
STRIP_W, STRIP_H = 1024, 64
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 34)
BG = {'cami': (18, 70, 60), 'okul': (170, 70, 10), 'kurum': (140, 20, 30)}
rows = len(items); AH = 1
while AH < rows * STRIP_H: AH *= 2
atlas = Image.new('RGB', (STRIP_W, AH), (40, 40, 40)); d = ImageDraw.Draw(atlas)
WID = {}
for k, (nm, kind, x, y, oid) in enumerate(items):
    tw = d.textbbox((0, 0), nm, font=font)[2]
    w = min(STRIP_W, tw + 48)
    y0_ = k * STRIP_H
    d.rounded_rectangle([1, y0_ + 1, w - 2, y0_ + STRIP_H - 2], radius=12, fill=BG[kind], outline=(233, 211, 154), width=3)
    d.text((w / 2, y0_ + STRIP_H / 2 + 1), nm, font=font, fill=(255, 255, 255), anchor='mm')
    WID[k] = w
texp = os.path.join(OUT, 'T_Isimler.png'); atlas.save(texp)
V, F, FM, UV = [], [], [], []
def quad(p, m, uv):
    b = len(V); V.extend(p); F.append((b, b + 1, b + 2, b + 3)); FM.append(m); UV.extend(uv)
nplates = 0
for k, (nm, kind, x, y, oid) in enumerate(items):
    P_ = Point(x, y); cand = None
    for i in TREE.query(P_.buffer(45)):
        poly, bid = BP[int(i)]
        if oid and bid == oid: cand = (poly, bid); break
        if poly.contains(P_): cand = (poly, bid); break
    if cand is None:
        bd = 1e9
        for i in TREE.query(P_.buffer(45)):
            poly, bid = BP[int(i)]; dd = poly.distance(P_)
            if dd < bd: bd, cand = dd, (poly, bid)
    if cand is None: continue
    poly, bid = cand
    poly = shapely.geometry.polygon.orient(poly, 1.0)
    rg = list(poly.exterior.coords)
    edges = []
    for i in range(len(rg) - 1):
        (x1, y1), (x2, y2) = rg[i], rg[i + 1]; L = math.hypot(x2 - x1, y2 - y1)
        if L < 4: continue
        m_ = Point((x1 + x2) / 2, (y1 + y2) / 2)
        edges.append((L - 0.4 * m_.distance(road_poly), x1, y1, x2, y2, L))
    edges.sort(reverse=True)
    pw_m = WID[k] / STRIP_H * 0.9          # plate width in metres (0.9 m tall)
    used = []
    for sc_, x1, y1, x2, y2, L in edges[:2]:
        if used and abs(math.atan2(y2 - y1, x2 - x1) - used[0]) < 0.2: continue
        ux, uy = (x2 - x1) / L, (y2 - y1) / L; nx, ny = uy, -ux   # outward for ccw ring
        w_ = min(pw_m, L - 1.0); h_ = 0.9 * w_ / pw_m
        off = OFFSET.get(bid, 0.3)
        mx, my = (x1 + x2) / 2 + nx * off, (y1 + y2) / 2 + ny * off
        zg = float(min(hz(x1, y1), hz(x2, y2)))
        zb = float(max(hz(x1, y1), hz(x2, y2))) + 0.15 + 3.0
        a = (mx - ux * w_ / 2, my - uy * w_ / 2); b = (mx + ux * w_ / 2, my + uy * w_ / 2)
        v0, v1 = 1 - (k + 1) * STRIP_H / AH, 1 - k * STRIP_H / AH
        u1 = WID[k] / STRIP_W
        # seen from outside (normal n): left edge of text is at 'b' side? text runs from left to right as seen facing the wall
        quad([(a[0], a[1], zb), (b[0], b[1], zb), (b[0], b[1], zb + h_), (a[0], a[1], zb + h_)], 0, [(0, v0), (u1, v0), (u1, v1), (0, v1)])
        used.append(math.atan2(y2 - y1, x2 - x1)); nplates += 1
print('plates', nplates)
me = bpy.data.meshes.new('KT_Isimler'); me.from_pydata([tuple(map(float, v)) for v in V], [], F)
uvl = me.uv_layers.new(name='UVMap'); uvl.data.foreach_set('uv', np.asarray(UV, np.float32).ravel())
m = bpy.data.materials.new('M_Isimler'); m.use_nodes = True
bs_ = m.node_tree.nodes['Principled BSDF']; tn = m.node_tree.nodes.new('ShaderNodeTexImage'); tn.image = bpy.data.images.load(texp)
m.node_tree.links.new(tn.outputs['Color'], bs_.inputs['Base Color']); me.materials.append(m)
me.validate(); me.update()
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
ob = bpy.data.objects.new('KT_Isimler', me); bpy.context.scene.collection.objects.link(ob); ob.select_set(True)
bpy.ops.export_scene.fbx(filepath=os.path.join(OUT, 'KT_Isimler.fbx'), use_selection=True, apply_scale_options='FBX_SCALE_ALL',
                         axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE', add_leaf_bones=False, bake_anim=False,
                         use_triangles=True, path_mode='COPY', embed_textures=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'isimler.blend'))
json.dump([{'ad': i[0], 'tur': i[1], 'x': round(i[2], 1), 'y': round(i[3], 1)} for i in items], open(os.path.join(OUT, 'isimler.json'), 'w', encoding='utf-8'), ensure_ascii=False)
