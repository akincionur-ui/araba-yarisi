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
            if abs(px) > HX - 5 or abs(py) > HY - 5: continue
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

# ---- texture atlas: 1024x256 tiles, 4 x 16 in 4096x4096 ----
TW_, TH_, COLS_ = 1024, 256, 4
ROWS_ = 8 if len(names) <= 32 else 16
assert len(names) <= COLS_ * ROWS_
img = Image.new('RGB', (TW_ * COLS_, TH_ * ROWS_), (16, 42, 110))
dr = ImageDraw.Draw(img)
FB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
def fit(lines, maxw, maxh):
    for sz in range(150, 20, -2):
        f = ImageFont.truetype(FB, sz)
        ws = [dr.textbbox((0, 0), l, font=f) for l in lines]
        if max(b[2] - b[0] for b in ws) <= maxw and sum(b[3] - b[1] for b in ws) + 14 * (len(lines) - 1) <= maxh: return f
    return ImageFont.truetype(FB, 20)
TILE = {}
for i, nm in enumerate(names):
    cx_, cy_ = (i % COLS_) * TW_, (i // COLS_) * TH_
    TILE[nm] = (i % COLS_, i // COLS_)
    dr.rectangle([cx_, cy_, cx_ + TW_ - 1, cy_ + TH_ - 1], fill=(16, 42, 110))
    dr.rounded_rectangle([cx_ + 12, cy_ + 12, cx_ + TW_ - 13, cy_ + TH_ - 13], radius=18, outline=(250, 250, 250), width=9)
    up = nm.replace('i', 'İ').upper()
    parts = up.split(' ')
    if len(up) > 16 and len(parts) > 1:  # name on line 1, CADDESİ/SOKAK/BULVARI on line 2
        lines = [' '.join(parts[:-1]), parts[-1]]
    else: lines = [up]
    f = fit(lines, TW_ - 90, TH_ - 70)
    hs = [dr.textbbox((0, 0), l, font=f) for l in lines]
    tot = sum(b[3] - b[1] for b in hs) + 14 * (len(lines) - 1)
    yy = cy_ + (TH_ - tot) / 2
    for l, b in zip(lines, hs):
        dr.text((cx_ + (TW_ - (b[2] - b[0])) / 2 - b[0], yy - b[1]), l, font=f, fill=(255, 255, 255))
        yy += b[3] - b[1] + 14
texp = os.path.join(OUT, 'T_Tabela_Isimler.png'); img.save(texp)

# ---- geometry ----
V, F, M, UV = [], [], [], []
PW, PH, PT, PZ, POLE = 2.2, 0.55, 0.05, 2.75, 3.45
def tile_uv(nm, u, v, flip):
    c, r = TILE[nm]
    if flip: u = 1 - u
    return ((c + u) / COLS_, 1 - (r + 1 - v) / ROWS_)
def quad(vs, m, uvs):
    b = len(V); V.extend(vs); F.append((b, b + 1, b + 2, b + 3)); M.append(m); UV.extend(uvs)
for nm, x, y, ang in signs:
    z = float(hz(x, y)) - 0.3
    ca, sa = math.cos(ang), math.sin(ang)
    # pole: 8-sided
    n8 = 8; r_ = 0.05
    for k in range(n8):
        a0, a1 = 2 * math.pi * k / n8, 2 * math.pi * (k + 1) / n8
        p0 = (x + r_ * math.cos(a0), y + r_ * math.sin(a0)); p1 = (x + r_ * math.cos(a1), y + r_ * math.sin(a1))
        quad([(p0[0], p0[1], z), (p1[0], p1[1], z), (p1[0], p1[1], z + POLE), (p0[0], p0[1], z + POLE)], 1, [(0, 0)] * 4)
    # panel centred on pole, long side along street direction
    def P(a, b_, c): return (x + a * ca - b_ * sa, y + a * sa + b_ * ca, z + c)
    hx, ht = PW / 2, PT / 2 + 0.06
    z0, z1 = PZ, PZ + PH
    # front (+side normal) and back
    quad([P(-hx, ht, z0), P(-hx, ht, z1), P(hx, ht, z1), P(hx, ht, z0)][::-1], 0,
         [tile_uv(nm, u, v, True) for u, v in [(0, 0), (0, 1), (1, 1), (1, 0)][::-1]])
    quad([P(-hx, -ht, z0), P(hx, -ht, z0), P(hx, -ht, z1), P(-hx, -ht, z1)][::-1], 0,
         [tile_uv(nm, u, v, False) for u, v in [(0, 0), (1, 0), (1, 1), (0, 1)][::-1]])
    # edges
    for a_, b2 in [((-hx, -ht), (-hx, ht)), ((hx, ht), (hx, -ht))]:
        quad([P(a_[0], a_[1], z0), P(b2[0], b2[1], z0), P(b2[0], b2[1], z1), P(a_[0], a_[1], z1)], 1, [(0, 0)] * 4)
    quad([P(-hx, -ht, z1), P(-hx, ht, z1), P(hx, ht, z1), P(hx, -ht, z1)][::-1], 1, [(0, 0)] * 4)
    quad([P(-hx, -ht, z0), P(hx, -ht, z0), P(hx, ht, z0), P(-hx, ht, z0)][::-1], 1, [(0, 0)] * 4)
me = bpy.data.meshes.new('KT_Tabela'); me.from_pydata(V, [], F)
mY = bpy.data.materials.new('M_TabelaYazi'); mY.use_nodes = True
bs_ = mY.node_tree.nodes['Principled BSDF']; tn = mY.node_tree.nodes.new('ShaderNodeTexImage'); tn.image = bpy.data.images.load(texp)
mY.node_tree.links.new(tn.outputs['Color'], bs_.inputs['Base Color']); bs_.inputs['Roughness'].default_value = 0.5
mD = bpy.data.materials.new('M_TabelaDirek'); mD.use_nodes = True
mD.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.45, 0.47, 0.5, 1); mD.diffuse_color = (0.45, 0.47, 0.5, 1)
me.materials.append(mY); me.materials.append(mD)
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
