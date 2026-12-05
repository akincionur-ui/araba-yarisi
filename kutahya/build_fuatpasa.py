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


# ================= KT_FuatPasa: Fuat Paşa Ortaokulu (not in OSM; Onur's point 39.422073, 29.983991 + photo) =================
from PIL import Image, ImageDraw, ImageFont
import mathutils
LA, LO = 39.422073, 29.983991
L_, W_, NF, FH = 36.0, 14.0, 4, 3.4
cx, cy = proj(LA, LO)
# facade parallel to nearest road
best, bd = None, 1e9
for line, wd, hw in roads:
    d_ = line.distance(Point(cx, cy))
    if d_ < bd:
        p_ = line.interpolate(line.project(Point(cx, cy)))
        q_ = line.interpolate(min(line.length, line.project(Point(cx, cy)) + 2.0))
        r_ = line.interpolate(max(0, line.project(Point(cx, cy)) - 2.0))
        bd, best = d_, (q_.x - r_.x, q_.y - r_.y, p_.x, p_.y)
ux, uy = best[0], best[1]; l_ = math.hypot(ux, uy); ux, uy = ux / l_, uy / l_
nx, ny = uy, -ux
if (best[2] - cx) * nx + (best[3] - cy) * ny < 0: ux, uy, nx, ny = -ux, -uy, -nx, -ny   # n points to the road (front)
WH, YL, OR, GL, FR = (236, 236, 232), (232, 178, 40), (232, 120, 30), (50, 62, 74), (248, 248, 248)
def front_tex():
    W, H = 2048, 512; img = Image.new('RGB', (W, H), WH); d = ImageDraw.Draw(img)
    px = W / L_; fh = H / (NF + 0.25)
    # yellow panels with orange frame (metres along facade, floors 1..3)
    for a, b in ((3.5, 10.0), (13.0, 19.5), (23.5, 26.0), (28.5, 35.0)):
        d.rectangle([a * px, H - (NF) * fh + 10, b * px, H - fh - 4], fill=YL, outline=OR, width=10)
    d.rectangle([21.3 * px, H - NF * fh, 21.9 * px, H - 4], fill=OR)   # orange vertical strip by the entrance
    # windows: 2 per 3.2 m bay
    for f in range(NF):
        yb = H - f * fh - 0.25 * fh; yt = yb - fh * 0.55
        k = 0.8
        while k < L_ - 0.8:
            if not (f == 0 and 17.5 < k < 21.0):
                d.rectangle([k * px, yt, (k + 1.6) * px, yb], fill=FR); d.rectangle([k * px + 8, yt + 8, (k + 1.6) * px - 8, yb - 8], fill=GL)
                d.line([(k + 0.8) * px, yt + 8, (k + 0.8) * px, yb - 8], fill=FR, width=6)
            k += 2.2
    # entrance: glass doors + sign
    d.rectangle([17.6 * px, H - fh * 0.95, 21.0 * px, H - 4], fill=(40, 48, 56))
    for k in range(4): d.line([(17.6 + k * 0.85) * px, H - fh * 0.95, (17.6 + k * 0.85) * px, H - 4], fill=(200, 200, 200), width=6)
    d.rectangle([15.8 * px, H - fh * 1.22, 22.8 * px, H - fh * 0.98], fill=(20, 60, 140))
    f_ = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 30)
    d.text((19.3 * px, H - fh * 1.10), 'FUAT PAŞA ORTAOKULU', font=f_, fill=(255, 255, 255), anchor='mm')
    return img
def side_tex():
    W, H = 512, 512; img = Image.new('RGB', (W, H), WH); d = ImageDraw.Draw(img); px = W / W_; fh = H / (NF + 0.25)
    d.rectangle([4.5 * px, H - NF * fh + 10, 9.5 * px, H - fh - 4], fill=YL, outline=OR, width=8)
    for f in range(NF):
        yb = H - f * fh - 0.25 * fh; yt = yb - fh * 0.55
        for k in (1.5, 5.6, 10.8):
            d.rectangle([k * px, yt, (k + 1.6) * px, yb], fill=FR); d.rectangle([k * px + 6, yt + 6, (k + 1.6) * px - 6, yb - 6], fill=GL)
    return img
def save(img, n): p = os.path.join(OUT, n); img.save(p); return p
TEXP = {'M_FPOn': save(front_tex(), 'T_FPOn.png'), 'M_FPYan': save(side_tex(), 'T_FPYan.png'),
        'M_FPSacak': save(Image.new('RGB', (16, 16), (90, 52, 36)), 'T_FPSacak.png'), 'M_FPCati': save(Image.new('RGB', (16, 16), (120, 70, 50)), 'T_FPCati.png'),
        'M_FPBeyaz': save(Image.new('RGB', (16, 16), WH), 'T_FPBeyaz.png')}
MATS = list(TEXP); MI = {n: i for i, n in enumerate(MATS)}
V, F, FM, UV = [], [], [], []
def quad(p, m, uv):
    b = len(V); V.extend(p); F.append((b, b + 1, b + 2, b + 3)); FM.append(MI[m]); UV.extend(uv)
def tri(p, m):
    b = len(V); V.extend(p); F.append((b, b + 1, b + 2)); FM.append(MI[m]); UV.extend([(0, 0), (1, 0), (0.5, 1)])
def P(a, b_, z): return (cx + a * ux + b_ * nx, cy + a * uy + b_ * ny, z)
hl, hw = L_ / 2, W_ / 2
corners = [P(-hl, -hw, 0), P(hl, -hw, 0), P(hl, hw, 0), P(-hl, hw, 0)]
zg = min(float(hz(c[0], c[1])) for c in corners) - 0.6
zf = max(float(hz(c[0], c[1])) for c in corners) + 0.15
zt = zf + NF * FH + 0.85        # texture covers NF + 0.25 floors (plinth)
zb = zf - 0.25 * FH
# plinth below texture
for (a1, b1), (a2, b2) in (((-hl, hw), (hl, hw)), ((hl, hw), (hl, -hw)), ((hl, -hw), (-hl, -hw)), ((-hl, -hw), (-hl, hw))):
    quad([P(a1, b1, zg), P(a2, b2, zg), P(a2, b2, zb), P(a1, b1, zb)][::-1] if False else [P(a2, b2, zg), P(a1, b1, zg), P(a1, b1, zb), P(a2, b2, zb)], 'M_FPBeyaz', [(0, 0), (1, 0), (1, 1), (0, 1)])
# walls: front (+n side, b=+hw) viewed from outside: left end is a=-hl ... check orientation after render
quad([P(hl, hw, zb), P(-hl, hw, zb), P(-hl, hw, zt), P(hl, hw, zt)], 'M_FPOn', [(1, 0), (0, 0), (0, 1), (1, 1)])
quad([P(-hl, -hw, zb), P(hl, -hw, zb), P(hl, -hw, zt), P(-hl, -hw, zt)], 'M_FPOn', [(1, 0), (0, 0), (0, 1), (1, 1)])
quad([P(hl, -hw, zb), P(hl, hw, zb), P(hl, hw, zt), P(hl, -hw, zt)], 'M_FPYan', [(1, 0), (0, 0), (0, 1), (1, 1)])
quad([P(-hl, hw, zb), P(-hl, -hw, zb), P(-hl, -hw, zt), P(-hl, hw, zt)], 'M_FPYan', [(1, 0), (0, 0), (0, 1), (1, 1)])
# eaves slab (1.0 m overhang) and hip roof
e = 1.0; ez = zt
E = [P(-hl - e, -hw - e, ez), P(hl + e, -hw - e, ez), P(hl + e, hw + e, ez), P(-hl - e, hw + e, ez)]
Et = [(x, y, z + 0.35) for x, y, z in E]
quad([E[3], E[2], E[1], E[0]], 'M_FPSacak', [(0, 0), (1, 0), (1, 1), (0, 1)])
for i in range(4): quad([E[i], E[(i + 1) % 4], Et[(i + 1) % 4], Et[i]], 'M_FPSacak', [(0, 0), (1, 0), (1, 1), (0, 1)])
rh = 3.2; R1, R2 = P(-hl + hw, 0, ez + 0.35 + rh), P(hl - hw, 0, ez + 0.35 + rh)
quad([Et[0], Et[1], R2, R1], 'M_FPCati', [(0, 0), (1, 0), (1, 1), (0, 1)])
quad([Et[2], Et[3], R1, R2], 'M_FPCati', [(0, 0), (1, 0), (1, 1), (0, 1)])
tri([Et[1], Et[2], R2], 'M_FPCati'); tri([Et[3], Et[0], R1], 'M_FPCati')
me = bpy.data.meshes.new('KT_FuatPasa'); me.from_pydata([tuple(map(float, v)) for v in V], [], F)
me.polygons.foreach_set('material_index', np.asarray(FM, np.int32))
uvl = me.uv_layers.new(name='UVMap'); uvl.data.foreach_set('uv', np.asarray(UV, np.float32).ravel())
for n_ in MATS:
    m = bpy.data.materials.new(n_); m.use_nodes = True
    bs_ = m.node_tree.nodes['Principled BSDF']; tn = m.node_tree.nodes.new('ShaderNodeTexImage'); tn.image = bpy.data.images.load(TEXP[n_])
    m.node_tree.links.new(tn.outputs['Color'], bs_.inputs['Base Color']); bs_.inputs['Roughness'].default_value = 0.7
    me.materials.append(m)
me.validate(); me.update()
# outward check (centre test)
C = mathutils.Vector((cx, cy, (zg + ez) / 2)); bad = 0
import bmesh
bm = bmesh.new(); bm.from_mesh(me)
flip = [f for f in bm.faces if f.normal.dot(f.calc_center_median() - C) < 0]
bmesh.ops.reverse_faces(bm, faces=flip, flip_multires=False)
bm.to_mesh(me); bm.free(); me.update()
print('flipped', len(flip))
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
ob = bpy.data.objects.new('KT_FuatPasa', me); bpy.context.scene.collection.objects.link(ob); ob.select_set(True)
bpy.ops.export_scene.fbx(filepath=os.path.join(OUT, 'KT_FuatPasa.fbx'), use_selection=True, apply_scale_options='FBX_SCALE_ALL',
                         axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE', add_leaf_bones=False, bake_anim=False,
                         use_triangles=True, path_mode='COPY', embed_textures=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'fuatpasa.blend'))
json.dump({'merkez': [round(cx, 1), round(cy, 1)], 'normal': [round(nx, 3), round(ny, 3)], 'zf': round(zf, 2), 'road_d': round(bd, 1)}, open(os.path.join(OUT, 'fuatpasa.json'), 'w'))
