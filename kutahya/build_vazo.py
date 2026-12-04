import math, sys, os, re
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from PIL import Image, ImageDraw
import bpy
OSM, HGT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
S, W, N, E = 39.4140, 29.9700, 39.4265, 29.9930
LAT0, LON0 = (S + N) / 2, (W + E) / 2
KX = 111320.0 * math.cos(math.radians(LAT0)); KY = 110574.0
def proj(lat, lon): return ((lon - LON0) * KX, (lat - LAT0) * KY)
HX, HY = (E - W) / 2 * KX, (N - S) / 2 * KY
MARGIN = 250.0
raw = np.frombuffer(open(HGT, 'rb').read(), '>i2').astype(np.float64)
n = int(math.sqrt(raw.size)); raw = raw.reshape(n, n)
raw[raw < -1000] = np.nan
if np.isnan(raw).any(): raw = np.where(np.isnan(raw), np.nanmean(raw), raw)
STEP = 5.0
xs = np.arange(-HX - MARGIN, HX + MARGIN + 0.1, STEP); ys = np.arange(-HY - MARGIN, HY + MARGIN + 0.1, STEP)
GX, GY = np.meshgrid(xs, ys)
lat = LAT0 + GY / KY; lon = LON0 + GX / KX
rows = (math.floor(LAT0) + 1 - lat) * (n - 1); cols = (lon - math.floor(LON0)) * (n - 1)
H = map_coordinates(raw, [rows, cols], order=3, mode='nearest'); H = gaussian_filter(H, sigma=3.0)
H = H - (float(H.min()) - 1.0)
def hz(x, y):
    return float(map_coordinates(H, [[(y - ys[0]) / STEP], [(x - xs[0]) / STEP]], order=1, mode='nearest')[0])

# fountain polygon (way 316743295)
txt = open(OSM, encoding='utf-8').read()
ids = ['3229016886','3229016887','3229016888','3229016889','3229016890','3229016880','3229016881','3229016882','3229016883','3229016874']
pts = []
for i in ids:
    m = re.search(r'<node id="%s"[^>]*lat="([\d.]+)" lon="([\d.]+)"' % i, txt)
    pts.append(proj(float(m.group(1)), float(m.group(2))))
pts = np.array(pts); cx, cy = pts.mean(0)
R = float(np.mean(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)))
zs = [hz(cx + R * math.cos(a), cy + R * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 16)]
g = max(zs); gmin = min(zs)
print('center', cx, cy, 'R', R, 'ground', gmin, g)

# ---------- texture ----------
TW = 1024
img = Image.new('RGB', (TW, TW), (244, 244, 240)); d = ImageDraw.Draw(img)
BLUE, TURQ, DBLUE, RED = (22, 52, 140), (40, 150, 170), (12, 30, 90), (170, 40, 40)
def band(v0, v1, c):  # v in 0..1 (bottom=0)
    d.rectangle([0, TW * (1 - v1), TW, TW * (1 - v0)], fill=c)
band(0.00, 0.05, BLUE); band(0.05, 0.065, TURQ)
band(0.30, 0.33, BLUE); band(0.62, 0.65, BLUE); band(0.80, 0.82, TURQ); band(0.92, 1.0, BLUE)
# tulips + carnations in belly (0.33..0.62), 4 repeats around
for k in range(8):
    x = (k + 0.5) * TW / 8; yb = TW * (1 - 0.35); yt = TW * (1 - 0.58)
    d.line([x, yb, x, yt + 60], fill=TURQ, width=10)
    d.ellipse([x - 20, (yb + yt) / 2 - 10, x + 20, (yb + yt) / 2 + 30], fill=TURQ)
    if k % 2 == 0:  # tulip
        d.polygon([(x - 40, yt + 70), (x + 40, yt + 70), (x + 30, yt), (x + 12, yt + 35), (x, yt - 10), (x - 12, yt + 35), (x - 30, yt)], fill=RED)
    else:  # carnation
        d.ellipse([x - 42, yt - 5, x + 42, yt + 75], fill=BLUE); d.ellipse([x - 22, yt + 15, x + 22, yt + 55], fill=TURQ)
# rumi leaves on shoulder (0.65..0.80)
for k in range(16):
    x = (k + 0.5) * TW / 16; y = TW * (1 - 0.725)
    d.ellipse([x - 24, y - 40, x + 24, y + 40], fill=BLUE); d.ellipse([x - 10, y - 20, x + 10, y + 20], fill=(244, 244, 240))
# lower petals (0.065..0.30)
for k in range(12):
    x = (k + 0.5) * TW / 12
    d.polygon([(x - 38, TW * (1 - 0.07)), (x + 38, TW * (1 - 0.07)), (x, TW * (1 - 0.27))], fill=BLUE)
# neck dots (0.82..0.92)
for k in range(20):
    x = (k + 0.5) * TW / 20; y = TW * (1 - 0.87); d.ellipse([x - 12, y - 12, x + 12, y + 12], fill=DBLUE)
texp = os.path.join(OUT, 'T_Vazo_Cini.png'); img.save(texp)

# ---------- geometry ----------
V, F, UV, FM = [], [], [], []
def lathe(profile, z0, seg, mat, vscale=None, urep=1.0):
    """profile: list of (r, h). Builds a closed-around surface of revolution."""
    hs = [p[1] for p in profile]; hmin, hmax = min(hs), max(hs)
    rings = []
    for (r, h) in profile:
        ring = []
        for k in range(seg + 1):
            a = 2 * math.pi * k / seg
            V.append((cx + r * math.cos(a), cy + r * math.sin(a), z0 + h)); ring.append(len(V) - 1)
        rings.append(ring)
    for j in range(len(profile) - 1):
        for k in range(seg):
            a, b, c, e = rings[j][k], rings[j][k + 1], rings[j + 1][k + 1], rings[j + 1][k]
            if profile[j][0] < 1e-4 and profile[j + 1][0] < 1e-4: continue
            F.append((a, b, c, e)); FM.append(mat)
            def vv(jj): return (profile[jj][1] - hmin) / (hmax - hmin) if vscale is None else profile[jj][1] / vscale
            UV.extend([(k / seg * urep, vv(j)), ((k + 1) / seg * urep, vv(j)), ((k + 1) / seg * urep, vv(j + 1)), (k / seg * urep, vv(j + 1))])
SEG = 48
zb = gmin - 0.6
# pool: outer wall, rim top, inner wall, water (mat 0 stone, 1 water, 2 vase)
top = g + 0.55
lathe([(R, zb - zb), (R, top - zb), (R - 0.45, top - zb), (R - 0.45, top - 0.25 - zb), (0.0, top - 0.25 - zb)], zb, SEG, 0, vscale=1.0, urep=12)
# change last band (water disc) to water material
for i in range(len(FM) - SEG, len(FM)): FM[i] = 1
# pedestal
pz = top - 0.25
lathe([(2.6, 0.0), (2.6, 0.4), (2.2, 0.5), (2.2, 1.7), (2.5, 1.85), (2.5, 2.0), (0.0, 2.0)], pz, SEG, 0, vscale=1.0, urep=6)
# vase (height 8 m), profile (r, h)
vz = pz + 2.0; VH = 8.0
prof = [(0.0, 0.0), (1.1, 0.0), (1.15, 0.25), (0.95, 0.45), (1.2, 0.9), (1.8, 1.8), (2.25, 2.9), (2.4, 3.8), (2.3, 4.6),
        (1.95, 5.3), (1.4, 5.9), (0.95, 6.4), (0.85, 6.9), (0.95, 7.4), (1.3, 7.85), (1.4, 8.0), (1.2, 8.0), (0.8, 7.6), (0.0, 7.4)]
lathe(prof, vz, 64, 2, vscale=VH, urep=1.0)

me = bpy.data.meshes.new('KT_Vazo'); me.from_pydata(V, [], F)
for nm, col in [('M_Vazo_Tas', (0.78, 0.74, 0.66)), ('M_Vazo_Su', (0.15, 0.45, 0.6)), ('M_Vazo_Cini', None)]:
    m = bpy.data.materials.new(nm); m.use_nodes = True
    bsdf = m.node_tree.nodes['Principled BSDF']
    if col: bsdf.inputs['Base Color'].default_value = col + (1,)
    else:
        tn = m.node_tree.nodes.new('ShaderNodeTexImage'); tn.image = bpy.data.images.load(texp)
        m.node_tree.links.new(tn.outputs['Color'], bsdf.inputs['Base Color'])
    me.materials.append(m)
me.polygons.foreach_set('material_index', np.array(FM, dtype=np.int32))
uv = me.uv_layers.new(name='UVMap'); uv.data.foreach_set('uv', np.array(UV, dtype=np.float32).ravel())
me.validate(); me.update()
for p in me.polygons: p.use_smooth = True
ob = bpy.data.objects.new('KT_Vazo', me); bpy.context.scene.collection.objects.link(ob)

# collision: pool cylinder (convex) + vase/pedestal cylinder
def ucx(name, r, z0, z1, seg=16):
    vv = []
    for zz in (z0, z1):
        for k in range(seg):
            a = 2 * math.pi * k / seg; vv.append((cx + r * math.cos(a), cy + r * math.sin(a), zz))
    ff = [tuple(range(seg))[::-1], tuple(range(seg, 2 * seg))] + [(k, (k + 1) % seg, seg + (k + 1) % seg, seg + k) for k in range(seg)]
    m_ = bpy.data.meshes.new(name); m_.from_pydata(vv, [], ff); m_.update()
    o_ = bpy.data.objects.new(name, m_); bpy.context.scene.collection.objects.link(o_); return o_
ucx('UCX_KT_Vazo_00', R, zb, top)
ucx('UCX_KT_Vazo_01', 2.4, pz, vz + VH)

bpy.ops.object.select_all(action='DESELECT')
for o in bpy.data.objects:
    if o.name.startswith(('KT_Vazo', 'UCX_KT_Vazo')): o.select_set(True)
bpy.ops.export_scene.fbx(filepath=os.path.join(OUT, 'KT_Vazo.fbx'), use_selection=True, apply_scale_options='FBX_SCALE_ALL',
                         axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE', add_leaf_bones=False, bake_anim=False,
                         path_mode='COPY', embed_textures=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'vazo.blend'))
print('UE center cm', round(cx * 100), round(-cy * 100), 'top z cm', round((vz + VH) * 100), 'faces', len(F))
