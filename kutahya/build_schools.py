import xml.etree.ElementTree as ET, math, json, sys, re
r = ET.parse(sys.argv[1]).getroot()
nodes = {n.get('id'): (float(n.get('lat')), float(n.get('lon'))) for n in r.iter('node')}
LAT0, LON0 = (39.4140 + 39.4265) / 2, (29.97 + 29.993) / 2; KX = 111320 * math.cos(math.radians(LAT0)); KY = 110574
FIX = {'Yıldırım Beyazıt İÖO': 'Yıldırım Beyazıt İlk-Ortaokulu', 'T.C. Halk Eğitim Merkezi': 'Halk Eğitim Merkezi',
       'Prof.Dr.Necmettin Erbakan Mesleki ve Teknik Anadolu Lisesi': 'Prof. Dr. Necmettin Erbakan MTAL'}
out = []
for e in list(r.iter('node')) + list(r.iter('way')):
    t = {x.get('k'): x.get('v') for x in e.findall('tag')}
    if t.get('amenity') not in ('school', 'kindergarten', 'college', 'university') and t.get('building') not in ('school', 'university', 'college'): continue
    nm = t.get('name')
    if not nm or 'Salonu' in nm: continue
    nm = FIX.get(nm, re.sub(r'\s+', ' ', nm).strip())
    if e.tag == 'node': la, lo = nodes[e.get('id')]
    else:
        p = [nodes[n.get('ref')] for n in e.findall('nd') if n.get('ref') in nodes]
        la = sum(q[0] for q in p) / len(p); lo = sum(q[1] for q in p) / len(p)
    x, z = (lo - LON0) * KX, -(la - LAT0) * KY
    if any(o['n'] == nm and math.hypot(o['x'] - x, o['z'] - z) < 150 for o in out): continue
    out.append({'n': nm, 'x': round(x, 1), 'z': round(z, 1)})
# schools missing from OSM (no building drawn there either), located by Onur on Google Maps: add a school block facing the nearest road
EXTRA = [('Fuat Paşa Ortaokulu', 39.422073, 29.983991, 36.0, 14.0, 4)]   # photo: 4 floors, 16 classrooms
d = json.load(open(sys.argv[2]))
d.pop('buildings_osm', None)
if 'nOsmBld' in d: d['buildings'] = d['buildings'][:d['nOsmBld']]
d['nOsmBld'] = len(d['buildings'])
d['extraBlds'] = []
for nm, la, lo, L, Wd, fl in EXTRA:
    x, z = (lo - LON0) * KX, -(la - LAT0) * KY
    best, bd = None, 1e9   # nearest road segment gives the facade direction
    for e in d['roads']:
        p = e['p']
        for k in range(0, len(p) - 2, 2):
            ax, az, bx, bz = p[k], p[k + 1], p[k + 2], p[k + 3]; vx, vz = bx - ax, bz - az; l2 = vx * vx + vz * vz or 1
            t = max(0, min(1, ((x - ax) * vx + (z - az) * vz) / l2)); qx, qz = ax + vx * t, az + vz * t
            dd = math.hypot(x - qx, z - qz)
            if dd < bd: bd, best = dd, (vx, vz)
    ang = math.atan2(best[1], best[0]); ux, uz = math.cos(ang), math.sin(ang); nx, nz = -uz, ux
    ring = []
    for a, b in ((-L / 2, -Wd / 2), (L / 2, -Wd / 2), (L / 2, Wd / 2), (-L / 2, Wd / 2)):
        ring += [round(x + ux * a + nx * b, 2), round(z + uz * a + nz * b, 2)]
    d['buildings'].append(ring)
    d['extraBlds'].append({'n': nm, 'ring': ring, 'floors': fl})
    out = [o for o in out if o['n'] != nm] + [{'n': nm, 'x': round(x, 1), 'z': round(z, 1)}]
d['schools'] = out
# Kütahya Belediyesi (2018 building) drawn after Onur's photo, over its OSM footprint (way 984942724), entrance + fountains on the plaza side
from shapely.geometry import Polygon as _Poly
for w in r.iter('way'):
    if w.get('id') != '984942724': continue
    pts = [((nodes[n.get('ref')][1] - LON0) * KX, -(nodes[n.get('ref')][0] - LAT0) * KY) for n in w.findall('nd')][:-1]
    poly = _Poly(pts).buffer(0.7, join_style=2)
    ring = [round(v, 2) for q in list(poly.exterior.coords)[:-1] for v in q]
    # entrance on the edge facing the plaza / Atatürk Bulvarı
    a_, b_ = pts[15], pts[16]
    ux, uz = b_[0] - a_[0], b_[1] - a_[1]; L = math.hypot(ux, uz); ux /= L; uz /= L
    nx, nz = uz, -ux
    mx, mz = (a_[0] + b_[0]) / 2, (a_[1] + b_[1]) / 2
    if poly.contains(__import__('shapely').geometry.Point(mx + nx * 3, mz + nz * 3)): nx, nz = -nx, -nz
    ent = {'mx': round(mx, 2), 'mz': round(mz, 2), 'ux': round(ux, 4), 'uz': round(uz, 4), 'nx': round(nx, 4), 'nz': round(nz, 4)}
    d['buildings'].append(ring)
    # colonnade + two fountain pools: collision boxes
    def box(cu, cn, hw, hd):
        return [round(v, 2) for (su, sn) in ((-hw, -hd), (hw, -hd), (hw, hd), (-hw, hd)) for v in (mx + ux * (cu + su) + nx * (cn + sn), mz + uz * (cu + su) + nz * (cn + sn))]
    for k in range(6): d['buildings'].append(box(-12.5 + k * 5, 4.5, 0.6, 0.6))
    for cu in (-11, 11): d['buildings'].append(box(cu, 17, 7, 3))
    d['extraBlds'].append({'n': 'Kütahya Belediyesi', 'style': 'belediye', 'ring': ring, 'ent': ent})
# public offices: name plates on their OSM buildings
KURUM = {'984942724': 'Kütahya Belediyesi', '754169585': 'İl Milli Eğitim Müdürlüğü', '1089049530': 'İl Müftülüğü', '374741159': 'Sera Kütahya AVM'}
kur = []
for e in r.iter('way'):
    if e.get('id') in KURUM:
        p = [nodes[n.get('ref')] for n in e.findall('nd') if n.get('ref') in nodes]
        la = sum(q[0] for q in p) / len(p); lo = sum(q[1] for q in p) / len(p)
        kur.append({'n': KURUM[e.get('id')], 'x': round((lo - LON0) * KX, 1), 'z': round(-(la - LAT0) * KY, 1)})
d['kurumlar'] = kur
# Onur Tekel (Onur's own shop photo) at the spot he gave: a 4-floor apartment set back from the road, shop on the ground floor
TK_LA, TK_LO = 39.3988866, 30.02412
x, z = (TK_LO - LON0) * KX, -(TK_LA - LAT0) * KY
best, bd = None, 1e9
for e in d['roads']:
    p = e['p']
    for k in range(0, len(p) - 2, 2):
        ax, az, bx, bz = p[k], p[k + 1], p[k + 2], p[k + 3]; vx, vz = bx - ax, bz - az; l2 = vx * vx + vz * vz or 1
        t = max(0, min(1, ((x - ax) * vx + (z - az) * vz) / l2)); qx, qz = ax + vx * t, az + vz * t
        dd = math.hypot(x - qx, z - qz)
        if dd < bd: bd, best = dd, (qx, qz, vx, vz, e['w'])
qx, qz, vx, vz, rw = best; L = math.hypot(vx, vz); ux, uz = vx / L, vz / L
nx, nz = -uz, ux   # pick the side of the road the pin is on (or the left side when it sits on the centre line)
if (x - qx) * nx + (z - qz) * nz < 0: nx, nz = -nx, -nz
fx, fz = qx + nx * (rw / 2 + 2.6), qz + nz * (rw / 2 + 2.6)   # front wall line: half road + 2.6 m sidewalk
# nothing between the shop and the road: drop trees in front of it
def _infront(tx, tz):
    a_ = (tx - qx) * ux + (tz - qz) * uz; b_ = (tx - qx) * nx + (tz - qz) * nz
    return abs(a_) < 11 and -rw / 2 - 3 < b_ < rw / 2 + 13
d['trees'] = [t for t in d['trees'] if not _infront(t[0], t[1])]
cx, cz = fx + nx * 5.0, fz + nz * 5.0                        # 12 m wide, 10 m deep
ring = [round(v, 2) for (a_, b_) in ((-6, -5), (6, -5), (6, 5), (-6, 5)) for v in (cx + ux * a_ + nx * b_, cz + uz * a_ + nz * b_)]
d['buildings'].append(ring)
d['extraBlds'].append({'n': 'Onur Tekel', 'style': 'tekel', 'ring': ring,
                       'ent': {'mx': round(fx, 2), 'mz': round(fz, 2), 'ux': round(ux, 4), 'uz': round(uz, 4), 'nx': round(-nx, 4), 'nz': round(-nz, 4)}})
# Sera Kütahya AVM after Onur's photo: entrance in the middle of the long side facing the street (edge 0)
for w in r.iter('way'):
    if w.get('id') != '374741159': continue
    pts = [((nodes[n.get('ref')][1] - LON0) * KX, -(nodes[n.get('ref')][0] - LAT0) * KY) for n in w.findall('nd')][:-1]
    poly = _Poly(pts)
    a_, b_ = pts[0], pts[1]
    ux, uz = b_[0] - a_[0], b_[1] - a_[1]; L = math.hypot(ux, uz); ux /= L; uz /= L
    nx, nz = uz, -ux
    mx, mz = (a_[0] + b_[0]) / 2, (a_[1] + b_[1]) / 2
    if poly.contains(__import__('shapely').geometry.Point(mx + nx * 3, mz + nz * 3)): nx, nz = -nx, -nz
    ring = [round(v, 2) for q in pts for v in q]
    d['extraBlds'].append({'n': 'Sera Kütahya AVM', 'style': 'avm', 'ring': ring,
                           'ent': {'mx': round(mx, 2), 'mz': round(mz, 2), 'ux': round(ux, 4), 'uz': round(uz, 4), 'nx': round(nx, 4), 'nz': round(nz, 4)}})
json.dump(d, open(sys.argv[2], 'w'), separators=(',', ':'))
print(len(out), [o['n'] for o in out])
