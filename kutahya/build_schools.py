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
# public offices: name plates on their OSM buildings
KURUM = {'984942724': 'Kütahya Belediyesi', '754169585': 'İl Milli Eğitim Müdürlüğü', '1089049530': 'İl Müftülüğü'}
kur = []
for e in r.iter('way'):
    if e.get('id') in KURUM:
        p = [nodes[n.get('ref')] for n in e.findall('nd') if n.get('ref') in nodes]
        la = sum(q[0] for q in p) / len(p); lo = sum(q[1] for q in p) / len(p)
        kur.append({'n': KURUM[e.get('id')], 'x': round((lo - LON0) * KX, 1), 'z': round(-(la - LAT0) * KY, 1)})
d['kurumlar'] = kur
json.dump(d, open(sys.argv[2], 'w'), separators=(',', ':'))
print(len(out), [o['n'] for o in out])
