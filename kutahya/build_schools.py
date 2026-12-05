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
d = json.load(open(sys.argv[2])); d['schools'] = out
json.dump(d, open(sys.argv[2], 'w'), separators=(',', ':'))
print(len(out), [o['n'] for o in out])
