import xml.etree.ElementTree as ET, math, json, sys
S, W, N, E = 39.4140, 29.9700, 39.4265, 29.9930   # origin box (keeps old coordinates)
LAT0, LON0 = (S + N) / 2, (W + E) / 2
KX = 111320.0 * math.cos(math.radians(LAT0)); KY = 110574.0
S, W, N, E = 39.3830, 29.9700, 39.4450, 30.0460   # map extent (otogar + south-east, Dec 10)
XMIN, XMAX, YMIN, YMAX = (W - LON0) * KX, (E - LON0) * KX, (S - LAT0) * KY, (N - LAT0) * KY
def INB(x, y, m=0.0): return XMIN - m < x < XMAX + m and YMIN - m < y < YMAX + m
ROAD_W = {'motorway': 12, 'trunk': 11, 'primary': 10, 'secondary': 9, 'tertiary': 8, 'unclassified': 6.5, 'residential': 6.5,
          'primary_link': 7, 'secondary_link': 7, 'tertiary_link': 6.5, 'trunk_link': 7}
root = ET.parse(sys.argv[1]).getroot()
nodes = {n.get('id'): (float(n.get('lat')), float(n.get('lon'))) for n in root.iter('node')}
ways = []
for w in root.iter('way'):
    t = {x.get('k'): x.get('v') for x in w.findall('tag')}
    hw = t.get('highway')
    if hw not in ROAD_W or t.get('area') == 'yes' or t.get('access') in ('private', 'no'): continue
    ids = [nd.get('ref') for nd in w.findall('nd') if nd.get('ref') in nodes]
    if len(ids) < 2: continue
    ow = 1 if t.get('oneway') in ('yes', '1', 'true') or t.get('junction') == 'roundabout' else (-1 if t.get('oneway') == '-1' else 0)
    wd = ROAD_W[hw]
    try:
        ln = int(t.get('lanes', '0'))
        if ln >= 2: wd = max(wd, ln * 3.3)
    except ValueError: pass
    ways.append((ids, ow, wd))
use = {}
for ids, _, _ in ways:
    for k, i in enumerate(ids): use[i] = use.get(i, 0) + (2 if k in (0, len(ids) - 1) else 1)
def P(i):
    lat, lon = nodes[i]; return ((lon - LON0) * KX, -(lat - LAT0) * KY)
inb = lambda p: XMIN + 5 < p[0] < XMAX - 5 and -YMAX + 5 < p[1] < -YMIN - 5
edges = []
for ids, ow, wd in ways:
    if ow == -1: ids = ids[::-1]; ow = 1
    cur = [ids[0]]
    for i in ids[1:]:
        cur.append(i)
        if use[i] >= 2 or i == ids[-1]:
            pts = [P(j) for j in cur]
            if all(inb(p) for p in pts) and len(cur) >= 2:
                L = sum(math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]) for k in range(len(pts) - 1))
                if L > 1: edges.append({'a': cur[0], 'b': cur[-1], 'o': ow, 'w': wd, 'p': [round(v, 2) for p in pts for v in p]})
            cur = [i]
ids_ = {}
for e in edges:
    for k in ('a', 'b'): e[k] = ids_.setdefault(e[k], len(ids_))
d = json.load(open(sys.argv[2])); d['roads'] = edges
json.dump(d, open(sys.argv[2], 'w'), separators=(',', ':'))
print('edges', len(edges), 'nodes', len(ids_), 'oneway', sum(e['o'] for e in edges))
