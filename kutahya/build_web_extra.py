import sys, json
src = open('/tmp/kt/build_web.py').read().split('# ================= WEB EXPORT (three.js) =================')[0]
exec(src)
mins = [proj(m['lat'], m['lon']) for m in minarets]
mosques = []
for p, t, oid in bldgs:
    if not (t.get('amenity') == 'place_of_worship' or t.get('building') in ('mosque', 'religious')): continue
    if t.get('religion', 'muslim') != 'muslim' or str(oid) == '192214685': continue
    for pi, poly in enumerate(clean(p)):
        if (oid, pi) not in BINFO: continue
        poly = shapely.simplify(poly, 0.2).buffer(0)
        if not isinstance(poly, Polygon) or poly.area < 60: continue
        z0, ztop = BINFO[(oid, pi)]; ztop -= 0.5
        mr = np.array(poly.minimum_rotated_rectangle.exterior.coords)[:-1]
        e1, e2 = math.hypot(*(mr[1] - mr[0])), math.hypot(*(mr[2] - mr[1]))
        c = np.array(poly.centroid.coords[0])
        dr = min(e1, e2) * 0.36
        # minaret: at the rectangle corner nearest an OSM minaret (or the first corner), just outside
        best = 0
        if mins:
            dd = [min(math.hypot(m[0] - q[0], m[1] - q[1]) for m in mins) for q in mr]
            if min(dd) < 40: best = int(np.argmin(dd))
        q = mr[best]; v = q - c; v = v / (np.linalg.norm(v) or 1); mpos = q + v * 1.9
        nm = t.get('name', '')
        big = 'Ulu' in nm or poly.area > 600
        mh = 38.0 if big else (30.0 if poly.area > 250 else 24.0)
        nomin = any(poly.buffer(20).contains(Point(*m)) for m in mins)
        mosques.append({'nomin': nomin, 'n': nm, 'x': round(float(c[0]), 2), 'z': round(float(-c[1]), 2), 'y': round(ztop, 2), 'r': round(dr, 2),
                        'mx': round(float(mpos[0]), 2), 'mz': round(float(-mpos[1]), 2), 'my': round(float(hz(*mpos)), 2), 'mh': mh})
ck = None
for lm in landmarks:
    if lm['ad'] == 'Saat Kulesi': ck = [lm['x'], -lm['y'], round(float(hz(lm['x'], lm['y']) ), 2)]
d = json.load(open('/tmp/ay/assets/kutahya.json'))
d['mosques'] = mosques; d['clock'] = None; d['start'] = [296.3, 118.06, d['start'][2]]
json.dump(d, open('/tmp/ay/assets/kutahya.json', 'w'), separators=(',', ':'))
print('MOSQUES', len(mosques), [m['n'] for m in mosques][:30], 'CLOCK', ck)
