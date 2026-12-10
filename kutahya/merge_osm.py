import sys, xml.etree.ElementTree as ET
out, ins = sys.argv[1], sys.argv[2:]
nodes, ways, rels = {}, {}, {}
for p in ins:
    r = ET.parse(p).getroot()
    for e in r:
        d = {'node': nodes, 'way': ways, 'relation': rels}.get(e.tag)
        if d is None: continue
        i = int(e.get('id')); v = int(e.get('version', 0))
        if i not in d or int(d[i].get('version', 0)) < v: d[i] = e
root = ET.Element('osm', version='0.6', generator='merge')
ET.SubElement(root, 'bounds', minlat='39.3830', minlon='29.9700', maxlat='39.4450', maxlon='30.0460')
for d in (nodes, ways, rels):
    for i in sorted(d): root.append(d[i])
ET.ElementTree(root).write(out, encoding='utf-8', xml_declaration=True)
print(len(nodes), len(ways), len(rels))
