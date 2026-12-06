import bpy, bmesh, sys, json
from shapely.geometry import Polygon, Point, LineString
P=[(723.46,700.63),(720.69,695.96),(713.22,700.34),(700.84,679.53),(678.11,692.87),(658.86,660.51),(646.40,667.82),(626.42,634.24),(638.85,626.94),(626.49,606.14),(680.52,574.44),(695.81,600.14),(712.02,627.40),(707.44,630.09),(717.97,647.81),(725.28,643.53),(749.98,685.06)]
FP=Polygon(P).buffer(1.0)
import json as _j
LONG=[Polygon(c).buffer(2.0) for c in _j.load(open('long.json')).values()]
RINGS=[LineString(r).buffer(1.5) for r in json.load(open(sys.argv[-3])).values()]   # building=no halkaları (duvar olarak çıkmış)
def kill_pt(x,y): return FP.contains(Point(x,y))
def kill_isl(vs):
    if kill_pt(sum(v[0] for v in vs)/len(vs), sum(v[1] for v in vs)/len(vs)): return True
    for L_ in LONG:
        if sum(L_.contains(Point(v[0],v[1])) for v in vs) >= 0.8*len(vs): return True
    for R in RINGS:
        if sum(R.contains(Point(v[0],v[1])) for v in vs) >= 0.8*len(vs): return True
    return False
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=sys.argv[-2])
nu=0
for o in list(bpy.context.scene.objects):
    if o.name.startswith('UCX_'):
        if kill_isl([(v.co.x,v.co.y) for v in o.data.vertices]): bpy.data.objects.remove(o); nu+=1
main=bpy.data.objects['KT_Binalar_v6']
bm=bmesh.new(); bm.from_mesh(main.data); bm.faces.ensure_lookup_table()
seen=set(); kill=[]
for f in bm.faces:
    if f.index in seen: continue
    isl=[]; st=[f]; seen.add(f.index)
    while st:
        g=st.pop(); isl.append(g)
        for e in g.edges:
            for h in e.link_faces:
                if h.index not in seen: seen.add(h.index); st.append(h)
    vs=list({v for g in isl for v in g.verts})
    if kill_isl([(v.co.x,v.co.y) for v in vs]): kill+=isl
print('UCX silindi',nu,'yüz silindi',len(kill))
bmesh.ops.delete(bm, geom=kill, context='FACES'); bm.to_mesh(main.data); bm.free()
bpy.ops.export_scene.fbx(filepath=sys.argv[-1], use_selection=False, axis_forward='-Y', axis_up='Z',
    apply_scale_options='FBX_SCALE_ALL', path_mode='COPY', embed_textures=True, mesh_smooth_type='FACE')
