import bpy, bmesh, os, sys, math
from PIL import Image
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
VAR = {'Kirmizi': (170, 25, 25), 'Beyaz': (235, 235, 235), 'Siyah': (25, 25, 28), 'Mavi': (30, 70, 160), 'Gri': (130, 134, 140), 'Taksi': (245, 200, 20)}
def tex(name, c):
    p = os.path.join(OUT, f'T_{name}.png'); Image.new('RGB', (8, 8), c).save(p); return p
def mat(name, path):
    m = bpy.data.materials.new(name); m.use_nodes = True
    bs = m.node_tree.nodes['Principled BSDF']; tn = m.node_tree.nodes.new('ShaderNodeTexImage'); tn.image = bpy.data.images.load(path)
    m.node_tree.links.new(tn.outputs['Color'], bs.inputs['Base Color']); return m
glass = mat('M_ArabaCam', tex('ArabaCam', (30, 38, 48))); tyre = mat('M_ArabaLastik', tex('ArabaLastik', (18, 18, 18)))
lamp = mat('M_ArabaFar', tex('ArabaFar', (250, 240, 200)))
for vn, c in VAR.items():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    body = mat(f'M_Araba{vn}', tex(f'Araba{vn}', c))
    g2 = bpy.data.materials.get('M_ArabaCam') or mat('M_ArabaCam', os.path.join(OUT, 'T_ArabaCam.png'))
    t2 = bpy.data.materials.get('M_ArabaLastik') or mat('M_ArabaLastik', os.path.join(OUT, 'T_ArabaLastik.png'))
    l2 = bpy.data.materials.get('M_ArabaFar') or mat('M_ArabaFar', os.path.join(OUT, 'T_ArabaFar.png'))
    bm = bmesh.new()
    def boxv(x0, x1, y0, y1, z0, z1, mi, tx0=None, tx1=None, ty0=None, ty1=None):
        tx0 = x0 if tx0 is None else tx0; tx1 = x1 if tx1 is None else tx1; ty0 = y0 if ty0 is None else ty0; ty1 = y1 if ty1 is None else ty1
        v = [bm.verts.new(p) for p in [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (tx0, ty0, z1), (tx1, ty0, z1), (tx1, ty1, z1), (tx0, ty1, z1)]]
        for f in [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]:
            bm.faces.new([v[k] for k in f]).material_index = mi
    boxv(-2.15, 2.15, -0.88, 0.88, 0.28, 0.95, 0)                       # body (forward = +x)
    boxv(-1.25, 0.95, -0.78, 0.78, 0.95, 1.42, 1, -1.0, 0.45, -0.68, 0.68)   # glass cabin
    boxv(-1.0, 0.45, -0.69, 0.69, 1.42, 1.46, 0)                         # roof skin
    for sx in (1.35, -1.35):
        for sy in (0.8, -0.8):
            bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=0.33, radius2=0.33, depth=0.22,
                                  matrix=__import__('mathutils').Matrix.Translation((sx, sy, 0.33)) @ __import__('mathutils').Matrix.Rotation(math.pi / 2, 4, 'X'))
    for f in bm.faces:
        if f.material_index == 0 and all(abs(v.co.y) > 0.69 and v.co.z < 0.7 for v in f.verts) and len(f.verts) > 4: f.material_index = 2
    # tyres: faces of cones (all verts with |y| in 0.69..0.91 and z < 0.67) -> tyre material
    for f in bm.faces:
        if all(0.68 < abs(v.co.y) < 0.92 for v in f.verts) and all(v.co.z < 0.67 for v in f.verts): f.material_index = 2
    boxv(2.15, 2.18, -0.75, -0.45, 0.65, 0.8, 3); boxv(2.15, 2.18, 0.45, 0.75, 0.65, 0.8, 3)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(f'KT_Araba_{vn}'); bm.to_mesh(me); bm.free()
    for m in (body, g2, t2, l2): me.materials.append(m)
    uv = me.uv_layers.new(name='UVMap')
    ob = bpy.data.objects.new(f'KT_Araba_{vn}', me); bpy.context.scene.collection.objects.link(ob); ob.select_set(True)
    bpy.ops.export_scene.fbx(filepath=os.path.join(OUT, f'KT_Araba_{vn}.fbx'), use_selection=True, apply_scale_options='FBX_SCALE_ALL',
                             axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE', add_leaf_bones=False, bake_anim=False, use_triangles=True, path_mode='COPY', embed_textures=True)
    print('car', vn, len(me.polygons))
