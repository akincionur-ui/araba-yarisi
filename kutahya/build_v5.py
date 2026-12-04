import bpy, numpy as np, os
from PIL import Image
OUT='/tmp/kt/out5'
PALETTE = [(0.92, 0.84, 0.66), (0.86, 0.70, 0.45), (0.90, 0.72, 0.68), (0.70, 0.76, 0.82), (0.78, 0.52, 0.40),
           (0.93, 0.90, 0.82), (0.80, 0.80, 0.76), (0.88, 0.80, 0.55), (0.74, 0.82, 0.70), (0.95, 0.93, 0.88)]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath='/tmp/ay/kutahya/KT_Binalar_v4.fbx')
ob = [o for o in bpy.data.objects if o.name.startswith('KT_Binalar')][0]
print('obj', ob.name, len([o for o in bpy.data.objects if o.name.startswith('UCX')]))
me = ob.data
ca = me.color_attributes[0]; c = np.zeros(len(ca.data) * 4); ca.data.foreach_get('color', c); c = c.reshape(-1, 4)[:, :3]
# imported colors may be linear: compare in both spaces
P = np.array(PALETTE)
def lin(x): return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
Pl = lin(P)
base = Image.open('/tmp/kt/tex/T_Bina_Pencere_Beyaz.png').convert('RGB'); A = np.asarray(base).astype(np.float32) / 255
mats = []
for k, col in enumerate(PALETTE):
    img = Image.fromarray((np.clip(A * np.array(col), 0, 1) * 255).astype(np.uint8))
    p = os.path.join(OUT, f'T_Bina_Renk_{k+1:02d}.png'); img.save(p)
    m = bpy.data.materials.new(f'M_Bina_Renk_{k+1:02d}'); m.use_nodes = True
    bsdf = m.node_tree.nodes['Principled BSDF']; tn = m.node_tree.nodes.new('ShaderNodeTexImage'); tn.image = bpy.data.images.load(p)
    m.node_tree.links.new(tn.outputs['Color'], bsdf.inputs['Base Color']); mats.append(m)
roof = bpy.data.materials.new('M_Bina_Cati_v5'); roof.use_nodes = True
roof.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.35, 0.12, 0.08, 1)
old = [m.name for m in me.materials]; print('old mats', old)
mi = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get('material_index', mi)
ls = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get('loop_start', ls)
fc = c[ls]
d1 = ((fc[:, None, :] - P[None]) ** 2).sum(-1).min(1); d2 = ((fc[:, None, :] - Pl[None]) ** 2).sum(-1).min(1)
PP = P if d1.mean() < d2.mean() else Pl
idx = ((fc[:, None, :] - PP[None]) ** 2).sum(-1).argmin(1)
roofidx = [i for i, n in enumerate(old) if 'Cati' in n]
is_roof = np.isin(mi, roofidx)
me.materials.clear()
for m in mats: me.materials.append(m)
me.materials.append(roof)
new = np.where(is_roof, len(mats), idx).astype(np.int32)
me.polygons.foreach_set('material_index', new); me.update()
print('counts', np.bincount(new))
ob.name = 'KT_Binalar_v5'
for o in bpy.data.objects:
    if o.name.startswith('UCX_'): o.name = o.name.replace('UCX_KT_Binalar_v2', 'UCX_KT_Binalar_v5').replace('UCX_KT_Binalar_', 'UCX_KT_Binalar_v5_') if 'v5' not in o.name else o.name
print([o.name for o in bpy.data.objects][:3])
bpy.ops.object.select_all(action='SELECT')
bpy.ops.export_scene.fbx(filepath=os.path.join(OUT, 'KT_Binalar_v5.fbx'), use_selection=True, apply_scale_options='FBX_SCALE_ALL',
    axis_forward='-Y', axis_up='Z', mesh_smooth_type='FACE', add_leaf_bones=False, bake_anim=False, path_mode='COPY', embed_textures=True)
