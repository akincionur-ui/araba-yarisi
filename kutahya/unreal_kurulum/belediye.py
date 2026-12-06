# -*- coding: utf-8 -*-
"""Belediye: bina 5 m yukarıda, süs havuzları yerde. Aktörün Z'si 0'a döner.
Output Log > Cmd: py ".../belediye.py"  (KT_Belediye.fbx aynı klasörde)"""
import os, traceback, unreal
KLASOR = os.path.dirname(os.path.abspath(__file__))
EAL = unreal.EditorAssetLibrary
actor_sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
msg = []
try:
    t = unreal.AssetImportTask()
    for k, v in (('filename', os.path.join(KLASOR, 'KT_Belediye.fbx')), ('destination_path', '/Game/Kutahya/Ek/KT_Belediye'),
                 ('replace_existing', True), ('automated', True), ('save', True)):
        t.set_editor_property(k, v)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([t])
    m = None
    for p in EAL.list_assets('/Game/Kutahya/Ek/KT_Belediye', recursive=True):
        a = EAL.load_asset(p)
        if isinstance(a, unreal.StaticMesh): m = a
    bs = m.get_editor_property('body_setup')
    if bs: bs.set_editor_property('collision_trace_flag', unreal.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE); EAL.save_loaded_asset(m)
    n = 0
    for a in actor_sub.get_all_level_actors():
        if isinstance(a, unreal.StaticMeshActor) and a.get_actor_label().startswith('KT_Belediye'):
            a.static_mesh_component.set_static_mesh(m); a.set_actor_location(unreal.Vector(0, 0, 0), False, True); n += 1
    msg.append('✓ Belediye güncellendi, Z=0 (%d aktör)' % n if n else '✗ KT_Belediye aktörü bulunamadı')
    unreal.EditorLoadingAndSavingUtils.save_dirty_packages(True, True)
except Exception: msg.append('✗ ' + traceback.format_exc().strip().splitlines()[-1])
unreal.EditorDialog.show_message('Kütahya Belediye', '\n'.join(msg), unreal.AppMsgType.OK)
