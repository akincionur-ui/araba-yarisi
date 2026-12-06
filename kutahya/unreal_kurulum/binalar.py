# -*- coding: utf-8 -*-
"""v8: Belediye yanındaki kavisli fazla blok kaldırıldı + Belediye yamaçta gömülmesin diye 4 m yükseltildi.
Output Log > Cmd: py ".../binalar.py"  (KT_Binalar_v8.fbx ve KT_Belediye.fbx aynı klasörde olmalı)"""
import os, traceback, unreal
KLASOR = os.path.dirname(os.path.abspath(__file__))
EAL = unreal.EditorAssetLibrary
actor_sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
msg = []
def al(dosya, hedef):
    t = unreal.AssetImportTask()
    for k, v in (('filename', os.path.join(KLASOR, dosya)), ('destination_path', hedef),
                 ('replace_existing', True), ('automated', True), ('save', True)):
        t.set_editor_property(k, v)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([t])
    for p in EAL.list_assets(hedef, recursive=True):
        a = EAL.load_asset(p)
        if isinstance(a, unreal.StaticMesh): return a
def tak(mesh, onekler, yeni_ad):
    n = 0
    for a in actor_sub.get_all_level_actors():
        if isinstance(a, unreal.StaticMeshActor) and a.get_actor_label().startswith(onekler):
            a.static_mesh_component.set_static_mesh(mesh); a.set_actor_label(yeni_ad); n += 1
    return n
try:
    m = al('KT_Binalar_v8.fbx', '/Game/Kutahya/Ek/KT_Binalar_v8')
    n = tak(m, ('KT_Binalar_v6', 'KT_Binalar_v7'), 'KT_Binalar_v8') if m else 0
    msg.append('✓ Binalar v8 (%d aktör)' % n if n else '✗ Binalar: aktör ya da mesh bulunamadı')
except Exception: msg.append('✗ Binalar: ' + traceback.format_exc().strip().splitlines()[-1])
try:
    m = al('KT_Belediye.fbx', '/Game/Kutahya/Ek/KT_Belediye')
    if m:
        bs = m.get_editor_property('body_setup')
        if bs: bs.set_editor_property('collision_trace_flag', unreal.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE); EAL.save_loaded_asset(m)
    n = tak(m, ('KT_Belediye',), 'KT_Belediye') if m else 0
    msg.append('✓ Belediye yükseltildi (%d aktör)' % n if n else '✗ Belediye: aktör ya da mesh bulunamadı')
except Exception: msg.append('✗ Belediye: ' + traceback.format_exc().strip().splitlines()[-1])
unreal.EditorLoadingAndSavingUtils.save_dirty_packages(True, True)
unreal.EditorDialog.show_message('Kütahya binalar', '\n'.join(msg), unreal.AppMsgType.OK)
