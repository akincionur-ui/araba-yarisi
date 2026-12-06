# -*- coding: utf-8 -*-
"""Belediye'nin içinden çıkan sarı bloğu kaldırır: KT_Binalar_v6 aktörüne v7 mesh'ini takar.
Output Log > Cmd: py ".../binalar.py" (KT_Binalar_v7.fbx aynı klasörde olmalı)"""
import os, traceback, unreal
KLASOR = os.path.dirname(os.path.abspath(__file__))
EAL = unreal.EditorAssetLibrary
actor_sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
msg = []
try:
    t = unreal.AssetImportTask()
    for k, v in (('filename', os.path.join(KLASOR, 'KT_Binalar_v7.fbx')), ('destination_path', '/Game/Kutahya/Ek/KT_Binalar_v7'),
                 ('replace_existing', True), ('automated', True), ('save', True)):
        t.set_editor_property(k, v)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([t])
    mesh = None
    for p in EAL.list_assets('/Game/Kutahya/Ek/KT_Binalar_v7', recursive=True):
        a = EAL.load_asset(p)
        if isinstance(a, unreal.StaticMesh): mesh = a
    if not mesh: raise RuntimeError('KT_Binalar_v7 içe alınamadı')
    n = 0
    for a in actor_sub.get_all_level_actors():
        if isinstance(a, unreal.StaticMeshActor) and a.get_actor_label().startswith('KT_Binalar_v6'):
            a.static_mesh_component.set_static_mesh(mesh); a.set_actor_label('KT_Binalar_v7'); n += 1
    msg.append('✓ %d bina aktörü güncellendi' % n if n else '✗ KT_Binalar_v6 aktörü bulunamadı')
    unreal.EditorLoadingAndSavingUtils.save_dirty_packages(True, True)
except Exception:
    msg.append('✗ ' + traceback.format_exc().strip().splitlines()[-1])
unreal.EditorDialog.show_message('Kütahya binalar', '\n'.join(msg), unreal.AppMsgType.OK)
