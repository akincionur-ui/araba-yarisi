# -*- coding: utf-8 -*-
"""Gündüze dön (gece.py'nin kaydettiği ayarlarla)."""
import os, json, unreal
K = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else r'C:\Kutahya\KT_Kurulum'
p = os.path.join(K, 'gunduz_ayar.json')
kayit = json.load(open(p)) if os.path.exists(p) else {}
sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
for a in sub.get_all_level_actors():
    k = kayit.get(a.get_actor_label())
    if isinstance(a, unreal.DirectionalLight):
        c = a.get_component_by_class(unreal.DirectionalLightComponent)
        a.set_actor_rotation(unreal.Rotator(roll=0, pitch=(k or {}).get('pitch', -40.0), yaw=(k or {}).get('yaw', a.get_actor_rotation().yaw)), True)
        c.set_editor_property('intensity', (k or {}).get('i', 10.0))
    elif isinstance(a, unreal.SkyLight):
        a.get_component_by_class(unreal.SkyLightComponent).set_editor_property('intensity', (k or {}).get('i', 1.0))
unreal.log('[KT] gunduz')
