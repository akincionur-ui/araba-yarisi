# -*- coding: utf-8 -*-
"""Geceye geç: güneşi ufkun altına indirir, gökyüzü ışığını kısar. Geri almak için gunduz.py."""
import os, json, unreal
K = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else r'C:\Kutahya\KT_Kurulum'
sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
kayit = {}
for a in sub.get_all_level_actors():
    if isinstance(a, unreal.DirectionalLight):
        c = a.get_component_by_class(unreal.DirectionalLightComponent); r = a.get_actor_rotation()
        kayit[a.get_actor_label()] = {'pitch': r.pitch, 'yaw': r.yaw, 'i': c.get_editor_property('intensity')}
        a.set_actor_rotation(unreal.Rotator(roll=0, pitch=12.0, yaw=r.yaw), True); c.set_editor_property('intensity', 0.05)
    elif isinstance(a, unreal.SkyLight):
        c = a.get_component_by_class(unreal.SkyLightComponent)
        kayit[a.get_actor_label()] = {'i': c.get_editor_property('intensity')}
        c.set_editor_property('intensity', 0.25)
p = os.path.join(K, 'gunduz_ayar.json')
if not os.path.exists(p): json.dump(kayit, open(p, 'w'))
unreal.log('[KT] gece')
