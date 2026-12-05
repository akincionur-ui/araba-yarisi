# -*- coding: utf-8 -*-
"""Araba havada asılı kalıyorsa: görünmez kaba çarpışma kutularını temizler.
Output Log > Cmd: py ".../carpisma.py" """
import os, traceback
import unreal
KLASOR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else r'C:\Kutahya\KT_Kurulum'
LOG = []
def log(s): LOG.append(s); unreal.log('[KT] ' + s)
actor_sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
SMS = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
EAL = unreal.EditorAssetLibrary
world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()

# çarpışması OLMAMASI gerekenler (tabela, isim, su, ağaç/lamba)
YOK = ('KT_Tabela', 'KT_Isimler', 'KT_Ek_Su', 'KT_Ek_Sokak', 'KT_Trafik_')
# zemin/yol gibi tam şekliyle çarpışanlar
TAM = ('KT_Simgeler', 'KT_Valilik', 'KT_Belediye', 'KT_FuatPasa', 'KT_Ek_Zemin', 'KT_Ek_Yollar',
       'KT_Ek_Kaldirim', 'KT_Ek_Meydan', 'KT_Ek_Camiler')

def araba():
    for a in actor_sub.get_all_level_actors():
        if 'SportsCar' in a.get_actor_label() or 'SportsCar' in a.get_class().get_name(): return a

def alt_ust(a, baslik):
    try:
        p = a.get_actor_location()
        for yon, dz in (('altında', -5000), ('üstünde', 5000)):
            hits = unreal.SystemLibrary.line_trace_multi(world, p, unreal.Vector(p.x, p.y, p.z + dz),
                     unreal.TraceTypeQuery.TRACE_TYPE_QUERY1, False, [a], unreal.DrawDebugTrace.NONE, True)
            ad = []
            for h in hits or []:
                t = h.to_tuple(); ha = t[9] if len(t) > 9 else None
                ad.append('%s (z=%.0f)' % (ha.get_actor_label() if ha else '?', t[4].z))
            log('%s arabanın %s: %s' % (baslik, yon, ', '.join(ad) or 'hiçbir şey'))
    except Exception: log('ışın testi olmadı: ' + traceback.format_exc().splitlines()[-1])

car = araba()
if car: alt_ust(car, 'ÖNCE')

islenen = set()
for a in actor_sub.get_all_level_actors():
    lab = a.get_actor_label()
    if not isinstance(a, unreal.StaticMeshActor): continue
    comp = a.static_mesh_component; m = comp.static_mesh
    if not m: continue
    try:
        if lab.startswith(YOK):
            comp.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
            comp.set_collision_profile_name('NoCollision')
            if m.get_path_name() not in islenen:
                SMS.remove_collisions(m); EAL.save_loaded_asset(m); islenen.add(m.get_path_name())
            log('çarpışma kapatıldı: ' + lab)
        elif lab.startswith(TAM) or lab.startswith('KT_Ek_Binalar'):
            if m.get_path_name() in islenen: continue
            nb = SMS.get_simple_collision_count(m); nc = SMS.get_convex_collision_count(m)
            log('%s: kutu %d, dışbükey %d' % (lab, nb, nc))
            if lab.startswith(TAM) or (nb + nc) < 50:   # binalarda UCX gelmediyse tek dev kutu olur
                SMS.remove_collisions(m)
                bs = m.get_editor_property('body_setup')
                bs.set_editor_property('collision_trace_flag', unreal.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
                EAL.save_loaded_asset(m)
                log('  → tam şekil çarpışma (complex as simple)')
            islenen.add(m.get_path_name())
    except Exception: log('✗ ' + lab + ': ' + traceback.format_exc().splitlines()[-1])

if car:
    car.set_actor_location(unreal.Vector(39506, 12429, 3600), False, True)
    car.set_actor_rotation(unreal.Rotator(roll=0, pitch=0, yaw=16.7), True)
    alt_ust(car, 'SONRA')
unreal.EditorLoadingAndSavingUtils.save_dirty_packages(True, True)
open(os.path.join(KLASOR, 'carpisma_log.txt'), 'w', encoding='utf-8').write('\n'.join(LOG))
oz = [l for l in LOG if 'arabanın' in l or '✗' in l][:8]
unreal.EditorDialog.show_message('Kütahya çarpışma', '\n'.join(oz) + '\n\nAyrıntı: carpisma_log.txt', unreal.AppMsgType.OK)
