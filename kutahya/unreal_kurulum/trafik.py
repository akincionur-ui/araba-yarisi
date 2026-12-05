# -*- coding: utf-8 -*-
"""Sadece trafiği kurar (kurulum.py'deki Trafik adımı ✗ verdiyse). Output Log > Cmd: py "…/trafik.py"
Her alt adımı ayrı dener, hata olursa hangi satırda olduğunu pencerede gösterir."""
import os, json, math, traceback
import unreal

KLASOR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else r'C:\Kutahya\KT_Kurulum'
HEDEF = '/Game/Kutahya/Ek'
ETIKET = 'KT_KURULUM'
ARABALAR = ['KT_Araba_Kirmizi', 'KT_Araba_Beyaz', 'KT_Araba_Siyah', 'KT_Araba_Mavi', 'KT_Araba_Gri', 'KT_Araba_Taksi']
LOG = []; HATALAR = []
def log(s): LOG.append(s); unreal.log('[KT] ' + s)
def hata(nerede):
    tb = traceback.format_exc(); log('✗ ' + nerede + '\n' + tb)
    son = [l for l in tb.strip().split('\n') if l.strip()][-1]
    if len(HATALAR) < 6: HATALAR.append('✗ %s: %s' % (nerede, son[:160]))

actor_sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
EAL = unreal.EditorAssetLibrary
tools = unreal.AssetToolsHelpers.get_asset_tools()
VERI = json.load(open(os.path.join(KLASOR, 'kt_veri.json'), encoding='utf-8'))
def ue(x, y, z): return unreal.Vector(x * 100.0, -y * 100.0, z * 100.0)

def araba_mesh(name):
    klas = HEDEF + '/Trafik/' + name
    def bul():
        for p in EAL.list_assets(klas, recursive=True):
            a = EAL.load_asset(p)
            if isinstance(a, unreal.StaticMesh): return a
    m = bul()
    if m: return m
    path = os.path.join(KLASOR, 'fbx', name + '.fbx')
    t = unreal.AssetImportTask()
    for k, v in (('filename', path), ('destination_path', klas), ('replace_existing', True), ('automated', True), ('save', True)):
        t.set_editor_property(k, v)
    tools.import_asset_tasks([t])
    return bul()

# 1) eski trafik aktörlerini sil
n = 0
for a in actor_sub.get_all_level_actors():
    if a.get_actor_label().startswith('KT_Trafik'):
        actor_sub.destroy_actor(a); n += 1
log('eski trafik aktörü silindi: %d' % n)

# 2) arabalar
cars = []
for nm in ARABALAR:
    try:
        m = araba_mesh(nm)
        if m: cars.append(m)
        else: log('mesh yok: ' + nm)
    except Exception: hata('araba içe alma ' + nm)
log('araba modeli: %d' % len(cars))

FPS = 30
def kanallar(sec):
    for fn in (lambda: sec.get_all_channels(),
               lambda: sec.get_channels_by_type(unreal.MovieSceneScriptingDoubleChannel),
               lambda: sec.get_channels_by_type(unreal.MovieSceneScriptingFloatChannel),
               lambda: unreal.MovieSceneSectionExtensions.get_all_channels(sec)):
        try:
            ch = list(fn())
            if len(ch) >= 9: return ch
        except Exception: pass
    raise RuntimeError('dönüşüm kanalları bulunamadı')

def anahtar(ch, f, val):
    try: ch.add_key(f, val, 0.0, unreal.MovieSceneTimeUnit.DISPLAY_RATE, unreal.MovieSceneKeyInterpolation.LINEAR); return
    except Exception: pass
    try: ch.add_key(f, val, interpolation=unreal.MovieSceneKeyInterpolation.LINEAR); return
    except Exception: pass
    ch.add_key(f, val)

def oynat_ayari(la):
    ps = la.get_editor_property('playback_settings')
    for k in ('auto_play', 'b_auto_play'):
        try: ps.set_editor_property(k, True); break
        except Exception: pass
    try: ps.set_editor_property('loop_count', unreal.MovieSceneSequenceLoopCount(value=-1))
    except Exception:
        lc = ps.get_editor_property('loop_count'); lc.set_editor_property('value', -1); ps.set_editor_property('loop_count', lc)
    la.set_editor_property('playback_settings', ps)
    try: la.set_editor_property('auto_play', True)   # bazı sürümlerde aktörün kendisinde
    except Exception: pass

ok = 0
for i, r in enumerate(VERI['routes']):
    if not cars: break
    ad = 'KT_Trafik_%02d' % i; adim = 'araba'
    try:
        pts = r['p']; v = r['v']
        car = actor_sub.spawn_actor_from_object(cars[i % len(cars)], ue(*pts[0]), unreal.Rotator(0, 0, 0))
        car.set_actor_label(ad); car.set_editor_property('tags', [unreal.Name(ETIKET)])
        car.root_component.set_mobility(unreal.ComponentMobility.MOVABLE)
        adim = 'sequence oluştur'
        yol = HEDEF + '/Trafik/' + ad
        if EAL.does_asset_exist(yol): EAL.delete_asset(yol)
        seq = tools.create_asset(ad, HEDEF + '/Trafik', unreal.LevelSequence, unreal.LevelSequenceFactoryNew())
        seq.set_display_rate(unreal.FrameRate(FPS, 1))
        adim = 'arabayı bağla'
        b = seq.add_possessable(car)
        tr = b.add_track(unreal.MovieScene3DTransformTrack)
        sec = tr.add_section()
        adim = 'zaman hesabı'
        t = 0.0; yp = None; keys = []
        for k in range(len(pts)):
            x, y, z = pts[k]
            if k + 1 < len(pts): nx, ny, nz = pts[k + 1]
            else: nx, ny, nz = x + (x - pts[k - 1][0]), y + (y - pts[k - 1][1]), z
            dx, dy = nx - x, ny - y; d = math.hypot(dx, dy) or 1e-3
            yaw = math.degrees(math.atan2(-dy, dx))
            if yp is not None:
                while yaw - yp > 180: yaw -= 360
                while yaw - yp < -180: yaw += 360
            yp = yaw
            keys.append((t, x, y, z, yaw, math.degrees(math.atan2(nz - z, d))))
            if k + 1 < len(pts): t += math.dist(pts[k], pts[k + 1]) / v
        end = int(t * FPS) + 1
        seq.set_playback_start(0); seq.set_playback_end(end)
        try: sec.set_range(0, end)
        except Exception: sec.set_end_frame(end)
        adim = 'kanallar'
        ch = kanallar(sec)
        adim = 'anahtarlar'
        for (tt, x, y, z, yaw, pitch) in keys:
            f = unreal.FrameNumber(int(round(tt * FPS)))
            for idx, val in ((0, x * 100), (1, -y * 100), (2, z * 100), (4, pitch), (5, yaw)):
                anahtar(ch[idx], f, val)
        anahtar(ch[3], unreal.FrameNumber(0), 0.0)
        for idx in (6, 7, 8): anahtar(ch[idx], unreal.FrameNumber(0), 1.0)
        EAL.save_loaded_asset(seq)
        adim = 'oynatıcı aktör'
        la = actor_sub.spawn_actor_from_class(unreal.LevelSequenceActor, ue(*pts[0]))
        la.set_actor_label('KT_TrafikSirasi_%02d' % i); la.set_editor_property('tags', [unreal.Name(ETIKET)])
        la.set_sequence(seq)
        adim = 'otomatik oynat / döngü'
        oynat_ayari(la)
        try: car.set_folder_path('KT_Trafik'); la.set_folder_path('KT_Trafik')
        except Exception: pass
        ok += 1
    except Exception:
        hata('%s (%s)' % (ad, adim))

log('trafik: %d / %d araba tamam' % (ok, len(VERI['routes'])))
try: unreal.EditorLoadingAndSavingUtils.save_dirty_packages(True, True); log('kaydedildi')
except Exception: hata('kaydet')
open(os.path.join(KLASOR, 'trafik_log.txt'), 'w', encoding='utf-8').write('\n'.join(LOG))
ozet = ('✓' if ok and not HATALAR else '✗') + ' Trafik: %d / %d araba\n\n' % (ok, len(VERI['routes'])) + '\n'.join(HATALAR)
unreal.EditorDialog.show_message('Kütahya trafik', ozet + '\n\nAyrıntı: trafik_log.txt', unreal.AppMsgType.OK)
