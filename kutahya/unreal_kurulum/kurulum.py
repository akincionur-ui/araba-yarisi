# -*- coding: utf-8 -*-
"""Kütahya haritası: tek tıkla kurulum (Unreal Editor > Tools > Execute Python Script).
Tekrar çalıştırılabilir: önce kendi koyduğu aktörleri siler, sonra yeniden koyar."""
import os, json, math, traceback
import unreal

KLASOR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else r'C:\Kutahya\KT_Kurulum'
HEDEF = '/Game/Kutahya/Ek'          # yeni varlıkların klasörü
ETIKET = 'KT_KURULUM'               # bu betiğin koyduğu aktörlerin etiketi
LOG = []
def log(s):
    LOG.append(s); unreal.log('[KT] ' + s)

actor_sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
EAL = unreal.EditorAssetLibrary
MEL = unreal.MaterialEditingLibrary
tools = unreal.AssetToolsHelpers.get_asset_tools()

# (dosya, çarpışma: complex as simple?)
PARCALAR = [
    ('KT_Tabela', False), ('KT_Isimler', False), ('KT_Simgeler', True), ('KT_Valilik', True), ('KT_Belediye', True),
    ('KT_FuatPasa', True), ('KT_Ek_Zemin', True), ('KT_Ek_Yollar', True), ('KT_Ek_Kaldirim', True), ('KT_Ek_Meydan', True),
    ('KT_Ek_Su', False), ('KT_Ek_Binalar', False), ('KT_Ek_Sokak', False), ('KT_Ek_Camiler', True),
]
ARABALAR = ['KT_Araba_Kirmizi', 'KT_Araba_Beyaz', 'KT_Araba_Siyah', 'KT_Araba_Mavi', 'KT_Araba_Gri', 'KT_Araba_Taksi']

def ue(x, y, z): return unreal.Vector(x * 100.0, -y * 100.0, z * 100.0)

def import_fbx(name, folder=HEDEF):
    path = os.path.join(KLASOR, 'fbx', name + '.fbx')
    if not os.path.exists(path):
        log('YOK: ' + path); return None
    t = unreal.AssetImportTask()
    t.set_editor_property('filename', path)
    t.set_editor_property('destination_path', folder + '/' + name)
    t.set_editor_property('replace_existing', True)
    t.set_editor_property('automated', True)
    t.set_editor_property('save', True)
    tools.import_asset_tasks([t])
    meshes = []
    for p in t.get_editor_property('imported_object_paths') or []:
        a = EAL.load_asset(p)
        if isinstance(a, unreal.StaticMesh): meshes.append(a)
    if not meshes:   # some versions do not fill imported_object_paths: look in the folder
        for p in EAL.list_assets(folder + '/' + name, recursive=True):
            a = EAL.load_asset(p)
            if isinstance(a, unreal.StaticMesh): meshes.append(a)
    log('içe alındı: %s (%d mesh)' % (name, len(meshes)))
    return meshes

def remove_ours():
    n = 0
    for a in actor_sub.get_all_level_actors():
        if ETIKET in [str(t) for t in a.tags]:
            actor_sub.destroy_actor(a); n += 1
    log('önceki kurulumdan %d aktör silindi' % n)

def place(mesh, label, loc=None, rot=None, movable=False):
    a = actor_sub.spawn_actor_from_object(mesh, loc or unreal.Vector(0, 0, 0), rot or unreal.Rotator(0, 0, 0))
    a.set_actor_label(label)
    a.set_editor_property('tags', [unreal.Name(ETIKET)])
    if movable: a.root_component.set_mobility(unreal.ComponentMobility.MOVABLE)
    return a

def complex_as_simple(mesh):
    bs = mesh.get_editor_property('body_setup')
    if bs:
        bs.set_editor_property('collision_trace_flag', unreal.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
        EAL.save_loaded_asset(mesh)

_ALL = None
def find_assets_named(names, exclude=HEDEF):
    global _ALL
    if _ALL is None: _ALL = [p for p in EAL.list_assets('/Game', recursive=True) if not p.startswith(exclude)]
    out = {}
    for p in _ALL:
        base = p.split('/')[-1].split('.')[0]
        for n in names:
            if base in (n, 'MI_' + n) and n not in out: out[n] = p
    return out

def slot_index(mesh, slot):
    for i, m in enumerate(mesh.get_editor_property('static_materials')):
        if str(m.get_editor_property('material_slot_name')) == slot or str(m.get_editor_property('material_slot_name')).endswith(slot):
            return i
    return -1

def step(title, fn):
    try:
        fn(); log('✓ ' + title)
    except Exception:
        log('✗ ' + title + '\n' + traceback.format_exc())

# ---------------------------------------------------------------------------------------------------------
VERI = json.load(open(os.path.join(KLASOR, 'kt_veri.json'), encoding='utf-8'))
MESH = {}

def s_temizle():
    remove_ours()
    for a in actor_sub.get_all_level_actors():
        if a.get_actor_label().startswith('KT_Tarihi'):
            actor_sub.destroy_actor(a); log('KT_Tarihi silindi')
    # elle konmuş eski kopyalar (ör. ilk KT_Tabela) varsa onları da kaldır
    ours = [p[0] for p in PARCALAR]
    for a in actor_sub.get_all_level_actors():
        if a.get_actor_label() in ours: actor_sub.destroy_actor(a); log('eski elle konan silindi: ' + a.get_actor_label())

def s_parcalar():
    for name, cas in PARCALAR:
        ms = import_fbx(name)
        if not ms: continue
        MESH[name] = ms
        for i, m in enumerate(ms):
            if cas: complex_as_simple(m)
            place(m, name if len(ms) == 1 else '%s_%d' % (name, i))

def s_zemin_malzeme():
    want = ['M_Asfalt', 'M_Kaldirim', 'M_TasZemin', 'M_Su', 'M_Zemin']
    found = find_assets_named(want)
    log('eski zemin malzemeleri bulundu: ' + ', '.join(found) if found else 'eski zemin malzemesi bulunamadı (yeni renkler kalır)')
    for name in ('KT_Ek_Zemin', 'KT_Ek_Yollar', 'KT_Ek_Kaldirim', 'KT_Ek_Meydan', 'KT_Ek_Su'):
        for m in MESH.get(name, []):
            for slot, p in found.items():
                i = slot_index(m, slot)
                if i >= 0: m.set_material(i, EAL.load_asset(p))
            EAL.save_loaded_asset(m)

def s_yapraklar():
    found = find_assets_named(['M_Yaprak1', 'M_Yaprak2'])
    for n, p in found.items():
        mi = EAL.load_asset(p)
        col = unreal.LinearColor(0.10, 0.32, 0.07, 1.0) if n.endswith('1') else unreal.LinearColor(0.20, 0.45, 0.10, 1.0)
        if isinstance(mi, unreal.MaterialInstanceConstant):
            for pn in ('DiffuseColor', 'BaseColor', 'Base Color', 'Color'):
                try: MEL.set_material_instance_vector_parameter_value(mi, pn, col)
                except Exception: pass
            MEL.update_material_instance(mi); EAL.save_loaded_asset(mi)
    log('yaprak malzemeleri: %d' % len(found))

def s_baslangic():
    s = VERI['start']
    for a in actor_sub.get_all_level_actors():
        lab = a.get_actor_label(); cls = a.get_class().get_name()
        if 'SportsCar' in lab or 'SportsCar' in cls:
            a.set_actor_location(ue(s['x'], s['y'], s['z']), False, True)
            a.set_actor_rotation(unreal.Rotator(roll=0, pitch=0, yaw=s['yaw_deg_ue']), True)
            log('araba başlangıca taşındı: ' + lab); return
    log('BP_VehicleAdvSportsCar sahnede bulunamadı, araba taşınmadı')

def s_gece():
    # parlayan lamba başlığı
    m = None
    p = HEDEF + '/M_LambaIsik'
    if EAL.does_asset_exist(p): m = EAL.load_asset(p)
    else:
        m = tools.create_asset('M_LambaIsik', HEDEF, unreal.Material, unreal.MaterialFactoryNew())
        e = MEL.create_material_expression(m, unreal.MaterialExpressionConstant3Vector, -400, 0)
        e.set_editor_property('constant', unreal.LinearColor(18.0, 13.0, 7.0, 1.0))
        MEL.connect_material_property(e, '', unreal.MaterialProperty.MP_EMISSIVE_COLOR)
        b = MEL.create_material_expression(m, unreal.MaterialExpressionConstant3Vector, -400, -200)
        b.set_editor_property('constant', unreal.LinearColor(1.0, 0.9, 0.7, 1.0))
        MEL.connect_material_property(b, '', unreal.MaterialProperty.MP_BASE_COLOR)
        MEL.recompile_material(m); EAL.save_loaded_asset(m)
    n = 0
    for p_ in EAL.list_assets('/Game', recursive=True):
        base = p_.split('/')[-1].split('.')[0]
        if base.startswith('KT_Sokak') or base.startswith('KT_Ek_Sokak'):
            a = EAL.load_asset(p_)
            if isinstance(a, unreal.StaticMesh):
                i = slot_index(a, 'M_Lamba')
                if i >= 0: a.set_material(i, m); EAL.save_loaded_asset(a); n += 1
    log('lamba başlığı malzemesi %d meshe verildi' % n)
    # ana caddelerde gerçek ışıklar (gölgesiz, hafif)
    k = 0
    for x, y, z in VERI['lights']:
        a = actor_sub.spawn_actor_from_class(unreal.PointLight, ue(x, y, z - 0.3))
        a.set_actor_label('KT_Isik_%03d' % k); a.set_editor_property('tags', [unreal.Name(ETIKET)])
        c = a.get_component_by_class(unreal.PointLightComponent)
        try: c.set_editor_property('intensity_units', unreal.LightUnits.CANDELAS)
        except Exception: pass
        c.set_editor_property('intensity', 600.0)
        c.set_editor_property('attenuation_radius', 1800.0)
        c.set_editor_property('cast_shadows', False)
        c.set_editor_property('light_color', unreal.Color(255, 196, 130, 255))
        try: a.set_folder_path('KT_Gece')
        except Exception: pass
        k += 1
    log('%d sokak ışığı kondu' % k)

def channels_of(sec):
    for f in ('get_all_channels', 'get_channels_by_type'):
        try:
            ch = sec.get_all_channels() if f == 'get_all_channels' else sec.get_channels_by_type(unreal.MovieSceneScriptingDoubleChannel)
            if ch: return ch
        except Exception: pass
    return unreal.MovieSceneSectionExtensions.get_all_channels(sec)

def s_trafik():
    cars = {}
    for n in ARABALAR:
        ms = import_fbx(n, HEDEF + '/Trafik')
        if ms: cars[n] = ms[0]
    if not cars: log('araba modeli yok'); return
    names = list(cars)
    FPS = 30
    for i, r in enumerate(VERI['routes']):
        pts = r['p']; v = r['v']
        car = place(cars[names[i % len(names)]], 'KT_Trafik_%02d' % i, ue(*pts[0]), movable=True)
        seq_path = HEDEF + '/Trafik/KT_Trafik_%02d' % i
        if EAL.does_asset_exist(seq_path): EAL.delete_asset(seq_path)
        seq = tools.create_asset('KT_Trafik_%02d' % i, HEDEF + '/Trafik', unreal.LevelSequence, unreal.LevelSequenceFactoryNew())
        seq.set_display_rate(unreal.FrameRate(FPS, 1))
        b = seq.add_possessable(car)
        tr = b.add_track(unreal.MovieScene3DTransformTrack)
        sec = tr.add_section()
        # times + yaw (unwrapped) + pitch
        t = 0.0; yaw_prev = None; keys = []
        for k in range(len(pts)):
            x, y, z = pts[k]
            nx_, ny_, nz_ = pts[min(k + 1, len(pts) - 1)] if k + 1 < len(pts) else pts[k]
            if k + 1 >= len(pts): nx_, ny_, nz_ = x + (x - pts[k - 1][0]), y + (y - pts[k - 1][1]), z
            dx, dy = nx_ - x, ny_ - y; d = math.hypot(dx, dy) or 1e-3
            yaw = math.degrees(math.atan2(-dy, dx))
            if yaw_prev is not None:
                while yaw - yaw_prev > 180: yaw -= 360
                while yaw - yaw_prev < -180: yaw += 360
            yaw_prev = yaw
            pitch = math.degrees(math.atan2(nz_ - z, d))
            keys.append((t, x, y, z, yaw, pitch))
            if k + 1 < len(pts): t += math.dist(pts[k], pts[k + 1]) / v
        end = int(t * FPS) + 1
        seq.set_playback_start(0); seq.set_playback_end(end)
        sec.set_range(0, end)
        ch = channels_of(sec)
        LIN = unreal.MovieSceneKeyInterpolation.LINEAR
        for (tt, x, y, z, yaw, pitch) in keys:
            f = unreal.FrameNumber(int(round(tt * FPS)))
            for idx, val in ((0, x * 100), (1, -y * 100), (2, z * 100), (4, pitch), (5, yaw)):
                ch[idx].add_key(f, val, 0.0, unreal.MovieSceneTimeUnit.DISPLAY_RATE, LIN)
        for idx in (3,): ch[idx].add_key(unreal.FrameNumber(0), 0.0, 0.0, unreal.MovieSceneTimeUnit.DISPLAY_RATE, LIN)
        for idx in (6, 7, 8): ch[idx].add_key(unreal.FrameNumber(0), 1.0, 0.0, unreal.MovieSceneTimeUnit.DISPLAY_RATE, LIN)
        EAL.save_loaded_asset(seq)
        la = actor_sub.spawn_actor_from_class(unreal.LevelSequenceActor, ue(*pts[0]))
        la.set_actor_label('KT_TrafikSirasi_%02d' % i); la.set_editor_property('tags', [unreal.Name(ETIKET)])
        la.set_sequence(seq)
        ps = la.get_editor_property('playback_settings')
        ps.set_editor_property('auto_play', True)
        ps.set_editor_property('loop_count', unreal.MovieSceneSequenceLoopCount(value=-1))
        la.set_editor_property('playback_settings', ps)
        try: car.set_folder_path('KT_Trafik'); la.set_folder_path('KT_Trafik')
        except Exception: pass
    log('%d trafik arabası kondu' % len(VERI['routes']))

def s_harita():
    les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    w = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    if w and 'kutahya' in w.get_name().lower(): log('açık harita: ' + w.get_name()); return
    for p in EAL.list_assets('/Game', recursive=True):
        base = p.split('/')[-1].split('.')[0]
        if base.lower() == 'kutahya' and isinstance(EAL.find_asset_data(p).get_asset(), unreal.World):
            les.load_level(p.split('.')[0]); log('Kutahya haritası açıldı: ' + p); return
    raise RuntimeError('Kutahya haritası bulunamadı; önce haritayı açıp betiği öyle çalıştır')
step('Kutahya haritasını aç', s_harita)
step('Temizlik (eski kopyalar, KT_Tarihi)', s_temizle)
step('Parçaları içe al ve yerleştir', s_parcalar)
step('Yeni bölgede eski zemin malzemeleri', s_zemin_malzeme)
step('Yapraklar yeşil', s_yapraklar)
step('Araba başlangıç noktası', s_baslangic)
step('Gece ışıkları', s_gece)
step('Trafik', s_trafik)
try:
    unreal.EditorLoadingAndSavingUtils.save_dirty_packages(True, True); log('✓ Kaydedildi')
except Exception:
    log('✗ Kaydetme: ' + traceback.format_exc())
open(os.path.join(KLASOR, 'kurulum_log.txt'), 'w', encoding='utf-8').write('\n'.join(LOG))
ozet = '\n'.join(l.split('\n')[0] for l in LOG if l.startswith('✓') or l.startswith('✗'))
unreal.EditorDialog.show_message('Kütahya kurulumu bitti', ozet + '\n\nAyrıntı: kurulum_log.txt', unreal.AppMsgType.OK)
