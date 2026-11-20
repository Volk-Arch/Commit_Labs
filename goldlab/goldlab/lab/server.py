"""ЛАБОРАТОРИЯ. Сервер на стандартной библиотеке: python -m goldlab [--port 8765]; / — студия (lab/ui/studio.html: единая страница — мир 3D, песочница, коллайдер, атом на срезе, расширение, опыты, конструктор и сцены, числа мира). Пульт и классик — нативные вкладки студии (custom-elements lab-pult/lab-classic из ui/pult.js, ui/classic.js); /pult, /classic — редиректы на /#exp, /#classic.
Конструктор: GET /api/lab, POST /api/lab/describe, POST /api/lab/run; GET /api/scenes, /api/shows, /api/crystal.
API: GET /api/catalog, GET /api/instruments, GET /api/world?kind=&rho=&L=, POST /api/run {exp, params, region}, GET /api/jobs, GET /api/job/<id>, POST /api/cancel/<id>,
GET /api/runs, GET /api/run/<id>. Опыты считаются в фоновой очереди (по одному), результат сохраняется в runs/."""
import json, os, sys, threading, queue, time, traceback
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from goldlab import experiments as E
from goldlab.lab import store
from goldlab.world import regions as Wd

UI = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ui', 'studio.html')
JOBS = {}; Q = queue.Queue(); LOCK = threading.Lock()

def worker():
    while True:
        jid = Q.get(); job = JOBS[jid]
        if job.get('cancel'):
            with LOCK: job['status'] = 'cancelled'
            continue
        with LOCK: job['status'] = 'running'; job['started'] = time.time(); job['tid'] = threading.get_ident()
        if job.get('type') == 'lab':                                        # конструктор: описание опыта → мир из порядка (lab/orderworlds)
            try:
                from goldlab.lab import world as LW
                def prog(x):
                    with LOCK: job['progress'] = round(x, 3)
                    return not job.get('cancel')
                t0 = time.time(); obj = LW.run(job['desc'], progress=prog)
                with LOCK: job.update(status='done', result=obj, seconds=round(time.time() - t0, 1), progress=1.0)
            except Exception as ex:
                with LOCK: job.update(status='error', error=f'{type(ex).__name__}: {ex}', trace=traceback.format_exc()[-1500:])
            continue
        try:
            res = E.run(job['exp'], job['params'], job['region'])
            if job.get('cancel'):
                with LOCK: job['status'] = 'cancelled'
                continue
            rid = store.save(res)
            with LOCK: job.update(status='done', run=rid, seconds=res['seconds'])
        except Exception as ex:
            with LOCK: job.update(status='cancelled' if job.get('cancel') else 'error', error=f'{type(ex).__name__}: {ex}', trace=traceback.format_exc()[-1500:])

def world_json(kind, rho, L):
    w = Wd.make(kind, rho=rho, L=L); return {'t': w.t.round(4).tolist(), 'x': w.x.round(4).tolist(), 'n': w.n, 'L': L, 'kind': kind, 'rho': rho}

def lab_meta():
    from goldlab.lab import numbers as C, world as LW, orderworlds as OW
    from goldlab.world.particle import generation
    gen = [dict(bits=g['bits'], kind=g['kind'], Q=str(g['Q']), Y=str(g['Y'])) for g in generation()]
    ow = dict(worlds=OW.WORLDS, sorts=OW.sorts(), cond11=[dict(name=k, **v) for k, v in OW.COND11.items()], cond31=[dict(name=k, **v) for k, v in OW.COND31.items()])
    return dict(ow, numbers=C.NUMBERS, hand=C.HAND, generation=gen, catalog=[], conditions=[], instruments=[], sizes=[], grid=[48],
                durations=[dict(name=k, T=v, au=v / LW.T_AU) for k, v in LW.DURATIONS.items()])

SHOWS = ['twoslit31', 'observer31', 'hom31', 'atom3d31', 'h2show31', 'scatshow31', 'clockshow31', 'ymtube31', 'pairs31']
# 3D-показы, возвращённые из сохранённых прогонов (уборка J, §624). Их опыт-код снят в §522 («один мир»: решётка счёта — именованное
# приближение, ymtube31 — внешнее действие Вильсона SU(3)); объёмы прогонов сохранены в runs/. Метаданные восстановлены из pre-§522 реестра.
# Это справочные отображения известной физики (НЕ вывод из кристалла); реестр опытов остаётся crystal-only. Честные метки сохранены.
_LAT = 'известная физика на решётке счёта: обычная квантовая механика, события среза на узлах ровной решётки (latcheck31: не портится с размером)'
SHOWS_META = {
    'twoslit31': dict(title='Двухщелевой опыт на решётке счёта: полосы, одна щель — без полос, Кирхгоф тем же чтением',
        what='Пакет (k₀ = 1.5 вдоль z) на стенку толщины 10ā с двумя щелями (3×16ā, центры ±6ā); экран — поток j_z через плоскость за всё время. Кинетика — точный импульс решётки. Контроль: одна щель, стенка без щелей (утечка: точный импульс нелокален). Эталон — дифракция Кирхгофа от тех же щелей со спектром пакета, читаем в той же полосе |y| ≤ 3.',
        honesty=_LAT, ref='track31-doc §26 (корреляция с Кирхгофом 0.9987 / 0.9994; шаг полос 21.42 против 21.41; видность 0.984; утечка 1.3·10⁻⁵)'),
    'observer31': dict(title='Две щели с наблюдателем и стирателем: полосы гаснут ровно настолько, насколько путь помечен (V² + D² ≤ 1)',
        what='У частицы — спин; в левой щели поле поворачивает его на угол θ (метка пути), правая не трогает. Метку не читают — картина tr F; различимость меток D — из опыта «только левая щель». Стиратель: метку читают вдоль y — в каждой половине полосы возвращаются (полосы и антиполосы), сумма — картина без полос.',
        honesty=_LAT, ref='track31-doc §27 (θ = 0 / 0.5π / π: V = 0.97 / 0.57 / 0.33, D = 0 / 0.82 / 0.90; стиратель при θ = π: 0.79 / 0.96)'),
    'hom31': dict(title='Обмен: опыт Хонга — Оу — Манделя на решётке счёта — бозоны слипаются, фермионы расходятся',
        what='Две одинаковые частицы летят навстречу на делитель (барьер с прохождением ½ — условие опыта). Без взаимодействия — симметризованное произведение одночастичных волн: бозоны (+) уходят вместе (совпадений нет), фермионы (−) всегда расходятся, различимые — ½. Задержка одной частицы — кривая провала.',
        honesty=_LAT, ref='track31-doc §27 (при одновременном приходе: бозоны 0.0003, фермионы 0.9997, различимые 0.5000; провал = ½(1 ∓ e^{−Δ²/4σ²}))'),
    'atom3d31': dict(title='Показ: водород на решётке счёта в 3D — орбитали 1s, 2s, 2p',
        what='Ядро — событие на узле, поле — (−Δ)⁻¹ решётки счёта, кинетика — точный импульс решётки (машина levels31). Нижние состояния; 2s — единственная комбинация, не нулевая в ядре, 2p_z — наибольшее ⟨z²⟩ в тройке (поворот внутри вырожденной тройки). Окно 24a₀ мало для точных уровней n = 2 — их даёт levels31.',
        honesty=_LAT, ref='track31-doc §26 (48³, a₀/ā = 2: E/Ry = −0.9956, −0.2523, −0.2490 ×3; ⟨r⟩ 1s = 1.502)'),
    'h2show31': dict(title='Показ: молекула H₂ на решётке счёта — плотность, связь, корреляция электронов',
        what='ψ(r1, r2) — точное нижнее состояние на 6D узлах (синглет; машина twoe31), ядра — события на узлах (R = 2ā = 1.4a₀). Показ: ρ двух электронов; плотность связи ρ_H₂ − ρ_H(A) − ρ_H(B) (атомы на той же решётке); где второй электрон, если первый у ядра A.',
        honesty=_LAT, ref='track31-doc §13, §26 (окно 16³, h = 0.7a₀: D_e на этом шаге 0.2045 при отталкивании ядер решёткой; предел по шагу 0.1730)'),
    'scatshow31': dict(title='Показ: рассеяние пакета на решётке счёта во времени',
        what='Пакет (k₀ = 1 вдоль z) пролетает мимо центра Юкавы того же оператора (машина scat31): кадры |ψ|² и в конце — рассеянная часть ψ − ψ_своб (сферическая волна).',
        honesty=_LAT, ref='track31-doc §14, §26 (72³ — показ: сечение 0.923 от непрерывного; большое окно scat31 — 0.982)'),
    'ymtube31': dict(title='Показ: трубка поля Янга — Миллса между кварком и антикварком и «звезда» бариона',
        what='SU(3) на решётке счёта (как ym31). Петля Вильсона в каждом узле мира × плотность действия плакетов: где около неподвижных кварков глюонное поле сильнее вакуумного. Электрическое поле E² (плакеты с осью слоёв, евклидов знак) — на среднем слое петли. Пара: R = 4 вдоль x; барион: три плеча R = 3 вдоль x, y, z.',
        honesty='известная физика на решётке счёта: действие Вильсона SU(3) взято готовым; порядок задаёт только решётку', ref='track31-doc §29 (E² в середине трубки +0.0108, за кварком +0.0019, вне −0.0001; шум ±0.003)'),
}

def shows_json():
    """3D-показы опытов: для каждого — последний прогон, в котором есть объёмы (сами объёмы берутся потом через /api/run/<id>).
    Метаданные — из реестра (crystal-only опыты) или SHOWS_META (возвращённые справочные показы из сохранённых прогонов, §624)."""
    import glob
    out = []
    for e in SHOWS:
        r = E.REG.get(e); m = SHOWS_META.get(e, {})
        title = r['title'].split('] ', 1)[-1] if r else m.get('title', e)
        what = r.get('what', '') if r else m.get('what', '')
        honesty = r.get('honesty', '') if r else m.get('honesty', '')
        for fn in sorted(glob.glob(os.path.join(store.ROOT, '*-%s-*.json' % e)), reverse=True):
            try:
                with open(fn, encoding='utf-8') as f: d = json.load(f)
            except Exception: continue
            if d.get('volumes'):
                out.append(dict(id=e, run=os.path.basename(fn)[:-5], title=title, what=what, honesty=honesty, n=len(d['volumes']))); break
    return out

def crystal_json(L, rho, seed):
    """мир 1+1 для вкладки «Мир»: события в ромбе |t| + |x| ≤ L и их тени (сопряжение Галуа); seed — сдвиг окна (фазон).
    Единый построитель core.crystal(shadow=True); прежняя локальная копия правила окна удалена (уборка I)."""
    import numpy as np
    from goldlab.world.core import crystal, r_for_density
    r = r_for_density(rho, 2); s = np.zeros(2)
    if seed: rs = np.random.default_rng(seed); v = rs.normal(size=2); s = v / np.linalg.norm(v) * r * 0.9 * rs.random() ** 0.5
    X, S = crystal([(-L, L), (-L, L)], r, shift=s, shadow=True)
    m = np.abs(X[:, 0]) + np.abs(X[:, 1]) <= L; X, S = X[m], S[m]
    return {'t': X[:, 0].round(4).tolist(), 'x': X[:, 1].round(4).tolist(), 'tp': S[:, 0].round(4).tolist(), 'xp': S[:, 1].round(4).tolist(), 'r': r, 's': s.round(4).tolist(), 'L': L, 'rho': rho, 'seed': seed}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, obj, code=200, ctype='application/json'):
        body = obj if isinstance(obj, (bytes, bytearray)) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header('Content-Type', ctype + ('; charset=utf-8' if 'json' in ctype or 'html' in ctype else ''))
        self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path.startswith('/ui/'):                                  # статика нативных вкладок (classic.js / pult.js / vol3.js)
                fn = os.path.join(os.path.dirname(UI), os.path.basename(u.path))
                if not os.path.isfile(fn): return self.send({'error': 'нет файла'}, 404)
                with open(fn, 'rb') as f: return self.send(f.read(), ctype='text/javascript; charset=utf-8')
            if u.path in ('/pult', '/pult.html'):                          # пульт — нативная вкладка студии
                self.send_response(302); self.send_header('Location', '/#exp'); self.end_headers(); return
            if u.path in ('/', '/index.html', '/studio'):                  # студия: единая страница (мир 3D, песочница, коллайдер, атом, расширение, опыты, конструктор и сцены, числа мира)
                with open(UI, 'rb') as f: return self.send(f.read(), ctype='text/html')
            if u.path in ('/lab', '/classic'):                             # классик — нативная вкладка студии
                self.send_response(302); self.send_header('Location', '/#classic'); self.end_headers(); return
            if u.path.startswith('/api/play/'):
                from goldlab.lab import play as PL
                w = u.path.split('/')[-1]
                if w == 'catalog': return self.send(dict(catalog=PL.catalog(), presets=list(PL.PRESETS), numbers=_numbers()))
                if w == 'world': return self.send(PL.world_view(q.get('mode', '2+1'), float(q.get('H', 7)), float(q.get('rho', 2)), int(q.get('cap', 60000))))
                if w == 'cone': return self.send(PL.light_cone([float(v) for v in q['pt'].split(',')], float(q.get('H', 7)), float(q.get('rho', 2))))
                if w == 'preset': return self.send(PL.preset(q['name']) if q['name'] in PL.PRESETS else (PL.dust() if q['name'] == 'пыль' else PL.cluster(int(q.get('n', 60)))))
                if w == 'rscan': return self.send(PL.r_scan())
                if w == 'flight': return self.send(PL.flight(alpha=float(q.get('alpha', 0.8)), k=float(q.get('k', 0.6)), b=float(q.get('b', 1.5)), m2=float(q.get('m2', 30))))
                if w == 'atom': return self.send(PL.atom(float(q.get('alpha', 0.8)), float(q.get('m', 1.0)), q.get('how', 'σ̂'), 8, float(q.get('kappa', 0))))
                if w == 'expand': return self.send(PL.expand_world(q.get('mode', 'window'), q.get('sort', 'D'), int(q.get('n', 150)), float(q.get('R', 6.0)), float(q.get('rate', 0.08)), int(q.get('steps', 24)), q.get('solver', 'slice')))
            if u.path == '/api/lab': return self.send(lab_meta())
            if u.path == '/api/scenes':
                fn = os.path.join(store.ROOT, '..', 'work', 'scenes.json')
                with open(fn, 'rb') as f: return self.send(f.read())
            if u.path == '/api/shows': return self.send(shows_json())
            if u.path == '/api/crystal': return self.send(crystal_json(float(q.get('L', 12)), float(q.get('rho', 1)), int(q.get('seed', 0))))
            if u.path == '/api/catalog': return self.send(E.catalog())
            if u.path == '/api/instruments': return self.send(instruments())
            if u.path == '/api/world': return self.send(world_json(q.get('kind', 'gold11'), float(q.get('rho', 4)), float(q.get('L', 12))))
            if u.path == '/api/jobs':
                with LOCK: return self.send([dict({k: v for k, v in j.items() if k not in ('trace', 'result', 'spec')}, id=i) for i, j in sorted(JOBS.items(), reverse=True)][:30])
            if u.path.startswith('/api/job/'):
                with LOCK: j = dict(JOBS.get(u.path.split('/')[-1], {'status': 'нет такой задачи'}))
                j.pop('trace', None); return self.send(j)
            if u.path == '/api/runs': return self.send(store.list_runs())
            if u.path.startswith('/api/run/'): return self.send(store.load(u.path.split('/')[-1]))
            return self.send({'error': 'нет такого пути'}, 404)
        except Exception as ex:
            return self.send({'error': str(ex)}, 500)
    def do_POST(self):
        u = urlparse(self.path); n = int(self.headers.get('Content-Length', 0)); body = json.loads(self.rfile.read(n) or b'{}')
        if u.path.startswith('/api/play/'):
            from goldlab.lab import play as PL
            w = u.path.split('/')[-1]
            try:
                if w == 'run':
                    o = {k: body[k] for k in ('T', 'frames', 'alpha', 'sigma', 'kappa', 'Bz', 'rho', 'decays', 'life', 'box', 'on_crystal', 'seed') if k in body}
                    return self.send(PL.simulate(body.get('items', []), **o))
                if w == 'collide':
                    return self.send(PL.collide(body.get('a', 'e'), body.get('b', 'e'), bool(body.get('anti_b', True)), float(body.get('E', 5000)), int(body.get('n', 60)), float(body.get('Bz', 0.6)), int(body.get('seed', 0))))
            except Exception as ex:
                return self.send({'error': f'{type(ex).__name__}: {ex}', 'trace': traceback.format_exc()[-800:]}, 400)
        if u.path == '/api/lab/describe':
            from goldlab.lab import world as LW
            try: return self.send({'lines': LW.describe(body), 'est': LW.estimate(body)})
            except Exception as ex: return self.send({'error': str(ex)}, 400)
        if u.path == '/api/lab/run':                   # конструктор / песочница → очередь (3D); итог — GET /api/job/<id>
            jid = time.strftime('%H%M%S') + f'-{len(JOBS)}'
            job = {'type': 'lab', 'exp': 'конструктор', 'desc': body}
            with LOCK: JOBS[jid] = dict(job, status='queued', queued=time.time())
            Q.put(jid); return self.send({'job': jid})
        if u.path == '/api/run':
            if body.get('exp') not in E.REG: return self.send({'error': 'нет такого опыта'}, 400)
            jid = time.strftime('%H%M%S') + f'-{len(JOBS)}'
            with LOCK: JOBS[jid] = {'exp': body['exp'], 'params': body.get('params', {}), 'region': body.get('region'), 'status': 'queued', 'queued': time.time()}
            Q.put(jid); return self.send({'job': jid})
        if u.path.startswith('/api/cancel/'):                         # отмена: из очереди — сразу; идущий опыт — его процесс снимается
            jid = u.path.split('/')[-1]
            with LOCK:
                j = JOBS.get(jid)
                if not j: return self.send({'error': 'нет такой задачи'}, 404)
                j['cancel'] = True
                if j['status'] == 'queued': j['status'] = 'cancelled'
                p = E.RUNNING.get(j.get('tid')) if j['status'] == 'running' else None
            if p is not None:
                try: p.kill()
                except Exception: pass
            return self.send({'ok': True})
        return self.send({'error': 'нет такого пути'}, 404)

def _numbers():
    from goldlab.lab import numbers as C
    return dict(numbers=C.NUMBERS, hand=C.HAND)

def instruments():
    """каталог приборов и готовой физики: функции модулей instruments/ и physics/ (слой — имя модуля), какие сценарии их импортируют и какие опыты эти сценарии запускают."""
    import ast, re, glob
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); out = []
    scripts = {os.path.basename(f): open(f, encoding='utf-8').read() for f in glob.glob(os.path.join(base, 'scripts', '*.py'))}
    ex = open(os.path.join(base, 'experiments', 'registry.py'), encoding='utf-8').read(); s2e = {}
    for m in re.finditer(r"@experiment\(id='([^']+)'.*?(?=@experiment\(|\Z)", ex, flags=re.S):
        for sc in re.findall(r"_S\('([^']+)'\)", m.group(0)): s2e.setdefault(sc, set()).add(m.group(1))
    for pkg in ('instruments', 'physics'):
        for fn in sorted(glob.glob(os.path.join(base, pkg, '*.py'))):
            mod = os.path.basename(fn)[:-3]
            if mod.startswith('_'): continue
            src = open(fn, encoding='utf-8').read(); tree = ast.parse(src); lay = '[%s.%s] ' % (pkg, mod) + (ast.get_docstring(tree) or '').split('\n')[0][:120]
            for f in tree.body:
                if not isinstance(f, (ast.FunctionDef, ast.ClassDef)) or f.name.startswith('_'): continue
                scs = sorted(n for n, t in scripts.items() if re.search(r'goldlab\.%s\.%s import[^\n]*(\b%s\b|\*)' % (pkg, mod, f.name), t) and re.search(r'\b%s\b' % f.name, t))
                out.append({'name': f.name, 'args': [a.arg for a in f.args.args] if isinstance(f, ast.FunctionDef) else [], 'layer': lay, 'section': mod,
                            'doc': ast.get_docstring(f) or '', 'line': f.lineno, 'scripts': scs, 'exps': sorted({e for sc in scs for e in s2e.get(sc, ())})})
    return {'items': out, 'versions': store.versions()}

def check():
    """самопроверка установки: версии, зависимости, реестр, готовые предметы, короткий расчёт."""
    ok = True
    print('goldlab — проверка установки', flush=True); print('  Python', sys.version.split()[0], flush=True)
    if sys.version_info < (3, 9): print('  ✗ нужен Python 3.9 или новее', flush=True); ok = False
    try:
        import numpy, scipy; print('  numpy', numpy.__version__, '· scipy', scipy.__version__, flush=True)
    except Exception as ex: print('  ✗ нет numpy/scipy:', ex, flush=True); return False
    try: print('  опытов в реестре:', len(E.REG), flush=True)
    except Exception as ex: print('  ✗ реестр не загрузился:', ex, flush=True); ok = False
    try:
        from goldlab.world.core import crystal, r_for_density
        X = crystal([(-4, 4), (-4, 4)], r_for_density(4.0, 2)); print('  короткий расчёт: мир 1+1 — %d событий ✓' % len(X), flush=True)
    except Exception as ex: print('  ✗ расчёт не прошёл:', ex, flush=True); ok = False
    print('  итог:', 'всё готово' if ok else 'есть ошибки (см. выше)', flush=True); return ok

def main():
    if '--check' in sys.argv: sys.exit(0 if check() else 1)
    port = int(sys.argv[sys.argv.index('--port') + 1]) if '--port' in sys.argv else 8765
    host = '0.0.0.0' if '--lan' in sys.argv else '127.0.0.1'                 # по умолчанию — только этот компьютер; --lan — открыть в локальной сети
    threading.Thread(target=worker, daemon=True).start()
    srv = ThreadingHTTPServer((host, port), H); url = f'http://localhost:{port}/'
    print(f'лаборатория goldlab: {url}  (остановить — Ctrl+C)', flush=True)
    if '--no-browser' not in sys.argv:
        import webbrowser; threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try: srv.serve_forever()
    except KeyboardInterrupt: print('остановлено', flush=True)

if __name__ == '__main__':
    main()
