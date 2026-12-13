"""ЛАБОРАТОРИЯ. Сервер на стандартной библиотеке: python -m goldlab [--port 8765]; / — студия (lab/ui/studio.html: единая страница — Вселенная (мир+операции+Конструктор), Сцены, Опыты, Числа мира). Нативные вкладки студии — custom-elements lab-pult (ui/pult.js), lab-ctor/lab-scenes (ui/ctor-scenes.js, разборка прежнего lab-classic §642); /pult, /classic, /lab — редиректы на /#exp, /#scenes, /#uni.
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
    ow = dict(worlds=OW.WORLDS, sorts=OW.sorts(), composites31=OW.composites31(),
              cond11=[dict(name=k, **v) for k, v in OW.COND11.items()], cond31=[dict(name=k, **v) for k, v in OW.COND31.items()])
    return dict(ow, numbers=C.NUMBERS, hand=C.HAND, generation=gen, catalog=[], conditions=[], instruments=[], sizes=[], grid=[48],
                durations=[dict(name=k, T=v, au=v / LW.T_AU) for k, v in LW.DURATIONS.items()])

SHOWS = ['twoslit_crystal31', 'observer_crystal31', 'hom_crystal31', 'atom3d_crystal31', 'h2show_crystal31', 'scatshow_crystal31', 'ymtube_crystal31', 'pairs31']
SHOW_LABELS = {
    'twoslit_crystal31':  ('Две щели (интерференция)', 'Волновой пакет проходит 2 щели → полосы Кирхгофа'),
    'observer_crystal31': ('Наблюдатель и квантовый стиратель', 'Метка пути гасит полосы (V²+D²≤1), стиратель возвращает'),
    'hom_crystal31':      ('Эффект Хонга–Оу–Мандела', 'Бозоны слипаются на делителе 50/50, фермионы расходятся'),
    'atom3d_crystal31':   ('Атом водорода 3D', 'Орбиталь 1s на 3+1 кристалле без формул 1/r'),
    'h2show_crystal31':   ('Молекула водорода H₂ 3D', 'Плотность 2 электронов, химическая связь и корреляция'),
    'scatshow_crystal31': ('Рассеяние пакета на мишени', 'Сферическая рассеянная волна и сечение Борна'),
    'ymtube_crystal31':   ('Глюонная трубка кварк–антикварк', 'Конфайнмент поля E² на причинном графе SU(3)'),
    'pairs31':            ('Рождение пар из вакуума', 'Сильное поле переворачивает ветвь — рождаются e⁻ и e⁺'),
}
# 3D-показы (SHOWS): все квантовые показы переведены на кристалл (атом/H₂ — резольвента §869–870, трубка YM — граф §876–877,
# рассеяние/две щели/наблюдатель/ХОМ — причинный марш ExchangeWorld.packet_march §897, G23; clockshow31 архивирован со стендом bent §899).
# Метаданные — из реестра; объёмы — из последнего сохранённого прогона (runs/).
def shows_json():
    """3D-показы опытов: для каждого — последний прогон, в котором есть объёмы (сами объёмы берутся потом через /api/run/<id>)."""
    import glob
    out = []
    for e in SHOWS:
        r = E.REG.get(e)
        if not r: continue
        for fn in sorted(glob.glob(os.path.join(store.ROOT, '*-%s-*.json' % e)), reverse=True):
            try:
                with open(fn, encoding='utf-8') as f: d = json.load(f)
            except Exception: continue
            if d.get('volumes'):
                short_t, short_sub = SHOW_LABELS.get(e, (r['title'].split('] ', 1)[-1], ''))
                out.append(dict(id=e, run=os.path.basename(fn)[:-5], title=short_t, subtitle=short_sub,
                                full_title=r['title'].split('] ', 1)[-1],
                                what=r.get('what', ''), honesty=r.get('honesty', ''), cost=r.get('cost', ''),
                                params=r.get('params', []), presets=r.get('presets', {}), n=len(d['volumes']))); break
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
            if u.path.startswith('/ui/'):                                  # статика нативных вкладок (ctor-scenes.js / pult.js / vol3.js)
                fn = os.path.join(os.path.dirname(UI), os.path.basename(u.path))
                if not os.path.isfile(fn): return self.send({'error': 'нет файла'}, 404)
                with open(fn, 'rb') as f: return self.send(f.read(), ctype='text/javascript; charset=utf-8')
            if u.path in ('/pult', '/pult.html'):                          # пульт — нативная вкладка студии
                self.send_response(302); self.send_header('Location', '/#exp'); self.end_headers(); return
            if u.path in ('/', '/index.html', '/studio'):                  # студия: единая страница (мир 3D, песочница, коллайдер, атом, расширение, опыты, конструктор и сцены, числа мира)
                with open(UI, 'rb') as f: return self.send(f.read(), ctype='text/html')
            if u.path == '/classic':                                       # прежний классик (разобран §642) → Сцены
                self.send_response(302); self.send_header('Location', '/#scenes'); self.end_headers(); return
            if u.path == '/lab':                                           # прежний конструктор → Вселенная (Конструктор внутри)
                self.send_response(302); self.send_header('Location', '/#uni'); self.end_headers(); return
            if u.path.startswith('/api/play/'):
                from goldlab.lab import play as PL
                w = u.path.split('/')[-1]
                if w == 'catalog': return self.send(dict(catalog=PL.catalog(), presets=list(PL.PRESETS), numbers=_numbers()))
                if w == 'world': return self.send(PL.world_view(q.get('mode', '2+1'), float(q.get('H', 7)), float(q.get('rho', 2)), int(q.get('cap', 60000))))
                if w == 'world_show':                                                                 # большой мир дёшево: все события в диапазоне [t0,t1] (§780/G6/§816)
                    Hs = float(q.get('H', 20)); return self.send(PL.world_show(Hs, float(q.get('rho', 1)), int(q.get('cap', 120000)), float(q.get('t0', -Hs)), float(q.get('t1', Hs))))
                if w == 'cone': return self.send(PL.light_cone([float(v) for v in q['pt'].split(',')], float(q.get('H', 7)), float(q.get('rho', 2))))
                if w == 'preset': return self.send(PL.preset(q['name']) if q['name'] in PL.PRESETS else (PL.dust() if q['name'] == 'пыль' else PL.cluster(int(q.get('n', 60)))))
                if w == 'rscan': return self.send(PL.r_scan())
                if w == 'flight': return self.send(PL.flight(alpha=float(q.get('alpha', 0.8)), k=float(q.get('k', 0.6)), b=float(q.get('b', 1.5)), m2=float(q.get('m2', 30))))
                if w == 'atom': return self.send(PL.atom(float(q.get('alpha', 0.8)), float(q.get('m', 1.0)), q.get('how', 'σ̂'), 8, float(q.get('kappa', 0))))
                if w == 'expand': return self.send(PL.expand_world(q.get('mode', 'window'), q.get('sort', 'D'), int(q.get('n', 150)), float(q.get('R', 6.0)), float(q.get('rate', 0.08)), int(q.get('steps', 24)), q.get('solver', 'slice')))
            if u.path == '/api/compute':
                from goldlab.world import compute as CM
                if 'H' in q or 'R' in q or 'rho' in q:
                    return self.send(CM.estimate_world(float(q.get('H', 12)), float(q.get('R', 4)), float(q.get('rho', 1.5)), float(q.get('box', 30)), q.get('backend')))
                return self.send(CM.device_info())
            if u.path == '/api/qc/info':
                from goldlab.lab import qc_api as QC
                return self.send(QC.info_json())
            if u.path == '/api/lab': return self.send(lab_meta())
            if u.path == '/api/scenes':
                fn = os.path.join(store.ROOT, '..', 'work', 'scenes.json')
                if not os.path.isfile(fn): return self.send([])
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
                if w == 'quantum':
                    return self.send(PL.quantum_eval(mode=body.get('mode', 'auto'), items=body.get('items', []),
                                                     alpha=float(body.get('alpha', 0.8)), alpha_s=float(body.get('alpha_s', 0.4)),
                                                     mw=float(body.get('mw', 1.0)), omega=float(body.get('omega', 0.6)),
                                                     kappa=float(body.get('kappa', 0.0))))
                if w == 'blackhole':
                    if body.get('op') == 'crystal3d':
                        from goldlab.scripts.bh_crystal31 import simulate_bh_crystal_3d
                        return self.send(simulate_bh_crystal_3d(
                            M=float(body.get('M', 1.4)), rho=float(body.get('rho', 1.15)),
                            n_frames=int(body.get('n_frames', 36))))
                    from goldlab.lab import blackhole as BH
                    return self.send(BH.simulate_blackhole(
                        M=float(body.get('M', 1.5)), n_photons=int(body.get('n_photons', 7)),
                        b_min=float(body.get('b_min', 2.0)), b_max=float(body.get('b_max', 11.0)),
                        r_drop=float(body.get('r_drop', 11.0)), L_drop=float(body.get('L_drop', 2.2)),
                        hawking=bool(body.get('hawking', True))))
                if w == 'cosmo':
                    from goldlab.lab import cosmo as CS
                    op = body.get('op', 'expand')
                    if op == 'lambda31':
                        return self.send(CS.measure_lambda31(
                            T=float(body.get('T', 5.5)), eta=float(body.get('eta', 0.8)),
                            rho=float(body.get('rho', 1.0)), nworlds=int(body.get('nworlds', 18)),
                            nseed=int(body.get('nseed', 25)), seed=int(body.get('seed', 20261118))))
                    if op == 'bigbang':
                        return self.send(CS.simulate_bigbang(
                            seed=int(body.get('seed', 7)), n_q=int(body.get('n_q', 36)),
                            n_d=int(body.get('n_d', 28)), omega_l=float(body.get('omega_l', 0.69))))
                    if op == 'bogoliubov':
                        mu = float(body.get('mu', 2.0))
                        T_RH = float(body.get('T_RH', 1.0e7))
                        b = CS.bogoliubov_production(mu=mu, n_k=24) if mu <= 2.3 else dict(mu=mu, k=[], beta2=[], I_mu=None)
                        rel = CS.wimpzilla_relic(mu=mu, T_RH=T_RH, I_mu=b.get('I_mu'))
                        return self.send(dict(bog=b, relic=rel))
                    if op == 'stream_new':
                        return self.send(CS.cosmo_stream_new(
                            preset=body.get('preset', 'lcdm'), n_b=int(body.get('n_b', 30)),
                            n_d=int(body.get('n_d', 120)), omega_l=float(body.get('omega_l', 0.70)),
                            R=float(body.get('R', 6.0)), dt_frame=float(body.get('dt_frame', 2.0)),
                            seed=int(body.get('seed', 2))))
                    if op == 'stream_step':
                        return self.send(CS.cosmo_stream_step(
                            sid=body.get('sid', ''), n_steps=int(body.get('n_steps', 2))))
                    return self.send(CS.simulate_cosmo(
                        preset=body.get('preset', 'lcdm'), n_b=int(body.get('n_b', 30)),
                        n_d=int(body.get('n_d', 120)), omega_l=float(body.get('omega_l', 0.70)),
                        R=float(body.get('R', 6.0)), T=float(body.get('T', 120.0)),
                        frames=int(body.get('frames', 72)), seed=int(body.get('seed', 2))))
                if w == 'universe':                                              # единый мир: сессия = конфигурация, операции над одним кристаллом
                    from goldlab.lab import universe as UN
                    op = body.get('op', 'new')
                    if op == 'new':
                        kw = {k: body[k] for k in ('items', 'n', 'R', 'sort', 'T', 'frames', 'growth', 'fidelity', 'alpha', 'sigma', 'kappa', 'Bz', 'rho', 'decays', 'vertices', 'on_crystal', 'lam', 'box', 'infinite', 'boundary') if k in body}
                        wid = UN.new_world(body.get('seed', 'пыль'), **kw); return self.send(dict(world=wid, cfg=UN.get_world(wid).cfg))
                    wd = UN.get_world(body.get('world'))
                    if wd is None: return self.send({'error': 'нет такой сессии мира — создай заново'}, 400)
                    if op == 'populate': wd.populate(body.get('seed', wd.cfg['seed']), body.get('items')); return self.send(dict(cfg=wd.cfg))
                    if op == 'grow': wd.grow(body.get('rate', 0)); return self.send(dict(cfg=wd.cfg))
                    if op == 'add': wd.add(body.get('items', [])); return self.send(dict(cfg=wd.cfg))
                    if op == 'collide': wd.collide(body.get('a', 'e'), body.get('b', 'e'), bool(body.get('anti_b', True)), float(body.get('E', 5000))); return self.send(dict(cfg=wd.cfg))
                    if op == 'set': wd.set(**{k: body[k] for k in ('T', 'frames', 'fidelity', 'alpha', 'sigma', 'kappa', 'growth', 'Bz', 'rho', 'decays', 'vertices', 'on_crystal', 'lam', 'box', 'infinite', 'boundary') if k in body}); return self.send(dict(cfg=wd.cfg))
                    if op == 'run': return self.send(wd.run())
                    if op == 'step': return self.send(wd.step())
                    if op == 'query':
                        from goldlab.lab import query as QY
                        return self.send(QY.query_world(wd, body.get('filter', {})))
                    if op == 'watch':
                        from goldlab.lab import query as QY
                        return self.send(QY.run_until(wd, body.get('trigger', {}), max_steps=int(body.get('max_steps', 120))))
                    if op == 'qcache':
                        from goldlab.lab import query as QY
                        return self.send(dict(rows=QY.quantum_catalog(refresh=bool(body.get('refresh', False)))))
                    if op == 'kick': return self.send(wd.kick(body.get('id', 0), body.get('dv', [0.25, 0, 0])))
                    if op == 'impulse': return self.send(wd.impulse(body.get('center', [0, 0, 0]), float(body.get('strength', 0.35))))
                    if op == 'temp': return self.send(wd.scale_temp(float(body.get('factor', 0.5))))
                    if op == 'remove': return self.send(wd.remove_body(body.get('id', 0)))
                    return self.send({'error': 'нет такой операции'}, 400)
            except Exception as ex:
                return self.send({'error': f'{type(ex).__name__}: {ex}', 'trace': traceback.format_exc()[-800:]}, 400)
        if u.path == '/api/qc/run':
            from goldlab.lab import qc_api as QC
            try: return self.send(QC.run_task(body))
            except Exception as ex: return self.send({'error': f'{type(ex).__name__}: {ex}'}, 400)
        if u.path.startswith('/api/proto/'):
            repo_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            which = u.path.split('/')[-1]
            try:
                if which == 'arbiter':
                    from prototypes import arbiter as PA
                    op = body.get('op', 'demo')
                    if op == 'dup':
                        arb = PA.Arbiter(); arb.add_node('A'); arb.init_account('account:42', 100)
                        bal, v0 = arb.read('A', 'account:42')
                        arb.write('A', 'account:42', v0, bal - 50, request_id='A1')
                        r2 = arb.write('A', 'account:42', v0, bal - 50, request_id='A1')
                        out = arb.snapshot(); out['extra'] = r2.to_dict(); return self.send(out)
                    if op == 'overdraft':
                        arb = PA.Arbiter(); arb.add_node('A'); arb.init_account('account:42', 100)
                        r = arb.write('A', 'account:42', 'v:stale', -100, request_id='A_overdraft')
                        out = arb.snapshot(); out['extra'] = r.to_dict(); return self.send(out)
                    return self.send(PA.run_demo_scenario())
                if which == 'cache':
                    from prototypes import cache as PC
                    return self.send(PC.run_demo_scenario(ttl_sec=float(body.get('ttl_sec', 5.0))))
                if which == 'superconductor':
                    from prototypes import quasicrystal_sc as PSC
                    return self.send(PSC.run_superconductor_study(U=float(body.get('U', 1.5))))
                return self.send({'error': 'нет такого прототипа'}, 404)
            except Exception as ex:
                return self.send({'error': f'{type(ex).__name__}: {ex}'}, 400)
        if u.path == '/api/compute':
            from goldlab.world import compute as CM
            try:
                if 'mode' in body: CM.set_backend(body['mode'])
                if any(k in body for k in ('H', 'R', 'rho')):
                    return self.send(CM.estimate_world(float(body.get('H', 12)), float(body.get('R', 4)), float(body.get('rho', 1.5)), float(body.get('box', 30)), body.get('mode')))
                return self.send(CM.device_info())
            except Exception as ex:
                return self.send({'error': str(ex)}, 400)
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
    """Каталог ядра, приборов, физики и квантового ПК: функции и классы модулей world/, instruments/, physics/, quantum/, lab/
    с реальной привязкой к сценариям (scripts/) и опытам реестра (registry.py)."""
    import ast, re, glob
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); out = []
    scripts = {os.path.basename(f): open(f, encoding='utf-8').read() for f in glob.glob(os.path.join(base, 'scripts', '*.py'))}
    ex = open(os.path.join(base, 'experiments', 'registry.py'), encoding='utf-8').read(); s2e = {}; e_src = {}
    for m in re.finditer(r"@experiment\(id='([^']+)'.*?(?=@experiment\(|\Z)", ex, flags=re.S):
        eid = m.group(1); block = m.group(0); e_src[eid] = block
        for sc in re.findall(r"(?:_S|_vol_run)\('([^']+)'", block):
            sc_name = sc if sc.endswith('.py') else sc + '.py'
            s2e.setdefault(sc_name, set()).add(eid)
        for mod_sc in re.findall(r"from goldlab\.scripts\.(\w+) import|goldlab\.scripts\.(\w+)", block):
            sc_name = (mod_sc[0] or mod_sc[1]) + '.py'
            s2e.setdefault(sc_name, set()).add(eid)

    def _uses(text, pkg, mod, name):
        if not re.search(r'\b%s\b' % re.escape(name), text):
            return False
        if re.search(r'goldlab\.%s\.%s\s+import[^\n]*(\b%s\b|\*)' % (pkg, mod, re.escape(name)), text):
            return True
        if re.search(r'from\s+goldlab\.%s\s+import[^\n]*\b%s\b' % (pkg, re.escape(mod)), text):
            return True
        if re.search(r'import\s+goldlab\.%s\.%s\b' % (pkg, re.escape(mod)), text):
            return True
        return False

    pkgs = (
        ('world', 'Ядро мира'),
        ('instruments', 'Приборы чтения'),
        ('physics', 'Готовая физика'),
        ('quantum', '10D Квантовый ПК'),
    )
    for pkg, grp in pkgs:
        pkg_dir = os.path.join(base, pkg)
        if not os.path.isdir(pkg_dir): continue
        files = sorted(glob.glob(os.path.join(pkg_dir, '*.py')))
        # Подпакеты (напр. world/engine/*.py)
        for sub in sorted(glob.glob(os.path.join(pkg_dir, '*', '*.py'))):
            if not os.path.basename(sub).startswith('_'):
                files.append(sub)
        for fn in files:
            rel = os.path.relpath(fn, pkg_dir).replace('\\', '/')[:-3]
            mod = rel.replace('/', '.')
            base_mod = os.path.basename(fn)[:-3]
            if base_mod.startswith('_'): continue
            if pkg == 'instruments' and base_mod == 'bent': continue   # архивный стенд (§899)
            src = open(fn, encoding='utf-8').read(); tree = ast.parse(src)
            doc0 = (ast.get_docstring(tree) or '').split('\n')[0][:120]
            lay = '[%s · %s.%s] %s' % (grp, pkg, mod, doc0)
            for f in tree.body:
                if not isinstance(f, (ast.FunctionDef, ast.ClassDef)) or f.name.startswith('_'): continue
                scs = sorted(n for n, t in scripts.items() if _uses(t, pkg, base_mod, f.name))
                exps = {e for sc in scs for e in s2e.get(sc, ())}
                for eid, blk in e_src.items():
                    if _uses(blk, pkg, base_mod, f.name):
                        exps.add(eid)
                out.append({
                    'name': f.name,
                    'args': [a.arg for a in f.args.args] if isinstance(f, ast.FunctionDef) else [],
                    'layer': lay, 'section': mod, 'group': grp,
                    'doc': ast.get_docstring(f) or '', 'line': f.lineno,
                    'scripts': scs, 'exps': sorted(exps)
                })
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
