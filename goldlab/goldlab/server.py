"""ЛАБОРАТОРИЯ. Сервер на стандартной библиотеке: python -m goldlab (или python -m goldlab.server [--port 8765]); / — лаборатория одним экраном, /pult — подробный пульт опытов
API: GET /sandbox (страница песочницы), POST /api/scene {spec, name} (своя 3D-сцена в очередь), GET /api/job/<id>, POST /api/cancel/<id>, GET /api/catalog, GET /api/world?kind=&rho=&L=, POST /api/run {exp, params, region}, GET /api/jobs, GET /api/runs, GET /api/run/<id>.
Опыты считаются в фоновой очереди (по одному), результат сохраняется в runs/.
Экспорт просмотрщика: python -m goldlab.server --export viewer.html [--runs all|selftest|id1,id2] — страница с вшитыми прогонами."""
import json, os, sys, threading, queue, time, traceback
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from . import experiments as E, store, worlds as Wd

UI = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ui', 'index.html')
JOBS = {}; Q = queue.Queue(); LOCK = threading.Lock()

def worker():
    while True:
        jid = Q.get(); job = JOBS[jid]
        if job.get('cancel'):
            with LOCK: job['status'] = 'cancelled'
            continue
        with LOCK: job['status'] = 'running'; job['started'] = time.time(); job['tid'] = threading.get_ident()
        try:
            if job.get('type') == 'lab':                                    # конструктор: описание опыта → сцена движка
                from .lab import world as LW
                from . import sandbox as SB
                SB.NOTE = lambda msg: job.__setitem__('note', msg)
                def prog(x):
                    with LOCK: job['progress'] = round(x, 3)
                    return not job.get('cancel')
                t0 = time.time(); obj = LW.run(job['desc'], progress=prog)
                with LOCK: job.update(status='done', result=obj, seconds=round(time.time() - t0, 1), progress=1.0)
                continue
            if job.get('type') == 'scene':                                  # песочница: сцена по правилам мира (3D), результат — кадры и приборы
                from . import sandbox as SB
                SB.NOTE = lambda msg: job.__setitem__('note', msg)
                def prog(x):
                    with LOCK: job['progress'] = round(x, 3)
                    return not job.get('cancel')
                t0 = time.time(); obj, sc, hist = SB.record(job['spec'], job.get('name', 'своя сцена'), progress=prog)
                with LOCK: job.update(status='done', result=obj, seconds=round(time.time() - t0, 1), progress=1.0)
                continue
            res = E.run(job['exp'], job['params'], job['region'])
            if job.get('cancel'):
                with LOCK: job['status'] = 'cancelled'
                continue
            rid = store.save(res)
            with LOCK: job.update(status='done', run=rid, seconds=res['seconds'])
        except Exception as ex:
            with LOCK: job.update(status='cancelled' if job.get('cancel') else 'error', error=f'{type(ex).__name__}: {ex}', trace=traceback.format_exc()[-1500:])

def lab_meta():
    from .lab import core as C, particles as P, instruments as I, world as LW
    gen = [dict(bits=g['bits'], kind=g['kind'], Q=str(g['Q']), Y=str(g['Y'])) for g in P.generation()]
    cat = [dict(name=k, what=v['what'], Q=v['Q'], group=v['group'], made=[''.join(map(str, b)) for b in v['made']]) for k, v in P.CATALOG.items()]
    return dict(numbers=C.NUMBERS, hand=C.HAND, generation=gen, catalog=cat, conditions=[dict(name=k, what=v['what'], param=v['param']) for k, v in P.CONDITIONS.items()],
                instruments=I.available(), sizes=[dict(name=k, **v) for k, v in LW.SIZES.items()], grid=LW.NS, durations=[dict(name=k, T=v, au=v / LW.T_AU) for k, v in LW.DURATIONS.items()])

SHOWS = ['twoslit31', 'observer31', 'hom31', 'atom3d31', 'h2show31', 'scatshow31', 'clockshow31', 'ymtube31', 'pairs31']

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
                out.append(dict(id=e, run=os.path.basename(fn)[:-5], title=r['title'].split('] ', 1)[-1], what=r.get('what', ''), n=len(d['volumes']))); break
    return out

def crystal_json(L, rho, seed):
    """мир 1+1 для вкладки «Мир»: события в ромбе |t| + |x| ≤ L и их тени (сопряжение Галуа); seed — сдвиг окна (фазон)."""
    import numpy as np
    from .core import numbers, r_for_density, ST, SI
    r = r_for_density(rho, 2); s = np.zeros(2)
    if seed: rs = np.random.default_rng(seed); v = rs.normal(size=2); s = v / np.linalg.norm(v) * r * 0.9 * rs.random() ** 0.5
    ct, cpt = numbers(-L / ST, L / ST, (s[0] - r) / SI, (s[0] + r) / SI); cx, cpx = numbers(-L, L, s[1] - r, s[1] + r)
    I, J = np.nonzero((cpt[:, None] * SI - s[0]) ** 2 + (cpx[None, :] - s[1]) ** 2 <= r * r)
    t, x, tp, xp = ct[I] * ST, cx[J], cpt[I] * SI, cpx[J]; m = np.abs(t) + np.abs(x) <= L
    return {'t': t[m].round(4).tolist(), 'x': x[m].round(4).tolist(), 'tp': tp[m].round(4).tolist(), 'xp': xp[m].round(4).tolist(), 'r': r, 's': s.round(4).tolist(), 'L': L, 'rho': rho, 'seed': seed}

def world_json(kind, rho, L):
    w = Wd.make(kind, rho=rho, L=L); return {'t': w.t.round(4).tolist(), 'x': w.x.round(4).tolist(), 'n': w.n, 'L': L, 'kind': kind, 'rho': rho}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, obj, code=200, ctype='application/json'):
        body = obj if isinstance(obj, (bytes, bytearray)) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header('Content-Type', ctype + ('; charset=utf-8' if 'json' in ctype or 'html' in ctype else ''))
        self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ('/pult', '/pult.html'):                         # подробный пульт опытов (параметры, графики) — открывается и внутри лаборатории
                with open(UI, 'rb') as f: return self.send(f.read().replace(b'/*BOOT*/', b'window.GOLDLAB_MODE="live";'), ctype='text/html')
            if u.path in ('/', '/index.html', '/lab'):                     # лаборатория: конструктор + мир + сцены + опыты + числа мира
                with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lab', 'page.html'), 'rb') as f: return self.send(f.read(), ctype='text/html')
            if u.path in ('/old', '/sandbox'):                             # прежняя страница песочницы (для сверки)
                from . import sandbox as SB
                return self.send(SB.build_page(None, boot='window.GOLDLAB_LOCAL=true;').encode(), ctype='text/html')
            if u.path == '/api/lab': return self.send(lab_meta())
            if u.path == '/api/scenes':
                fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'work', 'scenes.json')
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
        if u.path == '/api/run':
            if body.get('exp') not in E.REG: return self.send({'error': 'нет такого опыта'}, 400)
            jid = time.strftime('%H%M%S') + f'-{len(JOBS)}'
            with LOCK: JOBS[jid] = {'exp': body['exp'], 'params': body.get('params', {}), 'region': body.get('region'), 'status': 'queued', 'queued': time.time()}
            Q.put(jid); return self.send({'job': jid})
        if u.path.startswith('/api/cancel/'):                         # отмена: из очереди — сразу; идущий опыт — его процесс снимается; идущая сцена — на ближайшем шаге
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
        if u.path == '/api/lab/describe':
            from .lab import world as LW
            try: return self.send({'lines': LW.describe(body), 'est': LW.estimate(body)})
            except Exception as ex: return self.send({'error': str(ex)}, 400)
        if u.path == '/api/lab/run':
            jid = time.strftime('%H%M%S') + f'-{len(JOBS)}'
            with LOCK: JOBS[jid] = {'type': 'lab', 'exp': 'конструктор', 'desc': body, 'status': 'queued', 'queued': time.time()}
            Q.put(jid); return self.send({'job': jid})
        if u.path == '/api/scene':                                  # песочница: сцена со страницы → очередь пульта (3D); ответ — номер задачи, итог — GET /api/job/<id>
            jid = time.strftime('%H%M%S') + f'-{len(JOBS)}'
            with LOCK: JOBS[jid] = {'type': 'scene', 'exp': 'сцена', 'spec': body['spec'], 'name': body.get('name', 'своя сцена'), 'status': 'queued', 'queued': time.time()}
            Q.put(jid); return self.send({'job': jid})
        return self.send({'error': 'нет такого пути'}, 404)

def instruments():
    """каталог приборов: функции instruments31 (слой — по разделу «[…]» или пометке в начале описания), какие прогоны их импортируют и какие опыты эти прогоны запускают."""
    import ast, re, glob
    base = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(base, 'instruments31.py'), encoding='utf-8').read(); lines = src.split('\n')
    tree = ast.parse(src); secs = []
    for i, ln in enumerate(lines, 1):
        m = re.match(r'#\s*=+\s*(\[[^\]]+\])', ln)
        if m: secs.append((i, 'L', m.group(1)))
        m = re.match(r'#\s*-{5,}\s*(.+?)\s*-{5,}\s*$', ln)
        if m: secs.append((i, 'S', m.group(1)))
    use = {}
    for f in glob.glob(os.path.join(base, 'scripts', '*.py')):
        t = open(f, encoding='utf-8').read(); nm = os.path.basename(f)
        for m in re.finditer(r'from goldlab\.instruments31 import ([^\n]+)', t):
            names = [x.strip().split(' as ')[0] for x in m.group(1).split('#')[0].split(',')]
            if '*' in names: names = [d.name for d in tree.body if isinstance(d, (ast.FunctionDef, ast.ClassDef)) and re.search(r'\b' + d.name + r'\(', t)]
            for x in names: use.setdefault(x, set()).add(nm)
    ex = open(os.path.join(base, 'experiments.py'), encoding='utf-8').read(); s2e = {}
    for m in re.finditer(r"@experiment\(id='([^']+)'.*?(?=@experiment\(|\Z)", ex, flags=re.S):
        for sc in re.findall(r"_S\('([^']+)'\)", m.group(0)): s2e.setdefault(sc, set()).add(m.group(1))
    out = []
    for f in tree.body:
        if not isinstance(f, (ast.FunctionDef, ast.ClassDef)) or f.name.startswith('_'): continue
        lay = next((v for i, k, v in reversed(secs) if k == 'L' and i < f.lineno), ''); sub = next((v for i, k, v in reversed(secs) if k == 'S' and i < f.lineno and i > max([j for j, kk, _ in secs if kk == 'L' and j < f.lineno] or [0])), '')
        doc = ast.get_docstring(f) or ''; m = re.match(r'\[([^\]]+)\]', doc)
        if m: lay = '[' + m.group(1) + ']'
        args = [a.arg for a in f.args.args] if isinstance(f, ast.FunctionDef) else []
        scs = sorted(use.get(f.name, set()))
        out.append({'name': f.name, 'args': args, 'layer': lay, 'section': sub, 'doc': doc, 'line': f.lineno, 'scripts': scs,
                    'exps': sorted({e for sc in scs for e in s2e.get(sc, ())})})
    return {'items': out, 'versions': store.versions()}

def export(out, which='all'):
    runs = store.list_runs()
    if which == 'selftest': runs = [r for r in runs if r['id'].endswith('selftest')]
    elif which != 'all': ids = set(which.split(',')); runs = [r for r in runs if r['id'] in ids]
    seen, full = set(), []
    for r in runs:                                                     # по одному последнему прогону каждого опыта
        if r['exp'] in seen: continue
        seen.add(r['exp']); full.append(store.load(r['id']))
    data = {'catalog': E.catalog(), 'runs': full, 'world': world_json('gold11', 4.0, 12.0), 'instruments': instruments()}
    with open(UI, encoding='utf-8') as f: html = f.read()
    boot = 'window.GOLDLAB_MODE="static";window.GOLDLAB_DATA=' + json.dumps(data, ensure_ascii=False).replace('</', '<\\/') + ';'
    html = html.replace('/*BOOT*/', boot)
    if out.endswith('.artifact.html'):                                 # для публикации: обёртку документа даёт хостинг
        import re
        for pat in (r'<!doctype html>\s*', r'<html[^>]*>\s*', r'</?head>\s*', r'<body>\s*', r'</body>\s*', r'</html>\s*', r'<meta charset[^>]*>\s*', r'<meta name="viewport"[^>]*>\s*'):
            html = re.sub(pat, '', html, flags=re.I)
    with open(out, 'w', encoding='utf-8') as f: f.write(html)
    print(f'просмотрщик: {out} — опытов {len(full)}')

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
    from . import engine31 as E31, sandbox as SB
    objs = sorted(os.listdir(os.path.join(E31._DIR, 'objects'))) if os.path.isdir(os.path.join(E31._DIR, 'objects')) else []
    have48 = any(o.startswith('Hlev_N48') for o in objs); have80 = any(o.startswith('Hlev_N80_m1_k0.25.npz') for o in objs)
    print('  готовые предметы: %d (решётка 48³: %s, 80³: %s — чего нет, соберётся при первом расчёте)' % (len(objs), 'есть' if have48 else 'нет', 'есть' if have80 else 'нет'), flush=True)
    try:
        sc = SB.Scene(16, 1.0, 0.25); sc.add('электрон', (0, 0, 0), (0.3, 0, 0)); h = sc.run(2.0, 0.25, 4, ['норма'])
        print('  короткий расчёт: норма %.6f — ✓' % h[-1]['норма'], flush=True)
    except Exception as ex: print('  ✗ расчёт не прошёл:', ex, flush=True); ok = False
    print('  итог:', 'всё готово' if ok else 'есть ошибки (см. выше)', flush=True); return ok

def main():
    if '--check' in sys.argv: sys.exit(0 if check() else 1)
    if '--export' in sys.argv:
        out = sys.argv[sys.argv.index('--export') + 1]; which = sys.argv[sys.argv.index('--runs') + 1] if '--runs' in sys.argv else 'all'
        return export(out, which)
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
