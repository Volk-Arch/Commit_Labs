"""МИР КАК БАЗА ДАННЫХ: ПОИСК, ФИЛЬТРЫ И ТРИГГЕРЫ (G29 §911, ДЕШЁВЫЙ-МИР.md §5).
Тонкий слой запросов поверх живой Вселенной (`lab/universe.py:World`, `lab/play.py:Sim`) и
материализованного кэша квантовых показаний (`resolvent` / `ExchangeWorld`): эволюция ⊥ чтение."""
import math
import numpy as np
from goldlab.lab import play as PL


def body_row(b):
    if isinstance(b, dict):
        s = b['sort']; c = PL.CAT.get(s, {}); tr = b.get('trail') or []
        pos = tr[-1][1:4] if tr else [0.0, 0.0, 0.0]
        return dict(id=b['id'], sort=s, label=b.get('label', s), kind=c.get('kind', ''),
                    mass=float(b.get('m', c.get('mass', 0.0))), Q=float(b.get('q', c.get('Q', 0.0))),
                    spin=float(c.get('spin', 0.5)), colour=b.get('colour'), anti=bool(b.get('anti', False)),
                    alive=(b.get('died') is None), x=[round(float(v), 3) for v in pos],
                    has_cloud=bool(b.get('cloud') or c.get('cloud_kind')))
    c = PL.CAT.get(b.sort, {})
    return dict(id=b.id, sort=b.sort, label=b.label(), kind=c.get('kind', ''),
                mass=float(b.m), Q=float(b.q), spin=float(c.get('spin', 0.5)),
                colour=b.colour, anti=bool(b.anti), alive=bool(b.alive),
                x=[round(float(v), 3) for v in b.x], E=round(float(b.energy()), 3),
                v=round(float(np.linalg.norm(b.vel())), 3), has_cloud=bool(c.get('cloud_kind')))


def match_row(row, spec):
    if not spec: return True
    if spec.get('alive_only', True) and not row['alive']: return False
    kind = spec.get('kind')
    if kind and kind != 'all' and row['kind'] != kind: return False
    sort = (spec.get('sort') or '').strip()
    if sort and row['sort'] != sort: return False
    m_min = spec.get('mass_min'); m_max = spec.get('mass_max')
    if m_min is not None and m_min != '' and row['mass'] < float(m_min): return False
    if m_max is not None and m_max != '' and row['mass'] > float(m_max): return False
    qs = spec.get('q_sign')
    if qs == '+' and row['Q'] <= 1e-9: return False
    if qs == '-' and row['Q'] >= -1e-9: return False
    if qs == '0' and abs(row['Q']) > 1e-9: return False
    sp = spec.get('spin')
    if sp is not None and sp != '' and sp != 'any' and abs(row['spin'] - float(sp)) > 1e-6: return False
    col = spec.get('colour')
    if col == 'colored' and not row['colour']: return False
    if col in ('r', 'g', 'b') and row['colour'] != col: return False
    anti = spec.get('anti')
    if anti == 'yes' and not row['anti']: return False
    if anti == 'no' and row['anti']: return False
    rr = spec.get('region_r')
    if rr is not None and rr != '' and float(rr) > 0:
        if math.sqrt(sum(v * v for v in row['x'])) > float(rr): return False
    return True


def query_world(wd, spec=None):
    spec = dict(spec or {})
    if wd.sim is not None:
        rows = [body_row(b) for b in wd.sim.B]; events = list(wd.sim.events); t_now = float(wd.sim.t)
    else:
        rows = []
        for idx, it in enumerate(wd.cfg.get('items') or []):
            s = it.get('sort', 'e'); c = PL.CAT.get(s, {}); anti = bool(it.get('anti', False)) and s != 'D'
            rows.append(dict(id=idx, sort=s, label=('анти-' if anti else '') + s, kind=c.get('kind', ''),
                             mass=float(c.get('mass', 0.0)), Q=float(-c.get('Q', 0.0) if anti else c.get('Q', 0.0)),
                             spin=float(c.get('spin', 0.5)), colour=it.get('colour'), anti=anti, alive=True,
                             x=[round(float(v), 3) for v in it.get('x', [0, 0, 0])], has_cloud=bool(c.get('cloud_kind'))))
        events = []; t_now = 0.0
    matched = [r for r in rows if match_row(r, spec)]
    ev_kind = (spec.get('event_kind') or '').strip()
    ev_matched = [e for e in events if (not ev_kind or ev_kind in e.get('kind', ''))]
    return dict(t=round(t_now, 3), total=len(rows), matched_count=len(matched),
                matched_ids=[r['id'] for r in matched], rows=matched[:80], events=ev_matched[-40:])


_Q_VIEW_CACHE = None
def quantum_catalog(refresh=False):
    global _Q_VIEW_CACHE
    if _Q_VIEW_CACHE is not None and not refresh: return _Q_VIEW_CACHE
    rows = []
    for mode, name, sector, spin in (
        ('atom_H', 'атом H (1s)', 'EM (resolvent K⁻²)', 0.5),
        ('helium', 'гелий He (FCI 2e)', 'EM (resolvent FCI)', 0.0),
        ('h2', 'молекула H₂ (FCI)', 'EM (resolvent FCI)', 0.0),
    ):
        r = PL.quantum_eval(mode=mode, alpha=0.8)
        rows.append(dict(name=name, mode=mode, sector=sector, spin=spin, verdict=r['verdict'], lines=r['lines'][:2]))
    _Q_VIEW_CACHE = rows
    return rows


def run_until(wd, trigger, max_steps=120):
    """Continuous query / триггер (G29 §911): крутит мир `wd.step()`, пока не появится
    нужная частица или вершина-событие, и останавливает мир на найденном кадре."""
    trigger = dict(trigger or {}); max_steps = max(1, min(int(max_steps), 400))
    ev_kind = (trigger.get('event_kind') or '').strip(); new_only = bool(trigger.get('new_only', True))
    if wd.sim is None: wd._start_sim()
    prev_ev_len = len(wd.sim.events); prev_ids = {b.id for b in wd.sim.B}
    triggered = False; reason = 'не найдено за %d шагов' % max_steps; hit_ids = []; steps_run = 0
    has_p = any(trigger.get(k) not in (None, '', 'all', 'any')
                for k in ('kind', 'sort', 'mass_min', 'mass_max', 'q_sign', 'spin', 'colour', 'anti', 'region_r'))
    for step_i in range(1, max_steps + 1):
        wd.step(); steps_run = step_i
        if ev_kind:
            hits = [e for e in wd.sim.events[prev_ev_len:] if ev_kind in e.get('kind', '')]
            if hits:
                triggered = True; reason = f'Событие на шаге {step_i} (t={wd.sim.t:.1f}): {hits[-1]["text"]}'
                hit_ids = [b.id for b in wd.sim.B if b.alive and b.id not in prev_ids]; break
        if has_p:
            cand = [body_row(b) for b in wd.sim.B if b.alive and (not new_only or b.id not in prev_ids)]
            hits = [r for r in cand if match_row(r, trigger)]
            if hits:
                triggered = True; hit_ids = [r['id'] for r in hits]; h0 = hits[0]
                reason = f'Найдено на шаге {step_i} (t={wd.sim.t:.1f}): {h0["label"]} (m={h0["mass"]:.3g} МэВ, Q={h0["Q"]:+.2g}, s={h0["spin"]})'; break
    q = query_world(wd, trigger if not ev_kind else {})
    if hit_ids: q['matched_ids'] = hit_ids
    return dict(triggered=triggered, steps_run=steps_run, reason=reason, matched_ids=hit_ids, query=q, state=wd._live_result())
