/* Нативные вкладки прототипов на причинном DAG: <lab-arbiter> и <lab-cache>. */
(function () {
async function pApi(p, body) {
  const r = await fetch(p, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {});
  const j = await r.json();
  if (j && j.error) throw new Error(j.error);
  return j;
}

class LabArbiter extends HTMLElement {
  connectedCallback() {
    if (this._init) return;
    this._init = true;
    this.innerHTML = `<div class="card">
      <div class="row" style="justify-content:space-between;margin:0 0 8px">
        <div>
          <h3 style="margin:0;font-size:16px">⚖ Арбитр конкурентности (CAS по фронтиру)</h3>
          <p class="hint" style="margin:2px 0 0">Версия = SHA-256 от фронтира. A и B → 1 OK, 1 CONFLICT с причиной → sync сводит фронтир.</p>
        </div>
        <div class="row" style="margin:0">
          <button class="b go" id="arb-demo">▶ Сценарий (100)</button>
          <button class="b" id="arb-k4">К4 (дубль)</button>
          <button class="b" id="arb-k5">К5 (овердрафт)</button>
        </div>
      </div>
      <div id="arb-banner" class="verdict">Загрузка…</div>
      <svg id="arb-svg" viewBox="0 0 880 320" style="width:100%;height:320px;background:var(--canvas);border:1px solid var(--line);border-radius:12px;margin:8px 0"></svg>
      <div id="arb-info" class="hint"></div>
    </div>`;
    this.querySelector('#arb-demo').onclick = () => this._run('demo');
    this.querySelector('#arb-k4').onclick = () => this._run('dup');
    this.querySelector('#arb-k5').onclick = () => this._run('overdraft');
    this._run('demo');
  }
  async _run(mode) {
    try { this._render(await pApi('/api/proto/arbiter', { op: mode }), mode); }
    catch (e) { this.querySelector('#arb-banner').textContent = 'Ошибка: ' + e.message; }
  }
  _render(d, mode) {
    const svg = this.querySelector('#arb-svg'), sc = d.scenario || {}, acc = d.accounts['account:42'] || {};
    const b = this.querySelector('#arb-banner');
    if (mode === 'dup') b.textContent = `К4: повторный A1 → ${d.extra.status} (${d.extra.reason})`;
    else if (mode === 'overdraft') b.textContent = `К5: debit(200) при 100 → ${d.extra.status} (${d.extra.reason})`;
    else b.textContent = `К3+К6: A1=${sc.write_A1.status} (100→0), B1=${sc.write_B1.status} (${sc.write_B1.reason}) · A1∥B1: ${sc.concurrent_A1_B1 ? 'ДА' : 'нет'} · после sync B видит A1: ${sc.B_sees_winner_in_causal_past ? 'ДА ✓' : 'нет'}`;

    const evs = d.dag.events || [], laneY = n => n === 'A' ? 88 : (n === 'B' ? 232 : 160), pos = {};
    for (const ev of evs) pos[ev.id] = { x: ev.kind === 'init' ? 110 : (ev.kind === 'sync' ? 670 : 370), y: laneY(ev.node), ev };
    let s = `<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="var(--ink3)"/></marker><marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#e06a6a"/></marker></defs>
      <line x1="30" y1="88" x2="850" y2="88" stroke="var(--grid)" stroke-dasharray="4 4"/>
      <line x1="30" y1="160" x2="850" y2="160" stroke="var(--grid)" stroke-dasharray="2 4"/>
      <line x1="30" y1="232" x2="850" y2="232" stroke="var(--grid)" stroke-dasharray="4 4"/>
      <text x="16" y="76" fill="var(--good)" font-weight="700">A</text>
      <text x="16" y="150" fill="var(--gold)" font-weight="700">Sync</text>
      <text x="16" y="220" fill="var(--accent)" font-weight="700">B</text>`;
    if (pos['A1'] && pos['B1']) s += `<rect x="305" y="42" width="130" height="236" rx="14" fill="#e06a6a" fill-opacity="0.08" stroke="#e06a6a" stroke-dasharray="5 4"/><text x="370" y="34" text-anchor="middle" fill="#e06a6a" font-weight="700">CONCURRENT (A1 ∥ B1)</text>`;
    for (const ev of evs) for (const pid of ev.parents) {
      const fr = pos[pid], to = pos[ev.id]; if (!fr) continue;
      const dx = to.x - fr.x, dy = to.y - fr.y, L = Math.hypot(dx, dy) || 1;
      s += `<line x1="${(fr.x+dx/L*28).toFixed(1)}" y1="${(fr.y+dy/L*28).toFixed(1)}" x2="${(to.x-dx/L*30).toFixed(1)}" y2="${(to.y-dy/L*30).toFixed(1)}" stroke="var(--ink3)" stroke-width="2" marker-end="url(#arr)"/>`;
    }
    for (const c of (d.conflicts || [])) {
      const lo = pos[c.loser], wi = pos[c.winner];
      if (lo && wi) s += `<path d="M ${lo.x+26} ${lo.y-10} C ${lo.x+95} ${lo.y-45}, ${wi.x+95} ${wi.y+45}, ${wi.x+26} ${wi.y+10}" fill="none" stroke="#e06a6a" stroke-width="2.4" stroke-dasharray="6 4" marker-end="url(#arr-red)"/><text x="${lo.x+98}" y="164" fill="#e06a6a" font-weight="700">← причина: ${c.winner}</text>`;
    }
    for (const ev of evs) {
      const p = pos[ev.id];
      const col = ev.kind === 'write_ok' ? '#2e7d4f' : (ev.kind === 'write_conflict' ? '#c64a4a' : (ev.kind === 'sync' ? '#2c5fa8' : '#a8730d'));
      const tag = ev.kind === 'write_ok' ? '✓ OK' : (ev.kind === 'write_conflict' ? '✗ CONFLICT' : (ev.kind === 'sync' ? 'фронтир=1' : 'bal=100'));
      const sub = ev.kind === 'write_ok' ? `bal=${ev.payload.balance}` : (ev.kind === 'write_conflict' ? 'отклонён' : (ev.kind === 'sync' ? 'видят A1' : 'v0'));
      s += `<g><circle cx="${p.x}" cy="${p.y}" r="26" fill="${col}" fill-opacity="0.16" stroke="${col}" stroke-width="2.6"/><text x="${p.x}" y="${p.y-2}" text-anchor="middle" fill="var(--ink)" font-weight="700">${ev.id.slice(0,10)}</text><text x="${p.x}" y="${p.y+12}" text-anchor="middle" fill="${col}" font-size="10">${sub}</text><text x="${p.x}" y="${p.y+42}" text-anchor="middle" fill="${col}" font-weight="600">${tag}</text></g>`;
    }
    svg.innerHTML = s;
    const fl = (d.frontiers || []).map(f => `<code>${f.step}</code>→<b>{${f.global_frontier.join(',')}}</b>`).join(' · ');
    this.querySelector('#arb-info').innerHTML = `<b>Фронтиры:</b> ${fl} · баланс: <b>${acc.balance}</b> · версия: <code>${acc.version}</code>`;
  }
}


class LabCache extends HTMLElement {
  connectedCallback() {
    if (this._init) return;
    this._init = true;
    this.innerHTML = `<div class="card">
      <div class="row" style="justify-content:space-between;margin:0 0 8px">
        <div>
          <h3 style="margin:0;font-size:16px">🗂 Кэш с причинной инвалидацией (derived_from vs TTL)</h3>
          <p class="hint" style="margin:2px 0 0">Ключ помнит компактную антицепь <code>derived_from</code>; обратный индекс гасит точно по потомкам, <code>gc()</code> чистит индекс, не трогая DAG.</p>
        </div>
        <button class="b go" id="ca-run">▶ Перезапустить сценарий</button>
      </div>
      <div id="ca-banner" class="verdict">Загрузка…</div>
      <svg id="ca-svg" viewBox="0 0 880 320" style="width:100%;height:320px;background:var(--canvas);border:1px solid var(--line);border-radius:12px;margin:8px 0"></svg>
      <div id="ca-cmp"></div>
    </div>`;
    this.querySelector('#ca-run').onclick = () => this._load();
    this._load();
  }
  async _load() {
    try { this._render(await pApi('/api/proto/cache', { op: 'demo' })); }
    catch (e) { this.querySelector('#ca-banner').textContent = 'Ошибка: ' + e.message; }
  }
  _render(d) {
    const sc = d.scenario;
    this.querySelector('#ca-banner').textContent =
      `feed:42: старт stale=${sc.stale_initial} → после post:99@v2 stale=${sc.stale_after_post99} (не тронут!) → после profile:42@v8 stale=${sc.stale_after_profile42_v8} ✓ · GC очистил dependents: [${sc.gc_removed.join(', ')}], v7 в DAG: ${sc.v7_still_in_dag ? 'ДА ✓' : 'нет'}`;

    const P = {
      'profile:42@v7': { x: 150, y: 80,  col: '#a8730d', sub: 'в DAG (GC из index)' },
      'follows:42@v3': { x: 150, y: 175, col: '#a8730d', sub: 'в DAG (GC из index)' },
      'post:99@v1':    { x: 150, y: 265, col: '#2c5fa8', sub: 'другая ветка' },
      'profile:42@v8': { x: 430, y: 80,  col: '#c64a4a', sub: '⚡ ПОТОМОК v7 (t=2с)' },
      'post:99@v2':    { x: 430, y: 265, col: '#2e7d4f', sub: 'не потомок (t=1с)' },
      'feed:42':       { x: 720, y: 120, col: '#7c828d', sub: 'УСТАРЕЛ: profile:42@v8' },
      'post_view:99':  { x: 720, y: 265, col: '#2e7d4f', sub: 'СВЕЖИЙ (TTL погасил бы!)' },
    };
    const box = (id, isKey) => {
      const p = P[id], w = isKey ? 185 : 168, h = 48;
      return `<g><rect x="${p.x-w/2}" y="${p.y-h/2}" width="${w}" height="${h}" rx="${isKey?12:24}" fill="${p.col}" fill-opacity="${id==='feed:42'?'0.20':'0.15'}" stroke="${p.col}" stroke-width="2.4"/><text x="${p.x}" y="${p.y-3}" text-anchor="middle" fill="var(--ink)" font-weight="700">${isKey?'🔑 ':''}${id}</text><text x="${p.x}" y="${p.y+13}" text-anchor="middle" fill="${p.col}" font-size="10.5">${p.sub}</text></g>`;
    };
    this.querySelector('#ca-svg').innerHTML = `
      <defs>
        <marker id="ca-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="var(--ink3)"/></marker>
        <marker id="ca-hot" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#e06a6a"/></marker>
      </defs>
      <text x="150" y="28" text-anchor="middle" fill="var(--ink3)" font-weight="700">Исходные события DAG</text>
      <text x="430" y="28" text-anchor="middle" fill="var(--ink3)" font-weight="700">Новые события</text>
      <text x="720" y="28" text-anchor="middle" fill="var(--ink3)" font-weight="700">Ключи кэша (derived_from)</text>
      <line x1="234" y1="80" x2="342" y2="80" stroke="#e06a6a" stroke-width="2.8" marker-end="url(#ca-hot)"/>
      <line x1="234" y1="265" x2="342" y2="265" stroke="#2e7d4f" stroke-width="2" marker-end="url(#ca-arr)"/>
      <path d="M 627 110 C 520 40, 320 40, 234 72" fill="none" stroke="#e06a6a" stroke-width="2.4" stroke-dasharray="6 4" marker-end="url(#ca-hot)"/>
      <text x="430" y="45" text-anchor="middle" fill="#e06a6a" font-weight="700">🔥 derived_from загорелось → инвалидация!</text>
      <line x1="627" y1="130" x2="236" y2="175" stroke="var(--ink3)" stroke-width="1.6" stroke-dasharray="4 4" marker-end="url(#ca-arr)"/>
      <line x1="627" y1="265" x2="516" y2="265" stroke="#2e7d4f" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#ca-arr)"/>
      <text x="560" y="218" text-anchor="middle" fill="#2e7d4f" font-weight="600">post:99@v2 — не потомок → feed:42 не затронут</text>
      ${box('profile:42@v7', false)}${box('follows:42@v3', false)}${box('post:99@v1', false)}
      ${box('profile:42@v8', false)}${box('post:99@v2', false)}${box('feed:42', true)}${box('post_view:99', true)}`;

    const c = sc.ttl_comparison;
    this.querySelector('#ca-cmp').innerHTML = `<table class="t" style="margin-top:6px">
      <tr><th>Момент (К6: vs TTL = ${c.ttl_sec} с)</th><th>Причинный кэш</th><th>Обычный TTL</th><th>Итог</th></tr>
      <tr><td><b>t = 2 с</b> (реальное изменение <code>profile:42@v8</code>)</td><td style="color:var(--good)"><b>stale = true ✓</b></td><td style="color:var(--bad)"><b>stale = false ✗</b></td><td>${c.at_t2_after_real_change.verdict}</td></tr>
      <tr><td><b>t = 7 с</b> (у <code>post_view:99</code> без изменений)</td><td style="color:var(--good)"><b>stale = false ✓</b></td><td style="color:var(--bad)"><b>stale = true ✗</b></td><td>${c.at_t7_without_change.verdict}</td></tr>
    </table>`;
  }
}

class LabSupercond extends HTMLElement {
  connectedCallback() {
    if (this._init) return;
    this._init = true;
    this.innerHTML = `<div class="card">
      <div class="row" style="justify-content:space-between;margin:0 0 8px">
        <div>
          <h3 style="margin:0;font-size:16px">🧊 Сверхпроводимость и сверхток на Z[τ]² vs Z²</h3>
          <p class="hint" style="margin:2px 0 0">Комплексный BdG + джозефсоновский твист фазы (N=144, W=8.0): истинная 2D жёсткость D_s(T) / T_BKT против порога локальных пар T_onset.</p>
        </div>
        <div class="row" style="margin:0">
          <span class="hint">U:</span>
          <select id="sc-u"><option value="1.0">U=1.0 (слабая)</option><option value="1.5" selected>U=1.5 (средняя)</option><option value="2.2">U=2.2 (сильная)</option></select>
          <button class="b go" id="sc-go">▶ Посчитать BdG + D_s</button>
        </div>
      </div>
      <div id="sc-verd" class="verdict">Нажми «▶ Посчитать BdG + D_s» (~3 с) — построит карту щели Δ(x,y) и кривую D_s(T).</div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:8px">
        <div><div class="hint" style="margin-bottom:4px"><b>1. Сверхтекучая жёсткость D_s(T) и линия BKT (2T/π)</b></div><svg id="sc-curve" viewBox="0 0 430 240" style="width:100%;height:240px;background:var(--canvas);border:1px solid var(--line);border-radius:10px"></svg></div>
        <div><div class="hint" style="margin-bottom:4px"><b>2. Карта щели Δ(x,y) на квазикристалле Z[τ]²</b></div><svg id="sc-map" viewBox="0 0 430 240" style="width:100%;height:240px;background:var(--canvas);border:1px solid var(--line);border-radius:10px"></svg></div>
      </div>
      <div id="sc-tbl" style="margin-top:8px"></div>
    </div>`;
    this.querySelector('#sc-go').onclick = () => this._run();
  }
  async _run() {
    const btn = this.querySelector('#sc-go');
    btn.classList.add('busy'); btn.textContent = '⏳ Считаю…';
    try { this._render(await pApi('/api/proto/superconductor', { U: +this.querySelector('#sc-u').value })); }
    catch (e) { this.querySelector('#sc-verd').textContent = 'Ошибка: ' + e.message; }
    btn.classList.remove('busy'); btn.textContent = '▶ Посчитать BdG + D_s';
  }
  _render(d) {
    const sq = d.rows[0], q = d.rows[1], fib = d.rows[2];
    this.querySelector('#sc-verd').textContent =
      `U=${d.U}: в Z[τ]² куперовские пары возникают в ×${d.enhancement_onset} выше (T_onset=${q.Tc_onset} vs Z² ${sq.Tc_onset}), но жёсткость D_s ниже ⇒ T_BKT=${q.Tc_BKT} vs Z² ${sq.Tc_BKT} (×${d.enhancement_BKT}); псевдощель T_onset/T_BKT = ${q.pseudogap_window}× (vs ${sq.pseudogap_window}× у Z²)!`;
    const W = 430, H = 240, L = 46, R = 16, T = 18, B = 32;
    const allPts = [...sq.curve, ...q.curve, ...fib.curve];
    const tmax = Math.max(...allPts.map(p => p.T), 0.1), dmax = Math.max(...allPts.map(p => Math.max(p.D_s, p.bkt_line)), 0.1);
    const X = t => L + (t / tmax) * (W - L - R), Y = v => H - B - (v / dmax) * (H - T - B);
    const poly = (arr, col, dash) => `<path d="${arr.map((x,i)=>(i?'L':'M')+X(x.T).toFixed(1)+','+Y(x.D_s).toFixed(1)).join('')}" fill="none" stroke="${col}" stroke-width="2.4" ${dash?`stroke-dasharray="${dash}"`:''}/>` + arr.map(x=>`<circle cx="${X(x.T).toFixed(1)}" cy="${Y(x.D_s).toFixed(1)}" r="3.2" fill="${col}"/>`).join('');
    const bktEnd = Math.min(dmax, 2 * tmax / Math.PI);
    this.querySelector('#sc-curve').innerHTML = `<line x1="${L}" y1="${H-B}" x2="${W-R}" y2="${H-B}" stroke="var(--line)"/><line x1="${L}" y1="${T}" x2="${L}" y2="${H-B}" stroke="var(--line)"/>
      <line x1="${X(0)}" y1="${Y(0)}" x2="${X(bktEnd*Math.PI/2)}" y2="${Y(bktEnd)}" stroke="#e06a6a" stroke-width="1.6" stroke-dasharray="5 4"/>
      ${poly(sq.curve,'#7aa7e8','')}${poly(q.curve,'#e0ac4a','')}${poly(fib.curve,'#5cc08a','4 3')}
      <text x="6" y="${T+6}" fill="var(--ink3)">${dmax.toFixed(2)}</text><text x="6" y="${H-B}" fill="var(--ink3)">0</text>
      <text x="${W-R}" y="${H-8}" text-anchor="end" fill="var(--ink3)">T → (красный пунктир = 2T/π → T_BKT)</text>
      <text x="${L+8}" y="${T+10}" fill="#7aa7e8">● Z²</text><text x="${L+58}" y="${T+10}" fill="#e0ac4a">● Z[τ]²</text><text x="${L+118}" y="${T+10}" fill="#5cc08a">● Фиб.</text>`;
    const pts = q.pts, dm = q.Delta_map, dhi = Math.max(...dm, 1e-6);
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const sc = Math.min((W - 60) / Math.max(x1 - x0, 1), (H - 44) / Math.max(y1 - y0, 1));
    const ox = W / 2 - (x0 + x1) / 2 * sc, oy = H / 2 + (y0 + y1) / 2 * sc;
    let ms = '';
    for (let i = 0; i < pts.length; i++) {
      const f = dm[i] / dhi, col = f > 0.72 ? '#fde047' : (f > 0.45 ? '#e0ac4a' : '#3b82f6');
      ms += `<circle cx="${(ox+pts[i][0]*sc).toFixed(1)}" cy="${(oy-pts[i][1]*sc).toFixed(1)}" r="${(2.6+5.8*f).toFixed(1)}" fill="${col}" fill-opacity="${(0.35+0.65*f).toFixed(2)}"/>`;
    }
    this.querySelector('#sc-map').innerHTML = ms + `<text x="12" y="${H-8}" fill="var(--ink3)">локальная щель Δ_i (макс ${dhi.toFixed(3)}, медиана ${q.Delta_median_lowT})</text>`;
    this.querySelector('#sc-tbl').innerHTML = `<table class="t"><tr><th>Решётка (N=${d.N}, W=${d.bandwidth}, U=${d.U})</th><th>T_BKT</th><th>T_glob</th><th>T_onset</th><th>Псевдощель</th><th>D_s(0)</th><th>PR</th></tr>
      ${d.rows.map(r=>`<tr><td><b>${r.label}</b></td><td><b>${r.Tc_BKT}</b></td><td>${r.Tc_global}</td><td>${r.Tc_onset}</td><td><b>${r.pseudogap_window}×</b></td><td>${r.Ds_lowT}</td><td>${r.coherence_PR}</td></tr>`).join('')}
    </table><p class="hint" style="margin:6px 0 0">${d.honesty}</p>`;
  }
}

customElements.define('lab-arbiter', LabArbiter);
customElements.define('lab-cache', LabCache);
customElements.define('lab-supercond', LabSupercond);
})();
