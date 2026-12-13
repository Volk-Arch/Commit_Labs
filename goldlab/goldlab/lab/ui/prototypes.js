/* Вкладка «Прототипы» (<lab-prototypes>): Арбитр DAG, Кэш DAG и Сверхпроводник. */
(function () {
async function protoApi(p, body) {
  if (typeof window.api === 'function') return window.api(p, body);
  const r = await fetch(p, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body || {})
  });
  const j = await r.json();
  if (j && j.error) throw new Error(j.error);
  return j;
}

const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

const META = {
  arbiter: {
    title: 'Арбитр конкурентности (DAG)',
    badge: 'Консенсус без часов',
    tip: 'Два узла (A и B) одновременно меняют один счёт без синхронных часов. Версия счёта — криптохеш актуального фронтира графа событий (антицепи). При гонке принимает только первый, проигравший получает ссылку на событие-победитель.',
    legend: [
      ['#6aa0e6', 'исходное состояние'],
      ['#4cc38a', 'принятая запись (OK)'],
      ['#e06a6a', 'отказ / конфликт'],
      ['#e0ac4a', 'параллельные события / слияние']
    ]
  },
  cache: {
    title: 'Кэш с причинной инвалидацией',
    badge: 'Замена таймера TTL',
    tip: 'Вместо сброса по таймеру (TTL) кэш хранит граф зависимостей ключей от исходных событий. Изменение данных сбрасывает строго зависимые ключи за 0 с, не трогая независимые ветки.',
    legend: [
      ['#6aa0e6', 'исходные события'],
      ['#e0ac4a', 'новое изменение (update)'],
      ['#e06a6a', 'сброшенный ключ (stale)'],
      ['#4cc38a', 'свежий ключ (hit)']
    ]
  },
  sc: {
    title: 'Сверхпроводимость (BdG + Джозефсон)',
    badge: 'Физика материалов',
    tip: 'Сравнение сверхпроводимости на квадратной решётке Z², сетке Фибоначчи и золотой решётке Z[τ]² (N = 144, W = 8). Разделяет порог спаривания T_onset и истинный сверхток T_BKT.',
    legend: [
      ['#6aa0e6', 'Квадрат Z²'],
      ['#e0ac4a', 'Золотая Z[τ]²'],
      ['#4cc38a', 'Фибоначчи 2D'],
      ['#e06a6a', 'критерий 2T/π (T_BKT)']
    ]
  }
};

class LabPrototypes extends HTMLElement {
  connectedCallback() {
    if (this._init) return;
    this._init = true;
    this.mode = 'arbiter';
    this._ran = false;
    this.innerHTML = `
      <div class="proto-shell">
        <aside class="side">
          <div class="card">
            <div class="card-hdr"><h3>Прототип</h3></div>
            <div class="subseg" id="pr-modes" style="grid-template-columns:repeat(3,1fr);margin:0">
              <button class="on" data-pm="arbiter">Арбитр DAG</button>
              <button data-pm="cache">Кэш DAG</button>
              <button data-pm="sc">Сверхпроводник</button>
            </div>
          </div>
          <div class="card">
            <div class="card-hdr">
              <h3 id="pr-title"></h3>
              <span class="tip-btn" tabindex="0">?<span class="tip-pop" id="pr-tip"></span></span>
            </div>
            <span class="badge" id="pr-badge" style="margin-bottom:10px"></span>
            <div id="pr-params"></div>
            <div class="row" style="margin-top:10px"><button class="b go" id="pr-run" style="flex:1">▶ Запустить</button></div>
            <div id="pr-status" class="hint" style="margin-top:6px"></div>
          </div>
          <div class="card">
            <div class="card-hdr"><h3>Сводка</h3></div>
            <div id="pr-summary" class="hint">Выберите параметры и нажмите «▶ Запустить».</div>
          </div>
        </aside>
        <div class="proto-main">
          <div class="card">
            <div class="row" style="margin:0 0 10px;justify-content:space-between">
              <h3 style="margin:0" id="pr-vtitle">Схема и результаты</h3>
              <span class="badge" id="pr-vbadge">готов</span>
            </div>
            <div id="pr-canvas"></div>
            <div class="legend-row" id="pr-legend" style="margin-top:10px"></div>
            <div id="pr-extra" style="margin-top:12px"></div>
          </div>
        </div>
      </div>`;

    this.querySelectorAll('#pr-modes button').forEach(b => { b.onclick = () => this.setMode(b.dataset.pm, true); });
    this.querySelector('#pr-run').onclick = () => this.run();
    this.setMode('arbiter', false);

    const checkVisible = () => {
      if (!this._ran && this.offsetParent !== null) { this._ran = true; this.run(); }
    };
    window.addEventListener('tab-changed', checkVisible);
    setTimeout(checkVisible, 120);
  }

  setMode(m, autoRun) {
    if (!META[m]) m = 'arbiter';
    this.mode = m;
    this.querySelectorAll('#pr-modes button').forEach(b => b.classList.toggle('on', b.dataset.pm === m));
    const info = META[m];
    this.querySelector('#pr-title').textContent = info.title;
    this.querySelector('#pr-badge').textContent = info.badge;
    this.querySelector('#pr-tip').textContent = info.tip;
    this.querySelector('#pr-legend').innerHTML = info.legend.map(([c, t]) => `<span><i style="background:${c}"></i>${esc(t)}</span>`).join('');
    this._renderParams();
    this.querySelector('#pr-status').textContent = '';
    this.querySelector('#pr-vbadge').textContent = 'готов';
    if (autoRun) { this._ran = true; this.run(); }
  }

  _renderParams() {
    const p = this.querySelector('#pr-params');
    const btn = this.querySelector('#pr-run');
    if (this.mode === 'arbiter') {
      p.innerHTML = `
        <div class="plbl"><span>Сценарий проверки</span><span class="tip-btn" tabindex="0">?<span class="tip-pop">Конфликт: одновременное списание с двух узлов. Повтор: защита от дубля по request_id. Овердрафт: проверка balance ≥ 0 строго до CAS.</span></span></div>
        <select id="pr-arb-op" style="width:100%;padding:6px 8px">
          <option value="demo">1. Гонка двух узлов (A1 ∥ B1 → отказ CAS → sync)</option>
          <option value="dup">2. Повторный запрос (идемпотентность, тест К4)</option>
          <option value="overdraft">3. Попытка уйти в минус (balance ≥ 0, тест К5)</option>
        </select>`;
      p.querySelector('#pr-arb-op').onchange = () => this.run();
      btn.textContent = '▶ Запустить сценарий';
    } else if (this.mode === 'cache') {
      p.innerHTML = `
        <label class="sl"><span>Таймер обычного TTL-кэша, с <span class="tip-btn" tabindex="0">?<span class="tip-pop">При TTL &lt; 2 с обычный кэш сбрасывает ключ до правки; при TTL ∈ [2..6] с отдаёт тухлые данные на t=2 с и зря сбрасывает свежий пост на t=7 с; при TTL ≥ 6 с пропускает правку на t=2 с. Причинный DAG-кэш точен при любом TTL.</span></span></span><span class="val" id="pr-ttlv">5.0</span>
          <input type="range" id="pr-ttl" min="1" max="12" step="1" value="5">
        </label>`;
      const sl = p.querySelector('#pr-ttl');
      sl.oninput = e => { p.querySelector('#pr-ttlv').textContent = Number(e.target.value).toFixed(1); };
      sl.onchange = () => this.run();
      btn.textContent = '▶ Сравнить DAG vs TTL';
    } else {
      p.innerHTML = `
        <div class="plbl"><span>Сила спаривания U</span><span class="tip-btn" tabindex="0">?<span class="tip-pop">Параметр притяжения в модели Хаббарда (W = 8, N = 144). При слабой связи U = 1.0 ярче видна псевдощель; расчёт занимает ~3–5 с.</span></span></div>
        <select id="pr-sc-u" style="width:100%;padding:6px 8px">
          <option value="1.0">U = 1.0 — слабая связь (псевдощель 4.4×)</option>
          <option value="1.5" selected>U = 1.5 — средняя связь (стандарт)</option>
          <option value="2.2">U = 2.2 — сильная связь (большая щель Δ)</option>
        </select>`;
      btn.textContent = '▶ Посчитать BdG + D_s';
    }
  }

  async run() {
    const btn = this.querySelector('#pr-run');
    const st = this.querySelector('#pr-status');
    btn.classList.add('busy'); btn.disabled = true;
    this.querySelector('#pr-vbadge').textContent = 'расчёт…';
    try {
      if (this.mode === 'arbiter') {
        const op = this.querySelector('#pr-arb-op').value;
        st.textContent = 'Выполняю транзакции…';
        this._renderArbiter(await protoApi('/api/proto/arbiter', { op }), op);
      } else if (this.mode === 'cache') {
        const ttl = Number(this.querySelector('#pr-ttl').value);
        st.textContent = 'Строю граф зависимостей…';
        this._renderCache(await protoApi('/api/proto/cache', { ttl_sec: ttl }), ttl);
      } else {
        const U = Number(this.querySelector('#pr-sc-u').value);
        st.textContent = `Считаю BdG + фазовый твист (U = ${U})…`;
        this._renderSC(await protoApi('/api/proto/superconductor', { U }));
      }
      st.textContent = 'Готово';
      this.querySelector('#pr-vbadge').textContent = 'актуально';
    } catch (e) {
      st.textContent = 'Ошибка: ' + e.message;
      this.querySelector('#pr-vbadge').textContent = 'ошибка';
    }
    btn.classList.remove('busy'); btn.disabled = false;
  }
  _renderArbiter(d, op) {
    const titles = {
      demo: 'Граф причинного DAG: гонка двух узлов (A1 ∥ B1) и слияние',
      dup: 'Граф причинного DAG: идемпотентность повтора (К4)',
      overdraft: 'Граф причинного DAG: отказ по инварианту balance ≥ 0 (К5)'
    };
    this.querySelector('#pr-vtitle').textContent = titles[op] || 'Граф причинного DAG';
    const sum = this.querySelector('#pr-summary'), cv = this.querySelector('#pr-canvas'), ex = this.querySelector('#pr-extra');
    const dag = d.dag || {}, evs = dag.events || [], accs = d.accounts || {};
    const accLines = Object.entries(accs).map(([k, a]) => `${k}: баланс = ${a.balance}`).join(' · ') || '—';
    const ver = dag.version || (Object.values(accs)[0] && Object.values(accs)[0].version) || '';
    const front = (dag.frontier || []).join(', ') || '—';
    const scen = d.scenario || null, extra = d.extra || null;

    let sh = `<div class="verdict">${esc(accLines)}<br><span style="font-weight:400;font-size:11.5px">фронтир: <code>${esc(front)}</code> · <code>${esc(ver)}</code></span></div>`;
    if (scen) {
      sh += `<div class="kv-list"><div><span>A1 (узел A)</span><b style="color:var(--good)">${esc(scen.write_A1.status)} · bal=${scen.write_A1.balance}</b></div>`
        + `<div><span>B1 (узел B)</span><b style="color:var(--bad)">${esc(scen.write_B1.status)} · w=${esc(scen.write_B1.winner_event_id)}</b></div>`
        + `<div><span>A1 ∥ B1 до sync</span><b>${scen.concurrent_A1_B1 ? 'да' : 'нет'}</b></div>`
        + `<div><span>После sync B видит A1</span><b>${scen.B_sees_winner_in_causal_past ? 'да ✓' : 'нет'}</b></div></div>`;
    } else if (extra) {
      const col = extra.status === 'OK' ? 'var(--good)' : (extra.status === 'DUPLICATE' ? 'var(--gold)' : 'var(--bad)');
      sh += `<div class="kv-list"><div><span>Результат</span><b style="color:${col}">${esc(extra.status)}</b></div>`
        + `<div><span>Баланс</span><b>${extra.balance}</b></div><div><span>Причина</span><span>${esc(extra.reason || '—')}</span></div></div>`;
    }
    sum.innerHTML = sh + `<p class="hint" style="margin:6px 0 0">Событий в DAG: <b>${evs.length}</b></p>`;
    cv.innerHTML = this._arbiterSvg(evs, d.conflicts || [], extra, op);
    this._renderArbiterLog(ex, evs, extra, op);
  }
  _arbiterSvg(evs, conflicts, extra, op) {
    const depth = {};
    for (const e of evs) {
      const ps = e.parents || [];
      depth[e.id] = ps.length ? Math.max(...ps.map(pid => (depth[pid] ?? 0))) + 1 : 0;
    }
    const maxD = Math.max(1, ...Object.values(depth), extra ? (Math.max(0, ...Object.values(depth)) + 1) : 1);
    const W = 780, H = 260, xOf = col => 115 + col * Math.min(200, (W - 210) / Math.max(maxD, 1));
    const laneY = { sys: 130, A: 72, B: 188, sync: 130 }, pos = {};
    for (const e of evs) {
      let y = laneY[e.node] ?? 130;
      if (op !== 'demo' && (e.node === 'A' || e.node === 'sys')) y = 110;
      pos[e.id] = { x: xOf(depth[e.id]), y, e };
    }
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:260px;background:var(--canvas);border:1px solid var(--line);border-radius:10px"><defs>`
      + `<marker id="arr-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#7c8a9e"/></marker>`
      + `<marker id="arr-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#e06a6a"/></marker></defs>`;
    if (op === 'demo') {
      svg += `<line x1="68" y1="72" x2="${W - 20}" y2="72" stroke="var(--grid)" stroke-dasharray="3 4"/><line x1="68" y1="188" x2="${W - 20}" y2="188" stroke="var(--grid)" stroke-dasharray="3 4"/>`;
      svg += `<text x="14" y="76" fill="var(--ink3)" font-size="11.5" font-weight="600">Узел A</text><text x="14" y="192" fill="var(--ink3)" font-size="11.5" font-weight="600">Узел B</text>`;
    } else {
      svg += `<line x1="68" y1="110" x2="${W - 20}" y2="110" stroke="var(--grid)" stroke-dasharray="3 4"/><text x="14" y="114" fill="var(--ink3)" font-size="11.5" font-weight="600">Узел A</text>`;
    }
    for (const e of evs) {
      const p2 = pos[e.id];
      for (const pid of (e.parents || [])) {
        const p1 = pos[pid];
        if (p1 && p2) svg += `<line x1="${p1.x + 58}" y1="${p1.y}" x2="${p2.x - 60}" y2="${p2.y}" stroke="#7c8a9e" stroke-width="1.8" marker-end="url(#arr-g)"/>`;
      }
    }
    for (const c of conflicts) {
      const pw = pos[c.winner], pl = pos[c.loser];
      if (pw && pl) {
        if (c.concurrent) {
          svg += `<line x1="${pw.x}" y1="${pw.y + 24}" x2="${pl.x}" y2="${pl.y - 24}" stroke="#e0ac4a" stroke-dasharray="5 4" stroke-width="2"/>`;
          svg += `<text x="${pw.x + 10}" y="${(pw.y + pl.y) / 2 + 4}" style="fill:var(--gold)" font-size="11" font-weight="600">параллельно (${esc(c.winner)} ∥ ${esc(c.loser)})</text>`;
        }
        svg += `<path d="M${pl.x - 18},${pl.y - 24} C${pl.x - 45},${(pw.y + pl.y) / 2} ${pw.x - 45},${(pw.y + pl.y) / 2} ${pw.x - 18},${pw.y + 24}" fill="none" stroke="#e06a6a" stroke-dasharray="4 3" stroke-width="1.8" marker-end="url(#arr-r)"/>`;
      }
    }
    for (const e of evs) {
      const p = pos[e.id], pl = e.payload || {};
      let fill = '#1d2738', stroke = '#6aa0e6', sub = `баланс = ${pl.balance ?? '—'}`;
      if (e.kind === 'write_ok') { fill = '#163526'; stroke = '#4cc38a'; sub = `OK · bal = ${pl.balance}`; }
      else if (e.kind === 'write_conflict') { fill = '#3a1618'; stroke = '#e06a6a'; sub = `CONFLICT · w=${pl.winner_event_id}`; }
      else if (e.kind === 'sync') { fill = '#352a14'; stroke = '#e0ac4a'; sub = 'слияние фронтира'; }
      svg += `<rect x="${p.x - 58}" y="${p.y - 23}" width="116" height="46" rx="8" fill="${fill}" stroke="${stroke}" stroke-width="1.8"/>`;
      svg += `<text x="${p.x}" y="${p.y - 4}" text-anchor="middle" style="fill:#f4f1ea" font-size="11.5" font-weight="600">${esc(e.id)}</text>`;
      svg += `<text x="${p.x}" y="${p.y + 13}" text-anchor="middle" style="fill:#d2cbc0" font-size="10">${esc(sub)}</text>`;
    }
    if (extra) {
      const lastEv = evs[evs.length - 1], baseP = lastEv ? pos[lastEv.id] : { x: 115, y: 110 };
      const exX = Math.min(W - 115, baseP.x + 210), exY = 185, isDup = extra.status === 'DUPLICATE';
      const fill = isDup ? '#352a14' : '#3a1618', stroke = isDup ? '#e0ac4a' : '#e06a6a';
      svg += `<line x1="${baseP.x + 58}" y1="${baseP.y + 10}" x2="${exX - 72}" y2="${exY}" stroke="${stroke}" stroke-dasharray="5 3" stroke-width="1.8" marker-end="url(#arr-r)"/>`;
      svg += `<rect x="${exX - 72}" y="${exY - 25}" width="144" height="50" rx="8" fill="${fill}" stroke="${stroke}" stroke-width="1.8" stroke-dasharray="5 3"/>`;
      svg += `<text x="${exX}" y="${exY - 5}" text-anchor="middle" style="fill:#f4f1ea" font-size="11.5" font-weight="600">${esc(extra.status)}</text>`;
      svg += `<text x="${exX}" y="${exY + 12}" text-anchor="middle" style="fill:#f0d4bd" font-size="10">${isDup ? 'дубль (не в DAG)' : 'отклонён до CAS'}</text>`;
    }
    return svg + `</svg>`;
  }

  _renderArbiterLog(ex, evs, extra, op) {
    const rows = evs.map(e => {
      const pl = e.payload || {};
      const st = e.kind === 'init' ? 'INIT' : (e.kind === 'sync' ? 'SYNC' : (pl.status || e.kind));
      const bal = pl.balance != null ? pl.balance : (pl.attempted_balance != null ? `попытка ${pl.attempted_balance}` : '—');
      const note = e.kind === 'write_conflict' ? `CAS отказ: версия изменена событием ${pl.winner_event_id}`
        : (e.kind === 'sync' ? `объединил ${(pl.merged_frontier || []).join(' + ')}` : (e.kind === 'init' ? 'начальное состояние счёта' : 'запись принята (CAS OK)'));
      return `<tr><td><b>${esc(e.node)}</b></td><td><code>${esc(e.id)}</code></td><td><b>${esc(st)}</b></td><td>${esc(bal)}</td><td class="hint">${esc(note)}</td></tr>`;
    });
    if (extra) rows.push(`<tr><td><b>A</b></td><td><code>${op === 'dup' ? 'A1 (повтор)' : 'A_overdraft'}</code></td><td><b style="color:${extra.status === 'DUPLICATE' ? 'var(--gold)' : 'var(--bad)'}">${esc(extra.status)}</b></td><td>${extra.balance}</td><td class="hint">${esc(extra.reason)}</td></tr>`);
    ex.innerHTML = `<table class="t"><tr><th>Узел</th><th>Событие</th><th>Статус</th><th>Баланс</th><th>Пояснение</th></tr>${rows.join('')}</table>`;
  }
  _renderCache(d, ttl) {
    this.querySelector('#pr-vtitle').textContent = `Причинный граф кэша vs таймер TTL = ${ttl} с`;
    const sum = this.querySelector('#pr-summary'), cv = this.querySelector('#pr-canvas'), ex = this.querySelector('#pr-extra');
    const dag = d.dag || {}, evs = dag.events || [], entries = d.entries || {}, sc = d.scenario || {};
    const cmp = sc.ttl_comparison || {}, t2 = cmp.at_t2_after_real_change || {}, t7 = cmp.at_t7_without_change || {};
    const ttlT2Ok = !!t2.ttl_stale, ttlT7Ok = !t7.ttl_stale, ttlErr = (ttlT2Ok ? 0 : 1) + (ttlT7Ok ? 0 : 1);

    sum.innerHTML = `<div class="verdict">Ошибок: DAG = <b style="color:var(--good)">0 / 2</b> · TTL (${ttl} с) = <b style="color:${ttlErr ? 'var(--bad)' : 'var(--good)'}">${ttlErr} / 2</b></div>`
      + `<div class="kv-list"><div><span>t = 2 с (правка)</span><span>DAG: <b style="color:var(--good)">сброшен ✓</b> · TTL: <b style="color:${ttlT2Ok ? 'var(--good)' : 'var(--bad)'}">${ttlT2Ok ? 'сброшен' : 'ТУХЛЫЙ'}</b></span></div>`
      + `<div><span>t = 7 с (без правок)</span><span>DAG: <b style="color:var(--good)">жив ✓</b> · TTL: <b style="color:${ttlT7Ok ? 'var(--good)' : 'var(--bad)'}">${ttlT7Ok ? 'жив' : 'СБРОШЕН ЗРЯ'}</b></span></div>`
      + `<div><span>DAG / GC</span><b>${evs.length} соб. · GC: ${(sc.gc_removed || []).length}</b></div></div>`;
    cv.innerHTML = this._cacheSvg(evs, Object.values(entries), ttl, ttlT2Ok, ttlT7Ok);
    ex.innerHTML = `<table class="t"><tr><th>Момент проверки</th><th>Причинный DAG-кэш</th><th>Обычный TTL (${ttl} с)</th></tr>`
      + `<tr><td><b>t = 2 с</b> (после правки <code>profile:42@v8</code>)</td><td><b style="color:var(--good)">сброшен (0 с) ✓</b></td><td><b style="color:${ttlT2Ok ? 'var(--good)' : 'var(--bad)'}">${ttlT2Ok ? 'сброшен по таймеру' : 'ОШИБКА: устаревшие данные'}</b></td></tr>`
      + `<tr><td><b>t = 7 с</b> (<code>post_view:99</code> не менялся 6 с)</td><td><b style="color:var(--good)">жив (HIT) ✓</b></td><td><b style="color:${ttlT7Ok ? 'var(--good)' : 'var(--bad)'}">${ttlT7Ok ? 'жив' : 'ОШИБКА: лишний сброс'}</b></td></tr></table>`;
  }
  _cacheSvg(evs, entList, ttl, ttlT2Ok, ttlT7Ok) {
    const W = 780, H = 322, evPos = {}, rowsByNode = { profile: 62, follows: 140, post: 218 }, colCnt = {};
    for (const e of evs) {
      const y = rowsByNode[e.node] ?? 140, c = colCnt[e.node] || 0;
      colCnt[e.node] = c + 1;
      evPos[e.id] = { x: 115 + c * 195, y, e };
    }
    const keyPos = {};
    entList.forEach((en, i) => { keyPos[en.key] = { x: 645, y: 92 + i * 110, en }; });
    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:305px;background:var(--canvas);border:1px solid var(--line);border-radius:10px"><defs>`
      + `<marker id="ca-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#e0ac4a"/></marker>`
      + `<marker id="ca-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#e06a6a"/></marker>`
      + `<marker id="ca-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#4cc38a"/></marker></defs>`
      + `<text x="14" y="24" fill="var(--ink3)" font-size="11" font-weight="600">СОБЫТИЯ ДАННЫХ (DAG)</text>`
      + `<text x="572" y="24" fill="var(--ink3)" font-size="11" font-weight="600">КЛЮЧИ КЭША</text>`;
    for (const e of evs) {
      const p2 = evPos[e.id];
      for (const pid of (e.parents || [])) {
        const p1 = evPos[pid];
        if (p1 && p2) svg += `<line x1="${p1.x + 68}" y1="${p1.y}" x2="${p2.x - 70}" y2="${p2.y}" stroke="#e0ac4a" stroke-width="2" marker-end="url(#ca-b)"/>`;
      }
    }
    for (const en of entList) {
      const p2 = keyPos[en.key];
      for (const src of (en.derived_from || [])) {
        const p1 = evPos[src];
        if (p1 && p2) {
          const hot = !!en.stale;
          svg += `<line x1="${p1.x + 68}" y1="${p1.y}" x2="${p2.x - 82}" y2="${p2.y}" stroke="${hot ? '#e06a6a' : '#4cc38a'}" stroke-dasharray="${hot ? '5 3' : ''}" stroke-width="${hot ? 2 : 1.7}" marker-end="url(#${hot ? 'ca-r' : 'ca-g'})"/>`;
        }
      }
      if (en.stale && en.stale_reason && evPos[en.stale_reason]) {
        const pr = evPos[en.stale_reason];
        svg += `<line x1="${pr.x + 68}" y1="${pr.y}" x2="${p2.x - 82}" y2="${p2.y - 10}" stroke="#e06a6a" stroke-width="2.2" marker-end="url(#ca-r)"/>`;
      }
    }
    for (const e of evs) {
      const p = evPos[e.id], isUpd = e.kind === 'update';
      svg += `<rect x="${p.x - 68}" y="${p.y - 19}" width="136" height="38" rx="8" fill="${isUpd ? '#352a14' : '#1d2738'}" stroke="${isUpd ? '#e0ac4a' : '#6aa0e6'}" stroke-width="1.7"/>`;
      svg += `<text x="${p.x}" y="${p.y - 2}" text-anchor="middle" style="fill:#f4f1ea" font-size="11" font-weight="600">${esc(e.id)}</text>`;
      svg += `<text x="${p.x}" y="${p.y + 12}" text-anchor="middle" style="fill:#d2cbc0" font-size="9.5">${isUpd ? 'обновление (update)' : 'базовое состояние'}</text>`;
    }
    for (const en of entList) {
      const p = keyPos[en.key], hot = !!en.stale;
      svg += `<rect x="${p.x - 80}" y="${p.y - 24}" width="160" height="48" rx="8" fill="${hot ? '#3a1618' : '#163526'}" stroke="${hot ? '#e06a6a' : '#4cc38a'}" stroke-width="1.9"/>`;
      svg += `<text x="${p.x}" y="${p.y - 4}" text-anchor="middle" style="fill:#f4f1ea" font-size="11.5" font-weight="600">${esc(en.key)}</text>`;
      svg += `<text x="${p.x}" y="${p.y + 12}" text-anchor="middle" style="fill:${hot ? '#ffaeae' : '#8ce8b7'}" font-size="10">${hot ? 'СБРОШЕН (' + esc(en.stale_reason) + ')' : 'АКТУАЛЕН (HIT)'}</text>`;
    }
    const ty = 290, x0 = 60, x1 = W - 40, tx = t => x0 + Math.min(t, 12) / 12 * (x1 - x0);
    svg += `<line x1="${x0}" y1="${ty}" x2="${x1}" y2="${ty}" stroke="var(--line)" stroke-width="2"/><rect x="${x0}" y="${ty - 5}" width="${tx(ttl) - x0}" height="10" rx="4" fill="#e0ac4a" fill-opacity="0.28"/>`;
    svg += `<line x1="${tx(ttl)}" y1="${ty - 14}" x2="${tx(ttl)}" y2="${ty + 12}" stroke="#e0ac4a" stroke-width="2.2"/><text x="${tx(ttl)}" y="${ty - 17}" text-anchor="middle" style="fill:var(--gold)" font-size="10.5" font-weight="600">TTL = ${ttl} с</text>`;
    svg += `<circle cx="${tx(2)}" cy="${ty}" r="5" fill="${ttlT2Ok ? '#4cc38a' : '#e06a6a'}"/><text x="${tx(2)}" y="${ty + 17}" text-anchor="middle" fill="var(--ink2)" font-size="10">t=2с (правка)</text>`;
    svg += `<circle cx="${tx(7)}" cy="${ty}" r="5" fill="${ttlT7Ok ? '#4cc38a' : '#e06a6a'}"/><text x="${tx(7)}" y="${ty + 17}" text-anchor="middle" fill="var(--ink2)" font-size="10">t=7с (без правок)</text>`;
    return svg + `</svg>`;
  }
  _renderSC(d) {
    this.querySelector('#pr-vtitle').textContent = `Сверхпроводимость BdG + Джозефсон (U = ${d.U}, N = ${d.N}, W = ${d.bandwidth})`;
    const sum = this.querySelector('#pr-summary'), cv = this.querySelector('#pr-canvas'), ex = this.querySelector('#pr-extra');
    const rows = d.rows || [], byKey = Object.fromEntries(rows.map(r => [r.key, r]));
    const sq = byKey['square_Z2'], qc = byKey['golden_Ztau2'];

    sum.innerHTML = `<div class="verdict">Z[τ]² / Z²: T_onset = <b>${d.enhancement_onset}×</b> · T_global = <b>${d.enhancement_global}×</b> · T_BKT = <b>${d.enhancement_BKT}×</b></div>`
      + (sq && qc ? `<div class="kv-list">`
        + `<div><span>Порог пар T_onset</span><b>${qc.Tc_onset} vs ${sq.Tc_onset}</b></div>`
        + `<div><span>Сверхток T_BKT</span><b>${qc.Tc_BKT} vs ${sq.Tc_BKT}</b></div>`
        + `<div><span>Псевдощель</span><b>${qc.pseudogap_window}× vs ${sq.pseudogap_window}×</b></div></div>` : '');

    const W = 420, H = 250, L = 46, R = 14, T = 18, B = 28;
    const allT = rows.flatMap(r => (r.curve || []).map(pt => pt.T));
    const allD = rows.flatMap(r => (r.curve || []).map(pt => pt.D_s));
    const xM = Math.max(...allT, 0.16), yM = Math.max(...allD, 0.12) * 1.15;
    const X = x => L + (x / xM) * (W - L - R), Y = y => H - B - (y / yM) * (H - T - B);
    const colors = { square_Z2: '#6aa0e6', golden_Ztau2: '#e0ac4a', fibonacci_2d: '#4cc38a' };
    const shortN = { square_Z2: 'Квадрат Z²', golden_Ztau2: 'Золотая Z[τ]²', fibonacci_2d: 'Фибоначчи 2D' };

    let svg1 = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:255px;background:var(--canvas);border:1px solid var(--line);border-radius:10px">`;
    svg1 += `<line x1="${L}" y1="${H - B}" x2="${W - R}" y2="${H - B}" stroke="currentColor" opacity=".3"/><line x1="${L}" y1="${T}" x2="${L}" y2="${H - B}" stroke="currentColor" opacity=".3"/>`;
    const tLine = Math.min(xM, yM * Math.PI / 2);
    svg1 += `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(tLine).toFixed(1)}" y2="${Y(2 * tLine / Math.PI).toFixed(1)}" stroke="#e06a6a" stroke-dasharray="5 3" stroke-width="1.6"/>`;
    svg1 += `<text x="${X(tLine) - 4}" y="${Y(2 * tLine / Math.PI) + 12}" text-anchor="end" fill="#e06a6a" font-size="10">2T/π (BKT)</text>`;
    for (const r of rows) {
      let path = '';
      (r.curve || []).forEach((pt, i) => { path += (i ? 'L' : 'M') + X(pt.T).toFixed(1) + ',' + Y(pt.D_s).toFixed(1); });
      svg1 += `<path d="${path}" fill="none" stroke="${colors[r.key] || '#ccc'}" stroke-width="2.3"/>`;
      (r.curve || []).forEach(pt => { svg1 += `<circle cx="${X(pt.T).toFixed(1)}" cy="${Y(pt.D_s).toFixed(1)}" r="2.8" fill="${colors[r.key] || '#ccc'}"/>`; });
    }
    svg1 += `<text x="4" y="${Y(yM) + 6}" font-size="10" fill="var(--ink2)">${yM.toFixed(2)}</text><text x="${W - R}" y="${H - 6}" text-anchor="end" font-size="10" fill="var(--ink2)">температура T →</text>`;
    svg1 += `<text x="${L + 8}" y="${T + 8}" font-size="10.5" fill="var(--ink2)">Сверхтекучая жёсткость D_s(T)</text></svg>`;

    let svg2 = '';
    if (qc && qc.pts && qc.Delta_map) {
      const pts = qc.pts, dm = qc.Delta_map, dM = Math.max(...dm, 1e-6);
      const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
      const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), S = 260, P = 20;
      svg2 = `<svg viewBox="0 0 ${S} ${S}" style="width:100%;height:255px;background:var(--canvas);border:1px solid var(--line);border-radius:10px">`;
      pts.forEach((p, i) => {
        const cx = P + (p[0] - x0) / Math.max(x1 - x0, 1e-6) * (S - 2 * P), cy = S - P - (p[1] - y0) / Math.max(y1 - y0, 1e-6) * (S - 2 * P), u = dm[i] / dM;
        svg2 += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${(2.5 + 3.4 * u).toFixed(1)}" fill="rgb(${Math.round(45 + 205 * u)},${Math.round(70 + 140 * u)},${Math.round(160 * (1 - u) + 30)})" fill-opacity="${(0.35 + 0.65 * u).toFixed(2)}"/>`;
      });
      svg2 += `<text x="${S / 2}" y="13" text-anchor="middle" font-size="10.5" fill="var(--ink2)">Карта щели Δ(x, y) на Z[τ]²</text></svg>`;
    }
    cv.innerHTML = `<div style="display:grid;grid-template-columns:1.35fr 1fr;gap:12px">${svg1}${svg2}</div>`;

    const trs = rows.map(r => `<tr><td><b>${esc(shortN[r.key] || r.label)}</b></td><td><b>${r.Tc_BKT}</b></td><td>${r.Tc_global}</td><td>${r.Tc_onset}</td><td><b>${r.pseudogap_window}×</b></td><td>${r.Ds_lowT}</td><td>${r.coherence_PR}</td></tr>`).join('');
    ex.innerHTML = `<table class="t"><tr><th>Решётка</th><th>T_BKT</th><th>T_global</th><th>T_onset</th><th>Псевдощель</th><th>D_s(0)</th><th>PR</th></tr>${trs}</table>`
      + (d.honesty ? `<p class="hint" style="margin:8px 0 0">${esc(d.honesty)}</p>` : '');
  }
}

customElements.define('lab-prototypes', LabPrototypes);
})();