/* Единая вкладка «Прототипы» (<lab-prototypes>): Арбитр DAG, Кэш DAG и Сверхпроводник Z[τ]².
   Принцип: один выбранный инструмент → его понятное описание, параметры и одна кнопка запуска. */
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
    title: 'Арбитр конкурентности на причинном DAG',
    badge: 'Прикладной прототип · Консенсус без часов',
    what: 'Решает задачу распределённых баз: два узла (A и B) одновременно списывают деньги с одного счёта без синхронных часов. Версия счёта — хеш причинного фронтира (антицепи DAG).',
    watch: 'На схеме справа: зелёные — принятые записи, жёлтый пунктир — конкурентные события (A1 ∥ B1), красная пунктирная стрелка — причина отказа проигравшему с указанием победителя.'
  },
  cache: {
    title: 'Кэш с причинной инвалидацией',
    badge: 'Прикладной прототип · Замена TTL',
    what: 'Обычный кэш по таймеру (TTL) отдаёт устаревшие данные до конца таймера. Причинный кэш хранит граф зависимостей и сбрасывает строго затронутые ключи в момент изменения.',
    watch: 'На схеме справа: красные — мгновенно сброшенные по причинному ребру ключи, зелёный — нетронутая независимая ветка. Ниже — сравнение ошибок с классическим TTL.'
  },
  sc: {
    title: 'Сверхпроводимость на квазикристалле Z[τ]²',
    badge: 'Физика материалов · BdG + Джозефсон',
    what: 'Сравнивает сверхпроводимость на квадратной решётке Z², сетке Фибоначчи и золотом квазикристалле Z[τ]² (N = 144, равная ширина зоны W = 8). Меряет локальную щель Δ и истинный сверхток D_s (переход T_BKT).',
    watch: 'Слева график сверхтекучей жёсткости D_s(T) — пересечение с красной прямой 2T/π даёт реальную T_BKT. Справа — карта щели Δ(x, y) с «куперовскими островками».'
  }
};

class LabPrototypes extends HTMLElement {
  connectedCallback() {
    if (this._init) return;
    this._init = true;
    this.mode = 'arbiter';
    this.innerHTML = `
      <div class="proto-shell">
        <aside class="side">
          <div class="card">
            <h3 style="margin:0 0 8px">Выберите прототип</h3>
            <div class="seg" id="pr-modes" style="grid-template-columns:repeat(3,1fr)">
              <button class="on" data-pm="arbiter">⚖ Арбитр DAG</button>
              <button data-pm="cache">🗂 Кэш DAG</button>
              <button data-pm="sc">🧊 Сверхпроводник</button>
            </div>
          </div>
          <div class="card" id="pr-about">
            <h3 style="margin:0 0 4px" id="pr-title"></h3>
            <span class="badge" id="pr-badge" style="margin-bottom:8px;display:inline-block"></span>
            <p class="hint" id="pr-what" style="margin:0 0 8px;line-height:1.45"></p>
            <div class="verdict" id="pr-watch" style="font-size:12px;font-weight:400;margin:0"></div>
          </div>
          <div class="card">
            <h3 style="margin:0 0 8px">Параметры запуска</h3>
            <div id="pr-params"></div>
            <div class="row" style="margin-top:10px">
              <button class="b go" id="pr-run" style="flex:1">▶ Запустить расчёт</button>
            </div>
            <div id="pr-status" class="hint" style="margin-top:6px"></div>
          </div>
          <div class="card">
            <h3 style="margin:0 0 6px">Итог последнего запуска</h3>
            <div id="pr-summary" class="hint">Нажмите «▶ Запустить расчёт» — результаты появятся здесь и на схеме справа.</div>
          </div>
        </aside>
        <div class="proto-main">
          <div class="card">
            <div class="row" style="margin:0 0 8px;justify-content:space-between">
              <h3 style="margin:0" id="pr-vtitle">Рабочая область</h3>
              <span class="badge" id="pr-vbadge">готов к запуску</span>
            </div>
            <div id="pr-canvas"></div>
            <div id="pr-extra" style="margin-top:10px"></div>
          </div>
        </div>
      </div>`;

    this.querySelectorAll('#pr-modes button').forEach(b => {
      b.onclick = () => this.setMode(b.dataset.pm, true);
    });
    this.querySelector('#pr-run').onclick = () => this.run();
    this.setMode('arbiter', false);
  }

  setMode(m, autoRun) {
    if (!META[m]) m = 'arbiter';
    this.mode = m;
    this.querySelectorAll('#pr-modes button').forEach(b => b.classList.toggle('on', b.dataset.pm === m));
    const info = META[m];
    this.querySelector('#pr-title').textContent = info.title;
    this.querySelector('#pr-badge').textContent = info.badge;
    this.querySelector('#pr-what').textContent = info.what;
    this.querySelector('#pr-watch').textContent = info.watch;
    this._renderParams();
    this.querySelector('#pr-status').textContent = '';
    this.querySelector('#pr-vbadge').textContent = 'готов к запуску';
    if (autoRun) this.run();
  }

  _renderParams() {
    const p = this.querySelector('#pr-params');
    const btn = this.querySelector('#pr-run');
    if (this.mode === 'arbiter') {
      p.innerHTML = `
        <label class="sl" style="display:block;margin-bottom:4px">Сценарий проверки</label>
        <select id="pr-arb-op" style="width:100%;padding:6px 8px">
          <option value="demo">Конфликт A1 ∥ B1 → отказ по CAS → sync (основной)</option>
          <option value="dup">Повторный запрос (идемпотентность, тест К4)</option>
          <option value="overdraft">Попытка уйти в минус (инвариант balance ≥ 0, тест К5)</option>
        </select>
        <p class="hint" style="margin:6px 0 0">Меняет проверяемое свойство: гонка двух узлов, защита от дублей или запрет отрицательного баланса.</p>`;
      btn.textContent = '▶ Запустить сценарий арбитра';
    } else if (this.mode === 'cache') {
      p.innerHTML = `
        <label class="sl">Окно обычного TTL-кэша, сек <span class="val" id="pr-ttlv">5.0</span>
          <input type="range" id="pr-ttl" min="1" max="15" step="1" value="5">
        </label>
        <p class="hint" style="margin:4px 0 0">Чем больше TTL, тем дольше обычный кэш отдаёт устаревшие данные; причинный DAG-кэш сбрасывает их за 0 с.</p>`;
      p.querySelector('#pr-ttl').oninput = e => p.querySelector('#pr-ttlv').textContent = Number(e.target.value).toFixed(1);
      btn.textContent = '▶ Прогнать сравнение DAG vs TTL';
    } else {
      p.innerHTML = `
        <label class="sl" style="display:block;margin-bottom:4px">Сила притяжения электронов U</label>
        <select id="pr-sc-u" style="width:100%;padding:6px 8px">
          <option value="1.0">U = 1.0 — слабая связь БКШ (контраст псевдощели 4.4×)</option>
          <option value="1.5" selected>U = 1.5 — средняя связь (стандартный режим)</option>
          <option value="2.2">U = 2.2 — сильная связь (большая щель Δ)</option>
        </select>
        <p class="hint" style="margin:6px 0 0">Задаёт силу спаривания в модели Хаббарда (W = 8). Расчёт BdG + твист фазы занимает ~3–6 с.</p>`;
      btn.textContent = '▶ Посчитать BdG + сверхток D_s';
    }
  }

  async run() {
    const btn = this.querySelector('#pr-run');
    const st = this.querySelector('#pr-status');
    btn.classList.add('busy'); btn.disabled = true;
    this.querySelector('#pr-vbadge').textContent = 'считаю…';
    try {
      if (this.mode === 'arbiter') {
        const op = this.querySelector('#pr-arb-op').value;
        st.textContent = 'Выполняю транзакции на причинном DAG…';
        this._renderArbiter(await protoApi('/api/proto/arbiter', { op }), op);
      } else if (this.mode === 'cache') {
        const ttl = Number(this.querySelector('#pr-ttl').value);
        st.textContent = 'Строю граф зависимостей и сравниваю с TTL…';
        this._renderCache(await protoApi('/api/proto/cache', { ttl_sec: ttl }), ttl);
      } else {
        const U = Number(this.querySelector('#pr-sc-u').value);
        st.textContent = `Решаю самосогласованный BdG + фазовый твист (U = ${U})…`;
        this._renderSC(await protoApi('/api/proto/superconductor', { U }));
      }
      st.textContent = 'Готово.';
      this.querySelector('#pr-vbadge').textContent = 'обновлено';
    } catch (e) {
      st.textContent = 'Ошибка: ' + e.message;
      this.querySelector('#pr-vbadge').textContent = 'ошибка';
    }
    btn.classList.remove('busy'); btn.disabled = false;
  }

  _renderArbiter(d, op) {
    this.querySelector('#pr-vtitle').textContent = 'Граф причинного DAG (узлы A и B)';
    const sum = this.querySelector('#pr-summary'), cv = this.querySelector('#pr-canvas'), ex = this.querySelector('#pr-extra');
    const bal = d.balances ? Object.entries(d.balances).map(([k, v]) => `${k} = ${v}`).join(', ') : '—';
    let head = `<div class="verdict">Итог: <b>${esc(bal)}</b> · фронтир <code>${esc((d.frontier_hash || '').slice(0, 14))}…</code></div>`;
    if (d.extra) head += `<p class="hint" style="margin:6px 0">Проверка (${esc(op)}): <b>${esc(d.extra.status)}</b>${d.extra.reason ? ' — ' + esc(d.extra.reason) : ''} · баланс = ${d.extra.balance}</p>`;
    sum.innerHTML = head + `<p class="hint" style="margin:6px 0">Событий в DAG: <b>${(d.events || []).length}</b> · записей в журнале: <b>${(d.log || []).length}</b></p>`;

    const evs = d.events || [], pos = {}, rows = { init: 55, A: 115, B: 205 }, cnt = { init: 0, A: 0, B: 0 };
    evs.forEach(e => {
      const k = e.node === 'A' ? 'A' : (e.node === 'B' ? 'B' : 'init');
      pos[e.id] = { x: 85 + (cnt[k]++) * 175, y: rows[k], e };
    });
    let svg = `<svg viewBox="0 0 760 270" style="width:100%;height:260px;background:var(--canvas);border:1px solid var(--line);border-radius:10px">`;
    svg += `<text x="14" y="119" fill="var(--ink2)" font-size="12">Узел A</text><text x="14" y="209" fill="var(--ink2)" font-size="12">Узел B</text>`;
    for (const e of evs) {
      const p2 = pos[e.id];
      for (const pid of (e.parents || [])) {
        const p1 = pos[pid];
        if (p1 && p2) svg += `<line x1="${p1.x + 48}" y1="${p1.y}" x2="${p2.x - 48}" y2="${p2.y}" stroke="#7c8a9e" stroke-width="1.6"/>`;
      }
    }
    const a1 = evs.find(e => e.request_id === 'A1'), b1 = evs.find(e => e.request_id === 'B1');
    if (a1 && b1 && pos[a1.id] && pos[b1.id]) {
      const pa = pos[a1.id], pb = pos[b1.id];
      svg += `<line x1="${pa.x}" y1="${pa.y + 20}" x2="${pb.x}" y2="${pb.y - 20}" stroke="#e0ac4a" stroke-dasharray="5 4" stroke-width="2"/>`;
      svg += `<text x="${(pa.x + pb.x) / 2 + 8}" y="${(pa.y + pb.y) / 2 + 4}" fill="#e0ac4a" font-size="11" font-weight="600">CONCURRENT (A1 ∥ B1)</text>`;
    }
    for (const rec of (d.log || [])) {
      if (rec.status === 'CONFLICT' && rec.conflict_with && pos[rec.conflict_with]) {
        const pw = pos[rec.conflict_with], bx = pw.x + 170, by = rows.B;
        svg += `<rect x="${bx - 56}" y="${by - 20}" width="112" height="40" rx="8" fill="#3a1618" stroke="#e06a6a" stroke-width="1.8"/>`;
        svg += `<text x="${bx}" y="${by - 3}" text-anchor="middle" fill="#ff9e9e" font-size="11" font-weight="600">${esc(rec.request_id)}: ОТКАЗ</text>`;
        svg += `<text x="${bx}" y="${by + 12}" text-anchor="middle" fill="#e0a0a0" font-size="10">CAS conflict</text>`;
        svg += `<line x1="${bx - 56}" y1="${by - 6}" x2="${pw.x + 48}" y2="${pw.y + 8}" stroke="#e06a6a" stroke-dasharray="4 3" stroke-width="1.8"/>`;
      }
    }
    for (const e of evs) {
      const p = pos[e.id];
      const fill = e.node === 'init' ? '#243044' : '#163526', stroke = e.node === 'init' ? '#6aa0e6' : '#4cc38a';
      svg += `<rect x="${p.x - 48}" y="${p.y - 19}" width="96" height="38" rx="8" fill="${fill}" stroke="${stroke}" stroke-width="1.6"/>`;
      svg += `<text x="${p.x}" y="${p.y - 2}" text-anchor="middle" fill="var(--ink)" font-size="11" font-weight="600">${esc(e.request_id || e.id)}</text>`;
      svg += `<text x="${p.x}" y="${p.y + 12}" text-anchor="middle" fill="var(--ink2)" font-size="10">bal = ${e.value}</text>`;
    }
    cv.innerHTML = svg + `</svg>`;
    const logRows = (d.log || []).map(r =>
      `<tr><td><b>${esc(r.node)}</b></td><td><code>${esc(r.request_id)}</code></td><td><b>${esc(r.status)}</b></td><td>${r.balance}</td><td class="hint">${esc(r.reason || (r.conflict_with ? 'причина: ' + r.conflict_with : 'принято'))}</td></tr>`
    ).join('');
    ex.innerHTML = `<table class="t"><tr><th>Узел</th><th>Запрос</th><th>Статус</th><th>Баланс</th><th>Пояснение</th></tr>${logRows}</table>`;
  }

  _renderCache(d, ttl) {
    this.querySelector('#pr-vtitle').textContent = 'Граф зависимостей DAG и сравнение с TTL';
    const sum = this.querySelector('#pr-summary'), cv = this.querySelector('#pr-canvas'), ex = this.querySelector('#pr-extra');
    const c = d.comparison || {};
    sum.innerHTML = `<div class="verdict">Событие <b>${esc(d.trigger_event)}</b> сбросило <b>${(d.invalidated || []).length}</b> зав. ключ(ей): <code>${esc((d.invalidated || []).join(', '))}</code></div>`
      + `<p class="hint" style="margin:6px 0">Ветка <code>${esc(d.untouched)}</code>: не тронута (0 лишних промахов).<br>Устаревших ответов (stale): DAG = <b>${c.dag_stale}</b> · TTL (${ttl} с) = <b>${c.ttl_stale}</b>.</p>`;
    const invSet = new Set(d.invalidated || []);
    let svg = `<svg viewBox="0 0 760 255" style="width:100%;height:250px;background:var(--canvas);border:1px solid var(--line);border-radius:10px">`;
    const evPos = { E1: [110, 65], E2: [280, 65], E3: [450, 65], E4: [110, 195] };
    const keyPos = { 'report:A': [635, 65], 'report:A2': [635, 130], 'report:B': [635, 195] };
    for (const [a, b] of [['E1', 'E2'], ['E2', 'E3']]) {
      const p1 = evPos[a], p2 = evPos[b];
      svg += `<line x1="${p1[0] + 40}" y1="${p1[1]}" x2="${p2[0] - 40}" y2="${p2[1]}" stroke="${b === 'E3' ? '#e0ac4a' : '#6aa0e6'}" stroke-width="${b === 'E3' ? 2.4 : 1.6}"/>`;
    }
    for (const [eid, k] of [['E2', 'report:A'], ['E2', 'report:A2'], ['E4', 'report:B']]) {
      const p1 = evPos[eid], p2 = keyPos[k], hot = invSet.has(k);
      svg += `<line x1="${p1[0] + 40}" y1="${p1[1]}" x2="${p2[0] - 62}" y2="${p2[1]}" stroke="${hot ? '#e06a6a' : '#4cc38a'}" stroke-dasharray="${hot ? '5 3' : ''}" stroke-width="${hot ? 2.2 : 1.5}"/>`;
    }
    const evLabels = { E1: 'E1: старт A', E2: 'E2: данные A', E3: 'E3: правка A ⚡', E4: 'E4: ветка B' };
    for (const [id, p] of Object.entries(evPos)) {
      const hot = id === 'E3';
      svg += `<rect x="${p[0] - 48}" y="${p[1] - 19}" width="96" height="38" rx="8" fill="${hot ? '#3c2b12' : '#1d2738'}" stroke="${hot ? '#e0ac4a' : '#6aa0e6'}" stroke-width="1.7"/>`;
      svg += `<text x="${p[0]}" y="${p[1] + 4}" text-anchor="middle" fill="var(--ink)" font-size="11">${evLabels[id]}</text>`;
    }
    for (const [k, p] of Object.entries(keyPos)) {
      const hot = invSet.has(k);
      svg += `<rect x="${p[0] - 62}" y="${p[1] - 19}" width="124" height="38" rx="8" fill="${hot ? '#3a1618' : '#163526'}" stroke="${hot ? '#e06a6a' : '#4cc38a'}" stroke-width="1.8"/>`;
      svg += `<text x="${p[0]}" y="${p[1] - 1}" text-anchor="middle" fill="var(--ink)" font-size="11" font-weight="600">${esc(k)}</text>`;
      svg += `<text x="${p[0]}" y="${p[1] + 12}" text-anchor="middle" fill="${hot ? '#ff9e9e' : '#7ee0ac'}" font-size="10">${hot ? 'СБРОШЕН (0 с)' : 'ЖИВ (HIT)'}</text>`;
    }
    cv.innerHTML = svg + `</svg>`;
    ex.innerHTML = `<table class="t">
      <tr><th>Метрика (после правки ветки A)</th><th>Причинный DAG-кэш</th><th>Обычный TTL (${ttl} с)</th></tr>
      <tr><td>Устаревшие ответы (stale reads)</td><td><b style="color:var(--ok)">${c.dag_stale}</b> (мгновенный сброс)</td><td><b style="color:var(--bad)">${c.ttl_stale}</b> (тухлые до конца TTL)</td></tr>
      <tr><td>Лишние промахи по ветке B</td><td><b style="color:var(--ok)">${c.dag_unnecessary_miss}</b></td><td>${c.ttl_unnecessary_miss}</td></tr>
    </table>`;
  }

  _renderSC(d) {
    this.querySelector('#pr-vtitle').textContent = `Сверхпроводник Z[τ]² vs Z² vs Фибоначчи (U = ${d.U}, N = ${d.N})`;
    const sum = this.querySelector('#pr-summary'), cv = this.querySelector('#pr-canvas'), ex = this.querySelector('#pr-extra');
    const rows = d.results || [], byName = Object.fromEntries(rows.map(r => [r.name, r]));
    const sq = byName['square_Z2'], qc = byName['golden_Ztau2'];
    sum.innerHTML = `<div class="verdict">${esc(d.verdict)}</div>`
      + (sq && qc ? `<p class="hint" style="margin:6px 0">На <b>Z[τ]²</b> пары рождаются при T_onset = <b>${qc.T_onset}</b> (в <b>${(qc.T_onset / Math.max(sq.T_onset, 1e-6)).toFixed(2)}×</b> выше Z²), а сверхток T_BKT = <b>${qc.T_BKT}</b> (vs ${sq.T_BKT}) — широкая псевдощель куперовских островков.</p>` : '');
    const W = 400, H = 240, L = 44, R = 14, T = 16, B = 28;
    const allT = rows.flatMap(r => r.T_grid || []), allD = rows.flatMap(r => r.Ds_curve || []);
    const xM = Math.max(...allT, 0.16), yM = Math.max(...allD, 0.12) * 1.12;
    const X = x => L + (x / xM) * (W - L - R), Y = y => H - B - (y / yM) * (H - T - B);
    const colors = { square_Z2: '#6aa0e6', golden_Ztau2: '#e0ac4a', fibonacci_2d: '#4cc38a' };
    const names = { square_Z2: 'Квадрат Z²', golden_Ztau2: 'Золотой Z[τ]²', fibonacci_2d: 'Фибоначчи 2D' };
    let svg1 = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:245px;background:var(--canvas);border:1px solid var(--line);border-radius:10px">`;
    svg1 += `<line x1="${L}" y1="${H - B}" x2="${W - R}" y2="${H - B}" stroke="currentColor" opacity=".3"/><line x1="${L}" y1="${T}" x2="${L}" y2="${H - B}" stroke="currentColor" opacity=".3"/>`;
    const tLine = Math.min(xM, yM * Math.PI / 2);
    svg1 += `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(tLine).toFixed(1)}" y2="${Y(2 * tLine / Math.PI).toFixed(1)}" stroke="#e06a6a" stroke-dasharray="5 3" stroke-width="1.6"/>`;
    svg1 += `<text x="${X(tLine) - 4}" y="${Y(2 * tLine / Math.PI) + 12}" text-anchor="end" fill="#e06a6a" font-size="10">2T/π (BKT)</text>`;
    for (const r of rows) {
      let path = '';
      (r.T_grid || []).forEach((t, i) => { path += (i ? 'L' : 'M') + X(t).toFixed(1) + ',' + Y(r.Ds_curve[i]).toFixed(1); });
      svg1 += `<path d="${path}" fill="none" stroke="${colors[r.name] || '#ccc'}" stroke-width="2.3"/>`;
    }
    svg1 += `<text x="4" y="${Y(yM) + 6}" font-size="10" fill="var(--ink2)">${yM.toFixed(2)}</text><text x="${W - R}" y="${H - 6}" text-anchor="end" font-size="10" fill="var(--ink2)">температура T →</text>`;
    let lx = L + 8;
    for (const r of rows) { svg1 += `<text x="${lx}" y="${T + 10}" fill="${colors[r.name]}" font-size="10.5" font-weight="600">● ${names[r.name] || r.name}</text>`; lx += 116; }
    svg1 += `</svg>`;
    let svg2 = '';
    if (qc && qc.pts && qc.delta_map) {
      const pts = qc.pts, dm = qc.delta_map, dM = Math.max(...dm, 1e-6);
      const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
      const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), S = 260, P = 18;
      svg2 = `<svg viewBox="0 0 ${S} ${S}" style="width:100%;height:245px;background:var(--canvas);border:1px solid var(--line);border-radius:10px">`;
      pts.forEach((p, i) => {
        const cx = P + (p[0] - x0) / Math.max(x1 - x0, 1e-6) * (S - 2 * P), cy = S - P - (p[1] - y0) / Math.max(y1 - y0, 1e-6) * (S - 2 * P), u = dm[i] / dM;
        svg2 += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${(2.6 + 3.2 * u).toFixed(1)}" fill="rgb(${Math.round(45 + 205 * u)},${Math.round(70 + 140 * u)},${Math.round(160 * (1 - u) + 30)})" fill-opacity="${(0.35 + 0.65 * u).toFixed(2)}"/>`;
      });
      svg2 += `<text x="${S / 2}" y="13" text-anchor="middle" font-size="10.5" fill="var(--ink2)">Карта щели Δ(x,y) на Z[τ]²</text></svg>`;
    }
    cv.innerHTML = `<div style="display:grid;grid-template-columns:1.35fr 1fr;gap:12px">${svg1}${svg2}</div>`;
    const trs = rows.map(r => `<tr><td><b>${esc(names[r.name] || r.name)}</b></td><td><b>${r.T_BKT}</b></td><td>${r.T_glob}</td><td>${r.T_onset}</td><td><b>${r.pseudogap_ratio}×</b></td><td>${r.Ds0}</td><td>${r.PR}</td></tr>`).join('');
    ex.innerHTML = `<table class="t"><tr><th>Решётка</th><th>T_BKT (сверхток)</th><th>T_glob</th><th>T_onset (пары)</th><th>Псевдощель</th><th>D_s(0)</th><th>PR</th></tr>${trs}</table>`
      + (d.honest_note ? `<p class="hint" style="margin:6px 0 0">${esc(d.honest_note)}</p>` : '');
  }
}

customElements.define('lab-prototypes', LabPrototypes);
})();
