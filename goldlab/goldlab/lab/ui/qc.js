/* Нативная вкладка «Квантовый ПК 10D» (<lab-qc>) — визуализация 10D ромб-DAG и живой запуск задач. */
(function () {
async function qcApi(p, body) {
  if (typeof window.api === 'function') return window.api(p, body);
  const r = await fetch(p, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {});
  const j = await r.json();
  if (j && j.error) throw new Error(j.error);
  return j;
}
class LabQC extends HTMLElement {
  connectedCallback() {
    if (this._init) return;
    this._init = true;
    this.innerHTML = `
      <div style="display:grid;grid-template-columns:390px 1fr;gap:16px;align-items:start">
        <div class="side">
          <div class="hero-card">
            <div class="hero-title"><h3>⚛ Квантовый компьютер 10D</h3><span class="badge" id="qc-st">Z[τ]¹⁰ · ρ*=τ⁻³</span></div>
            <p class="hint" style="margin:0 0 8px">У каждой задачи ниже указан честный уровень кристалла: <b>💎 100% 10D DAG</b> (0 statevector) · <b>🔷 10D DAG-гейты</b> · <b>🟡 гибрид GPU/CPU</b> · <b>⚪ классический симулятор</b>.</p>
            <div class="show-grid" id="qc-presets">
              <button class="show-btn on" data-task="wave_mesh" style="grid-column:span 3;flex-direction:row;align-items:center;justify-content:center;gap:8px;border-color:var(--gold)"><span class="ic">💎</span><span class="tt">100% 10D Кристалл-волновод (0 statevector): M = 4..128 рельсов Z[τ]¹⁰ — DFT, Haar, Гровер, Шор</span></button>
              <button class="show-btn" data-task="vqe_h2"><span class="ic">🔷</span><span class="tt">VQE H₂</span><span class="dd">10D DAG-гейты</span></button>
              <button class="show-btn" data-task="qaoa"><span class="ic">🔷</span><span class="tt">QAOA Cut</span><span class="dd">10D DAG-гейты</span></button>
              <button class="show-btn" data-task="teleport"><span class="ic">🔷</span><span class="tt">Телепорт</span><span class="dd">10D DAG-арбитр</span></button>
              <button class="show-btn" data-task="ising"><span class="ic">🔷</span><span class="tt">Изинг 1D</span><span class="dd">10D DAG-гейты</span></button>
              <button class="show-btn" data-task="bb84"><span class="ic">🔷</span><span class="tt">BB84 QKD</span><span class="dd">10D H/X фотоны</span></button>
              <button class="show-btn" data-task="qpe"><span class="ic">🔷</span><span class="tt">QPE Фаза</span><span class="dd">10D QFT† + оракул</span></button>
              <button class="show-btn" data-task="grover"><span class="ic">🟡</span><span class="tt">Гровер Nq</span><span class="dd">n=3 DAG / GPU</span></button>
              <button class="show-btn" data-task="shor"><span class="ic">🟡</span><span class="tt">Шор N</span><span class="dd">гибрид y=1 GPU</span></button>
              <button class="show-btn" data-task="scale"><span class="ic">⚪</span><span class="tt">Clifford</span><span class="dd">симулятор RAM</span></button>
            </div>
            <div class="row" style="margin-top:8px"><button class="b go" id="qc-run" style="flex:1">▶ Запустить задачу на 10D кристалле</button></div>
          </div>

          <div class="card" id="qc-params">
            <h3 id="qc-ptitle">Параметры задачи и кубитов</h3>
            <div id="qc-pbody"></div>
          </div>

          <div class="card">
            <h3>Железо и автолимит кубитов (GPU / CPU)</h3>
            <div id="qc-hw" class="hint">Определяю VRAM / RAM…</div>
          </div>

          <div class="card">
            <h3>Паспорт 10D кристаллической ячейки</h3>
            <div id="qc-meta" class="hint">Загрузка топологии Z[τ]¹⁰…</div>
          </div>

          <div class="card">
            <h3>QEC [[5, 1, 3]] — подавление шума считывания</h3>
            <div class="row"><span class="hint">p_data</span><input type="number" id="qc-pd" value="0.001" step="0.0005" style="width:76px"><span class="hint">p_readout</span><input type="number" id="qc-pr" value="0.001" step="0.0005" style="width:76px"><button class="b" id="qc-qec-go">Посчитать</button></div>
            <div id="qc-qec-out" class="hint" style="margin-top:6px">Нажми «Посчитать» — сравнит 1 / 3 / 5 повторов синдрома.</div>
          </div>
        </div>

        <div style="display:flex;flex-direction:column;gap:14px">
          <div class="card">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">
              <h3 style="margin:0">Живой 10D причинный ромб-DAG (Z[τ]¹⁰, рельсы x = −1, 0, +τ)</h3>
              <span class="badge" id="qc-stats">DAG-прогонов: 0</span>
            </div>
            <svg id="qc-dag" viewBox="0 0 760 220" style="width:100%;height:220px;background:var(--canvas);border:1px solid var(--line);border-radius:10px;margin-top:8px"></svg>
          </div>

          <div class="card">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">
              <h3 style="margin:0" id="qc-rtitle">Результат вычисления</h3>
              <span class="badge" id="qc-rbadge">готов</span>
            </div>
            <div id="qc-honesty" class="verdict" style="margin-top:8px;font-size:12px;border-left:3px solid var(--gold);padding-left:10px"></div>
            <div id="qc-verdict" class="verdict" style="margin-top:6px">Выбери задачу слева и нажми «Запустить» — она прогонится с честной маркировкой роли 10D кристалла.</div>
            <svg id="qc-chart" viewBox="0 0 760 250" style="width:100%;height:250px;background:var(--canvas);border:1px solid var(--line);border-radius:10px;margin-top:8px"></svg>
            <div id="qc-table" style="margin-top:10px"></div>
          </div>
        </div>
      </div>`;

    this.task = 'wave_mesh';
    this.querySelectorAll('#qc-presets .show-btn').forEach(btn => {
      btn.onclick = () => {
        this.querySelectorAll('#qc-presets .show-btn').forEach(b => b.classList.toggle('on', b === btn));
        this.task = btn.dataset.task;
        this._renderParams();
        this._run();
      };
    });
    this.querySelector('#qc-run').onclick = () => this._run();
    this.querySelector('#qc-qec-go').onclick = () => this._runQec();
    this._renderParams();
    this._loadInfo();
  }


  _fmtMem(b) {
    return b >= 1024**3 ? (b/1024**3).toFixed(2)+' ГБ' : (b >= 1024**2 ? (b/1024**2).toFixed(1)+' МБ' : (b/1024).toFixed(0)+' КБ');
  }

  _renderParams() {
    const pb = this.querySelector('#qc-pbody');
    const hw = (this.info && this.info.hardware) || {
      active_backend: 'cpu', max_shor_counting_qubits: 19, max_shor_N: 1000000,
      max_clifford_qubits: 50000, grover_max_qubits: 16, ram_avail_gb: 16
    };
    if (this.task === 'shor') {
      const maxT = hw.max_shor_counting_qubits, defT = Math.min(maxT, hw.active_backend === 'gpu' ? 26 : 17);
      pb.innerHTML = `
        <label class="sl">Счётные кубиты t (Q=2ᵗ) <span class="val" id="qc-tv">${defT}</span><input type="range" id="qc-t" min="4" max="${maxT}" step="1" value="${defT}"></label>
        <div id="qc-t-info" class="verdict" style="font-size:11.5px;margin:4px 0 8px"></div>
        <div class="row"><span class="hint">N:</span><input type="number" id="qc-N" value="988027" min="4" max="${hw.max_shor_N}" style="width:114px"><span class="hint">a:</span><input type="number" id="qc-a" placeholder="авто" min="2" style="width:62px"><label class="hint" style="margin-left:auto"><input type="checkbox" id="qc-tauto" checked> авто t</label></div>
        <div class="qchips" id="qc-shor-chips" style="margin-top:6px">
          <button class="b" data-n="15" data-t="4">15</button>
          <button class="b" data-n="143" data-t="10">143</button>
          <button class="b" data-n="64507" data-t="18">64 507</button>
          <button class="b" data-n="988027" data-t="22">988 027</button>
          <button class="b" data-n="10017221" data-t="26">10 017 221</button>
          <button class="b" data-n="99400891" data-t="26">99 400 891</button>
          <button class="b" data-n="999634589" data-t="28">999 634 589</button>
        </div>
        <p class="hint" style="margin:6px 0 0">Схема QFT† универсальна (не переписывается под N): слайдер t задаёт память 8·2ᵗ и макс. N.</p>`;
      const updT = () => {
        const t = Number(pb.querySelector('#qc-t').value), maxN = Math.min(2000000000, Math.pow(2, Math.min(31, t + 2)));
        pb.querySelector('#qc-tv').textContent = t;
        pb.querySelector('#qc-t-info').textContent = `Q=2^${t} (${Math.pow(2,t).toLocaleString()}) · ${this._fmtMem(Math.pow(2,t)*(t>=16?8:16))} (${hw.active_backend.toUpperCase()}) → N ≤ ${maxN.toLocaleString()}`;
      };
      pb.querySelector('#qc-t').oninput = () => { pb.querySelector('#qc-tauto').checked = false; updT(); };
      updT();
      pb.querySelectorAll('#qc-shor-chips button').forEach(btn => {
        btn.onclick = () => {
          pb.querySelector('#qc-N').value = btn.dataset.n; pb.querySelector('#qc-a').value = '';
          if (Number(btn.dataset.t) <= maxT) { pb.querySelector('#qc-t').value = btn.dataset.t; pb.querySelector('#qc-tauto').checked = false; updT(); }
          else pb.querySelector('#qc-tauto').checked = true;
          this._run();
        };
      });
    } else if (this.task === 'vqe_h2') {
      pb.innerHTML = `<p class="hint" style="margin:0">VQE (2 куб., анзац UCCSD на 10D DAG): кривая E(R) для H₂ (7 расстояний 0.45..2.25 Å).</p>`;
    } else if (this.task === 'qaoa') {
      pb.innerHTML = `<div class="row"><span class="hint">Слоёв p:</span><select id="qc-p"><option value="1">p = 1</option><option value="2" selected>p = 2</option></select></div><p class="hint" style="margin:4px 0 0">Max-Cut на 4-узловом графе с 5 рёбрами (opt = 4).</p>`;
    } else if (this.task === 'grover') {
      const maxG = hw.grover_max_qubits;
      pb.innerHTML = `<label class="sl">Кубитов n (2ⁿ сост.) <span class="val" id="qc-gnv">3</span><input type="range" id="qc-gn" min="2" max="${maxG}" step="1" value="3"></label><div id="qc-g-info" class="verdict" style="font-size:11.5px;margin:4px 0 8px"></div><div class="row"><span class="hint">Цель x:</span><input type="number" id="qc-target" value="5" min="0" style="width:94px"><span class="hint">раунды</span><input type="number" id="qc-rounds" placeholder="опт." min="0" style="width:64px"></div>`;
      const updG = () => {
        const n = Number(pb.querySelector('#qc-gn').value), Nst = Math.pow(2, n);
        pb.querySelector('#qc-gnv').textContent = n;
        pb.querySelector('#qc-g-info').textContent = `2^${n} = ${Nst.toLocaleString()} · опт. ≈ ${Math.max(1, Math.round(Math.PI/4*Math.sqrt(Nst)))} р. · ${this._fmtMem(Nst*(n>=16?8:16))}`;
        pb.querySelector('#qc-target').max = Nst - 1;
      };
      pb.querySelector('#qc-gn').oninput = updG; updG();
    } else if (this.task === 'teleport') {
      pb.innerHTML = `<label class="sl">θ <span class="val" id="qc-thv">1.15</span><input type="range" id="qc-th" min="0" max="3.14" step="0.05" value="1.15"></label><label class="sl">φ <span class="val" id="qc-phv">0.72</span><input type="range" id="qc-ph" min="0" max="6.28" step="0.05" value="0.72"></label>`;
      pb.querySelector('#qc-th').oninput = e => pb.querySelector('#qc-thv').textContent = e.target.value;
      pb.querySelector('#qc-ph').oninput = e => pb.querySelector('#qc-phv').textContent = e.target.value;
    } else if (this.task === 'scale') {
      const maxC = hw.max_clifford_qubits;
      pb.innerHTML = `<label class="sl">Кубитов N (uint64) <span class="val" id="qc-nqv">10000</span><input type="range" id="qc-nq" min="500" max="${maxC}" step="500" value="10000"></label><div id="qc-c-info" class="verdict" style="font-size:11.5px;margin:4px 0 6px"></div><p class="hint" style="margin:0">GHZ + QEC [[5,1,3]]. Лимит ${maxC.toLocaleString()} по RAM (${hw.ram_avail_gb} ГБ).</p>`;
      const updC = () => {
        const n = Number(pb.querySelector('#qc-nq').value);
        pb.querySelector('#qc-nqv').textContent = n;
        pb.querySelector('#qc-c-info').textContent = `Таблица ≈ ${this._fmtMem(0.5*n*n)} RAM · ${Math.floor(n/5).toLocaleString()} QEC · 10D: ${(3*n).toLocaleString()} рельсов`;
      };
      pb.querySelector('#qc-nq').oninput = updC; updC();
    } else if (this.task === 'bb84') {
      pb.innerHTML = `<label class="sl">Доля перехвата Евы <span class="val" id="qc-evv">0.00</span><input type="range" id="qc-eve" min="0" max="1" step="0.05" value="0"></label><label class="sl">Фотонов N <span class="val" id="qc-bv">256</span><input type="range" id="qc-bbn" min="64" max="512" step="64" value="256"></label><p class="hint" style="margin:4px 0 0">Порог безопасности BB84: QBER &lt; 11%. При перехвате Евы (eve=1) QBER прыгает до ~25% — прослушка обнаружена!</p>`;
      pb.querySelector('#qc-eve').oninput = e => pb.querySelector('#qc-evv').textContent = Number(e.target.value).toFixed(2);
      pb.querySelector('#qc-bbn').oninput = e => pb.querySelector('#qc-bv').textContent = e.target.value;
    } else if (this.task === 'ising') {
      pb.innerHTML = `<label class="sl">Спинов в цепочке <span class="val" id="qc-isnv">4</span><input type="range" id="qc-isn" min="2" max="5" step="1" value="4"></label><label class="sl">Поперечное поле h <span class="val" id="qc-ishv">0.8</span><input type="range" id="qc-ish" min="0.2" max="2.0" step="0.1" value="0.8"></label><p class="hint" style="margin:4px 0 0">Троттер-эволюция H = −JΣZᵢZᵢ₊₁ − hΣXᵢ на 10D DAG: намагниченность ⟨M_z(t)⟩ против точной диагонализации и энтропия запутанности.</p>`;
      pb.querySelector('#qc-isn').oninput = e => pb.querySelector('#qc-isnv').textContent = e.target.value;
      pb.querySelector('#qc-ish').oninput = e => pb.querySelector('#qc-ishv').textContent = e.target.value;
    } else if (this.task === 'qpe') {
      pb.innerHTML = `<label class="sl">Истинная фаза φ ∈ [0,1) <span class="val" id="qc-qpphv">0.3125</span><input type="range" id="qc-qpph" min="0.02" max="0.98" step="0.0125" value="0.3125"></label><label class="sl">Бит точности t <span class="val" id="qc-qptv">8</span><input type="range" id="qc-qpt" min="4" max="10" step="1" value="8"></label><p class="hint" style="margin:4px 0 0">Квантовая оценка фазы U|ψ⟩=e^{2πiφ}|ψ⟩ через QFT† на 10D ромб-DAG (шаг 2⁻ᵗ).</p>`;
      pb.querySelector('#qc-qpph').oninput = e => pb.querySelector('#qc-qpphv').textContent = Number(e.target.value).toFixed(4);
      pb.querySelector('#qc-qpt').oninput = e => pb.querySelector('#qc-qptv').textContent = e.target.value;
    } else if (this.task === 'wave_mesh') {
      pb.innerHTML = `
        <div class="row">
          <span class="hint">Рельсов M в Z[τ]¹⁰:</span>
          <select id="qc-wm">
            <option value="4">M = 4 (2 куб., 65 соб., ~0.04 с)</option>
            <option value="8">M = 8 (3 куб., 303 соб., Шор 15)</option>
            <option value="16" selected>M = 16 (4 куб., 1 322 соб., Шор 21, ~1 с)</option>
            <option value="32">M = 32 (5 куб., 5 132 соб., Шор 35, ~3 с)</option>
            <option value="64">M = 64 (6 куб., 21 149 соб., Шор 77, ~13 с)</option>
            <option value="128">M = 128 (7 куб., ~85 000 соб., Шор 143, ~45 с)</option>
          </select>
        </div>
        <div class="row">
          <span class="hint">Цель Гровера (0..M−1):</span><input type="number" id="qc-wt" value="11" min="0" max="127" style="width:66px">
          <span class="hint">Шор N (пусто=авто):</span><input type="number" id="qc-wsn" placeholder="авто" min="15" max="500" style="width:74px">
        </div>
        <p class="hint" style="margin:6px 0 0"><b>100% вычисление на кристалле (0 statevector):</b> топология Клементса (глубина ровно M) строится напрямую из Z[τ]¹⁰ и кэшируется — повторный запуск с новой целью/числом идёт за миллисекунды!</p>`;
      pb.querySelector('#qc-wm').onchange = () => {
        const m = Number(pb.querySelector('#qc-wm').value);
        pb.querySelector('#qc-wt').max = m - 1;
        if (Number(pb.querySelector('#qc-wt').value) >= m) pb.querySelector('#qc-wt').value = m - 1;
      };
    }
  }

  async _loadInfo() {
    try {
      const d = await qcApi('/api/qc/info');
      this.info = d;
      const hw = d.hardware;
      this.querySelector('#qc-hw').innerHTML = `
        <table class="t">
          <tr><td>Устройство</td><td><b>${hw.gpu_ok ? hw.gpu_name : 'CPU'}</b> (${hw.active_backend.toUpperCase()})</td></tr>
          <tr><td>Память</td><td>VRAM <b>${hw.vram_free_gb}/${hw.vram_total_gb} ГБ</b> · RAM <b>${hw.ram_avail_gb}/${hw.ram_total_gb} ГБ</b></td></tr>
          <tr><td>Шор QFT† (in-place)</td><td>до <b>${hw.max_shor_counting_qubits}</b> счётн. куб. → <b>N ≤ ${hw.max_shor_N.toLocaleString()}</b></td></tr>
          <tr><td>Гровер (statevec)</td><td>до <b>${hw.grover_max_qubits}</b> куб. (${Math.pow(2, hw.grover_max_qubits).toLocaleString()} сост.)</td></tr>
          <tr><td>Clifford (uint64)</td><td>до <b>${hw.max_clifford_qubits.toLocaleString()}</b> куб. (GHZ + QEC)</td></tr>
        </table>`;
      this.querySelector('#qc-meta').innerHTML = `
        <table class="t">
          <tr><td>Кристалл</td><td><b>Z[τ]¹⁰</b>, ρ* = τ⁻³ = ${d.rho.toFixed(5)} (r = ${d.window_radius})</td></tr>
          <tr><td>1Q-ячейка</td><td><b>${d.cell_events}</b> событий, <b>${d.cell_edges}</b> звеньев, миксы ${d.stage_mixes.join(' / ')}</td></tr>
          <tr><td>10D HOM-провал</td><td>P(1,1) = <b>${d.hom.P_11_coincidence.toExponential(2)}</b>, P(2,0) = 0.500</td></tr>
          <tr><td>10D Knill CSign</td><td>p = <b>${d.knill.p_succ.toFixed(6)}</b> (2/27), err = ${d.knill.csign_error.toExponential(2)}</td></tr>
          <tr><td>10D Exchange CNOT</td><td>err = <b>${d.exchange.CNOT_error.toExponential(2)}</b>, C = ${d.exchange.concurrence.toFixed(9)}</td></tr>
        </table>`;
      this._renderParams();
      this._drawDAG(d);
      this._run();
    } catch (e) {
      this.querySelector('#qc-meta').textContent = 'Ошибка загрузки: ' + e.message;
    }
  }

  _drawDAG(d) {
    const svg = this.querySelector('#qc-dag');
    const ts = d.nodes.map(n => n.t);
    const tmin = Math.min(...ts), tmax = Math.max(...ts);
    const px = t => 55 + ((t - tmin) / Math.max(1e-6, tmax - tmin)) * 650;
    const py = x => x < -0.2 ? 48 : (x > 0.2 ? 172 : 110);
    const byId = Object.fromEntries(d.nodes.map(n => [n.id, n]));
    let out = `
      <line x1="35" y1="48" x2="730" y2="48" stroke="var(--grid)" stroke-dasharray="4 4"/>
      <line x1="35" y1="110" x2="730" y2="110" stroke="var(--grid)" stroke-dasharray="2 4"/>
      <line x1="35" y1="172" x2="730" y2="172" stroke="var(--grid)" stroke-dasharray="4 4"/>
      <text x="10" y="52" fill="var(--ink3)">|0⟩ x=−1</text>
      <text x="10" y="114" fill="var(--gold)">x=0</text>
      <text x="10" y="176" fill="var(--ink3)">|1⟩ x=+τ</text>
      <text x="688" y="206" fill="var(--ink3)">время t →</text>`;
    for (const e of d.edges) {
      const a = byId[e.a], b = byId[e.b];
      out += `<line x1="${px(a.t)}" y1="${py(a.x)}" x2="${px(b.t)}" y2="${py(b.x)}" stroke="var(--gold)" stroke-width="2.2" stroke-opacity="0.72"/>`;
    }
    for (const n of d.nodes) {
      const col = n.kind === 'coupler' ? 'var(--gold)' : (n.kind === 'source' ? 'var(--good)' : (n.kind === 'sink' ? 'var(--accent)' : 'var(--ink2)'));
      const r = n.kind === 'coupler' ? 10 : 7;
      out += `<circle cx="${px(n.t)}" cy="${py(n.x)}" r="${r}" fill="${col}" stroke="var(--panel)" stroke-width="2"/>`;
      out += `<text x="${px(n.t)}" y="${py(n.x) - 13}" text-anchor="middle" fill="var(--ink2)">${n.kind === 'coupler' ? '2→2' : (n.kind === 'source' ? 'in' : (n.kind === 'sink' ? 'out' : '1→1'))}</text>`;
    }
    svg.innerHTML = out;
  }


  async _run() {
    const btn = this.querySelector('#qc-run');
    const badge = this.querySelector('#qc-rbadge');
    btn.classList.add('busy');
    badge.textContent = 'считаю на 10D DAG…';
    const body = { task: this.task };
    if (this.task === 'shor') {
      body.N = Number(this.querySelector('#qc-N').value);
      const av = this.querySelector('#qc-a').value.trim();
      if (av) body.a = Number(av);
      if (!this.querySelector('#qc-tauto').checked) {
        body.t_counting = Number(this.querySelector('#qc-t').value);
      }
    }
    if (this.task === 'qaoa') body.p_layers = Number(this.querySelector('#qc-p').value);
    if (this.task === 'grover') {
      body.n_qubits = Number(this.querySelector('#qc-gn').value);
      body.target = Number(this.querySelector('#qc-target').value);
      const rv = this.querySelector('#qc-rounds').value.trim();
      if (rv) body.rounds = Number(rv);
    }
    if (this.task === 'teleport') {
      body.theta = Number(this.querySelector('#qc-th').value);
      body.phi = Number(this.querySelector('#qc-ph').value);
    }
    if (this.task === 'scale') body.n_qubits = Number(this.querySelector('#qc-nq').value);
    if (this.task === 'bb84') {
      body.eve_rate = Number(this.querySelector('#qc-eve').value);
      body.n_bits = Number(this.querySelector('#qc-bbn').value);
    }
    if (this.task === 'ising') {
      body.n_spins = Number(this.querySelector('#qc-isn').value);
      body.h_field = Number(this.querySelector('#qc-ish').value);
    }
    if (this.task === 'qpe') {
      body.phase = Number(this.querySelector('#qc-qpph').value);
      body.t_bits = Number(this.querySelector('#qc-qpt').value);
    }
    if (this.task === 'wave_mesh') {
      body.n_modes = Number(this.querySelector('#qc-wm').value);
      body.target = Number(this.querySelector('#qc-wt').value);
      const sn = this.querySelector('#qc-wsn').value.trim();
      if (sn) body.shor_N = Number(sn);
    }

    try {
      const resp = await qcApi('/api/qc/run', body);
      const st = resp.stats;
      this.querySelector('#qc-stats').textContent = `10D DAG: ${st.native_1q_dag_runs} · 2Q: ${st.native_2q_ops} · leak ≤ ${st.max_shadow_leak.toExponential(1)}`;
      badge.textContent = (resp.honesty && resp.honesty.badge) || '✓ готово';
      const hBox = this.querySelector('#qc-honesty');
      if (resp.honesty && resp.honesty.detail) {
        hBox.innerHTML = `<b>Честность реализации:</b> ${resp.honesty.badge} — ${resp.honesty.detail}`;
        hBox.style.display = '';
      } else {
        hBox.style.display = 'none';
      }
      this._renderResult(resp.task, resp.result);
    } catch (e) {
      badge.textContent = 'ошибка';
      this.querySelector('#qc-verdict').textContent = 'Ошибка: ' + e.message;
    } finally {
      btn.classList.remove('busy');
    }
  }

  async _runQec() {
    const pd = Number(this.querySelector('#qc-pd').value);
    const pr = Number(this.querySelector('#qc-pr').value);
    const out = this.querySelector('#qc-qec-out');
    out.textContent = 'Считаю 1024 Pauli-строки…';
    try {
      const r = (await qcApi('/api/qc/run', { task: 'qec', p_data: pd, p_readout: pr })).result;
      out.innerHTML = `<table class="t"><tr><th>Режим</th><th>Ошибка</th><th>На 1000</th></tr>
        <tr><td>Идеал</td><td>${r.ideal_readout.toExponential(3)}</td><td>${(r.ideal_readout*1000).toFixed(4)}</td></tr>
        <tr><td>1 замер</td><td>${r.repeats_1.toExponential(3)}</td><td>${(r.repeats_1*1000).toFixed(3)}</td></tr>
        <tr><td>3 повт.</td><td>${r.repeats_3.toExponential(3)}</td><td>${(r.repeats_3*1000).toFixed(4)}</td></tr>
        <tr><td><b>5 повт.</b></td><td><b>${r.repeats_5.toExponential(3)}</b></td><td><b>${(r.repeats_5*1000).toFixed(4)}</b></td></tr></table>`;
    } catch (e) { out.textContent = 'Ошибка: ' + e.message; }
  }

  _barChart(labels, values, highlightIdx = -1, yLabel = 'P') {
    const svg = this.querySelector('#qc-chart');
    const n = labels.length, vmax = Math.max(1e-6, ...values, 1.0);
    const padL = 46, padR = 20, padT = 22, padB = 38;
    const W = 760 - padL - padR, H = 250 - padT - padB;
    const bw = Math.min(54, W / n - 8);
    let s = `<line x1="${padL}" y1="${padT+H}" x2="${padL+W}" y2="${padT+H}" stroke="var(--line)"/>`
          + `<text x="8" y="${padT+10}" fill="var(--ink3)">${yLabel}</text>`;
    for (let i = 0; i < n; i++) {
      const x = padL + (i + 0.5) * (W / n) - bw / 2;
      const h = (values[i] / vmax) * H;
      const col = i === highlightIdx ? 'var(--gold)' : 'var(--accent)';
      s += `<rect x="${x}" y="${padT+H-h}" width="${bw}" height="${h}" rx="4" fill="${col}" fill-opacity="0.88"/>`
         + `<text x="${x+bw/2}" y="${padT+H-h-5}" text-anchor="middle" fill="var(--ink)">${values[i].toFixed(3)}</text>`
         + `<text x="${x+bw/2}" y="${padT+H+18}" text-anchor="middle" fill="var(--ink2)">${labels[i]}</text>`;
    }
    svg.innerHTML = s;
  }


  _renderResult(task, r) {
    const title = this.querySelector('#qc-rtitle');
    const verd = this.querySelector('#qc-verdict');
    const tbl = this.querySelector('#qc-table');
    if (task === 'shor') {
      title.textContent = `Алгоритм Шора: факторизация N = ${r.N}` + (r.a ? ` (a = ${r.a})` : '');
      verd.textContent = r.success
        ? `✓ ${r.N} = ${r.factors.join(' × ')} | ${r.period_r ? `период r = ${r.period_r} · ` : ''}${r.note}`
        : `✗ ${r.note}`;
      if (r.probs && r.probs.length) {
        const hi = r.peaks && r.peaks[1] ? r.peaks[1].x : (r.peaks && r.peaks[0] ? r.peaks[0].x : -1);
        this._barChart(r.probs.map((_, i) => `x=${i}`), r.probs, hi, 'P(x)');
      } else if (r.peaks && r.peaks.length) {
        const ps = [...r.peaks].sort((a, b) => a.x - b.x);
        this._barChart(ps.map(p => `${p.x}/${r.Q}`), ps.map(p => p.prob), -1, 'P(x)');
      } else {
        this.querySelector('#qc-chart').innerHTML = `<text x="380" y="130" text-anchor="middle" fill="var(--ink2)">${r.note}</text>`;
      }
      tbl.innerHTML = r.peaks && r.peaks.length
        ? `<table class="t"><tr><th>Пик x</th><th>Фаза x/${r.Q}</th><th>Непр. дробь s/r</th><th>Вероятность</th></tr>`
          + r.peaks.map(p => `<tr><td>${p.x}</td><td>${p.phase}</td><td><b>${p.frac}</b></td><td>${p.prob}</td></tr>`).join('') + `</table>`
        : `<p class="hint">${r.note}</p>`;
    } else if (task === 'vqe_h2') {
      title.textContent = 'VQE: кривая потенциальной энергии H₂';
      verd.textContent = `✓ R_eq = ${r.R_eq_angstrom} Å, E_min = ${r.E_min_Ha.toFixed(6)} Ha (${r.E_min_eV} eV), max err = ${r.max_err_Ha.toExponential(2)} Ha`;
      const svg = this.querySelector('#qc-chart'), pts = r.points;
      const rs = pts.map(p => p.R_angstrom), es = pts.map(p => p.E_vqe_Ha);
      const r0 = Math.min(...rs), r1 = Math.max(...rs), e0 = Math.min(...es) - 0.1, e1 = Math.max(...es) + 0.1;
      const px = v => 64 + ((v - r0) / (r1 - r0)) * 650, py = v => 210 - ((v - e0) / (e1 - e0)) * 180;
      let s = `<line x1="64" y1="210" x2="720" y2="210" stroke="var(--line)"/><line x1="64" y1="25" x2="64" y2="210" stroke="var(--line)"/>`
            + `<polyline fill="none" stroke="var(--gold)" stroke-width="2.5" points="${pts.map(p => `${px(p.R_angstrom)},${py(p.E_vqe_Ha)}`).join(' ')}"/>`
            + `<text x="10" y="34">E (Ha)</text><text x="665" y="236">R (Å)</text>`;
      for (const p of pts) s += `<circle cx="${px(p.R_angstrom)}" cy="${py(p.E_vqe_Ha)}" r="5" fill="var(--accent)" stroke="var(--panel)" stroke-width="1.5"/><text x="${px(p.R_angstrom)}" y="226" text-anchor="middle">${p.R_angstrom}</text>`;
      svg.innerHTML = s;
      tbl.innerHTML = `<table class="t"><tr><th>R (Å)</th><th>E_VQE (Ha)</th><th>E_exact</th><th>Ошибка</th></tr>`
        + pts.map(p => `<tr><td>${p.R_angstrom}</td><td><b>${p.E_vqe_Ha.toFixed(6)}</b></td><td>${p.E_exact_Ha.toFixed(6)}</td><td>${p.err_Ha.toExponential(2)}</td></tr>`).join('') + `</table>`;
    } else if (task === 'qaoa') {
      title.textContent = `QAOA Max-Cut (4 узла, 5 рёбер, p = ${r.p_layers})`;
      verd.textContent = `✓ Разрез ${r.best_bitstring} (cut = ${r.best_cut}/${r.opt_cut}) | ⟨cut⟩ = ${r.expected_cut} (ratio = ${r.approx_ratio}, P(opt) = ${(r.opt_probability*100).toFixed(1)}%)`;
      this._barChart(r.top_states.map(x => `${x.bits}(${x.cut})`), r.top_states.map(x => x.prob), 0, 'P(z)');
      tbl.innerHTML = `<table class="t"><tr><th>Разбиение</th><th>Разрез</th><th>P</th></tr>`
        + r.top_states.map(x => `<tr><td><b>${x.bits}</b></td><td>${x.cut}</td><td>${x.prob}</td></tr>`).join('') + `</table>`;
    } else if (task === 'grover') {
      title.textContent = `Гровер (${r.n_qubits} куб., 2^${r.n_qubits} = ${r.N_states.toLocaleString()} сост., цель x = ${r.target})`;
      verd.textContent = `✓ P(цель |${r.target_bits}⟩) за ${r.rounds} раундов (опт. ${r.opt_rounds}): ${r.history[0].p_target.toExponential(2)} → ${r.final_p_target.toFixed(6)} (${r.mem_mb} МБ)`;
      const last = r.history[r.history.length - 1].probs;
      if (last && last.length) {
        this._barChart(last.map((_, i) => `|${i.toString(2).padStart(r.n_qubits,'0')}⟩`), last, r.target, 'P(x)');
      } else {
        this._barChart(r.history.map(h => `r=${h.round}`), r.history.map(h => h.p_target), r.history.length - 1, 'P(x*)');
      }
      tbl.innerHTML = `<table class="t"><tr><th>Раунд</th><th>P(цель x=${r.target})</th></tr>`
        + r.history.map(h => `<tr><td>${h.round}</td><td><b>${h.p_target.toFixed(6)}</b></td></tr>`).join('') + `</table>`;
    } else if (task === 'teleport') {
      title.textContent = 'Телепортация с 10D DAG-арбитром feedforward';
      verd.textContent = `✓ 4 ветви доставили |ψ(θ=${r.theta}, φ=${r.phi})⟩ с min F = ${r.min_fidelity.toFixed(12)}`;
      this._barChart(r.branches.map(b => `m=${b.m0}${b.m1}(${b.correction})`), r.branches.map(b => b.fidelity), -1, 'F');
      tbl.innerHTML = `<table class="t"><tr><th>Исход</th><th>P</th><th>Корр.</th><th>Арбитр</th><th>F</th></tr>`
        + r.branches.map(b => `<tr><td>${b.m0},${b.m1}</td><td>${b.prob}</td><td><b>${b.correction}</b></td><td>${b.arbiter_events}</td><td><b>${b.fidelity.toFixed(12)}</b></td></tr>`).join('') + `</table>`;
    } else if (task === 'scale') {
      title.textContent = `Масштаб ${r.n_qubits} кубитов (Clifford + QEC [[5,1,3]])`;
      verd.textContent = `✓ GHZ-${r.n_qubits} (глубина ${r.ghz_depth}, ${r.ghz_gates} гейтов) за ${r.ghz_build_sec} с → ${r.ghz_sampled_qubits} замеров совпали (bit=${r.ghz_collapsed_bit}) | QEC: ${r.qec_errors_corrected}/${r.qec_errors_injected}`;
      this._barChart(['GHZ сборка', 'GHZ замер', 'QEC цикл', 'Итого'], [r.ghz_build_sec, r.ghz_measure_sec, r.qec_sec, r.total_sec], 3, 'сек');
      tbl.innerHTML = `<table class="t">
        <tr><td>Физических / логических [[5,1,3]]</td><td><b>${r.n_qubits}</b> / <b>${r.qec_logical_qubits}</b></td></tr>
        <tr><td>Глубина GHZ-дерева</td><td><b>${r.ghz_depth}</b> (⌈log₂ N⌉)</td></tr>
        <tr><td>Рельсов / событий на 1Q-слой 10D</td><td><b>${r.crystal_10d_rails_needed}</b> рельсов / <b>${r.crystal_10d_events_per_1q_layer}</b> событий</td></tr>
        <tr><td>Исправлено одиночных Pauli-ошибок</td><td><b>${r.qec_errors_corrected} / ${r.qec_errors_injected}</b> (100%)</td></tr></table>`;
    } else if (task === 'bb84') {
      title.textContent = `Квантовая криптография BB84 (N = ${r.n_bits}, Ева = ${Math.round(r.eve_rate*100)}%)`;
      verd.textContent = r.secure
        ? `✓ КАНАЛ БЕЗОПАСЕН: QBER = ${(r.qber*100).toFixed(2)}% (< 11%) · ключ ${r.sifted_len} бит (${r.key_preview}…)`
        : `⚠ ПЕРЕХВАТ ОБНАРУЖЕН! QBER = ${(r.qber*100).toFixed(2)}% (теор. ${(r.qber_theory*100).toFixed(1)}%) — ключ отброшен!`;
      this._barChart(['QBER (факт)', 'QBER (теор.)', 'Порог 11%', 'Перехват Евы'], [r.qber, r.qber_theory, 0.11, r.eve_rate], r.secure ? 2 : 0, 'доля');
      tbl.innerHTML = `<table class="t"><tr><th>#</th><th>Базис</th><th>Алиса</th><th>Боб</th><th>Ева</th><th>Совпал</th></tr>`
        + r.sample.map(x => `<tr><td>${x.idx}</td><td>${x.basis}</td><td>${x.alice}</td><td>${x.bob}</td><td>${x.eve?'👁':'—'}</td><td>${x.ok?'✓':'✗'}</td></tr>`).join('') + `</table>`;
    } else if (task === 'ising') {
      title.textContent = `Квантовый симулятор Изинга (${r.n_spins} спинов, h = ${r.h_field}, Троттер на 10D DAG)`;
      verd.textContent = `✓ max |⟨M_z⟩_Троттер − ⟨M_z⟩_точн.| = ${r.max_mz_err} · макс. энтропия запутанности S_vN = ${r.max_entropy_bits.toFixed(3)} бит`;
      const svg = this.querySelector('#qc-chart'), pts = r.series;
      const t1 = Math.max(...pts.map(p => p.t));
      const px = t => 54 + (t / t1) * 660, py = v => 125 - v * 92;
      let s = `<line x1="54" y1="125" x2="720" y2="125" stroke="var(--grid)" stroke-dasharray="4 4"/><line x1="54" y1="25" x2="54" y2="225" stroke="var(--line)"/>`
            + `<polyline fill="none" stroke="var(--accent)" stroke-width="2" stroke-dasharray="5 3" points="${pts.map(p=>`${px(p.t)},${py(p.mz_exact)}`).join(' ')}"/>`
            + `<polyline fill="none" stroke="var(--gold)" stroke-width="2.6" points="${pts.map(p=>`${px(p.t)},${py(p.mz_trotter)}`).join(' ')}"/>`
            + `<text x="64" y="34" fill="var(--gold)">— 10D Троттер ⟨M_z(t)⟩</text><text x="230" y="34" fill="var(--accent)">-- точное e^{-iHt}</text>`;
      for (const p of pts) s += `<circle cx="${px(p.t)}" cy="${py(p.mz_trotter)}" r="3.5" fill="var(--gold)"/>`;
      svg.innerHTML = s;
      tbl.innerHTML = `<table class="t"><tr><th>t</th><th>⟨M_z⟩ Троттер</th><th>⟨M_z⟩ точное</th><th>Энтропия S_vN (бит)</th></tr>`
        + pts.filter((_, i) => i % 2 === 0 || i === pts.length - 1).map(p => `<tr><td>${p.t}</td><td><b>${p.mz_trotter}</b></td><td>${p.mz_exact}</td><td>${p.entropy_bits}</td></tr>`).join('') + `</table>`;
    } else if (task === 'qpe') {
      title.textContent = `Квантовая оценка фазы QPE (t = ${r.t_bits} бит, Q = ${r.Q})`;
      verd.textContent = `✓ Истинная φ = ${r.true_phase} → оценка φ̂ = ${r.estimated_phase} (ошибка ${r.error.toExponential(2)}, пик P = ${r.peak_prob})`;
      const ps = [...r.peaks].sort((a, b) => a.x - b.x);
      this._barChart(ps.map(p => `${p.phase}`), ps.map(p => p.prob), ps.findIndex(p => p.x === r.best_x), 'P(φ̂)');
      tbl.innerHTML = `<table class="t"><tr><th>Индекс x</th><th>Оценка фазы x/${r.Q}</th><th>Вероятность</th></tr>`
        + r.peaks.map(p => `<tr><td>${p.x}</td><td><b>${p.phase}</b></td><td>${p.prob}</td></tr>`).join('') + `</table>`;
    } else if (task === 'wave_mesh') {
      title.textContent = `100% Кристалл-волновод Z[τ]¹⁰: M = ${r.n_modes} рельсов (${r.equiv_qubits} экв. куб., ${r.mesh_events.toLocaleString()} соб., ${r.mesh_edges.toLocaleString()} звеньев)`;
      const sw = r.shor15_wave;
      verd.textContent = `✓ БЕЗ STATEVECTOR (${r.total_sec} с): DFT_${r.n_modes} err=${r.dft_error.toExponential(2)} · Haar err=${r.haar_error.toExponential(2)} · утечка ${r.max_shadow_leak.toExponential(2)} · Гровер P(рельс ${r.grover_target})=${r.grover_final_p}` + (sw && sw.factors ? ` · Шор ${sw.N}=${sw.factors.join('×')}` : '');
      if (r.grover_probs && r.grover_probs.length) {
        this._barChart(r.grover_probs.map((_, i) => `R${i}`), r.grover_probs, r.grover_target, 'P(рельс)');
      } else {
        this._barChart(r.grover_history.map(h => `r=${h.round}`), r.grover_history.map(h => h.p_target), r.grover_history.length - 1, 'P(цель)');
      }
      tbl.innerHTML = `<table class="t">
        <tr><td>Единый 10D граф Клементса</td><td><b>${r.mesh_events.toLocaleString()}</b> событий, <b>${r.mesh_edges.toLocaleString()}</b> звеньев, <b>${r.n_2x2_blocks.toLocaleString()}</b> полярных 3-ромб блоков (глубина ${r.clements_depth})</td></tr>
        <tr><td>Точность DFT_${r.n_modes} / Haar U(${r.n_modes})</td><td><b>${r.dft_error.toExponential(2)}</b> / <b>${r.haar_error.toExponential(2)}</b> (утечка в тень: ${r.max_shadow_leak.toExponential(2)})</td></tr>
        <tr><td>Волновой Гровер (${r.grover_rounds} проходов)</td><td>P(рельс ${r.grover_target}): ${r.grover_history[0].p_target} → <b>${r.grover_final_p}</b></td></tr>
        ${sw ? `<tr><td>Волновой Шор на ${r.n_modes} рельсах</td><td><b>${sw.N} = ${sw.factors ? sw.factors.join(' × ') : '?'}</b> (a=${sw.a}, r=${sw.period_r}, утечка ${sw.leak.toExponential(1)})</td></tr>` : ''}
      </table>`;
    }
  }
}
customElements.define('lab-qc', LabQC);
})();


