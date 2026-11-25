/* ОБЩИЙ 3D-РЕНДЕР ОБЪЁМОВ (three.js, WebGL) — один на пульт и классик (уборка J: прежние дубль V3/renderV3 и Show3D сведены сюда).
   Воксельные кадры (uint8, base64 или массив), порог яркости, маркеры (статические или покадровые markersAt), плотный каркас solid, плоский режим nz<=2.
   Хост передаёт root (shadowRoot или document) и карту id элементов управления. Палитра и геометрия — прежние, побитово. */
(function () {
  const PAL = [[0.25, 0.15, 0.55], [0.55, 0.35, 0.85], [0.95, 0.70, 0.25], [1, 1, 0.92]];
  function b64u8(s) { const b = atob(s), a = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) a[i] = b.charCodeAt(i); return a; }
  function u8(f) { return typeof f === 'string' ? b64u8(f) : f; }
  // чистое преобразование кадра в точки+цвета (порог thr): вынесено для сверки node
  function framePoints(a, shape, thr) {
    const [nx, ny, nz] = shape, c = [nx / 2, ny / 2, nz / 2], pos = [], col = [];
    for (let x = 0; x < nx; x++) for (let y = 0; y < ny; y++) for (let z = 0; z < nz; z++) {
      const q = a[(x * ny + y) * nz + z]; if (q < thr) continue;
      pos.push(x - c[0] + 0.5, y - c[1] + 0.5, z - c[2] + 0.5);
      const t = Math.min(2.999, q / 255 * 3), i = Math.floor(t), fr = t - i;
      for (let j = 0; j < 3; j++) col.push(PAL[i][j] + (PAL[i + 1][j] - PAL[i][j]) * fr);
    }
    return { pos, col, c };
  }
  function solidPoints(s, shape) {
    const a = u8(s), [nx, ny, nz] = shape, c = [nx / 2, ny / 2, nz / 2], pos = [];
    for (let x = 0; x < nx; x++) for (let y = 0; y < ny; y++) for (let z = 0; z < nz; z++) if (a[(x * ny + y) * nz + z] > 127) pos.push(x - c[0] + 0.5, y - c[1] + 0.5, z - c[2] + 0.5);
    return pos;
  }
  let THREE_PROMISE = null;
  function loadScript(src) { return new Promise((ok, no) => { const e = document.createElement('script'); e.src = src; e.onload = ok; e.onerror = no; document.head.appendChild(e); }); }
  function three() {
    if (window.THREE && window.THREE.OrbitControls) return Promise.resolve(window.THREE);
    if (!THREE_PROMISE) THREE_PROMISE = loadScript('https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js')
      .then(() => loadScript('https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js')).then(() => window.THREE);
    return THREE_PROMISE;
  }
  class Vol3 {
    // ids: {box, sel, frame, thr, play, lab, note} — id элементов внутри root
    constructor(root, ids) { this.root = root; this.ids = ids || {}; this.data = []; this.vol = null; this.k = 0; this.timer = null; this.pts = null; this.marks = []; this.mk = []; this.rend = null; this.flat = false; }
    el(k) { return this.root.getElementById(this.ids[k] || k); }
    async set(vols) {
      let T; try { T = await three(); } catch (e) { const b = this.el('box'); if (b) b.innerHTML = '<div class="empty">Не удалось загрузить three.js (нужен интернет) — 3D недоступен.</div>'; return; }
      this.data = vols || [];
      const sel = this.el('sel'); if (sel) { sel.innerHTML = this.data.map((v, i) => `<option value="${i}">${v.title}</option>`).join(''); sel.hidden = this.data.length < 2; sel.onchange = () => this.show(+sel.value); }
      if (!this.rend) {
        const box = this.el('box'); box.innerHTML = ''; this.rend = new T.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true }); this.rend.setPixelRatio(Math.min(2, window.devicePixelRatio || 1)); box.appendChild(this.rend.domElement);
        this.sc = new T.Scene(); this.cam = new T.PerspectiveCamera(40, 1, 0.1, 5000); this.ctl = new T.OrbitControls(this.cam, this.rend.domElement); this.ctl.enableDamping = true;
        const loop = () => { requestAnimationFrame(loop); if (!box.clientWidth) return; this.ctl.update(); const w = box.clientWidth, h = box.clientHeight; if (this.rend.domElement.width !== Math.round(w * this.rend.getPixelRatio())) { this.rend.setSize(w, h, false); this.cam.aspect = w / h; this.cam.updateProjectionMatrix(); } this.rend.render(this.sc, this.cam); }; loop();
        const fr = this.el('frame'), thr = this.el('thr'), play = this.el('play');
        if (fr) fr.oninput = () => this.frame(+fr.value);
        if (thr) thr.oninput = () => this.frame(this.k);
        if (play) play.onclick = () => { if (this.timer) return this.stop(); play.textContent = '❚❚'; this.timer = setInterval(() => { const n = this.vol.frames.length; this.frame((this.k + 1) % n); if (fr) fr.value = this.k; }, 350); };
      }
      if (this.data.length) this.show(0);
    }
    stop() { if (this.timer) clearInterval(this.timer); this.timer = null; const p = this.el('play'); if (p) p.textContent = '▶'; }
    show(i) {
      const T = window.THREE, v = this.data[i]; if (!v) return; this.vol = v; this.stop();
      this.marks.forEach(m => this.sc.remove(m)); this.marks = [];
      if (this.solid) { this.sc.remove(this.solid); this.solid = null; }
      const [nx, ny, nz] = v.shape, R = Math.max(nx, ny, nz); this.c = [nx / 2, ny / 2, nz / 2]; this.flat = nz <= 2;
      if (this.flat) { this.cam.up.set(0, 1, 0); this.cam.position.set(0, 0, R * 1.25); } else this.cam.position.set(R * 0.75, R * 0.55, R * 0.95);
      this.ctl.target.set(0, 0, 0); this.cam.lookAt(0, 0, 0);
      if (v.solid) { const pos = solidPoints(v.solid, v.shape); const g = new T.BufferGeometry(); g.setAttribute('position', new T.Float32BufferAttribute(pos, 3)); this.solid = new T.Points(g, new T.PointsMaterial({ size: 0.9, color: 0x5a6270, transparent: true, opacity: 0.35 })); this.sc.add(this.solid); }
      const ax = new T.AxesHelper(R * 0.25); ax.position.set(-this.c[0], -this.c[1], -this.c[2]); this.sc.add(ax); this.marks.push(ax);
      const thr = this.el('thr'), fr = this.el('frame'), play = this.el('play'), note = this.el('note');
      if (thr) thr.value = v.thr != null ? v.thr : 45;
      if (fr) { fr.max = v.frames.length - 1; fr.value = 0; fr.hidden = v.frames.length < 2; fr.style.display = v.frames.length > 1 ? '' : 'none'; }
      if (play) { play.hidden = v.frames.length < 2; play.style.display = v.frames.length > 1 ? '' : 'none'; }
      if (note) { const lg = (v.markers || []).filter(m => m.label).map(m => `<span style="color:${m.c || '#fff'}">●</span> ${m.label}`).join(' · '); note.innerHTML = (v.note || '') + (v.step ? ` Воксель — ${(+v.step).toFixed(2)} ā.` : '') + ' Оси: x — красная, y — зелёная, z — синяя. Мышь — повернуть, колесо — приблизить.' + (lg ? '<br>' + lg : ''); }
      this.frame(0);
    }
    frame(k) {
      const T = window.THREE, v = this.vol; if (!v) return; this.k = k;
      const a = u8(v.frames[k]), thrEl = this.el('thr'), thr = thrEl ? +thrEl.value : (v.thr != null ? v.thr : 45);
      const { pos, col } = framePoints(a, v.shape, thr);
      if (this.pts) { this.sc.remove(this.pts); this.pts.geometry.dispose(); }
      const g = new T.BufferGeometry(); g.setAttribute('position', new T.Float32BufferAttribute(pos, 3)); g.setAttribute('color', new T.Float32BufferAttribute(col, 3));
      this.pts = new T.Points(g, new T.PointsMaterial({ size: this.flat ? 1.0 : 0.75, vertexColors: true, transparent: true, opacity: this.flat ? 0.95 : 0.6, depthWrite: false })); this.sc.add(this.pts);
      (this.mk || []).forEach(m => this.sc.remove(m)); this.mk = [];
      const ms = v.markersAt ? v.markersAt(k) : (v.markers || []);
      for (const m of ms) { const s = new T.Mesh(new T.SphereGeometry(m.r || 0.6, 16, 12), new T.MeshBasicMaterial({ color: m.c || '#ffffff' })); s.position.set(m.p[0] - this.c[0] + 0.5, m.p[1] - this.c[1] + 0.5, m.p[2] - this.c[2] + 0.5); this.sc.add(s); this.mk.push(s); }
      const lab = this.el('lab'); if (lab) lab.textContent = (v.labels && v.labels[k]) || (v.frames.length > 1 ? `кадр ${k + 1} из ${v.frames.length}` : '');
    }
  }
  window.Vol3 = Vol3; window.Vol3._framePoints = framePoints; window.Vol3._solidPoints = solidPoints; window.Vol3._b64u8 = b64u8;
})();
