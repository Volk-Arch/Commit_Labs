/* КОНСТРУКТОР + СЦЕНЫ как отдельные элементы (разборка прежнего lab-classic, §642):
   lab-ctor — Конструктор (встраивается во «Вселенную»): мир/сорта/условия/приборы/посчитать (orderworlds, Lab11/Lab31), результат-срез + 3D inline.
   lab-scenes — Сцены (отдельная топ-вкладка): готовые сцены + посчитанные (MADE) + 3D-показы опытов, Viewer + Vol3.
   Общие: Viewer (2D-срез+график), Show3D (Vol3), MADE/SCENES/SHOWS. Прежний lab-classic (второй HTML с дублями вкладок) удалён. */
(function(){
const CSS="*{box-sizing:border-box}\n:host{display:block;width:100%;margin:0;background:transparent;color:var(--fg);font:14px/1.45 var(--body);padding:0}\n.wrap{width:100%;max-width:none;margin:0;display:flex;flex-direction:column;gap:16px}\n.grid2{display:grid;grid-template-columns:340px minmax(0,1fr);gap:16px;align-items:start}\n@media (max-width:900px){.grid2{grid-template-columns:minmax(0,1fr)}}\n.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px;display:flex;flex-direction:column;gap:10px;min-width:0}\n.step{display:flex;gap:10px;align-items:baseline}\n.step i{font:700 13px var(--display);font-style:normal;color:var(--bg);background:var(--gold);border-radius:99px;width:24px;height:24px;display:inline-flex;align-items:center;justify-content:center;flex:none}\n.step h2{font:600 16px var(--display);margin:0}\n.hint{font-size:13px;color:var(--muted);margin:0}\n.opts{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px}\n.opt{border:1px solid var(--line);border-radius:10px;padding:8px 10px;cursor:pointer;background:var(--bg);text-align:left;font:inherit;color:inherit}\n.opt:hover{border-color:var(--gold)} .opt[aria-pressed=true]{border-color:var(--gold);box-shadow:inset 0 0 0 1px var(--gold)}\n.opt b{display:block;font-weight:600} .opt span{font-size:12px;color:var(--muted)}\n.items{display:flex;flex-direction:column;gap:6px}\n.item{display:grid;grid-template-columns:1fr auto;gap:4px 8px;border:1px solid var(--line);border-radius:10px;padding:8px 10px;background:var(--bg)}\n.item .nm{font-weight:600} .item .xyz{grid-column:1/-1;display:flex;flex-wrap:wrap;gap:6px;align-items:center;font-size:12px;color:var(--muted)}\n.item input{width:58px;font:13px var(--mono);background:var(--panel);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:3px 5px}\n.x{background:none;border:0;color:var(--muted);cursor:pointer;font-size:16px;line-height:1}\n.x:hover{color:var(--future)}\n.chk{display:flex;gap:8px;align-items:flex-start;font-size:14px;cursor:pointer}\n.chk input{accent-color:var(--violet);margin-top:4px} .chk small{display:block;color:var(--muted);font-size:12px}\nbutton.b{font:500 14px var(--body);background:var(--soft);color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:7px 12px;cursor:pointer}\nbutton.b:hover{border-color:var(--gold)} button.b.go{background:var(--gold);border-color:var(--gold);color:var(--bg);font-weight:600}\nbutton.b:disabled{opacity:.5;cursor:not-allowed}\ndetails{border-top:1px solid var(--line);padding-top:8px} summary{cursor:pointer;color:var(--muted);font-size:13px}\n.plan{background:var(--soft);border-radius:10px;padding:10px 12px;font-size:13px;display:flex;flex-direction:column;gap:4px}\n.status{font:13px var(--mono);color:var(--muted)} progress{width:100%;accent-color:var(--gold)}\n.viewer{display:flex;flex-direction:column;gap:10px;min-width:0}\n.viewer.blank .ctrls,.viewer.blank svg,.viewer.blank .card{display:none}\n.cv{position:relative;background:var(--panel);border:1px solid var(--line);border-radius:12px;overflow:hidden;aspect-ratio:1/1;width:100%;max-height:72vh}\n.cv canvas{width:100%;height:100%;display:block}\n.cv .lg span{background:color-mix(in srgb,var(--panel) 85%,transparent);padding:0 3px;border-radius:3px;width:fit-content}\n.cv .lg{position:absolute;left:10px;top:8px;font:12px var(--mono);color:var(--muted);display:flex;flex-direction:column;gap:2px;pointer-events:none;max-width:90%}\n.cv .empty{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:var(--muted);text-align:center;padding:24px}\n.ctrls{display:flex;flex-wrap:wrap;gap:8px;align-items:center} .ctrls input[type=range]{flex:1 1 200px;accent-color:var(--gold)}\nselect{font:14px var(--body);background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:5px 8px;max-width:100%}\nsvg.chart{width:100%;height:auto;display:block;background:var(--panel);border:1px solid var(--line);border-radius:12px}\nsvg .ax{stroke:var(--line)} svg .tk{fill:var(--muted);font:11px var(--mono)} svg .ln{fill:none;stroke:var(--gold);stroke-width:2} svg .cur{stroke:var(--violet);stroke-width:1.5;stroke-dasharray:4 3}\ndl.ro{display:grid;grid-template-columns:minmax(110px,220px) minmax(0,1fr);gap:4px 12px;margin:0;font-size:13px} dl.ro dt{color:var(--muted);overflow-wrap:anywhere} dl.ro dd{margin:0;overflow-wrap:anywhere;font-family:var(--mono)}\n.numtbl{width:100%;border-collapse:collapse;font-size:13px;table-layout:fixed} .numtbl td{padding:5px 6px;border-bottom:1px solid var(--line);vertical-align:top} .numtbl td.lbl{color:var(--muted);overflow-wrap:anywhere;word-break:break-word} .numtbl td.val{width:115px;text-align:right;font-family:var(--mono);white-space:nowrap} .numtbl .ok{color:var(--past)} .numtbl .near{color:var(--gold)} .numtbl .off{color:var(--future)}\n.list{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:6px;max-height:70vh;overflow:auto}\n.list button{width:100%;text-align:left}\ntable{border-collapse:collapse;width:100%;font-size:14px} th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}\nth{font-weight:600;color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.05em}\n.pill{font:12px var(--mono);border:1px solid var(--line);border-radius:99px;padding:1px 8px;white-space:nowrap}\n.pill.ok{color:var(--past);border-color:var(--past)} .pill.half{color:var(--gold);border-color:var(--gold)} .pill.in{color:var(--violet);border-color:var(--violet)}\n.bits{display:grid;grid-template-columns:repeat(auto-fill,minmax(112px,1fr));gap:6px;font-size:12px}\n.bits div{border:1px solid var(--line);border-radius:8px;padding:5px 7px;background:var(--bg)} .bits code{font-family:var(--mono);color:var(--violet)}\n.v3box{position:relative;background:#0B0E1A;border:1px solid var(--line);border-radius:10px;overflow:hidden;width:100%;height:min(62vh,580px);min-height:380px}\n.v3box canvas{width:100%!important;height:100%!important;display:block}\n.v3box .empty{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:#9AA0BA;text-align:center;padding:24px}\n.grp{font:600 11px var(--body);color:var(--muted);text-transform:uppercase;letter-spacing:.06em;margin:10px 0 3px}\n.list button.on{border-color:var(--gold);background:color-mix(in srgb,var(--gold) 12%,var(--panel));box-shadow:inset 3px 0 0 var(--gold)}\n.sc-hdr{display:flex;justify-content:space-between;align-items:center;gap:8px}\n.tip-btn{position:relative;display:inline-flex;align-items:center;justify-content:center;width:18px;height:18px;border-radius:50%;border:1px solid var(--line);background:var(--soft);color:var(--muted);font:700 11px var(--mono);cursor:help;flex:none}\n.tip-btn:hover,.tip-btn:focus{border-color:var(--gold);color:var(--gold);outline:none}\n.tip-pop{display:none;position:absolute;right:0;top:24px;width:270px;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 10px;font:400 12px/1.4 var(--body);color:var(--fg);box-shadow:0 8px 24px rgba(0,0,0,.22);z-index:30;text-align:left;white-space:normal}\n.tip-btn:hover .tip-pop,.tip-btn:focus .tip-pop{display:block}\n[hidden]{display:none!important}";
const api=(p,b)=>fetch(p,b?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)}:{}).then(r=>r.json());
const css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const MADE=[]; let SCENES=[], SHOWS=[];
api('/api/scenes').then(a=>{SCENES=a||[];window.dispatchEvent(new Event('scenes-changed'));}).catch(()=>{});
api('/api/shows').then(a=>{SHOWS=a||[];window.dispatchEvent(new Event('scenes-changed'));}).catch(()=>{});

// ---------- просмотр сцены (2D-срез + график прибора); onVol — показать объёмом ----------
function Viewer(host,onVol){
  host.innerHTML=`<div class="cv"><canvas></canvas><div class="lg"></div><div class="empty">Здесь появится результат: облако электрона (срез через ядра), ядра — точки.</div></div>
  <div class="ctrls"><button class="b" data-a="play">▶ Проиграть</button><button class="b" data-a="vol" hidden>Объёмом (3D)</button><input type="range" min="0" max="0" value="0" aria-label="Время"><span class="status" data-a="t"></span></div>
  <div class="ctrls"><label class="hint">прибор на графике</label><select aria-label="Прибор"></select></div><svg class="chart" viewBox="0 0 600 190" role="img" aria-label="график прибора по времени"></svg><div class="card"><dl class="ro"></dl></div>`;
  const vb=host.querySelector('[data-a=vol]');const cv=host.querySelector('canvas'),lg=host.querySelector('.lg'),em=host.querySelector('.empty'),sl=host.querySelector('input[type=range]'),pl=host.querySelector('[data-a=play]'),tt=host.querySelector('[data-a=t]'),sel=host.querySelector('select'),svg=host.querySelector('svg'),ro=host.querySelector('dl');
  let S=null,f=0,timer=null;
  function decode(s){if(s._u8)return;const bin=atob(s.frames),u=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);s._u8=u;}
  function draw(){if(!S)return;const dpr=devicePixelRatio||1,W=cv.clientWidth*dpr,H=cv.clientHeight*dpr;cv.width=W;cv.height=H;const c=cv.getContext('2d');
    const [nt,nx,ny]=S.shape,off=f*nx*ny,img=c.createImageData(nx,ny),g=css('--gold'),bg=css('--panel');const rgb=h=>{const v=parseInt(h.slice(1),16);return[v>>16&255,v>>8&255,v&255]};const G=rgb(g),Bk=rgb(bg);
    for(let a=0;a<nx;a++)for(let b=0;b<ny;b++){const v=S._u8[off+a*ny+b]/255,k=((ny-1-b)*nx+a)*4;for(let q=0;q<3;q++)img.data[k+q]=Bk[q]+(G[q]-Bk[q])*v;img.data[k+3]=255;}
    const tmp=document.createElement('canvas');tmp.width=nx;tmp.height=ny;tmp.getContext('2d').putImageData(img,0,0);c.fillStyle=bg;c.fillRect(0,0,W,H);const Q=Math.min(W,H),ox=(W-Q)/2,oy=(H-Q)/2;c.imageSmoothingEnabled=true;c.drawImage(tmp,ox,oy,Q,Q);
    c.fillStyle=css('--violet');for(const R of (S.nuclei[f]||[])){const x=((R[0]+nx/2)%nx+nx)%nx,z=((R[2]+ny/2)%ny+ny)%ny;c.beginPath();c.arc(ox+(x+.5)*Q/nx,oy+Q-(z+.5)*Q/ny,5*dpr,0,7);c.fill();}
    const au=S.a0?S.t[f]/(S.a0*S.a0):S.t[f];lg.innerHTML=`<span>${S.name}</span><span>t = ${S.a0?au.toFixed(1)+' ат. ед.':S.t[f].toFixed(0)}</span><span>${S.note||'срез через ядра: x → вправо, z → вверх'}</span>`;tt.textContent=`кадр ${f+1} из ${nt}`;chart();}
  function chart(){const k=sel.value,ys=(S.series||{})[k];svg.innerHTML='';if(!ys||!ys.length)return;const xs=S.tm,W=600,H=190,L=56,R=12,T=14,Bm=26;
    let y0=Math.min(...ys),y1=Math.max(...ys);const flat=(y1-y0)<=1e-6*Math.max(1,Math.abs(y1));if(flat){const c=(y0+y1)/2,h=Math.max(1e-3,Math.abs(c)*1e-2);y0=c-h;y1=c+h;}const dy=(y1-y0)||Math.abs(y1)||1,X=x=>L+(x-xs[0])/((xs[xs.length-1]-xs[0])||1)*(W-L-R),Y=y=>H-Bm-(y-(y0-.05*dy))/(1.1*dy)*(H-T-Bm);
    let p='';ys.forEach((y,i)=>p+=(i?'L':'M')+X(xs[i]).toFixed(1)+','+Y(y).toFixed(1));const ft=v=>Math.abs(v)>=1e3||(Math.abs(v)<1e-2&&v!==0)?v.toExponential(2):v.toFixed(3);
    svg.innerHTML=`<line class="ax" x1="${L}" y1="${H-Bm}" x2="${W-R}" y2="${H-Bm}"/><line class="ax" x1="${L}" y1="${T}" x2="${L}" y2="${H-Bm}"/><text class="tk" x="4" y="${Y(y1)+4}">${ft(y1)}</text><text class="tk" x="4" y="${Y(y0)+4}">${ft(y0)}</text><text class="tk" x="${W-R}" y="${H-6}" text-anchor="end">время →</text>${flat?`<text class="tk" x="${L+8}" y="${T+12}">не меняется: ${ys[0].toPrecision(6)} (разброс ${(Math.max(...ys)-Math.min(...ys)).toExponential(1)})</text>`:''}<path class="ln" d="${p}"/><line class="cur" x1="${X(S.t[f])}" y1="${T}" x2="${X(S.t[f])}" y2="${H-Bm}"/>`;}
  sl.oninput=()=>{f=+sl.value;draw();};sel.onchange=chart;addEventListener('resize',draw);
  pl.onclick=()=>{if(timer){clearInterval(timer);timer=null;pl.textContent='▶ Проиграть';return;}pl.textContent='❚❚ Пауза';timer=setInterval(()=>{f=(f+1)%S.shape[0];sl.value=f;draw();},90);};
  host.classList.add('blank');
  vb.onclick=()=>{if(S&&S.vol)onVol(S);};
  return {show(s){S=s;decode(s);f=0;em.hidden=true;host.classList.remove('blank');vb.hidden=!s.vol;sl.max=s.shape[0]-1;sl.value=0;sel.innerHTML=Object.keys(s.series||{}).map(k=>`<option>${k}</option>`).join('');
      const last=k=>{const v=s.series[k];return v&&v.length?v[v.length-1]:null};const fmt=v=>typeof v==='number'?(+v).toPrecision(5):JSON.stringify(v);
      ro.innerHTML=(s.about?s.about.map(l=>`<dt>·</dt><dd style="font-family:var(--body)">${l}</dd>`).join(''):'')+Object.keys(s.series||{}).map(k=>`<dt>${k}</dt><dd>${fmt(last(k))} (в конце)</dd>`).join('')+(s.check?`<dt>сверка</dt><dd style="font-family:var(--body)">${s.check}</dd>`:'')+(s.ref?`<dt>эталон</dt><dd style="font-family:var(--body)">${s.ref}</dd>`:'');draw();}};
}
// ---------- 3D (Vol3) в своем хосте; viewerId — что прятать при открытии объёма ----------
function renderSeriesSVG(series, numbers){
  let html='';
  if(numbers&&numbers.length){
    html+='<div class="card" style="margin-top:8px"><table class="numtbl">'+numbers.map(n=>{
      const v=typeof n.value==='number'?(Math.abs(n.value)>=1e3||(Math.abs(n.value)>0&&Math.abs(n.value)<1e-2)?n.value.toExponential(2):n.value.toFixed(4)):String(n.value??'—');
      const cls=n.status||'';
      const st=n.status==='ok'?'✓':(n.status==='near'?'≈':(n.status==='off'?'✗':''));
      return `<tr><td class="lbl">${n.label}</td><td class="val"><b>${v}</b>${st?` <span class="${cls}">${st}</span>`:''}</td></tr>`;
    }).join('')+'</table></div>';
  }
  const pal=['#e0ac4a','#7aa7e8','#5cc08a','#e07b6f'];
  for(const s of (series||[])){
    const lines=s.lines||[]; if(!lines.length) continue;
    const W=620,H=200,L=52,R=14,T=16,Bm=28;
    let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
    for(const l of lines) for(let i=0;i<l.x.length;i++){const x=l.x[i],y=l.y[i]; if(x==null||y==null)continue; if(x<x0)x0=x;if(x>x1)x1=x;if(y<y0)y0=y;if(y>y1)y1=y;}
    if(!Number.isFinite(x0)) continue;
    if(y0>0&&y0<0.25*y1) y0=0;
    const dy=(y1-y0)||1, dx=(x1-x0)||1;
    const X=x=>L+(x-x0)/dx*(W-L-R), Y=y=>H-Bm-(y-y0)/(dy*1.08)*(H-T-Bm);
    let svg=`<svg class="chart" viewBox="0 0 ${W} ${H}" style="margin-top:6px"><line class="ax" x1="${L}" y1="${H-Bm}" x2="${W-R}" y2="${H-Bm}"/><line class="ax" x1="${L}" y1="${T}" x2="${L}" y2="${H-Bm}"/>`;
    svg+=`<text class="tk" x="4" y="${Y(y1)+4}">${y1.toFixed(2)}</text><text class="tk" x="4" y="${Y(y0)+4}">${y0.toFixed(2)}</text><text class="tk" x="${W-R}" y="${H-6}" text-anchor="end">${s.xlabel||'x'}</text>`;
    // Светящаяся полоса-детектор экрана прямо над осью X для первой кривой (интенсивность интерференции!)
    const main=lines[0];
    if(main&&main.x.length>8&&/экран|полос|интерф/i.test(s.title||'')){
      const bw=Math.max(2,(W-L-R)/main.x.length);
      for(let i=0;i<main.x.length;i++){
        const a=Math.max(0,Math.min(1,(main.y[i]-y0)/dy));
        svg+=`<rect x="${(X(main.x[i])-bw/2).toFixed(1)}" y="${T}" width="${(bw+0.6).toFixed(1)}" height="12" fill="#e0ac4a" fill-opacity="${(a*0.92).toFixed(2)}"/>`;
      }
      svg+=`<text class="tk" x="${L+6}" y="${T+10}" style="fill:var(--fg)">детектор экрана |ψ(x)|²</text>`;
    }
    lines.forEach((l,li)=>{
      const col=pal[li%pal.length];
      if(l.style==='dots'){
        for(let i=0;i<l.x.length;i++) if(l.y[i]!=null) svg+=`<circle cx="${X(l.x[i]).toFixed(1)}" cy="${Y(l.y[i]).toFixed(1)}" r="2.6" fill="${col}"/>`;
      } else {
        let d=''; l.x.forEach((x,i)=>{if(l.y[i]!=null) d+=(d?'L':'M')+X(x).toFixed(1)+','+Y(l.y[i]).toFixed(1);});
        svg+=`<path d="${d}" fill="none" stroke="${col}" stroke-width="2.1"/>`;
      }
    });
    svg+='</svg>';
    const leg=lines.map((l,li)=>`<span style="margin-right:12px"><span style="color:${pal[li%pal.length]}">●</span> ${l.name}</span>`).join('');
    html+=`<div class="card" style="margin-top:8px"><b style="font-size:13.5px">${s.title||'Прибор'}</b><div class="hint">${leg}</div>${svg}</div>`;
  }
  return html;
}
function Show3DOf(root,$,viewerId){
  let curShow=null, curParams={}, jobId=null, pollT=null;
  const stopJob=()=>{ if(pollT){ clearInterval(pollT); pollT=null; } jobId=null; const b=$('v3re'), c=$('v3stop'); if(b){ b.disabled=false; b.textContent=(curShow&&curShow.params&&curShow.params.length)?'🔄 Пересчитать с параметрами':'🔄 Пересчитать вживую'; } if(c) c.hidden=true; };
  function renderShowParams(o){
    const box=$('v3params'); if(!box) return;
    const ps=(o&&o.params)||[];
    curParams={}; ps.forEach(p=>curParams[p.name]=p.default);
    if(!ps.length){ box.hidden=true; box.innerHTML=''; return; }
    box.hidden=false;
    const prs=o.presets||{};
    const prHtml=Object.keys(prs).length?'<div style="display:flex;gap:5px;flex-wrap:wrap;margin-bottom:8px"><span class="hint" style="align-self:center">Пресеты:</span>'+Object.keys(prs).map(k=>`<button class="b" style="font-size:12px;padding:3px 8px" data-pr="${k}">${k}</button>`).join('')+'</div>':'';
    const fHtml='<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:8px">'+ps.map(p=>{
      const v=curParams[p.name];
      const inp=p.choices
        ? `<select data-pn="${p.name}" style="width:100%;margin-top:3px">${p.choices.map(c=>`<option ${c==v?'selected':''}>${c}</option>`).join('')}</select>`
        : `<input type="number" data-pn="${p.name}" value="${v}" ${p.min!=null?`min="${p.min}"`:''} ${p.max!=null?`max="${p.max}"`:''} ${p.step!=null?`step="${p.step}"`:'step="any"'} style="width:100%;margin-top:3px">`;
      const tip=p.tip?`<div class="hint" style="font-size:11px;margin-top:2px;line-height:1.3">${p.tip}</div>`:'';
      return `<label style="display:block;font-size:12.5px;font-weight:600">${p.label}${inp}${tip}</label>`;
    }).join('')+'</div>';
    box.innerHTML=`<div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:6px"><b style="font-size:13px">Параметры живого расчёта</b><span class="hint">${o.cost||''}</span></div>${prHtml}${fHtml}`;
    box.querySelectorAll('[data-pn]').forEach(el=>el.onchange=()=>{ curParams[el.dataset.pn]=el.tagName==='SELECT'?el.value:+el.value; });
    box.querySelectorAll('[data-pr]').forEach(btn=>btn.onclick=()=>{
      const pv=prs[btn.dataset.pr]||{};
      ps.forEach(p=>{ curParams[p.name]=p.name in pv?pv[p.name]:p.default; });
      box.querySelectorAll('[data-pn]').forEach(el=>{ el.value=curParams[el.dataset.pn]; });
    });
  }
  return {v:new Vol3(root,{box:'v3',sel:'v3sel',frame:'v3f',thr:'v3thr',play:'v3play',lab:'v3lab',note:'v3note'}),
    hide(){this.v.stop();stopJob();$('v-3d').hidden=true;$(viewerId).hidden=false;},
    open(title,what){$(viewerId).hidden=true;$('v-3d').hidden=false;$('v3t').textContent=title;$('v3w').textContent=what||'';const ex=$('v3extra');if(ex)ex.innerHTML='';const st=$('v3st');if(st)st.textContent='';const bx=$('v3params');if(bx){bx.hidden=true;bx.innerHTML='';}},
    async loadRun(o, runId){
      const r=await api('/api/run/'+runId);
      o.run=runId;
      this.v.set(r.volumes||[]);
      const ex=$('v3extra'); if(ex) ex.innerHTML=renderSeriesSVG(r.series,r.numbers);
      const st=$('v3st'); if(st) st.textContent=`прогон: ${r.saved||runId}${r.seconds!=null?' · '+r.seconds+' с':''}`;
    },
    async run(o){
      stopJob(); curShow=o;
      this.open(o.title,(o.honesty?'⚑ '+o.honesty+'. ':'')+o.what);
      renderShowParams(o);
      const b=$('v3re'), c=$('v3stop');
      if(b){
        b.hidden=false; b.disabled=false; b.textContent=(o.params&&o.params.length)?'🔄 Пересчитать с параметрами':'🔄 Пересчитать вживую';
        b.onclick=async()=>{
          if(!curShow||jobId) return;
          b.disabled=true; b.textContent='⏳ Считаю…';
          if(c) c.hidden=false;
          const st=$('v3st'); if(st) st.textContent=`запускаю свежий расчёт ${curShow.id} на кристалле…`;
          const t0=Date.now();
          try{
            const res=await api('/api/run',{exp:curShow.id,params:Object.assign({},curParams)});
            if(res.error){ if(st) st.textContent='ошибка: '+res.error; stopJob(); return; }
            jobId=res.job;
            const target=curShow;
            pollT=setInterval(async()=>{
              if(!jobId) return;
              const j=await api('/api/job/'+jobId);
              const sec=Math.round((Date.now()-t0)/1000);
              if(j.status==='queued'||j.status==='running'){
                if(st) st.textContent=(j.status==='queued'?'в очереди… ':'считаю на кристалле: ')+sec+' с';
                b.textContent='⏳ '+sec+' с…';
              }else if(j.status==='done'&&j.run){
                stopJob();
                await this.loadRun(target, j.run);
                if(st) st.textContent=`✓ свежий расчёт готов за ${j.seconds} с (${j.run})`;
              }else{
                if(st) st.textContent=j.status==='cancelled'?'расчёт остановлен':'ошибка: '+(j.error||j.status);
                stopJob();
              }
            },800);
          }catch(e){ if(st) st.textContent='ошибка: '+e.message; stopJob(); }
        };
      }
      if(c){ c.hidden=true; c.onclick=()=>{ if(jobId) api('/api/cancel/'+jobId,{}); }; }
      await this.loadRun(o, o.run);
    },
    scene(s){stopJob();curShow=null;const b=$('v3re'),c=$('v3stop');if(b)b.hidden=true;if(c)c.hidden=true;
      this.open(s.name+' — объём',s.note||'');const [nt,n]=[s.vshape[0],s.vshape[1]],u8=s._v8||(s._v8=Uint8Array.from(atob(s.vol),c=>c.charCodeAt(0))),st=s.N/n;
      this.v.set([{title:'плотность электронов (каждый '+(st>1?'второй':'')+' узел)',shape:[n,n,n],frames:Array.from({length:nt},(_,k)=>u8.subarray(k*n*n*n,(k+1)*n*n*n)),thr:20,step:st,
        labels:s.t.map(t=>'t = '+(s.a0?(t/(s.a0*s.a0)).toFixed(1)+' ат. ед.':t.toFixed(0))),markersAt:k=>(s.nuclei[k]||[]).map(R=>({p:[R[0]/st+n/2-.5,R[1]/st+n/2-.5,R[2]/st+n/2-.5],r:.8,c:'#A88EFF'})),note:'Точки — узлы, где электрон есть; ядра — фиолетовые.'}]);},
    set(vols){this.v.set(vols);},stop(){this.v.stop();stopJob();}};
}
const V3HTML=`<div class="viewer" id="v-3d" hidden><h2 style="font:600 16px var(--display);margin:0" id="v3t"></h2><p class="hint" id="v3w" style="margin:0"></p>
  <div class="card" id="v3params" hidden style="padding:10px 12px"></div>
  <div id="v3" class="v3box"><div class="empty">Загрузка 3D…</div></div>
  <div class="ctrls"><select id="v3sel" aria-label="Что показать"></select><button class="b" id="v3play">▶ Проиграть</button><button class="b go" id="v3re" hidden title="Запустить свежий расчёт этого опыта прямо сейчас на GPU/CPU">🔄 Пересчитать вживую</button><button class="b" id="v3stop" hidden>✕ Стоп</button><input type="range" id="v3f" min="0" max="0" value="0" aria-label="Кадр"><span class="status" id="v3lab"></span></div>
  <div class="ctrls"><label class="hint">порог яркости</label><input type="range" id="v3thr" min="2" max="200" value="45" aria-label="Порог"><span class="status" id="v3st" style="margin-left:auto"></span></div>
  <p class="hint" id="v3note"></p><div id="v3extra"></div></div>`;

// ================= КОНСТРУКТОР (во Вселенную) =================
const CTOR_HTML=`<div class="wrap"><div class="grid2">
  <div style="display:flex;flex-direction:column;gap:12px">
    <div class="card"><div class="step"><i>1</i><h2>Мир</h2></div>
      <div class="opts" id="worlds"></div>
      <div id="gridbox"><p class="hint">Кусок среза кристалла, на котором считаются электроны. Больше — просторнее и медленнее; атом в любом куске одного размера (a₀ = 4 шага).</p>
      <div class="ctrls"><input type="range" id="grid" min="0" max="0" value="1" aria-label="Размер куска мира" style="flex:1 1 200px;accent-color:var(--gold)"><b id="gridv" style="font:600 15px var(--mono);min-width:5ch"></b></div>
      <div class="hint" id="gridh"></div></div>
      <p class="hint" id="worldh" hidden></p>
      <details><summary>Правила мира — что фиксировано</summary><div id="rules" class="hint" style="margin-top:6px"></div></details></div>
    <div class="card"><div class="step"><i>2</i><h2>Что положить</h2></div>
      <p class="hint" id="puth"></p><div class="opts" id="catalog"></div>
      <div id="compbox" hidden><p class="hint" style="margin:6px 0 4px">Готовые / собираемые составные объекты (3+1):</p><div class="opts" id="composites"></div></div>
      <div class="items" id="items"></div>
      <div id="conds" style="display:flex;flex-direction:column;gap:6px"></div>
      <details><summary>16 частиц поколения из битов</summary><div class="bits" id="gen" style="margin-top:8px"></div></details></div>
    <div class="card"><div class="step"><i>3</i><h2>Приборы</h2></div><p class="hint">Что читать из мира во время счёта. Подходящие отмечены сами.</p>
      <div id="instr" style="display:flex;flex-direction:column;gap:6px"></div></div>
    <div class="card"><div class="step"><i>4</i><h2>Посчитать</h2></div>
      <div class="opts" id="durs"></div><div class="plan" id="plan" aria-live="polite"></div>
      <div class="ctrls"><button class="b go" id="go">Посчитать</button><button class="b" id="stop" hidden>Остановить</button></div>
      <progress id="prog" max="1" value="0" hidden></progress><div class="status" id="status"></div></div>
  </div>
  <div style="min-width:0"><div class="viewer" id="v-build"></div>${V3HTML}</div>
</div></div>`;
class LabCtor extends HTMLElement{connectedCallback(){if(this._i)return;this._i=1;const root=this.attachShadow({mode:'open'});root.innerHTML='<style>'+CSS+'</style>'+CTOR_HTML;
const $=id=>root.getElementById(id);
let META=null; const ST={N:48,world:'кристалл 1+1',items:[],conds:{},instr:null,touched:false,dur:'короткое',job:null}; const ORD=()=>true;
const S3D=Show3DOf(root,$,'v-build'); const VB=Viewer($('v-build'),s=>S3D.scene(s));
function opt(host,arr,cur,on){host.innerHTML=arr.map(o=>`<button class="opt" aria-pressed="${o.name===cur}" data-n="${o.name}"><b>${o.name}</b><span>${o.what}</span></button>`).join('');host.querySelectorAll('.opt').forEach(b=>b.onclick=()=>{on(b.dataset.n);host.querySelectorAll('.opt').forEach(x=>x.setAttribute('aria-pressed',x===b));plan();});}
function names(){return ST.items.map(i=>i.name).concat(Object.keys(ST.conds).filter(k=>ST.conds[k].on));}
function suggest(){const n=names(),nh=n.filter(x=>x==='водород').length,nn=n.filter(x=>['водород','протон','ядро гелия','гелий'].includes(x)).length+2*n.filter(x=>x==='молекула H₂').length;const o=['норма'];
  if(n.includes('водород'))o.push('населённости уровней атома');if(n.includes('внешнее поле'))o.push('среднее положение электрона');if(nn>=2&&!n.includes('молекула H₂'))o.push('заселённость у второго ядра');
  if(n.includes('молекула H₂'))o.push('расстояние между ядрами','полная энергия (с отдачей)');if(nh>=2)o.push('фаза обмена спинов φ','CHSH (наибольшее)');return o;}
function drawItems(){if(ORD())return drawItemsOrd();$('items').innerHTML=ST.items.map((it,i)=>`<div class="item"><span class="nm">${it.name}</span><button class="x" data-i="${i}" aria-label="Убрать">✕</button>
  <div class="xyz">место (a₀) ${[0,1,2].map(k=>`<input type="number" step="0.5" data-i="${i}" data-k="p${k}" value="${it.pos[k]}" aria-label="координата ${'xyz'[k]}">`).join('')}</div>
  <div class="xyz">скорость (ат. ед.) ${[0,1,2].map(k=>`<input type="number" step="0.5" data-i="${i}" data-k="v${k}" value="${it.vel[k]}" aria-label="скорость ${'xyz'[k]}">`).join('')}</div></div>`).join('')||'<p class="hint">Пока пусто — нажмите на предмет выше.</p>';
  $('items').querySelectorAll('.x').forEach(b=>b.onclick=()=>{ST.items.splice(+b.dataset.i,1);changed();});
  $('items').querySelectorAll('input').forEach(e=>e.onchange=()=>{const it=ST.items[+e.dataset.i],k=e.dataset.k;(k[0]==='p'?it.pos:it.vel)[+k[1]]=+e.value;plan();});}
function drawItemsOrd(){const one=ST.world==='кристалл 1+1';const byName=n=>(META.sorts||[]).find(x=>x.name===n);const isComp=n=>(META.composites31||[]).some(x=>x.name===n);
  $('items').innerHTML=ST.items.map((it,i)=>{const s=byName(it.name),col=s&&s.colour,cp=isComp(it.name);
    const colSel=(!one&&col)?`<label style="font-size:12px">цвет <select data-i="${i}" data-k="color" style="font:12px var(--mono);background:var(--panel);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:2px 4px">${['R','G','B'].map(c=>`<option value="${c}" ${(it.color||'R')===c?'selected':''}>${c}</option>`).join('')}</select></label>`:'';
    const antiChk=(!cp&&it.name!=='γ'&&it.name!=='D')?`<label class="chk" style="font-size:13px"><input type="checkbox" data-i="${i}" data-k="anti" ${it.anti?'checked':''}> античастица</label>`:'';
    const tag=(it.anti?'анти-':'')+it.name+(col&&!one?` [${it.color||'R'}]`:'');
    return `<div class="item"><span class="nm">${tag}</span><button class="x" data-i="${i}" aria-label="Убрать">✕</button>`+
    (one?`<div class="xyz">${antiChk}</div><div class="xyz">место (событие 0…200) <input type="number" step="5" data-i="${i}" data-k="p0" value="${it.pos[0]}"> импульс <input type="number" step="0.05" data-i="${i}" data-k="v0" value="${it.vel[0]}"></div>`:
    (cp?`<div class="xyz hint">готовый составной объект на антицепи 3+1 (резольвента K⁻² / FCI)</div>`:
    `<div class="xyz">${antiChk} ${colSel}</div><div class="xyz">место ${[0,1,2].map(k=>`<input type="number" step="0.2" data-i="${i}" data-k="p${k}" value="${it.pos[k]||0}">`).join('')}</div><div class="xyz">импульс ${[0,1,2].map(k=>`<input type="number" step="0.1" data-i="${i}" data-k="v${k}" value="${it.vel[k]||0}">`).join('')}</div>`))+`</div>`;}).join('')||`<p class="hint">Пока пусто — нажмите на сорт или составной объект выше.</p>`;
  $('items').querySelectorAll('.x').forEach(b=>b.onclick=()=>{ST.items.splice(+b.dataset.i,1);changed();});
  $('items').querySelectorAll('input,select').forEach(e=>e.onchange=()=>{const it=ST.items[+e.dataset.i],k=e.dataset.k;if(k==='anti')it.anti=e.checked;else if(k==='color')it.color=e.value;else (k[0]==='p'?it.pos:it.vel)[+k[1]]=+e.value;drawItems();plan();});}
function drawCatalog(){const ord=ORD();$('gridbox').hidden=ord;$('worldh').hidden=!ord;$('instr').closest('.card').hidden=ord;
  $('worldh').textContent=(META.worlds.find(w=>w.name===ST.world)||{}).what||'';
  $('puth').textContent=!ord?'Каждая частица — из битов события (заряд считается из битов).':
    ST.world==='кристалл 1+1'?'Сорт — из битов события: заряд и цвет считаются из битов, масса — с кристалла. Одна или две частицы.':'Все 14 сортов из битов (1–3 частицы, античастица и цвет R/G/B у кварков) + готовые/собираемые составные: 3 кварка R+G+B → барион на марше Такера, 2 кварка → цветная пара, лептоны/свет/тёмная → резольвента GPU (~5–18 с).';
  if(!ord){const groups={};META.catalog.forEach(c=>(groups[c.group]=groups[c.group]||[]).push(c));
    $('catalog').innerHTML=Object.entries(groups).map(([g,a])=>a.map(c=>`<button class="opt" data-n="${c.name}" title="${c.what}"><b>${c.name}</b><span>заряд ${c.Q}${c.group==='атомы'?' · атом':''}</span></button>`).join('')).join('');
    $('catalog').querySelectorAll('.opt').forEach(b=>b.onclick=()=>{const k=ST.items.length;ST.items.push({name:b.dataset.n,pos:[k?4*k:0,0,0],vel:[0,0,0]});changed();});}
  else{const one=ST.world==='кристалл 1+1';const ss=META.sorts;const fm=v=>v>=1?v.toFixed(2)+' ГэВ':v>=1e-4?(v*1e3).toFixed(v>=1e-3?1:2)+' МэВ':v>=1e-7?(v*1e6).toFixed(0)+' кэВ':(v*1e9).toFixed(3)+' эВ';
    $('catalog').innerHTML=ss.map(c=>`<button class="opt" data-n="${c.name}" title="биты ${c.bits}, поколение ${c.gen}"><b>${c.name}</b><span>заряд ${c.Q}${c.colour?' · цвет':''} · ${fm(c.mass)}</span></button>`).join('');
    $('catalog').querySelectorAll('.opt').forEach(b=>b.onclick=()=>{const maxN=one?2:3;const compNames=(META.composites31||[]).map(x=>x.name);
      if(ST.items.some(x=>compNames.includes(x.name)))ST.items=[];
      if(ST.items.length>=maxN)ST.items.shift();
      const k=ST.items.length;const s=ss.find(x=>x.name===b.dataset.n);
      ST.items.push(one?{name:b.dataset.n,anti:false,pos:[k?130:70,0,0],vel:[k?-0.3:0.3,0,0]}:{name:b.dataset.n,anti:false,color:s&&s.colour?['R','G','B'][k%3]:undefined,pos:[0,0,0],vel:[0,0,0]});changed();});
    const cb=$('compbox'),cs=META.composites31||[];cb.hidden=one||!cs.length;
    if(!cb.hidden){$('composites').innerHTML=cs.map(c=>`<button class="opt" data-c="${c.name}" title="${c.what}"><b>${c.name}</b><span>Q = ${c.Q} · ${c.kind}</span></button>`).join('');
      $('composites').querySelectorAll('.opt').forEach(b=>b.onclick=()=>{const c=cs.find(x=>x.name===b.dataset.c);if(!c)return;
        if(c.parts){ST.items=c.parts.map(p=>({name:p.name,anti:!!p.anti,color:p.color,pos:[...p.pos],vel:[...p.vel]}));
          const ck=$('conds').querySelector('input[data-c^="цвет / сильное"]');if(ck&&!ck.checked){ck.checked=true;ck.onchange();}}
        else{ST.items=[{name:c.name,pos:[0,0,0],vel:[0,0,0]}];}
        changed();});}}
  const dl=ST.world==='кристалл 1+1'?['60 шагов (пары: сдвиг ΔK = 0.5)','120 шагов (ΔK = 1)','200 шагов (ΔK = 1.6)']:ST.world==='срез 3+1 из порядка'?['пакет: время 12','время 24','время 48']:null;
  opt($('durs'),META.durations.map((d,i)=>({name:d.name,what:dl?dl[i]:`${d.au.toFixed(0)} ат. ед. времени`})),ST.dur,n=>ST.dur=n);
  drawConds();}
function drawConds(){const list=!ORD()?META.conditions:ST.world==='кристалл 1+1'?META.cond11:META.cond31;ST.conds={};
  $('conds').innerHTML='<p class="hint" style="margin:4px 0 0">Условия опыта (ставит экспериментатор, не мир):</p>'+list.map(c=>`<label class="chk"><input type="checkbox" data-c="${c.name}"><span>${c.name}<small>${c.what}</small></span></label>${c.param?`<div class="xyz hint" data-cp="${c.name}" hidden>${c.param[1]} <input type="number" step="0.005" value="${c.param[2]}" data-cv="${c.name}" style="width:80px;font:13px var(--mono)"></div>`:''}`).join('');
  $('conds').querySelectorAll('input[data-c]').forEach(e=>e.onchange=()=>{const n=e.dataset.c;ST.conds[n]=ST.conds[n]||{F:+(($('conds').querySelector(`[data-cv="${n}"]`)||{}).value||0)};ST.conds[n].on=e.checked;const p=$('conds').querySelector(`[data-cp="${n}"]`);if(p)p.hidden=!e.checked;changed();});
  $('conds').querySelectorAll('input[data-cv]').forEach(e=>e.onchange=()=>{const n=e.dataset.cv;ST.conds[n]=ST.conds[n]||{};ST.conds[n].F=+e.value;plan();});}
function drawInstr(){if(!ST.touched)ST.instr=suggest();const row=o=>`<label class="chk"><input type="checkbox" value="${o.name}" ${ST.instr.includes(o.name)?'checked':''}><span>${o.name}<small>${o.what}${o.when?' · нужно: '+o.when:''}</small></span></label>`;
  const on=META.instruments.filter(o=>ST.instr.includes(o.name)),off=META.instruments.filter(o=>!ST.instr.includes(o.name)),open=$('instr').querySelector('details')?.open?' open':'';
  $('instr').innerHTML=on.map(row).join('')+(off.length?`<details${open}><summary>ещё приборы (${off.length})</summary><div style="display:flex;flex-direction:column;gap:6px;margin-top:6px">${off.map(row).join('')}</div></details>`:'');
  $('instr').querySelectorAll('input').forEach(e=>e.onchange=()=>{ST.touched=true;ST.instr=[...$('instr').querySelectorAll('input:checked')].map(x=>x.value);plan();});}
function changed(){drawItems();drawInstr();plan();}
function desc(){return {world:ST.world,N:ST.N,items:ST.items,conditions:Object.keys(ST.conds).filter(k=>ST.conds[k].on).map(k=>({name:k,F:ST.conds[k].F})),instruments:ST.instr,duration:ST.dur};}
const PAIRS=()=>Object.keys(ST.conds).some(k=>ST.conds[k].on&&/рождение пар|слабое V−A/.test(k));const READY=()=>ST.items.length>0||PAIRS();
let pt=null;function plan(){clearTimeout(pt);pt=setTimeout(async()=>{if(!READY()){$('plan').innerHTML='<span>Положите в мир хотя бы один предмет — здесь появится, что именно будет посчитано.</span>';$('go').disabled=true;return;}
  $('go').disabled=!!ST.job;const r=await api('/api/lab/describe',desc());const e=r.est,tm=s=>s<90?Math.max(1,Math.round(s))+' с':s<5400?Math.round(s/60)+' мин':(s/3600).toFixed(1)+' ч';
  $('plan').innerHTML='<b>Что будет посчитано</b>'+(r.lines||[r.error]).map(l=>`<span>${l}</span>`).join('')+(e?`<span><b>На этом компьютере:</b> ≈ ${tm(e.run_s)}${e.missing.length?` + один раз собрать ${e.missing.join(', ')} для ${e.N}³ ≈ ${tm(e.build_s)}`:''}; память ≈ ${e.mem<1024?Math.round(e.mem)+' МБ':(e.mem/1024).toFixed(1)+' ГБ'}.</span>`:'');},150);}
async function initBuild(){META=await api('/api/lab');
  const g=$('grid');g.max=META.grid.length-1;g.value=META.grid.indexOf(48);const gs=()=>{ST.N=META.grid[+g.value];$('gridv').textContent=ST.N+'³';$('gridh').textContent=`куб со стороной ${ST.N/4} a₀ · ${(ST.N**3/1e6).toFixed(2)} млн узлов`;};g.oninput=()=>{gs();plan();};gs();opt($('durs'),META.durations.map(d=>({name:d.name,what:`${d.au.toFixed(0)} ат. ед. времени`})),ST.dur,n=>ST.dur=n);
  $('rules').innerHTML='<p style="margin:0 0 6px">Из кристалла: решётка счёта — срез кристалла (шаг ā), поле заряда — тот же оператор, заряды частиц — из битов.</p>'+META.hand.filter(h=>/кинетика|масштаб/.test(h[0])).map(h=>`<p style="margin:0 0 4px">Руками: <b>${h[0]}</b> — ${h[1]}</p>`).join('');
  opt($('worlds'),META.worlds,ST.world,n=>{ST.world=n;ST.items=[];drawCatalog();changed();});drawCatalog();
  $('gen').innerHTML=META.generation.map(g=>`<div><code>${g.bits}</code><br>${g.kind} · Q = ${g.Q}</div>`).join('');changed();}
$('go').onclick=async()=>{const r=await api('/api/lab/run',desc());ST.job=r.job;$('go').disabled=true;$('stop').hidden=false;$('prog').hidden=false;$('prog').value=0;poll();};
$('stop').onclick=()=>{if(ST.job)api('/api/cancel/'+ST.job,{});};
async function poll(){if(!ST.job)return;const j=await api('/api/job/'+ST.job);const pc=Math.round(100*(j.progress||0));
  $('status').textContent=j.status==='queued'?'в очереди…':j.status==='running'?`считается: ${pc} %${j.note?' — '+j.note:''}`:j.status==='done'?`готово за ${j.seconds} с`:j.status==='error'?'ошибка: '+j.error:'остановлено';$('prog').value=j.progress||0;
  if(j.status==='done'){j.result.name=(ST.items.map(i=>i.name).join(' + ')||j.result.name)+' — своя сцена';MADE.unshift(j.result);window.dispatchEvent(new Event('scenes-changed'));VB.show(j.result);end();}else if(['error','cancelled'].includes(j.status))end();else setTimeout(poll,1000);}
function end(){ST.job=null;$('stop').hidden=true;$('prog').hidden=true;$('go').disabled=!READY();}
initBuild();
}}

// ================= СЦЕНЫ (отдельная топ-вкладка) =================
const SCENES_HTML=`<div class="wrap"><div class="grid2">
  <div class="card">
    <div class="sc-hdr"><h2 style="font:600 14px var(--display);margin:0">3D-опыты</h2><span class="tip-btn" tabindex="0">?<span class="tip-pop">Квантовые 3D-эксперименты: в каждом можно изменить параметры (k₀, щели, связь α, β) и пересчитать заново на GPU/CPU. Модельные единицы стенда: ħ = c = m = 1.</span></span></div>
    <ul class="list" id="sc-list"></ul>
  </div>
  <div style="min-width:0"><div class="viewer" id="v-scenes"></div>${V3HTML}</div>
</div></div>`;
class LabScenes extends HTMLElement{connectedCallback(){if(this._i)return;this._i=1;const root=this.attachShadow({mode:'open'});root.innerHTML='<style>'+CSS+'</style>'+SCENES_HTML;
const $=id=>root.getElementById(id);
const S3D=Show3DOf(root,$,'v-scenes'); const VS=Viewer($('v-scenes'),s=>S3D.scene(s));
let openedFirst=false;
function markOn(btn){$('sc-list').querySelectorAll('button').forEach(x=>x.classList.toggle('on',x===btn));}
function drawList(){const all=MADE.map(s=>({s,tag:'посчитано сейчас'})).concat(SCENES.map(s=>({s,tag:s.vol?'есть 3D':''})));
  $('sc-list').innerHTML=(SHOWS.length?'<li class="grp">Квантовые 3D-показы</li>'+SHOWS.map((o,i)=>`<li><button class="b" data-k="${i}"><b>${o.title}</b> <span class="pill in">3D</span>${o.params&&o.params.length?' <span class="pill">параметры</span>':''}<br><span class="hint">${o.subtitle||('опыт '+o.id)}</span></button></li>`).join(''):'')
   +(all.length?'<li class="grp">Записанные сцены</li>'+all.map((o,i)=>`<li><button class="b" data-i="${i}"><b>${o.s.name}</b>${o.tag?` <span class="pill in">${o.tag}</span>`:''}<br><span class="hint">${(o.s.objects||[]).map(x=>x.kind).join(', ')}</span></button></li>`).join(''):'');
  $('sc-list').querySelectorAll('button[data-i]').forEach(b=>b.onclick=()=>{markOn(b);S3D.hide();VS.show(all[+b.dataset.i].s);});
  $('sc-list').querySelectorAll('button[data-k]').forEach(b=>b.onclick=()=>{markOn(b);S3D.run(SHOWS[+b.dataset.k]);});
  if(!openedFirst&&SHOWS.length){const first=$('sc-list').querySelector('button[data-k="0"]');if(first){openedFirst=true;markOn(first);S3D.run(SHOWS[0]);}}}
window.addEventListener('scenes-changed',drawList);
drawList();
}}
customElements.define('lab-ctor',LabCtor);
customElements.define('lab-scenes',LabScenes);
})();