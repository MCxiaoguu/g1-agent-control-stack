import { html, render, useState, useEffect, useRef, useCallback } from '/vendor/htm-preact-standalone.module.js';

/* ===== Constants ===== */
const PANELS = [
  { id: 'status', label: 'Status' },
  { id: 'manual', label: 'Manual' },
  { id: 'tasks', label: 'Tasks' },
  { id: 'conv', label: 'Chat' },
  { id: 'actions', label: 'Actions' },
  { id: 'objects', label: 'Objects' },
  { id: 'raw', label: 'Raw' },
];

function panelLabel(id) {
  return (PANELS.find(p => p.id === id) || {}).label || id;
}

/* ===== Persistent layout ===== */
function loadLayout() {
  try {
    const s = localStorage.getItem('g1-layout');
    if (!s) return { pinned: [], activeTab: 'status' };
    const o = JSON.parse(s);
    return {
      pinned: Array.isArray(o.pinned) ? o.pinned.filter(id => PANELS.some(p => p.id === id)) : [],
      activeTab: o.activeTab && PANELS.some(p => p.id === o.activeTab) ? o.activeTab : 'status',
    };
  } catch { return { pinned: [], activeTab: 'status' }; }
}
function saveLayout(pinned, activeTab) {
  try { localStorage.setItem('g1-layout', JSON.stringify({ pinned, activeTab })); } catch {}
}

/* ===== WebSocket hook ===== */
function useWebSocket() {
  const [data, setData] = useState({});
  const [connected, setConnected] = useState(false);
  const wsRef = useRef(null);

  useEffect(() => {
    let alive = true;
    function connect() {
      if (!alive) return;
      const ws = new WebSocket('ws://' + location.host + '/ws');
      wsRef.current = ws;
      ws.onopen = () => setConnected(true);
      ws.onclose = () => { setConnected(false); if (alive) setTimeout(connect, 1000); };
      ws.onerror = () => ws.close();
      ws.onmessage = (e) => setData(JSON.parse(e.data));
    }
    connect();
    return () => { alive = false; if (wsRef.current) wsRef.current.close(); };
  }, []);

  const send = useCallback((msg) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
  }, []);

  return { data, connected, send };
}

/* ===== Drag hook ===== */
function useDrag(onDrop) {
  const dragRef = useRef(null);
  const ghostRef = useRef(null);
  const areaRef = useRef(null);
  const barRef = useRef(null);
  const [insertIdx, setInsertIdx] = useState(null);
  const [overBar, setOverBar] = useState(false);

  const startDrag = useCallback((e, id, origin) => {
    if (e.button !== 0) return;
    e.preventDefault();
    dragRef.current = { id, origin, startX: e.clientX, startY: e.clientY, active: false };

    function onMove(e) {
      const d = dragRef.current;
      if (!d) return;
      const dx = e.clientX - d.startX, dy = e.clientY - d.startY;
      if (!d.active) {
        if (Math.abs(dx) + Math.abs(dy) < 6) return;
        d.active = true;
        const ghost = document.createElement('div');
        ghost.className = 'drag-ghost';
        ghost.textContent = panelLabel(d.id);
        document.body.appendChild(ghost);
        ghostRef.current = ghost;
      }
      ghostRef.current.style.left = (e.clientX + 12) + 'px';
      ghostRef.current.style.top = (e.clientY - 14) + 'px';

      const area = areaRef.current;
      const tabBar = barRef.current;
      if (!area) return;

      if (tabBar) {
        const br = tabBar.getBoundingClientRect();
        if (e.clientY >= br.top && e.clientY <= br.bottom) {
          setInsertIdx(null);
          setOverBar(true);
          return;
        }
      }
      setOverBar(false);

      const pnls = area.querySelectorAll('.pnl');
      const tg = area.querySelector('.tab-group');
      const tgTop = tg ? tg.getBoundingClientRect().top : area.getBoundingClientRect().bottom;
      if (e.clientY > tgTop + 20) { setInsertIdx(null); return; }

      let bestIdx = 0, bestDist = Infinity;
      for (let i = 0; i < pnls.length; i++) {
        const r = pnls[i].getBoundingClientRect();
        const dTop = Math.abs(e.clientY - r.top);
        if (dTop < bestDist) { bestDist = dTop; bestIdx = i; }
        const dBot = Math.abs(e.clientY - r.bottom);
        if (dBot < bestDist) { bestDist = dBot; bestIdx = i + 1; }
      }
      setInsertIdx(bestIdx);
    }

    function onUp(e) {
      document.removeEventListener('mousemove', onMove);
      document.removeEventListener('mouseup', onUp);
      if (ghostRef.current) { ghostRef.current.remove(); ghostRef.current = null; }
      const d = dragRef.current;
      dragRef.current = null;
      if (!d || !d.active) { setInsertIdx(null); setOverBar(false); return; }

      const area = areaRef.current;
      const tabBar = barRef.current;

      if (tabBar) {
        const br = tabBar.getBoundingClientRect();
        if (e.clientY >= br.top && e.clientY <= br.bottom) {
          onDrop({ action: 'unpin', id: d.id });
          setInsertIdx(null); setOverBar(false);
          return;
        }
      }

      if (area) {
        const pnls = area.querySelectorAll('.pnl');
        const tg = area.querySelector('.tab-group');
        const tgTop = tg ? tg.getBoundingClientRect().top : area.getBoundingClientRect().bottom;

        if (e.clientY <= tgTop + 20) {
          let bestIdx = 0, bestDist = Infinity;
          for (let i = 0; i < pnls.length; i++) {
            const r = pnls[i].getBoundingClientRect();
            const dTop = Math.abs(e.clientY - r.top);
            if (dTop < bestDist) { bestDist = dTop; bestIdx = i; }
            const dBot = Math.abs(e.clientY - r.bottom);
            if (dBot < bestDist) { bestDist = dBot; bestIdx = i + 1; }
          }
          onDrop({ action: 'pin', id: d.id, index: bestIdx });
        }
      }
      setInsertIdx(null); setOverBar(false);
    }

    document.addEventListener('mousemove', onMove);
    document.addEventListener('mouseup', onUp);
  }, [onDrop]);

  return { startDrag, areaRef, barRef, insertIdx, overBar };
}

/* ===== Panel content components ===== */
function StatusPanel({ d }) {
  return html`
    <div class="kv"><span class="k">Motion</span><span class="v"><span class="badge m-${d.motion || 'stop'}">${d.motion || 'stop'}</span></span></div>
    <div class="kv"><span class="k">Objective</span><span class="v">${d.objective || '—'}</span></div>
    <div class="kv"><span class="k">Status</span><span class="v">${d.mem_status || 'idle'}</span></div>
    <div class="kv"><span class="k">Context</span><span class="v">${d.mem_context || '—'}</span></div>
    <div class="kv"><span class="k">Speech</span><span class="v">${d.speech || '—'}</span></div>
    <div class="kv"><span class="k">Pose</span><span class="v">${d.slam ? `x=${d.slam.x} y=${d.slam.y} yaw=${d.slam.yaw}°` : '—'}</span></div>
  `;
}

function TasksPanel({ d }) {
  const subtasks = d.subtasks || [];
  return html`
    <div class="sec-title">Active Subtask</div>
    <p style="font-size:13px;margin-bottom:12px">${d.active_subtask || '—'}</p>
    <div class="sec-title">Subtask Pool</div>
    ${subtasks.length
      ? subtasks.map(s => html`<div class="subtask ${s.status}">[${s.status}] ${s.description}${s.completion_hint ? ` — ${s.completion_hint}` : ''}</div>`)
      : html`<span class="empty">none</span>`}
  `;
}

function ChatPanel({ d }) {
  const conv = d.conversation || [];
  return conv.length
    ? conv.map(t => html`<div class="conv-turn"><span class="role ${t.role}">${t.role}:</span> ${t.text}</div>`)
    : html`<span class="empty">none</span>`;
}

function ActionsPanel({ d }) {
  const hist = d.action_history || [];
  return hist.length
    ? hist.slice(-20).map(a => html`<div class="action-row">${a.motion} <span class="outcome-${a.outcome}">${a.outcome}</span></div>`)
    : html`<span class="empty">none</span>`;
}

function ObjectsPanel({ d }) {
  const ko = d.known_objects || {};
  const tiers = ['current_interest', 'detail', 'coarse'].filter(t => ko[t]);
  return tiers.length
    ? tiers.map(t => html`<div class="tier-group"><div class="tier-name">${t.replace(/_/g, ' ')}</div><div class="tier-labels">${ko[t].join(', ')}</div></div>`)
    : html`<span class="empty">none</span>`;
}

function RawPanel({ d }) {
  return html`<pre style="font-size:11px;line-height:1.5;white-space:pre-wrap">${d.memory_md || '—'}</pre>`;
}

/* ===== Manual teleop panel (WASD move, QE turn) ===== */
function ManualPanel({ send }) {
  const pressed = useRef(new Set());
  const enabledRef = useRef(false);
  const [active, setActive] = useState([]);

  const sendVel = useCallback(() => {
    const k = pressed.current, L = 0.4, A = 0.6;
    let vx = 0, vy = 0, vyaw = 0;
    if (k.has('w')) vx += L;
    if (k.has('s')) vx -= L;
    if (k.has('a')) vy += L;   // strafe left = +vy
    if (k.has('d')) vy -= L;   // strafe right = -vy
    if (k.has('q')) vyaw += A;  // turn left (CCW) = +vyaw
    if (k.has('e')) vyaw -= A;  // turn right (CW) = -vyaw
    send({ cmd: 'teleop', vx, vy, vyaw });
  }, [send]);

  const press = useCallback((key) => {
    if (pressed.current.has(key)) return;
    if (!enabledRef.current) { enabledRef.current = true; send({ cmd: 'teleop_enable' }); }
    pressed.current.add(key);
    setActive([...pressed.current]);
    sendVel();
  }, [send, sendVel]);

  const release = useCallback((key) => {
    if (!pressed.current.delete(key)) return;
    setActive([...pressed.current]);
    sendVel();
  }, [sendVel]);

  useEffect(() => {
    const KEYS = ['w', 'a', 's', 'd', 'q', 'e'];
    function onKeyDown(e) {
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
      const key = e.key.toLowerCase();
      if (!KEYS.includes(key) || e.repeat) return;
      e.preventDefault(); press(key);
    }
    function onKeyUp(e) {
      const key = e.key.toLowerCase();
      if (!KEYS.includes(key)) return;
      e.preventDefault(); release(key);
    }
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    // Re-send held velocity faster than the mode's watchdog so motion persists.
    const iv = setInterval(() => { if (pressed.current.size) sendVel(); }, 100);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      clearInterval(iv);
      pressed.current.clear();
      if (enabledRef.current) {
        send({ cmd: 'teleop', vx: 0, vy: 0, vyaw: 0 });
        send({ cmd: 'teleop_disable' });
        enabledRef.current = false;
      }
    };
  }, [press, release, sendVel, send]);

  const btnStyle = (key) => ({
    width: '48px', height: '48px', margin: '3px', fontSize: '16px', fontWeight: 'bold',
    borderRadius: '8px', border: '1px solid #444', cursor: 'pointer', userSelect: 'none', touchAction: 'none',
    background: active.includes(key) ? '#4af' : '#222', color: active.includes(key) ? '#001' : '#ccc',
  });
  const btn = (key, label) => html`
    <button style=${btnStyle(key)}
      onMouseDown=${(e) => { e.preventDefault(); press(key); }} onMouseUp=${() => release(key)} onMouseLeave=${() => release(key)}
      onTouchStart=${(e) => { e.preventDefault(); press(key); }} onTouchEnd=${(e) => { e.preventDefault(); release(key); }}>${label}</button>`;

  return html`
    <div style=${{ padding: '4px' }}>
      <div style=${{ fontSize: '12px', color: '#999', marginBottom: '10px', lineHeight: 1.5 }}>
        <b>WASD</b> move · <b>Q/E</b> turn. First key takes control and stops the agent; switch tabs to release.
      </div>
      <div style=${{ display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
        <div style=${{ display: 'flex' }}>${btn('q', 'Q')}${btn('w', 'W')}${btn('e', 'E')}</div>
        <div style=${{ display: 'flex' }}>${btn('a', 'A')}${btn('s', 'S')}${btn('d', 'D')}</div>
      </div>
      <div style=${{ fontSize: '12px', color: '#888', marginTop: '12px', textAlign: 'center' }}>
        held: ${active.map(k => k.toUpperCase()).join(' ') || '—'}
      </div>
    </div>`;
}

const PANEL_COMPONENTS = { status: StatusPanel, manual: ManualPanel, tasks: TasksPanel, conv: ChatPanel, actions: ActionsPanel, objects: ObjectsPanel, raw: RawPanel };

/* ===== Command Center ===== */
function CommandCenter({ send, data }) {
  const [mode, setMode] = useState('agent');
  const [cmdLog, setCmdLog] = useState([]);
  const inputRef = useRef(null);

  const currentMode = data.mode || mode;

  function logEntry(text) {
    setCmdLog(prev => [...prev.slice(-7), { ts: new Date().toLocaleTimeString(), text }]);
  }

  function sendCmd(cmd) { send({ cmd }); logEntry(cmd); }
  function sendInput() {
    const text = inputRef.current.value.trim();
    if (!text) return;
    send({ cmd: 'user_input', text });
    logEntry(text);
    inputRef.current.value = '';
  }
  function switchMode(m) { send({ cmd: 'set_mode', mode: m }); setMode(m); }

  return html`
    <div class="card command-center">
      <h3>Command Center</h3>
      <div class="mode-toggle">
        <button class="mode-btn ${currentMode === 'agent' ? 'active' : ''}" onClick=${() => switchMode('agent')}>Agent</button>
        <button class="mode-btn ${currentMode === 'manual' ? 'active' : ''}" onClick=${() => switchMode('manual')}>Manual</button>
      </div>
      <div class="agent-controls ${currentMode !== 'agent' ? 'hidden' : ''}">
        <div class="ctrl-row">
          <button class="btn btn-start" disabled=${data.running} onClick=${() => sendCmd('start')}>Start</button>
          <button class="btn btn-stop" disabled=${!data.running} onClick=${() => sendCmd('stop')}>Stop</button>
        </div>
        <div class="cmd-input-row">
          <input ref=${inputRef} type="text" placeholder="Send command…" autocomplete="off"
            onKeyDown=${e => { if (e.key === 'Enter') sendInput(); if (e.key === 'Escape') e.target.blur(); }} />
          <button class="btn btn-send" onClick=${sendInput}>Send</button>
        </div>
      </div>
      <div class="cmd-log">
        ${cmdLog.map(e => html`<div class="cmd-log-entry"><span class="ts">${e.ts}</span> > ${e.text}</div>`)}
      </div>
    </div>
  `;
}

/* ===== Camera panel with click overlay ===== */
function CameraPanel({ data, send }) {
  const imgRef = useRef(null);
  const canvasRef = useRef(null);
  const statusRef = useRef(null);
  const [hasFrame, setHasFrame] = useState(false);
  const mode = data.mode || 'agent';
  const dragState = useRef({ active: false, sx: 0, sy: 0, cx: 0, cy: 0 });

  useEffect(() => {
    if (data.frame && imgRef.current) {
      imgRef.current.src = 'data:image/jpeg;base64,' + data.frame;
      setHasFrame(true);
    }
  }, [data.frame]);

  function syncCanvas() {
    const img = imgRef.current, cv = canvasRef.current;
    if (!img || !cv) return;
    const r = img.getBoundingClientRect();
    cv.style.left = img.offsetLeft + 'px';
    cv.style.top = img.offsetTop + 'px';
    cv.width = r.width; cv.height = r.height;
  }

  useEffect(() => { if (mode === 'manual') syncCanvas(); }, [mode, hasFrame]);
  useEffect(() => {
    const h = () => { if (mode === 'manual') syncCanvas(); };
    window.addEventListener('resize', h);
    return () => window.removeEventListener('resize', h);
  }, [mode]);

  function getPos(e) {
    const cv = canvasRef.current, r = cv.getBoundingClientRect();
    const cx = e.touches ? e.touches[0].clientX : e.clientX;
    const cy = e.touches ? e.touches[0].clientY : e.clientY;
    return { x: cx - r.left, y: cy - r.top };
  }
  function toPixel(cx, cy) {
    const cv = canvasRef.current, r = cv.getBoundingClientRect();
    const img = imgRef.current;
    const nw = img.naturalWidth || r.width, nh = img.naturalHeight || r.height;
    return { u: Math.round(cx / r.width * nw), v: Math.round(cy / r.height * nh) };
  }
  function drawOverlay() {
    const cv = canvasRef.current; if (!cv) return;
    const ctx = cv.getContext('2d');
    const ds = dragState.current;
    ctx.clearRect(0, 0, cv.width, cv.height);
    if (!ds.active) return;
    const dx = ds.cx - ds.sx, dy = ds.cy - ds.sy, dist = Math.sqrt(dx * dx + dy * dy);
    ctx.beginPath(); ctx.arc(ds.sx, ds.sy, 6, 0, 2 * Math.PI);
    ctx.fillStyle = 'rgba(0,255,80,0.9)'; ctx.fill();
    if (dist > 5) {
      ctx.beginPath(); ctx.moveTo(ds.sx, ds.sy); ctx.lineTo(ds.cx, ds.cy);
      ctx.strokeStyle = 'rgba(0,255,80,0.9)'; ctx.lineWidth = 3; ctx.stroke();
      const a = Math.atan2(dy, dx), hl = 16;
      ctx.beginPath();
      ctx.moveTo(ds.cx, ds.cy); ctx.lineTo(ds.cx - hl * Math.cos(a - 0.4), ds.cy - hl * Math.sin(a - 0.4));
      ctx.moveTo(ds.cx, ds.cy); ctx.lineTo(ds.cx - hl * Math.cos(a + 0.4), ds.cy - hl * Math.sin(a + 0.4));
      ctx.stroke();
      const ad = Math.atan2(dx, -dy) * 180 / Math.PI, na = ((ad % 360) + 360) % 360;
      ctx.fillStyle = 'rgba(0,255,80,0.9)'; ctx.font = '14px monospace';
      ctx.fillText(na.toFixed(0) + '°', ds.sx + 12, ds.sy - 12);
    }
  }
  function onStart(e) {
    if (mode !== 'manual') return; e.preventDefault();
    const p = getPos(e);
    dragState.current = { active: true, sx: p.x, sy: p.y, cx: p.x, cy: p.y };
    drawOverlay();
  }
  function onMove(e) {
    if (!dragState.current.active) return; e.preventDefault();
    const p = getPos(e);
    dragState.current.cx = p.x; dragState.current.cy = p.y;
    drawOverlay();
  }
  function onEnd(e) {
    const ds = dragState.current;
    if (!ds.active) return; e.preventDefault();
    ds.active = false;
    const dx = ds.cx - ds.sx, dy = ds.cy - ds.sy, dist = Math.sqrt(dx * dx + dy * dy);
    let angleDeg = 0;
    if (dist >= 10) { angleDeg = Math.atan2(dx, -dy) * 180 / Math.PI; angleDeg = ((angleDeg % 360) + 360) % 360; }
    const pix = toPixel(ds.sx, ds.sy);
    if (statusRef.current) {
      statusRef.current.textContent = 'Sent (' + pix.u + ', ' + pix.v + ') ' + angleDeg.toFixed(0) + '°';
      statusRef.current.style.display = 'block';
    }
    send({ cmd: 'click', u: pix.u, v: pix.v, angle_deg: angleDeg });
    const cv = canvasRef.current;
    setTimeout(() => { if (cv) cv.getContext('2d').clearRect(0, 0, cv.width, cv.height); }, 600);
  }

  return html`
    <div class="cam-panel">
      <img ref=${imgRef} style=${{ display: hasFrame ? 'block' : 'none' }} alt="Camera" onLoad=${() => { if (mode === 'manual') syncCanvas(); }} />
      <canvas ref=${canvasRef} style=${{ display: mode === 'manual' ? 'block' : 'none' }}
        onMouseDown=${onStart} onMouseMove=${onMove} onMouseUp=${onEnd}
        onTouchStart=${onStart} onTouchMove=${onMove} onTouchEnd=${onEnd} />
      ${!hasFrame && html`<span class="placeholder">Waiting for camera…</span>`}
      <div ref=${statusRef} class="cam-status" style=${{ display: mode === 'manual' ? 'block' : 'none' }}></div>
    </div>
  `;
}

/* ===== Panels area with drag-and-drop ===== */
function PanelsArea({ data, send, pinned, activeTab, onPin, onUnpin, onSetActive, startDrag, areaRef, barRef, insertIdx, overBar }) {
  const tabs = PANELS.filter(p => !pinned.includes(p.id));
  const validActive = tabs.find(t => t.id === activeTab) ? activeTab : (tabs[0] || {}).id;

  return html`
    <div class="panels-area" ref=${areaRef}>
      ${pinned.map((id, i) => html`
        ${insertIdx === i && html`<div class="insert-bar" />`}
        <${PinnedPanel} key=${id} id=${id} data=${data} send=${send} onClose=${() => onUnpin(id)}
          onGrab=${(e) => startDrag(e, id, 'pinned')} />
      `)}
      ${insertIdx === pinned.length && html`<div class="insert-bar" />`}
      ${tabs.length > 0 && html`
        <div class="tab-group">
          <div class="tab-bar" ref=${barRef} style=${{ boxShadow: overBar ? 'inset 0 -3px 0 #4af' : '' }}>
            ${tabs.map(p => html`
              <button class="tab-btn ${p.id === validActive ? 'active' : ''}"
                onClick=${() => onSetActive(p.id)}
                onMouseDown=${(e) => startDrag(e, p.id, 'tab')}>${p.label}</button>
            `)}
          </div>
          <div class="tab-body">
            ${validActive && html`<${PANEL_COMPONENTS[validActive]} d=${data} send=${send} />`}
          </div>
        </div>
      `}
    </div>
  `;
}

function PinnedPanel({ id, data, send, onClose, onGrab }) {
  const Comp = PANEL_COMPONENTS[id];
  return html`
    <div class="pnl">
      <div class="pnl-hdr" onMouseDown=${onGrab}>
        <span class="pnl-title">${panelLabel(id)}</span>
        <button class="pnl-close" onMouseDown=${e => e.stopPropagation()} onClick=${onClose}>×</button>
      </div>
      <div class="pnl-body">${Comp && html`<${Comp} d=${data} send=${send} />`}</div>
    </div>
  `;
}

/* ===== Root App ===== */
function App() {
  const { data, connected, send } = useWebSocket();
  const initial = useRef(loadLayout());
  const [pinned, setPinned] = useState(initial.current.pinned);
  const [activeTab, setActiveTab] = useState(initial.current.activeTab);

  useEffect(() => { saveLayout(pinned, activeTab); }, [pinned, activeTab]);

  const onDrop = useCallback(({ action, id, index }) => {
    if (action === 'pin') {
      setPinned(prev => {
        const next = prev.filter(x => x !== id);
        const idx = Math.min(index, next.length);
        next.splice(idx, 0, id);
        return next;
      });
      setActiveTab(prev => {
        if (prev === id) {
          const tabs = PANELS.filter(p => ![...pinned, id].includes(p.id));
          return tabs.length ? tabs[0].id : prev;
        }
        return prev;
      });
    } else if (action === 'unpin') {
      setPinned(prev => prev.filter(x => x !== id));
      setActiveTab(id);
    }
  }, [pinned]);

  const { startDrag, areaRef, barRef, insertIdx, overBar } = useDrag(onDrop);

  return html`
    <header>
      <div class="dot ${connected ? 'on' : ''}" />
      <h1>G1 Agent</h1>
      <span class="agent-badge ${data.running ? 'running' : 'stopped'}">${data.running ? 'RUNNING' : 'STOPPED'}</span>
    </header>
    <div class="content">
      <${CameraPanel} data=${data} send=${send} />
      <div class="sidebar">
        <${CommandCenter} send=${send} data=${data} />
        <${PanelsArea} data=${data} send=${send} pinned=${pinned} activeTab=${activeTab}
          onPin=${(id, idx) => onDrop({ action: 'pin', id, index: idx })}
          onUnpin=${(id) => onDrop({ action: 'unpin', id })}
          onSetActive=${setActiveTab}
          startDrag=${startDrag} areaRef=${areaRef} barRef=${barRef}
          insertIdx=${insertIdx} overBar=${overBar} />
      </div>
    </div>
  `;
}

render(html`<${App} />`, document.getElementById('app'));
