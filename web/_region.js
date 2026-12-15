/* ---------------- number formatting ---------------- */
function fmt(v, d) {
  d = (d == null) ? 3 : d;
  if (!isFinite(v)) return '—';
  let s = v.toFixed(d);
  if (/^-0(\.0*)?$/.test(s)) s = s.slice(1);
  return s;
}
const fmtVec = (v, d) => '[' + v.map(x => fmt(x, d)).join(', ') + ']';
const deg = v => v * 180 / Math.PI;
const rows4 = M => [[M[0],M[1],M[2],M[3]], [M[4],M[5],M[6],M[7]], [M[8],M[9],M[10],M[11]], [M[12],M[13],M[14],M[15]]];

function matHTML(rows, opts) {
  opts = opts || {};
  const d = (opts.digits == null) ? 3 : opts.digits;
  const ncols = rows[0].length;
  let h = '<div class="matwrap"><table class="mat">';
  if (opts.colLabels) {
    h += '<tr><th class="rl"></th>' + opts.colLabels.map(c => `<th>${c}</th>`).join('') + '</tr>';
  }
  rows.forEach((row, r) => {
    h += '<tr>';
    if (opts.rowLabels) h += `<th class="rl">${opts.rowLabels[r]}</th>`;
    for (let c = 0; c < ncols; c++) h += `<td>${fmt(row[c], d)}</td>`;
    h += '</tr>';
  });
  return h + '</table></div>';
}

function rpyOf(R) {                 // R row major 3x3, ZYX convention
  const pitch = Math.asin(Math.max(-1, Math.min(1, -R[6])));
  const roll = Math.atan2(R[7], R[8]);
  const yaw = Math.atan2(R[3], R[0]);
  return [roll, pitch, yaw];
}

/* ---------------- FK panel ---------------- */
let fkSliders = null;

function initFk() {
  if (!fkSliders) {
    const host = document.getElementById('fkSliders');
    fkSliders = [];
    for (let i = 0; i < 7; i++) {
      const row = document.createElement('div');
      row.className = 'slider';
      row.innerHTML = `<label>q${i+1}</label><input type="range" min="${QMIN[i]}" max="${QMAX[i]}"
        step="0.01" value="${state.q[i]}"><output>${state.q[i].toFixed(2)}</output>`;
      host.appendChild(row);
      const input = row.querySelector('input');
      const out = row.querySelector('output');
      input.addEventListener('input', () => {
        state.q[i] = Number(input.value);
        out.textContent = state.q[i].toFixed(2);
        drawRobot(state.q.slice(0, 7), state.q[7]);
        updateHud(state.q);
        renderFk();
      });
      fkSliders.push({ input, out });
    }
  }
  for (let i = 0; i < 7; i++) {
    fkSliders[i].input.value = state.q[i];
    fkSliders[i].out.textContent = Number(state.q[i]).toFixed(2);
  }
  renderFk();
}

function renderFk() {
  const q = state.q.slice(0, 7);
  const frames = fkFrames(q);
  document.getElementById('fkQ').textContent =
    'q = ' + fmtVec(q, 3) + ' rad   ·   ' + fmtVec(q.map(deg), 1) + ' deg';

  /* the seven link transforms, each evaluated at the current angle */
  let h = '';
  for (let i = 0; i < 7; i++) {
    const [al, a, d] = DH[i];
    const th = q[i];
    const A = mul(mul(mul(rx(al), tx(a)), rz(th)), tz(d));
    h += `<div class="step"><div class="steptitle">A<sub>${i+1}</sub> = Rx(α<sub>${i+1}</sub>)·Tx(a<sub>${i+1}</sub>)·Rz(θ<sub>${i+1}</sub>)·Tz(d<sub>${i+1}</sub>)</div>`;
    h += `<div class="stepparams">θ<sub>${i+1}</sub> = ${fmt(th, 3)} rad (${fmt(deg(th), 1)}°) · α = ${fmt(al, 4)} rad · a = ${fmt(a, 4)} m · d = ${fmt(d, 4)} m</div>`;
    h += matHTML(rows4(A));
    h += '</div>';
  }
  document.getElementById('fkLinks').innerHTML = h;

  /* the chain: partial products, then the flange matrix */
  let ch = '<div class="chainexpr">T<sub>7</sub> = A<sub>1</sub>·A<sub>2</sub>·A<sub>3</sub>·A<sub>4</sub>·A<sub>5</sub>·A<sub>6</sub>·A<sub>7</sub>' +
           '   ·   T<sub>flange</sub> = T<sub>7</sub> · Tz(' + fmt(FLANGE, 4) + ' m)</div>';
  ch += '<div class="chainrows">';
  for (let i = 1; i <= 7; i++) {
    const p = posOf(frames[i]);
    ch += `<span>T<sub>${i}</sub> origin = (${fmt(p[0], 3)}, ${fmt(p[1], 3)}, ${fmt(p[2], 3)}) m</span>`;
  }
  const pf = posOf(frames[8]);
  ch += `<span>T<sub>flange</sub> origin = (${fmt(pf[0], 3)}, ${fmt(pf[1], 3)}, ${fmt(pf[2], 3)}) m</span>`;
  ch += '</div>';
  document.getElementById('fkChain').innerHTML = ch;
  document.getElementById('fkFlange').innerHTML =
    '<div class="steptitle">T<sub>flange</sub></div>' + matHTML(rows4(frames[8]));

  /* the tool transform and the final pose */
  const Tt = mul(rz(YAW), tz(TOOL));
  document.getElementById('fkTool').innerHTML =
    `<div class="stepparams">T<sub>tool</sub> = Rz(${fmt(deg(YAW), 0)}°) · Tz(${fmt(TOOL, 4)} m)</div>` +
    matHTML(rows4(Tt));

  const T = frames[9];
  document.getElementById('fkEe').innerHTML =
    '<div class="steptitle">T<sub>ee</sub> = T<sub>flange</sub> · T<sub>tool</sub></div>' + matHTML(rows4(T));

  const p = posOf(T);
  const R = [T[0],T[1],T[2], T[4],T[5],T[6], T[8],T[9],T[10]];
  const rpy = rpyOf(R);
  const rv = rotvec(R);
  document.getElementById('fkPose').innerHTML =
    `<div class="pose"><span>position</span><b>x ${fmt(p[0], 3)} m · y ${fmt(p[1], 3)} m · z ${fmt(p[2], 3)} m</b></div>` +
    `<div class="pose"><span>in millimetres</span><b>(${fmt(p[0]*1000, 1)}, ${fmt(p[1]*1000, 1)}, ${fmt(p[2]*1000, 1)}) mm</b></div>` +
    `<div class="pose"><span>orientation</span><b>roll ${fmt(deg(rpy[0]), 1)}° · pitch ${fmt(deg(rpy[1]), 1)}° · yaw ${fmt(deg(rpy[2]), 1)}°</b></div>` +
    `<div class="pose"><span>rotation vector</span><b>(${fmt(rv[0], 3)}, ${fmt(rv[1], 3)}, ${fmt(rv[2], 3)}) rad · |r| = ${fmt(Math.hypot(rv[0],rv[1],rv[2]), 3)} rad</b></div>`;
}

/* ---------------- IK panel ---------------- */
function randomTarget() {
  const t = DATA.targets[Math.floor(Math.random() * DATA.targets.length)];
  return { p: t.p.slice(), R: t.R.slice() };
}

function resetIkState(target) {
  state.ik.target = target;
  state.ik.q = [0, -0.785, 0, -2.356, 0, 1.571, 0.785];
  state.ik.iter = 0;
  state.ik.history = [];
  state.ik.running = false;
  state.ik.done = false;
  state.ik.lam = 0.1;
  state.ik.lastPos = Infinity;
  state.ik.acc = 0;
}

function initIk() {
  if (!state.ik.target) newIkTarget();
}

function newIkTarget() {
  const t = randomTarget();
  resetIkState({ p: t.p, R: t.R });
  targetGroup.position.set(t.p[0], t.p[1], t.p[2]);
  targetGroup.visible = true;
  const m4 = new THREE.Matrix4().set(t.R[0], t.R[1], t.R[2], t.p[0], t.R[3], t.R[4], t.R[5], t.p[1],
                                     t.R[6], t.R[7], t.R[8], t.p[2], 0, 0, 0, 1);
  const qt = new THREE.Quaternion().setFromRotationMatrix(m4);
  targetBall.quaternion.copy(qt);
  axes.quaternion.copy(qt);
  drawRobot(state.ik.q, 0.04);
  updateIkReadout(Infinity, Infinity);
  document.getElementById('ikIterNo').textContent = '0';
  document.getElementById('ikDetail').innerHTML =
    '<div class="line">Press <b>Solve IK</b>. Each iteration prints the error, the Jacobian, the damped update and the new joint vector.</div>';
  document.getElementById('ikLog').innerHTML = '';
  document.getElementById('ikFinal').innerHTML = '';
  drawSparkline();
}

function updateIkReadout(pos, rot) {
  document.getElementById('ikIter').textContent = state.ik.iter;
  document.getElementById('ikPos').textContent = isFinite(pos) ? `${fmt(pos * 1000, 2)} mm` : '—';
  document.getElementById('ikRot').textContent = isFinite(rot) ? `${fmt(deg(rot), 3)}°` : '—';
}

function renderIk(d) {
  const ePos = Math.hypot(d.e[0], d.e[1], d.e[2]);
  const eRot = Math.hypot(d.e[3], d.e[4], d.e[5]);
  const dqMax = Math.max.apply(null, d.dq.map(Math.abs));
  let h = '';
  h += '<div class="steptitle">Pose error e = target − current</div>';
  h += `<div class="line">position error <b>${fmt(ePos * 1000, 3)} mm</b></div>`;
  h += `<div class="vec">(${fmt(d.e[0], 4)}, ${fmt(d.e[1], 4)}, ${fmt(d.e[2], 4)}) m</div>`;
  h += `<div class="line">orientation error <b>${fmt(deg(eRot), 3)}°</b></div>`;
  h += `<div class="vec">(${fmt(d.e[3], 4)}, ${fmt(d.e[4], 4)}, ${fmt(d.e[5], 4)}) rad</div>`;
  h += '<div class="steptitle">Jacobian J (6 × 7)</div>';
  h += matHTML(d.J, { colLabels: ['q1','q2','q3','q4','q5','q6','q7'],
                      rowLabels: ['vx','vy','vz','ωx','ωy','ωz'], digits: 3 });
  h += `<div class="steptitle">J·Jᵀ + λ²I  with λ = ${fmt(d.lam, 3)}</div>`;
  h += matHTML(d.JJt, { digits: 3 });
  h += '<div class="steptitle">y = (J·Jᵀ + λ²I)⁻¹ · e</div>';
  h += `<div class="vec">${fmtVec(d.y, 4)}</div>`;
  h += '<div class="steptitle">dq = Jᵀ · y</div>';
  h += `<div class="vec">${fmtVec(d.dq, 4)} rad</div>`;
  h += `<div class="line">largest joint step <b>${fmt(dqMax, 4)} rad</b> · scale applied <b>${fmt(d.scale, 3)}</b> · step after scaling <b>${fmt(dqMax * d.scale, 4)} rad</b></div>`;
  h += '<div class="steptitle">q after this iteration</div>';
  h += `<div class="vec">${fmtVec(d.q, 3)} rad</div>`;
  document.getElementById('ikDetail').innerHTML = h;
  document.getElementById('ikIterNo').textContent = String(state.ik.iter);
}

function renderIkLog() {
  const H = state.ik.history;
  const rows = H.slice(-12).reverse().map(r =>
    `<tr><td>${r.iter}</td><td>${fmt(r.pos * 1000, 3)}</td><td>${fmt(deg(r.rot), 3)}</td>` +
    `<td>${fmt(r.dqmax, 4)}</td><td>${fmt(r.lam, 3)}</td></tr>`).join('');
  document.getElementById('ikLog').innerHTML =
    '<div class="matwrap"><table class="mat log"><tr><th class="rl">k</th><th>pos err<br>mm</th>' +
    '<th>rot err<br>deg</th><th>|dq|<br>rad</th><th>λ</th></tr>' + rows + '</table></div>';
}

function drawSparkline() {
  const c = document.getElementById('spark');
  const ctx = c.getContext('2d');
  const w = c.width = Math.max(1, c.clientWidth * 2), h = c.height = 120;
  ctx.clearRect(0, 0, w, h);
  const H = state.ik.history;
  if (H.length < 2) {
    ctx.strokeStyle = 'rgba(148,163,184,0.35)';
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(4, h - 8); ctx.lineTo(w - 4, h - 8); ctx.stroke();
    ctx.fillStyle = 'rgba(148,163,184,0.65)';
    ctx.font = '18px system-ui';
    ctx.fillText('press Solve IK to watch the solver run', 8, 24);
    return;
  }
  const maxE = Math.max.apply(null, H.map(v => v.pos).concat([1e-6]));
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 3;
  ctx.beginPath();
  H.forEach((v, i) => {
    const x = (i / (H.length - 1)) * (w - 8) + 4;
    const y = h - 6 - (v.pos / maxE) * (h - 16);
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
  ctx.fillStyle = 'rgba(148,163,184,0.85)';
  ctx.font = '18px system-ui';
  ctx.fillText(`max ${fmt(maxE * 1000, 1)} mm`, 8, 22);
}

document.getElementById('ikSolve').addEventListener('click', () => {
  if (state.ik.done) newIkTarget();
  state.ik.running = true;
});
document.getElementById('ikNew').addEventListener('click', newIkTarget);
document.getElementById('ikReset').addEventListener('click', () => {
  resetIkState(state.ik.target);
  drawRobot(state.ik.q, 0.04);
  updateIkReadout(Infinity, Infinity);
  document.getElementById('ikIterNo').textContent = '0';
  document.getElementById('ikDetail').innerHTML = '';
  document.getElementById('ikLog').innerHTML = '';
  document.getElementById('ikFinal').innerHTML = '';
  drawSparkline();
});
