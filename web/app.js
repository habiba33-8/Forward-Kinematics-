/* ------------------------------------------------------------------
   Franka Panda forward-kinematics explorer
   Interactive visualisation for the Intelligent Autonomous Robotics
   course project.  Plain three.js, no build step.

   The robot model uses the same modified Denavit-Hartenberg parameters as
   the Python code, and the same three forward-kinematics routes: the DH
   matrix chain, the geometric link-vector construction and the algebraic
   scalar equations.  Every number shown is computed here, not copied.
------------------------------------------------------------------ */

const DATA = window.__ROBOT_DATA__;
const DH = DATA.dh;              // [[alpha, a, d], ...] 7 rows
const FLANGE = DATA.flange;      // 0.107 m
const TOOL = DATA.tool;          // 0.1034 m
const YAW = DATA.yaw;            // -45 deg
const QMIN = DATA.qmin, QMAX = DATA.qmax;

/* ---------------- 4x4 matrices, row major ---------------- */
const I4 = () => [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];

function mul(A, B) {
  const C = new Array(16);
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      C[r*4+c] = A[r*4]*B[c] + A[r*4+1]*B[4+c] + A[r*4+2]*B[8+c] + A[r*4+3]*B[12+c];
    }
  }
  return C;
}
function rx(a) { const c = Math.cos(a), s = Math.sin(a);
  return [1,0,0,0, 0,c,-s,0, 0,s,c,0, 0,0,0,1]; }
function rz(a) { const c = Math.cos(a), s = Math.sin(a);
  return [c,-s,0,0, s,c,0,0, 0,0,1,0, 0,0,0,1]; }
function tx(d) { const M = I4(); M[3] = d; return M; }
function tz(d) { const M = I4(); M[11] = d; return M; }
const posOf = M => [M[3], M[7], M[11]];
const colOf = (M, c) => [M[c], M[4+c], M[8+c]];

/* ---------------- kinematics ---------------- */
function fkFrames(q) {
  let T = I4();
  const frames = [T];
  for (let i = 0; i < 7; i++) {
    const [al, a, d] = DH[i];
    T = mul(T, mul(mul(mul(rx(al), tx(a)), rz(q[i])), tz(d)));
    frames.push(T);
  }
  const flange = mul(T, tz(FLANGE));
  frames.push(flange);
  const ee = mul(mul(flange, rz(YAW)), tz(TOOL));
  frames.push(ee);
  return frames;
}
const fk = q => fkFrames(q)[9];

function jacobian(q) {
  const frames = fkFrames(q);
  const pe = posOf(frames[9]);
  const J = new Array(6);
  for (let r = 0; r < 6; r++) J[r] = new Array(7).fill(0);
  for (let i = 0; i < 7; i++) {
    const z = colOf(frames[i + 1], 2);
    const p = posOf(frames[i + 1]);
    const d = [pe[0]-p[0], pe[1]-p[1], pe[2]-p[2]];
    J[0][i] = z[1]*d[2] - z[2]*d[1];
    J[1][i] = z[2]*d[0] - z[0]*d[2];
    J[2][i] = z[0]*d[1] - z[1]*d[0];
    J[3][i] = z[0]; J[4][i] = z[1]; J[5][i] = z[2];
  }
  return J;
}

function rotvec(R) {          // R: 3x3 as 9 numbers, row major
  const tr = R[0] + R[4] + R[8];
  let th = Math.acos(Math.min(1, Math.max(-1, (tr - 1) / 2)));
  if (th < 1e-12) return [0, 0, 0];
  if (Math.PI - th < 1e-6) {
    const ax = [Math.sqrt(Math.max(0, (R[0]+1)/2)), Math.sqrt(Math.max(0, (R[4]+1)/2)), Math.sqrt(Math.max(0, (R[8]+1)/2))];
    const n = Math.hypot(...ax) || 1;
    return ax.map(v => v / n * th);
  }
  const k = 1 / (2 * Math.sin(th));
  return [(R[7]-R[5])*k*th, (R[2]-R[6])*k*th, (R[3]-R[1])*k*th];
}

/* ---------------- scene ---------------- */
const canvas = document.getElementById('scene');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.outputEncoding = THREE.sRGBEncoding;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
scene.fog = new THREE.FogExp2(0x070b14, 0.09);

const camera = new THREE.PerspectiveCamera(42, 1, 0.01, 100);
camera.up.set(0, 0, 1);

const hemi = new THREE.HemisphereLight(0x9db8e8, 0x060a12, 0.55);
scene.add(hemi);
const key = new THREE.DirectionalLight(0xffffff, 1.05);
key.position.set(1.0, -0.9, 2.1);
key.castShadow = true;
key.shadow.mapSize.set(1024, 1024);
key.shadow.camera.left = -1.1; key.shadow.camera.right = 1.1;
key.shadow.camera.top = 1.1; key.shadow.camera.bottom = -1.1;
key.shadow.camera.near = 0.2; key.shadow.camera.far = 5.0;
key.shadow.bias = -0.0006;
scene.add(key);
const rim = new THREE.DirectionalLight(0x38bdf8, 0.45);
rim.position.set(-1.6, 1.4, 0.8);
scene.add(rim);
const fill = new THREE.DirectionalLight(0xffb020, 0.22);
fill.position.set(0.6, 1.8, -0.6);
scene.add(fill);

/* ground grid + table */
const grid = new THREE.GridHelper(3.0, 30, 0x24405e, 0x152436);
grid.rotation.x = Math.PI / 2;
grid.position.set(0.35, 0, 0.0);
scene.add(grid);

const tableMat = new THREE.MeshStandardMaterial({ color: 0x070c14, roughness: 1.0, metalness: 0.0 });
const table = new THREE.Mesh(new THREE.BoxGeometry(0.86, 0.86, 0.02), tableMat);
table.position.set(0.45, 0, -0.011);
table.receiveShadow = true;
scene.add(table);

/* robot materials */
const linkMat = new THREE.MeshStandardMaterial({ color: 0xdde6f0, roughness: 0.38, metalness: 0.35 });
const jointMat = new THREE.MeshStandardMaterial({ color: 0xff7a45, roughness: 0.35, metalness: 0.25,
  emissive: 0x38140a, emissiveIntensity: 0.6 });
const gripMat = new THREE.MeshStandardMaterial({ color: 0x2dd4bf, roughness: 0.4, metalness: 0.3 });

const robot = new THREE.Group();
scene.add(robot);

const base = new THREE.Mesh(new THREE.CylinderGeometry(0.062, 0.072, 0.055, 32), linkMat);
base.position.set(0, 0, 0.0275);
robot.add(base);

const RADII = [0.042, 0.040, 0.036, 0.034, 0.032, 0.029, 0.026];
const links = [], joints = [];
for (let i = 0; i < 7; i++) {
  const seg = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1, 20), linkMat);
  seg.userData.radius = RADII[i];
  seg.castShadow = true;
  robot.add(seg); links.push(seg);
  const sph = new THREE.Mesh(new THREE.SphereGeometry(1, 20, 14), jointMat);
  sph.userData.radius = RADII[i] * 1.15;
  sph.castShadow = true;
  robot.add(sph); joints.push(sph);
}
const wrist = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1, 18), linkMat);
wrist.userData.radius = 0.024;
wrist.castShadow = true;
robot.add(wrist);
const palm = new THREE.Mesh(new THREE.BoxGeometry(0.075, 0.055, 0.022), linkMat);
palm.castShadow = true;
robot.add(palm);
const fingers = [0, 1].map(() => {
  const f = new THREE.Mesh(new THREE.BoxGeometry(0.014, 0.009, 0.05), gripMat);
  f.castShadow = true;
  robot.add(f); return f;
});

/* objects in the scene */
const cubeMat = new THREE.MeshStandardMaterial({ color: 0xffb020, roughness: 0.5, metalness: 0.1,
  emissive: 0x3a2400, emissiveIntensity: 0.5 });
const cube = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.04, 0.04), cubeMat);
cube.castShadow = true;
cube.receiveShadow = true;
scene.add(cube);

// The recorded box centre sits at z = 0.11 m with its floor on the table, so the
// container is 0.20 m wide and 0.22 m tall.  It is drawn as edges only: a filled
// or opaque container would hide the arm whenever it reaches inside.
const BOX_W = 0.20, BOX_H = 0.22;
const boxGroup = new THREE.Group();
const boxWire = new THREE.LineSegments(
  new THREE.EdgesGeometry(new THREE.BoxGeometry(BOX_W, BOX_W, BOX_H)),
  new THREE.LineBasicMaterial({ color: 0xa78bfa, transparent: true, opacity: 0.95 }));
boxWire.renderOrder = 2;
boxGroup.add(boxWire);
const boxFloor = new THREE.Mesh(new THREE.BoxGeometry(BOX_W, BOX_W, 0.008),
  new THREE.MeshStandardMaterial({ color: 0x8b5cf6, transparent: true, opacity: 0.22,
    roughness: 0.9, depthWrite: false }));
boxFloor.position.z = -BOX_H / 2 + 0.004;
boxGroup.add(boxFloor);
scene.add(boxGroup);

/* end-effector trail */
let trail = null, trailPositions = null, trailColors = null, trailMax = 0;

function buildTrail(n) {
  if (trail) { scene.remove(trail); trail.geometry.dispose(); }
  trailMax = n;
  trailPositions = new Float32Array(n * 3);
  trailColors = new Float32Array(n * 3);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(trailPositions, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(trailColors, 3));
  geo.setDrawRange(0, 0);
  const mat = new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.95 });
  trail = new THREE.Line(geo, mat);
  scene.add(trail);
}

/* marker for the current end-effector */
const eeMark = new THREE.Mesh(new THREE.SphereGeometry(0.012, 16, 12),
  new THREE.MeshStandardMaterial({ color: 0x22d3ee, emissive: 0x0b4a5a, emissiveIntensity: 1.2 }));
scene.add(eeMark);

/* ---------------- camera controls ---------------- */
const camState = { target: new THREE.Vector3(0.32, 0.0, 0.33), dist: 2.2, theta: -1.18, phi: 1.03 };
function applyCamera() {
  const { target, dist, theta, phi } = camState;
  camera.position.set(
    target.x + dist * Math.sin(phi) * Math.cos(theta),
    target.y + dist * Math.sin(phi) * Math.sin(theta),
    target.z + dist * Math.cos(phi)
  );
  camera.lookAt(target);
}
applyCamera();

let dragging = false, lastX = 0, lastY = 0;
canvas.addEventListener('pointerdown', e => { dragging = true; lastX = e.clientX; lastY = e.clientY; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener('pointerup', e => { dragging = false; try { canvas.releasePointerCapture(e.pointerId); } catch (_) {} });
canvas.addEventListener('pointermove', e => {
  if (!dragging) return;
  const dx = e.clientX - lastX, dy = e.clientY - lastY;
  lastX = e.clientX; lastY = e.clientY;
  camState.theta -= dx * 0.008;
  camState.phi = Math.min(Math.PI - 0.15, Math.max(0.15, camState.phi - dy * 0.006));
  applyCamera();
});
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  camState.dist = Math.min(4.0, Math.max(0.5, camState.dist * (1 + Math.sign(e.deltaY) * 0.08)));
  applyCamera();
}, { passive: false });

/* touch: two fingers = pinch zoom */
let pinchStart = null;
canvas.addEventListener('touchstart', e => {
  if (e.touches.length === 2) {
    pinchStart = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
  }
}, { passive: true });
canvas.addEventListener('touchmove', e => {
  if (e.touches.length === 2 && pinchStart) {
    const d = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
    camState.dist = Math.min(4.0, Math.max(0.5, camState.dist * (pinchStart / d)));
    pinchStart = d;
    applyCamera();
  }
}, { passive: true });

function preset(name) {
  if (name === 'iso') { camState.theta = -1.18; camState.phi = 1.03; camState.dist = 2.25; }
  if (name === 'front') { camState.theta = -Math.PI / 2; camState.phi = Math.PI / 2 - 0.10; camState.dist = 2.2; }
  if (name === 'side') { camState.theta = 0; camState.phi = Math.PI / 2 - 0.10; camState.dist = 2.2; }
  if (name === 'top') { camState.theta = -Math.PI / 2; camState.phi = 0.14; camState.dist = 2.3; }
  applyCamera();
}

/* ---------------- state ---------------- */
const state = {
  mode: 'play',
  demoIndex: 0,
  frame: 0,
  playing: true,
  speed: 1,
  q: DATA.demos[0].q[0].slice(0, 7),
  showTrail: true,
  showObjects: true,
};

/* ---------------- robot drawing ---------------- */
const upVec = new THREE.Vector3(0, 1, 0);
const tmpDir = new THREE.Vector3();
const tmpMid = new THREE.Vector3();
const tmpQuat = new THREE.Quaternion();

function placeSegment(mesh, a, b, radius) {
  const A = new THREE.Vector3(a[0], a[1], a[2]);
  const B = new THREE.Vector3(b[0], b[1], b[2]);
  tmpDir.subVectors(B, A);
  const len = tmpDir.length();
  tmpMid.addVectors(A, B).multiplyScalar(0.5);
  mesh.position.copy(tmpMid);
  mesh.quaternion.setFromUnitVectors(upVec, tmpDir.clone().normalize());
  mesh.scale.set(radius, Math.max(len, 1e-4), radius);
}

function drawRobot(q, width) {
  const frames = fkFrames(q);
  const pts = frames.map(posOf);
  for (let i = 0; i < 7; i++) {
    placeSegment(links[i], pts[i], pts[i + 1], links[i].userData.radius);
    joints[i].position.set(pts[i][0], pts[i][1], pts[i + 1] ? pts[i][2] : 0);
    const r = joints[i].userData.radius;
    joints[i].scale.setScalar(i === 0 ? r * 1.25 : r);
  }
  // wrist: last DH frame -> flange
  placeSegment(wrist, pts[7], pts[8], wrist.userData.radius);

  // hand: flange frame + yaw
  const Tf = frames[8];
  const M = mul(Tf, rz(YAW));
  const handPos = posOf(M);
  const zAxis = colOf(M, 2);
  const yAxis = colOf(M, 1);
  palm.position.set(
    handPos[0] + zAxis[0] * 0.048,
    handPos[1] + zAxis[1] * 0.048,
    handPos[2] + zAxis[2] * 0.048);
  const m4 = new THREE.Matrix4().set(M[0], M[1], M[2], M[3], M[4], M[5], M[6], M[7],
                                     M[8], M[9], M[10], M[11], M[12], M[13], M[14], M[15]);
  palm.quaternion.setFromRotationMatrix(m4);
  for (let s = 0; s < 2; s++) {
    const sign = s === 0 ? 1 : -1;
    const off = width / 2 + 0.008;
    fingers[s].position.set(
      handPos[0] + zAxis[0] * 0.085 + yAxis[0] * off * sign,
      handPos[1] + zAxis[1] * 0.085 + yAxis[1] * off * sign,
      handPos[2] + zAxis[2] * 0.085 + yAxis[2] * off * sign);
    fingers[s].quaternion.copy(palm.quaternion);
  }
  eeMark.position.set(pts[9][0], pts[9][1], pts[9][2]);
  return pts;
}

/* ---------------- playback ---------------- */
const demoSelect = document.getElementById('demoSelect');
DATA.demos.forEach((d, i) => {
  const o = document.createElement('option');
  o.value = i;
  o.textContent = `${d.name}  ·  ${d.q.length} frames`;
  demoSelect.appendChild(o);
});

function loadDemo(i) {
  state.demoIndex = i;
  state.frame = 0;
  const d = DATA.demos[i];
  buildTrail(d.q.length);
  // pre-fill trail colours (time gradient)
  const c1 = new THREE.Color(0x1d4ed8), c2 = new THREE.Color(0x38bdf8), c3 = new THREE.Color(0xf472b6);
  for (let k = 0; k < d.q.length; k++) {
    const u = k / Math.max(1, d.q.length - 1);
    const col = u < 0.5 ? c1.clone().lerp(c2, u * 2) : c2.clone().lerp(c3, (u - 0.5) * 2);
    trailColors[k*3] = col.r; trailColors[k*3+1] = col.g; trailColors[k*3+2] = col.b;
  }
  trail.geometry.attributes.color.needsUpdate = true;
  const timeline = document.getElementById('timeline');
  timeline.max = d.q.length - 1;
  timeline.value = 0;
  document.getElementById('frameLabel').textContent = `0 / ${d.q.length - 1}`;
}

function setFrame(f) {
  const d = DATA.demos[state.demoIndex];
  const n = d.q.length;
  state.frame = Math.min(n - 1, Math.max(0, f));
  const i0 = Math.floor(state.frame), i1 = Math.min(n - 1, i0 + 1), u = state.frame - i0;
  const q0 = d.q[i0], q1 = d.q[i1];
  const q = q0.map((v, k) => v + (q1[k] - v) * u);
  state.q = q;
  const width = q[7];                       // finger opening (both fingers move together)
  drawRobot(q.slice(0, 7), width);

  // trail up to the current frame
  for (let k = 0; k <= i0; k++) {
    trailPositions[k*3] = d.eef[k][0];
    trailPositions[k*3+1] = d.eef[k][1];
    trailPositions[k*3+2] = d.eef[k][2];
  }
  trail.geometry.setDrawRange(0, i0 + 1);
  trail.geometry.attributes.position.needsUpdate = true;

  const cp = d.cube[i0], bp = d.box[i0];
  cube.position.set(cp[0], cp[1], cp[2]);
  boxGroup.position.set(bp[0], bp[1], bp[2]);
  cube.visible = boxGroup.visible = state.showObjects;

  document.getElementById('timeline').value = state.frame;
  document.getElementById('frameLabel').textContent = `${i0} / ${n - 1}`;
  updateHud(q);
}

/* ---------------- HUD ---------------- */
function updateHud(q) {
  const T = fk(q.slice(0, 7));
  const p = posOf(T);
  document.getElementById('eeX').textContent = p[0].toFixed(3);
  document.getElementById('eeY').textContent = p[1].toFixed(3);
  document.getElementById('eeZ').textContent = p[2].toFixed(3);
  const bars = document.getElementById('jointBars');
  if (bars.children.length === 0) {
    for (let i = 0; i < 7; i++) {
      const wrap = document.createElement('div');
      wrap.className = 'bar';
      wrap.innerHTML = `<span>q${i+1}</span><div class="track"><i></i></div>`;
      bars.appendChild(wrap);
    }
  }
  for (let i = 0; i < 7; i++) {
    const u = (q[i] - QMIN[i]) / (QMAX[i] - QMIN[i]);
    const el = bars.children[i].querySelector('i');
    el.style.width = `${Math.max(2, Math.min(100, u * 100))}%`;
    bars.children[i].querySelector('span').textContent = `q${i+1} ${q[i].toFixed(2)}`;
  }
}

/* ---------------- tabs ---------------- */
document.querySelectorAll('.tabs button').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tabs button').forEach(b => b.classList.toggle('active', b === btn));
    const tab = btn.dataset.tab;
    state.mode = tab;
    ['play', 'fk', 'geo', 'alg', 'jac'].forEach(t => {
      document.getElementById(`tab-${t}`).hidden = (t !== tab);
    });
    document.querySelector('.panel').classList.toggle('wide', tab !== 'play');
    document.getElementById('timelineWrap').style.display = tab === 'play' ? '' : 'none';
    if (tab === 'fk') initFk();
    if (tab === 'geo') initGeo();
    if (tab === 'alg') initAlg();
    if (tab === 'jac') initJac();
  });
});

/* ---------------- playback controls ---------------- */
demoSelect.addEventListener('change', e => { loadDemo(Number(e.target.value)); setFrame(0); });
document.getElementById('timeline').addEventListener('input', e => {
  state.playing = false;
  document.getElementById('playBtn').textContent = '▶';
  setFrame(Number(e.target.value));
});
document.getElementById('playBtn').addEventListener('click', () => {
  state.playing = !state.playing;
  document.getElementById('playBtn').textContent = state.playing ? '❚❚' : '▶';
});
document.querySelectorAll('.speed button').forEach(b => {
  b.addEventListener('click', () => {
    state.speed = Number(b.dataset.speed);
    document.querySelectorAll('.speed button').forEach(x => x.classList.toggle('active', x === b));
  });
});
document.querySelectorAll('.preset button').forEach(b => {
  b.addEventListener('click', () => preset(b.dataset.preset));
});
document.getElementById('toggleTrail').addEventListener('change', e => { state.showTrail = e.target.checked; trail.visible = state.showTrail; });
document.getElementById('toggleObjects').addEventListener('change', e => { state.showObjects = e.target.checked; });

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

/* ---------------- joint sliders, shared by the four method tabs ---------------- */
const sliderSets = {};

function buildSliders(hostId, rerender) {
  let set = sliderSets[hostId];
  if (!set) {
    const host = document.getElementById(hostId);
    set = [];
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
        rerender();
      });
      set.push({ input, out });
    }
    sliderSets[hostId] = set;
  }
  for (let i = 0; i < 7; i++) {
    set[i].input.value = state.q[i];
    set[i].out.textContent = Number(state.q[i]).toFixed(2);
  }
}

function initFk() { buildSliders('fkSliders', renderFk); renderFk(); }
function initGeo() { buildSliders('geoSliders', renderGeo); renderGeo(); }
function initAlg() { buildSliders('algSliders', renderAlg); renderAlg(); }
function initJac() { buildSliders('jacSliders', renderJac); renderJac(); }

/* ---------------- the other two closed-form routes ---------------- */
const D1 = DH[0][2], L_UP = DH[2][2], L_EL = DH[3][1];
const L_WR = DH[4][2], L_HAND = DH[6][1], L_TOOL = FLANGE + TOOL;
const vadd = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const vscale = (a, k) => [a[0] * k, a[1] * k, a[2] * k];

/* geometric route: link vectors in the waist frame */
function geoParts(q) {
  const s = q.map(Math.sin), c = q.map(Math.cos);
  const er = [c[0], s[0], 0], el = [-s[0], c[0], 0], ez = [0, 0, 1];
  const w2 = vadd(vscale(er, c[1]), vscale(ez, -s[1]));
  const u2 = vadd(vscale(er, s[1]), vscale(ez, c[1]));
  const r3x = vadd(vscale(w2, c[2]), vscale(el, s[2]));
  const r3y = vadd(vscale(w2, -s[2]), vscale(el, c[2]));
  const r3z = u2;
  const r4x = vadd(vscale(r3x, c[3]), vscale(r3z, s[3]));
  const r4y = vadd(vscale(r3x, -s[3]), vscale(r3z, c[3]));
  const r4z = vscale(r3y, -1);
  const r6x = vadd(vadd(vscale(r4x, c[4] * c[5]), vscale(r4y, s[5])), vscale(r4z, -s[4] * c[5]));
  const r6y = vadd(vadd(vscale(r4x, -s[5] * c[4]), vscale(r4y, c[5])), vscale(r4z, s[5] * s[4]));
  const r6z = vadd(vscale(r4x, s[4]), vscale(r4z, c[4]));
  const r7x = vadd(vscale(r6x, c[6]), vscale(r6z, s[6]));
  const r7y = vadd(vscale(r6x, -s[6]), vscale(r6z, c[6]));
  const r7z = vscale(r6y, -1);
  return { er, el, ez, w2, u2, r3x, r3y, r4x, r4y, r4z, r6x, r6y, r7x, r7y, r7z };
}

/* hand yaw and tool offset, applied to the frame of link 7 */
function toolFrame(cols, p) {
  const cy = Math.cos(YAW), sy = Math.sin(YAW);
  const x = vadd(vscale(cols[0], cy), vscale(cols[1], sy));
  const y = vadd(vscale(cols[0], -sy), vscale(cols[1], cy));
  const z = cols[2];
  return [x[0], y[0], z[0], p[0],
          x[1], y[1], z[1], p[1],
          x[2], y[2], z[2], p[2],
          0, 0, 0, 1];
}

const LINK_TERMS = [
  [L_UP, 'upper arm', 'u2'], [L_EL, 'elbow offset', 'R3x'],
  [-L_EL, 'elbow offset back', 'R4x'], [L_WR, 'forearm', 'R4y'],
  [L_HAND, 'hand', 'R6x'], [L_TOOL, 'tool', 'R7z'],
];

function fkGeo(q) {
  const g = geoParts(q);
  const p = [0, 0, D1];
  const vecs = [g.u2, g.r3x, g.r4x, g.r4y, g.r6x, g.r7z];
  for (let i = 0; i < LINK_TERMS.length; i++) {
    const k = LINK_TERMS[i][0], v = vecs[i];
    p[0] += k * v[0]; p[1] += k * v[1]; p[2] += k * v[2];
  }
  return toolFrame([g.r7x, g.r7y, g.r7z], p);
}

/* algebraic route: the same chain written as scalar components */
function algParts(q) {
  const s = q.map(Math.sin), c = q.map(Math.cos);
  const s1 = s[0], s2 = s[1], s3 = s[2], s4 = s[3], s5 = s[4], s6 = s[5], s7 = s[6];
  const c1 = c[0], c2 = c[1], c3 = c[2], c4 = c[3], c5 = c[4], c6 = c[5], c7 = c[6];
  const u2 = [s2, 0, c2], w2 = [c2, 0, -s2];
  const r3x = [c3 * w2[0], s3, c3 * w2[2]];
  const r3y = [-s3 * w2[0], c3, -s3 * w2[2]];
  const r3z = u2;
  const mix = (a, b, ka, kb) => [ka * a[0] + kb * b[0], ka * a[1] + kb * b[1], ka * a[2] + kb * b[2]];
  const r4x = mix(r3x, r3z, c4, s4);
  const r4y = mix(r3x, r3z, -s4, c4);
  const r4z = [-r3y[0], -r3y[1], -r3y[2]];
  const r6x = [0, 1, 2].map(k => c5 * c6 * r4x[k] + s6 * r4y[k] - s5 * c6 * r4z[k]);
  const r6y = [0, 1, 2].map(k => -s6 * c5 * r4x[k] + c6 * r4y[k] + s6 * s5 * r4z[k]);
  const r6z = [0, 1, 2].map(k => s5 * r4x[k] + c5 * r4z[k]);
  const r7x = [0, 1, 2].map(k => c7 * r6x[k] + s7 * r6z[k]);
  const r7y = [0, 1, 2].map(k => -s7 * r6x[k] + c7 * r6z[k]);
  const r7z = [-r6y[0], -r6y[1], -r6y[2]];
  return { s1, c1, u2, w2, r3x, r3y, r4x, r4y, r4z, r6x, r6y, r6z, r7x, r7y, r7z };
}

function fkAlg(q) {
  const g = algParts(q);
  const vecs = [g.u2, g.r3x, g.r4x, g.r4y, g.r6x, g.r7z];
  let radial = 0, lateral = 0, vertical = D1;
  for (let i = 0; i < LINK_TERMS.length; i++) {
    const k = LINK_TERMS[i][0], v = vecs[i];
    radial += k * v[0]; lateral += k * v[1]; vertical += k * v[2];
  }
  const toBase = v => [g.c1 * v[0] - g.s1 * v[1], g.s1 * v[0] + g.c1 * v[1], v[2]];
  const p = [g.c1 * radial - g.s1 * lateral, g.s1 * radial + g.c1 * lateral, vertical];
  return { T: toolFrame([toBase(g.r7x), toBase(g.r7y), toBase(g.r7z)], p),
           radial, lateral, vertical, parts: g };
}

/* how far apart are the three answers, in nanometres */
function compareStrip() {
  const q = state.q.slice(0, 7);
  const P = { DH: posOf(fkFrames(q)[9]), geometric: posOf(fkGeo(q)), algebraic: posOf(fkAlg(q)) };
  const names = Object.keys(P);
  let worst = 0;
  for (let i = 0; i < names.length; i++) {
    for (let j = i + 1; j < names.length; j++) {
      const a = P[names[i]], b = P[names[j]];
      worst = Math.max(worst, Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]));
    }
  }
  let h = '<div class="chainrows">';
  for (const k of names) {
    h += `<span>${k}: (${fmt(P[k][0], 6)}, ${fmt(P[k][1], 6)}, ${fmt(P[k][2], 6)}) m</span>`;
  }
  h += '</div>';
  h += `<div class="pose"><span>largest difference between the three routes</span><b>${(worst * 1e9).toFixed(2)} nm</b></div>`;
  return h;
}

function renderGeo() {
  const q = state.q.slice(0, 7);
  const g = geoParts(q);
  const T = fkGeo(q);
  document.getElementById('geoQ').textContent = 'q = ' + fmtVec(q, 3) + ' rad';
  const vecs = [g.u2, g.r3x, g.r4x, g.r4y, g.r6x, g.r7z];
  let h = '<div class="chainexpr">e<sub>r</sub> = (c1, s1, 0) · e<sub>l</sub> = (−s1, c1, 0) · e<sub>z</sub> = (0, 0, 1)</div>';
  h += '<div class="chainrows">';
  h += `<span>e<sub>r</sub> = (${fmt(g.er[0], 3)}, ${fmt(g.er[1], 3)}, ${fmt(g.er[2], 3)})</span>`;
  h += `<span>e<sub>l</sub> = (${fmt(g.el[0], 3)}, ${fmt(g.el[1], 3)}, ${fmt(g.el[2], 3)})</span>`;
  h += `<span>u2 = s2 e<sub>r</sub> + c2 e<sub>z</sub> = (${fmt(g.u2[0], 3)}, ${fmt(g.u2[1], 3)}, ${fmt(g.u2[2], 3)})</span>`;
  h += `<span>w2 = c2 e<sub>r</sub> − s2 e<sub>z</sub> = (${fmt(g.w2[0], 3)}, ${fmt(g.w2[1], 3)}, ${fmt(g.w2[2], 3)})</span>`;
  h += '</div>';
  h += '<div class="mathhead">Link vectors</div>';
  for (let i = 0; i < LINK_TERMS.length; i++) {
    const k = LINK_TERMS[i][0], v = vecs[i];
    h += `<div class="step"><div class="steptitle">${LINK_TERMS[i][1]}: ${k >= 0 ? '+' : '−'}${fmt(Math.abs(k), 4)} m · ${LINK_TERMS[i][2]}</div>`;
    h += `<div class="stepparams">(${fmt(k * v[0], 4)}, ${fmt(k * v[1], 4)}, ${fmt(k * v[2], 4)}) m</div></div>`;
  }
  document.getElementById('geoSteps').innerHTML = h;

  const p = posOf(T);
  document.getElementById('geoSum').innerHTML =
    `<div class="chainexpr">p = (0, 0, ${fmt(D1, 3)}) + Σ link vectors</div>` +
    `<div class="pose"><span>tool centre point</span><b>x ${fmt(p[0], 4)} m · y ${fmt(p[1], 4)} m · z ${fmt(p[2], 4)} m</b></div>` +
    `<div class="pose"><span>in millimetres</span><b>(${fmt(p[0] * 1000, 1)}, ${fmt(p[1] * 1000, 1)}, ${fmt(p[2] * 1000, 1)}) mm</b></div>`;
  document.getElementById('geoCompare').innerHTML = compareStrip();
}

function renderAlg() {
  const q = state.q.slice(0, 7);
  const a = fkAlg(q);
  const g = a.parts;
  document.getElementById('algQ').textContent = 'q = ' + fmtVec(q, 3) + ' rad';
  let h = '<div class="chainexpr">every direction resolved into (radial, lateral, vertical) before the sum</div>';
  h += '<div class="chainrows">';
  h += `<span>u2 = (s2, 0, c2) = (${fmt(g.u2[0], 3)}, ${fmt(g.u2[1], 3)}, ${fmt(g.u2[2], 3)})</span>`;
  h += `<span>R3x = (c3c2, s3, −c3s2) = (${fmt(g.r3x[0], 3)}, ${fmt(g.r3x[1], 3)}, ${fmt(g.r3x[2], 3)})</span>`;
  h += `<span>R4x = c4 R3x + s4 R3z = (${fmt(g.r4x[0], 3)}, ${fmt(g.r4x[1], 3)}, ${fmt(g.r4x[2], 3)})</span>`;
  h += `<span>R4y = −s4 R3x + c4 R3z = (${fmt(g.r4y[0], 3)}, ${fmt(g.r4y[1], 3)}, ${fmt(g.r4y[2], 3)})</span>`;
  h += `<span>R6x = c5c6 R4x + s6 R4y − s5c6 R4z = (${fmt(g.r6x[0], 3)}, ${fmt(g.r6x[1], 3)}, ${fmt(g.r6x[2], 3)})</span>`;
  h += `<span>R7z = −R6y = (${fmt(g.r7z[0], 3)}, ${fmt(g.r7z[1], 3)}, ${fmt(g.r7z[2], 3)})</span>`;
  h += '</div>';
  h += '<div class="mathhead">The three sums</div>';
  h += `<div class="pose"><span>radial</span><b>r = ${fmt(a.radial, 5)} m</b></div>`;
  h += `<div class="pose"><span>lateral</span><b>l = ${fmt(a.lateral, 5)} m</b></div>`;
  h += `<div class="pose"><span>vertical</span><b>z = ${fmt(a.vertical, 5)} m</b></div>`;
  h += '<div class="mathhead">Back to the base frame</div>';
  const par = v => (v < 0 ? `(${fmt(v, 4)})` : fmt(v, 4));
  h += `<div class="chainexpr">x = c1 r − s1 l = ${par(g.c1)}·${par(a.radial)} − ${par(g.s1)}·${par(a.lateral)} = ${fmt(a.T[3], 5)} m</div>`;
  h += `<div class="chainexpr">y = s1 r + c1 l = ${par(g.s1)}·${par(a.radial)} + ${par(g.c1)}·${par(a.lateral)} = ${fmt(a.T[7], 5)} m</div>`;
  h += `<div class="chainexpr">z = ${fmt(a.vertical, 5)} m</div>`;
  document.getElementById('algSteps').innerHTML = h;
  document.getElementById('algCompare').innerHTML = compareStrip();
}

/* jacobian route: joint rates in, tool velocity out */
function renderJac() {
  const q = state.q.slice(0, 7);
  const J = jacobian(q);
  const d = DATA.demos[state.demoIndex];
  const f = Math.max(1, Math.min(d.q.length - 2, Math.round(state.frame)));
  const dt = DATA.meta.dt;
  const qd = [0, 1, 2, 3, 4, 5, 6].map(k => (d.q[f + 1][k] - d.q[f - 1][k]) / (2 * dt));
  const twist = [0, 1, 2, 3, 4, 5].map(r => {
    let s = 0;
    for (let k = 0; k < 7; k++) s += J[r][k] * qd[k];
    return s;
  });
  const vRec = [0, 1, 2].map(k => (d.eef[f + 1][k] - d.eef[f - 1][k]) / (2 * dt));
  const err = Math.hypot(twist[0] - vRec[0], twist[1] - vRec[1], twist[2] - vRec[2]);
  const speed = Math.hypot(vRec[0], vRec[1], vRec[2]);

  document.getElementById('jacQ').textContent =
    'q = ' + fmtVec(q, 3) + ' rad  ·  q_dot = ' + fmtVec(qd, 2) + ' rad/s';
  let h = '<table class="jmat"><tr><th></th>' + [1, 2, 3, 4, 5, 6, 7].map(k => `<th>q${k}</th>`).join('') + '</tr>';
  const rowNames = ['vx', 'vy', 'vz', 'wx', 'wy', 'wz'];
  for (let r = 0; r < 6; r++) {
    h += `<tr><th>${rowNames[r]}</th>` + J[r].map(v => `<td>${fmt(v, 3)}</td>`).join('') + '</tr>';
  }
  h += '</table>';
  document.getElementById('jacMat').innerHTML = h;
  document.getElementById('jacTwist').innerHTML =
    `<div class="pose"><span>linear velocity J q_dot</span><b>(${fmt(twist[0], 4)}, ${fmt(twist[1], 4)}, ${fmt(twist[2], 4)}) m/s</b></div>` +
    `<div class="pose"><span>angular velocity</span><b>(${fmt(twist[3], 3)}, ${fmt(twist[4], 3)}, ${fmt(twist[5], 3)}) rad/s</b></div>` +
    `<div class="pose"><span>speed</span><b>${fmt(Math.hypot(twist[0], twist[1], twist[2]) * 1000, 1)} mm/s</b></div>`;
  document.getElementById('jacCheck').innerHTML =
    `<div class="pose"><span>recorded velocity, same frame</span><b>(${fmt(vRec[0], 4)}, ${fmt(vRec[1], 4)}, ${fmt(vRec[2], 4)}) m/s</b></div>` +
    `<div class="pose"><span>difference</span><b>${fmt(err * 1000, 2)} mm/s on a speed of ${fmt(speed * 1000, 1)} mm/s</b></div>`;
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

/* ---------------- resize + loop ---------------- */
function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);

const clock = new THREE.Clock();
let lam = 0.1;

function tick() {
  const dt = Math.min(clock.getDelta(), 0.05);

  if (state.mode === 'play' && state.playing) {
    const d = DATA.demos[state.demoIndex];
    state.frame += dt * 30 * state.speed;
    if (state.frame >= d.q.length - 1) state.frame = 0;
    setFrame(state.frame);
  }

  renderer.render(scene, camera);
  requestAnimationFrame(tick);
}

/* ---------------- boot ---------------- */
window.addEventListener('error', e => {
  const el = document.getElementById('err');
  el.hidden = false;
  el.textContent = 'JS error: ' + e.message;
});

loadDemo(0);
setFrame(0);
resize();
tick();

/* deep-link for screenshots and sharing: #demo=2&frame=120&tab=geo */
(function applyHash() {
  const h = new URLSearchParams(location.hash.replace('#', ''));
  if (h.has('demo')) { loadDemo(Number(h.get('demo'))); }
  if (h.has('frame')) { state.playing = false; setFrame(Number(h.get('frame'))); }
  if (h.has('tab')) {
    const b = document.querySelector(`.tabs button[data-tab="${h.get('tab')}"]`);
    if (b) b.click();
  }
  document.getElementById('ready').textContent = 'ready';
})();
