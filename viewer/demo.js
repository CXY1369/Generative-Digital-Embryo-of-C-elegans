import * as THREE from 'three';
import { OrbitControls } from './vendor/three-0.170.0/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from './vendor/three-0.170.0/examples/jsm/loaders/GLTFLoader.js';
import { DemoHud } from './demo-hud.js';
import { Section } from './section.js';

const DATA = './data/demo_baseline/';
const COMPASS_SIZE = 82;
const COMPASS_INSET = 14;
const $ = id => document.getElementById(id);
const view = $('view');
const timeline = $('timeline');
const clip = $('clip');
const status = $('view-status');
const loader = new GLTFLoader();
const scene = new THREE.Scene();
const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, .1, 800);
const direction = new THREE.Vector3(.32, .44, 1).normalize();
const compassScene = new THREE.Scene();
const compassCamera = new THREE.OrthographicCamera(-14, 14, 14, -14, .1, 100);
const axes = [
  { label: '+AP', direction: new THREE.Vector3(1, 0, 0), color: '#a73f35' },
  { label: '+DV', direction: new THREE.Vector3(0, 1, 0), color: '#26794f' },
  { label: '−LR', direction: new THREE.Vector3(0, 0, 1), color: '#365d9e' },
];
const nuclei = new THREE.Group();
const nucleusGeometry = new THREE.SphereGeometry(.37, 12, 8);
const plane = new THREE.Plane(new THREE.Vector3(0, -1, 0), Number(clip.max));
const clipPlanes = [];
const nucleusMaterial = new THREE.MeshBasicMaterial({
  color: '#192b38', depthTest: false, depthWrite: false, clippingPlanes: clipPlanes,
});
const section = new Section(scene, plane, clipPlanes);
const raycaster = new THREE.Raycaster();
const hud = new DemoHud();

for (const axis of axes) {
  compassScene.add(new THREE.ArrowHelper(axis.direction, new THREE.Vector3(), 9, axis.color, 1.7, 1.3));
}
const key = new THREE.DirectionalLight('#fff8eb', 2.1);
key.position.set(-25, 65, 55);
const fill = new THREE.DirectionalLight('#eef4ff', .8);
fill.position.set(45, 10, -45);
scene.add(new THREE.HemisphereLight('#ffffff', '#9caeaa', 2), key, fill, nuclei);

let index;
let colors;
let renderer;
let controls;
let width;
let height;
let record;
let active;
let requestId = 0;
let radius = 12;
let messages = ['正在加载几何基线…'];
let pendingDraw = 0;

function renderSoon() {
  if (!pendingDraw) pendingDraw = requestAnimationFrame(() => {
    pendingDraw = 0;
    draw();
  });
}

function draw() {
  if (!width || !height) return;
  const hudBottom = hud.paint(index?.title ?? '几何基线', index?.labels ?? [], messages);
  const viewTop = Math.min(hudBottom + 8, height * .74);
  const usableHeight = Math.max(height - viewTop - 16, 1);
  const scale = Math.max(6, radius * 2.55) / Math.max(1, Math.min(width - 26, usableHeight));
  const centerY = viewTop + usableHeight / 2;
  camera.left = -width * scale / 2;
  camera.right = width * scale / 2;
  camera.top = centerY * scale;
  camera.bottom = (centerY - height) * scale;
  camera.updateProjectionMatrix();

  renderer.setViewport(0, 0, width, height);
  renderer.clear();
  if (active) {
    renderer.render(scene, camera);
    compassCamera.position.copy(camera.position).sub(controls.target).setLength(42);
    compassCamera.up.copy(camera.up);
    compassCamera.lookAt(0, 0, 0);
    compassCamera.updateMatrixWorld();
    renderer.clearDepth();
    renderer.setViewport(COMPASS_INSET, COMPASS_INSET, COMPASS_SIZE, COMPASS_SIZE);
    renderer.render(compassScene, compassCamera);
    hud.paintCompass(axes, compassCamera, COMPASS_SIZE, COMPASS_INSET);
  }
  hud.render(renderer);
}

function resize() {
  width = view.clientWidth;
  height = view.clientHeight;
  if (!width || !height) return;
  const pixelRatio = Math.min(window.devicePixelRatio, 2);
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(width, height, false);
  hud.resize(width, height, pixelRatio);
  renderSoon();
}

function fit(bounds) {
  const sphere = bounds.getBoundingSphere(new THREE.Sphere());
  radius = Math.max(sphere.radius, 1);
  const offset = camera.position.clone().sub(controls.target).normalize();
  controls.target.copy(sphere.center);
  camera.position.copy(sphere.center).addScaledVector(offset, Math.max(36, radius * 3));
  camera.zoom = 1;
  controls.update();
}

function setMessages(lines) {
  messages = lines;
  status.textContent = [index?.title, ...(index?.labels ?? []), ...messages].filter(Boolean).join('。');
  status.classList.toggle('status-in-canvas', Boolean(renderer));
  if (renderer) renderSoon();
}

function frameMessages(entry, more) {
  const first = entry === index.frames[0] ? '实测起点' : '模拟核';
  const notices = [];
  if (entry.status === 'bad_sites' || entry.status === 'infeasible') notices.push('该帧划分失败');
  if (entry.n_zero === entry.n_nuclei) notices.push('全部为空');
  else if (entry.n_zero > 0) notices.push(`有 ${entry.n_zero} 个核未分到区域（核仍在）`);
  if (entry.status === 'not_converged') notices.push('未收敛');
  if (more) notices.push(more);
  const lines = [`第 ${entry.frame} 帧 · ${first} · ${entry.n_nuclei} 个核`];
  if (notices.length) lines.push(notices.join('｜'));
  if (index.trajectory_failure) lines.push(`轨迹在第 ${index.trajectory_failure.frame} 帧推进失败`);
  setMessages(lines);
}

function setSelection(name) {
  const cell = name && index.cells[name];
  $('selection-name').textContent = cell ? name : '点击网格选中细胞';
  $('cell-fields').hidden = !cell;
  if (cell) {
    $('cell-group').textContent = cell.group;
    $('cell-mother').textContent = cell.mother ?? '—';
    $('cell-span').textContent = `${cell.birth_frame}–${cell.end_frame}`;
  }
  for (const mesh of record?.meshes ?? []) {
    mesh.material.emissive.set(mesh.userData.cell === name ? '#366b60' : '#000000');
    mesh.material.emissiveIntensity = .3;
  }
  renderSoon();
}

function dispose(root) {
  const geometries = new Set();
  const materials = new Set();
  root.traverse(node => {
    if (!node.isMesh) return;
    geometries.add(node.geometry);
    for (const material of [node.material].flat()) materials.add(material);
  });
  for (const geometry of geometries) geometry.dispose();
  for (const material of materials) material.dispose();
}

function applyClip() {
  const cut = Number(clip.value);
  const cutting = Boolean(record) && cut < Number(clip.max);
  plane.constant = cut;
  clipPlanes.length = 0;
  if (cutting) clipPlanes.push(plane);
  $('clip-value').textContent = cutting ? `DV ≤ ${cut} µm` : '关闭';
  if (record) section.update(record, cutting);
  renderSoon();
}

function placeNuclei(rows) {
  nuclei.clear();
  const bounds = new THREE.Box3();
  for (const [, x, y, z] of rows) {
    const marker = new THREE.Mesh(nucleusGeometry, nucleusMaterial);
    marker.position.set(x, y, z);
    marker.renderOrder = 100;
    nuclei.add(marker);
    bounds.expandByPoint(marker.position);
  }
  return bounds;
}

async function showFrame(entry) {
  const id = ++requestId;
  const fitMesh = !record;
  if (record) {
    section.reset(undefined);
    scene.remove(record.root);
    dispose(record.root);
    record = undefined;
  }
  const rows = index.nuclei[entry.frame];
  const bounds = placeNuclei(rows);
  active = entry;
  setSelection(undefined);
  clip.disabled = true;
  applyClip();
  $('frame-readout').textContent = `第 ${entry.frame} 帧 · ${entry.n_nuclei} 个核`;
  if (entry.glb === null) {
    fit(bounds);
    frameMessages(entry);
    return;
  }
  if (fitMesh) fit(bounds);
  frameMessages(entry, '正在加载区域网格…');
  let root;
  try {
    ({ scene: root } = await loader.loadAsync(DATA + entry.glb));
    if (id !== requestId) {
      dispose(root);
      return;
    }
    const expected = new Set(rows.map(([name]) => name));
    const meshes = [];
    root.traverse(node => {
      if (!node.isMesh) return;
      if (!expected.delete(node.name)) throw new Error('网格细胞名与索引不符');
      meshes.push(node);
    });
    if (meshes.length !== entry.n_nuclei - entry.n_zero) throw new Error('网格数量与索引不符');
    const originalMaterials = new Set();
    for (const mesh of meshes) {
      originalMaterials.add(mesh.material);
      mesh.userData.cell = mesh.name;
      const group = index.cells[mesh.name].group;
      mesh.material = new THREE.MeshStandardMaterial({
        color: colors[group] ?? colors.unnamed, roughness: .8, flatShading: true, clippingPlanes: clipPlanes,
      });
    }
    for (const material of originalMaterials) material.dispose();
    record = { root, meshes };
    scene.add(root);
    root.updateMatrixWorld(true);
    if (fitMesh) fit(bounds.union(new THREE.Box3().setFromObject(root)));
    clip.disabled = false;
    applyClip();
    frameMessages(entry);
  } catch {
    if (root) {
      section.reset(undefined);
      scene.remove(root);
      dispose(root);
    }
    if (id !== requestId) return;
    record = undefined;
    clip.disabled = true;
    applyClip();
    fit(bounds);
    frameMessages(entry, '该帧网格加载失败');
  }
}

function bindCanvas() {
  const canvas = renderer.domElement;
  let pointer;
  canvas.addEventListener('pointerdown', event => {
    pointer = event.button === 0 ? [event.clientX, event.clientY] : undefined;
  });
  canvas.addEventListener('pointerup', event => {
    if (!record || !pointer || Math.hypot(event.clientX - pointer[0], event.clientY - pointer[1]) > 4) return;
    if (clipPlanes.length) {
      setSelection(section.pick(renderer, camera, event, [nuclei]));
    } else {
      const box = canvas.getBoundingClientRect();
      raycaster.setFromCamera({ x: 2 * (event.clientX - box.left) / box.width - 1,
                                y: 1 - 2 * (event.clientY - box.top) / box.height }, camera);
      setSelection(raycaster.intersectObjects(record.meshes, false)[0]?.object.userData.cell);
    }
  });
  $('export').addEventListener('click', () => {
    draw();
    const image = canvas.toDataURL('image/png');
    const link = document.createElement('a');
    link.href = image;
    link.download = active ? `demo_baseline-frame-${String(active.frame).padStart(3, '0')}.png` : 'demo_baseline.png';
    link.click();
  });
  $('export').disabled = false;
}

function checkIndex(data) {
  if (data.dataset !== 'demo_baseline' || typeof data.title !== 'string' ||
      !Array.isArray(data.labels) || data.labels.length !== 2 || data.labels.some(x => typeof x !== 'string') ||
      !Array.isArray(data.frames) || !data.nuclei || !data.cells) throw new Error('演示索引不匹配');
  const failure = data.trajectory_failure;
  if (failure !== null && (!failure || !Number.isSafeInteger(failure.frame))) throw new Error('演示轨迹状态无效');
  let last = -Infinity;
  for (const entry of data.frames) {
    const filename = `frame_${String(entry.frame).padStart(3, '0')}.glb`;
    const rows = data.nuclei[entry.frame];
    const partitionFailed = entry.status === 'bad_sites' || entry.status === 'infeasible';
    const validSolve = ['converged', 'not_converged'].includes(entry.status) &&
      Number.isSafeInteger(entry.n_zero) && entry.n_zero >= 0 && entry.n_zero <= entry.n_nuclei;
    const expectedFile = partitionFailed || entry.n_zero === entry.n_nuclei ? null : filename;
    if (!Number.isSafeInteger(entry.frame) || entry.frame < 0 || entry.frame <= last ||
        !Number.isSafeInteger(entry.n_nuclei) || entry.n_nuclei < 1 ||
        !Array.isArray(rows) || rows.length !== entry.n_nuclei ||
        rows.some(row => !Array.isArray(row) || row.length !== 4 || typeof row[0] !== 'string' ||
          !Object.hasOwn(data.cells, row[0]) || !row.slice(1).every(Number.isFinite)) ||
        !(partitionFailed ? entry.n_zero === null : validSolve) || entry.glb !== expectedFile) {
      throw new Error('演示帧索引无效');
    }
    last = entry.frame;
  }
  return data;
}

async function fetchJson(url, message) {
  try {
    const response = await fetch(url);
    if (!response.ok) throw new Error();
    return await response.json();
  } catch {
    throw new Error(message);
  }
}

async function start() {
  if (new URLSearchParams(location.search).has('surface')) throw new Error('几何基线不支持表面档位参数');
  renderer = new THREE.WebGLRenderer({ antialias: true, stencil: true });
  renderer.autoClear = false;
  renderer.localClippingEnabled = true;
  renderer.setClearColor('#eef4f2');
  renderer.domElement.setAttribute('aria-label', '三维演示，可旋转、缩放、平移和点选');
  view.prepend(renderer.domElement);
  camera.position.copy(direction).multiplyScalar(70);
  controls = new OrbitControls(camera, renderer.domElement);
  controls.addEventListener('change', renderSoon);
  setMessages(messages);
  bindCanvas();
  new ResizeObserver(resize).observe(view);
  window.addEventListener('resize', resize);
  resize();

  index = checkIndex(await fetchJson(DATA + 'index.json', '演示索引加载失败'));
  if (!index.frames.length) {
    setMessages(['起点初始化失败']);
    return;
  }
  colors = (await fetchJson('./palette.json', '谱系色表加载失败')).founder;
  timeline.max = String(index.frames.length - 1);
  timeline.disabled = false;
  $('frame-total').textContent = `共 ${index.frames.length} 帧`;
  timeline.addEventListener('input', () => showFrame(index.frames[Number(timeline.value)]));
  clip.addEventListener('input', applyClip);
  await showFrame(index.frames[0]);
}

start().catch(error => setMessages([error.message]));
