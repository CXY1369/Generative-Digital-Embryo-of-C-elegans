import * as THREE from 'three';
import { OrbitControls } from './vendor/three-0.170.0/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from './vendor/three-0.170.0/examples/jsm/loaders/GLTFLoader.js';

const EMBRYOS = new Set(['Sample04']);
const DATA = './data/Sample04/';
const CACHE_SIZE = 24;
const COMPASS = 98;
const PALETTE = {
  AB: '#479d90', MS: '#cc8d53', E: '#6e9e4e', C: '#7194d1',
  D: '#ab7fbd', P4: '#cf727c', early: '#c8ab60', unnamed: '#8b9697',
};
const $ = (id) => document.getElementById(id);
const view = $('view');
const slider = $('timeline');
const clip = $('clip');
const play = $('play');
const tooltip = $('tooltip');
const query = new URLSearchParams(location.search);
const debug = /^([0-9]{1,3}):([0-9]{1,5})$/.exec(query.get('debugDelay') ?? '');
const debugFrame = debug ? Number(debug[1]) : 0;
const debugMs = debug ? Math.min(Number(debug[2]), 10_000) : 0;

const scene = new THREE.Scene();
scene.name = 'SegCell';
const orthographic = new THREE.OrthographicCamera(-40, 40, 40, -40, .1, 800);
const perspective = new THREE.PerspectiveCamera(35, 1, .1, 800);
const compassScene = new THREE.Scene();
const compassCamera = new THREE.OrthographicCamera(-13, 13, 13, -13, .1, 100);
const loader = new GLTFLoader();
const clipping = new THREE.Plane(new THREE.Vector3(0, -1, 0), Number(clip.max));
const clipPlanes = [];
const ambient = new THREE.HemisphereLight('#ffffff', '#9caeaa', 2.2);
const light = new THREE.DirectionalLight('#fff8eb', 2.4);
const fill = new THREE.DirectionalLight('#c7effa', .9);
light.position.set(-25, 65, 55);
fill.position.set(45, 10, -45);
scene.add(ambient, light, fill);

const ornament = new THREE.Group();
ornament.name = 'Display outlines';
scene.add(ornament);

function shellMaterial(color, width, opacity) {
  return new THREE.ShaderMaterial({
    uniforms: { shade: { value: new THREE.Color(color) }, width: { value: width }, alpha: { value: opacity } },
    vertexShader: [
      '#include <clipping_planes_pars_vertex>',
      'uniform float width;',
      'void main() {',
      '  vec4 mvPosition = modelViewMatrix * vec4(position + normal * width, 1.0);',
      '  gl_Position = projectionMatrix * mvPosition;',
      '  #include <clipping_planes_vertex>',
      '}',
    ].join('\n'),
    fragmentShader: [
      '#include <clipping_planes_pars_fragment>',
      'uniform vec3 shade;',
      'uniform float alpha;',
      'void main() {',
      '  #include <clipping_planes_fragment>',
      '  gl_FragColor = vec4(shade, alpha);',
      '  #include <colorspace_fragment>',
      '}',
    ].join('\n'),
    side: THREE.BackSide, depthWrite: false, transparent: opacity < 1, clipping: true,
  });
}

const outline = shellMaterial('#3d6368', .08, 1);
const glow = [
  shellMaterial('#dbffda', .14, .72),
  shellMaterial('#a5f4c0', .27, .29),
  shellMaterial('#75e2a9', .46, .12),
];
const tint = new THREE.Color('#7e9b98');
const nucleusGeometry = new THREE.SphereGeometry(.37, 12, 8);
const nucleusMaterial = new THREE.MeshBasicMaterial({ color: '#192b38', depthTest: false, depthWrite: false });
const compassAxes = [
  { label: $('axis-ap'), direction: new THREE.Vector3(1, 0, 0), color: '#bb584b' },
  { label: $('axis-dv'), direction: new THREE.Vector3(0, 1, 0), color: '#398760' },
  { label: $('axis-lr'), direction: new THREE.Vector3(0, 0, 1), color: '#5478ba' },
];
for (const { direction, color } of compassAxes) {
  compassScene.add(new THREE.ArrowHelper(direction, new THREE.Vector3(), 10, color, 1.75, 1.3));
}
for (const [group, color] of Object.entries(PALETTE)) {
  const entry = document.createElement('li');
  const swatch = document.createElement('i');
  swatch.style.setProperty('--swatch', color);
  entry.append(swatch, group);
  $('lineage-legend').append(entry);
}

const cache = new Map();
const pending = new Map();
const byFrame = new Map();
const divisionsByMother = new Map();
let index;
let renderer;
let camera = orthographic;
let controls;
let mode = 'science';
let span = 66;
let visible;
let nucleiMesh;
let nucleusRows = [];
let selected;
let targetFrame;
let requestNumber = 0;
let firstView = true;
let dragging = false;
let playing = false;
let prefetchTimer;
let playTimer;
let drawQueued = false;
let prefetchWanted = new Set();
let width;
let height;

function invalidate() {
  if (!renderer || drawQueued) return;
  drawQueued = true;
  requestAnimationFrame(draw);
}

function draw() {
  drawQueued = false;
  if (!width || !height) return;
  renderer.setScissorTest(false);
  renderer.setViewport(0, 0, width, height);
  renderer.setClearColor(mode === 'science' ? '#eef4f2' : '#10191d');
  renderer.clear();
  renderer.render(scene, camera);
  compassCamera.position.copy(camera.position).sub(controls.target).setLength(42);
  compassCamera.up.copy(camera.up);
  compassCamera.lookAt(0, 0, 0);
  compassCamera.updateMatrixWorld();
  renderer.clearDepth();
  renderer.setViewport(14, 14, COMPASS, COMPASS);
  renderer.render(compassScene, compassCamera);
  for (const { direction, label } of compassAxes) {
    const point = direction.clone().multiplyScalar(12.6).project(compassCamera);
    label.style.left = ((point.x + 1) * COMPASS / 2) + 'px';
    label.style.top = ((1 - point.y) * COMPASS / 2) + 'px';
  }
  if (mode === 'science') {
    $('scale-bar').style.width = (10 * width * orthographic.zoom / (orthographic.right - orthographic.left)) + 'px';
  }
}

function resize() {
  width = view.clientWidth;
  height = view.clientHeight;
  if (!width || !height) return;
  renderer.setSize(width, height, false);
  const aspect = width / height;
  orthographic.left = -span * aspect / 2;
  orthographic.right = span * aspect / 2;
  orthographic.top = span / 2;
  orthographic.bottom = -span / 2;
  orthographic.updateProjectionMatrix();
  perspective.aspect = aspect;
  perspective.updateProjectionMatrix();
  invalidate();
}

function setControls(target) {
  controls?.dispose();
  controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(target);
  controls.enableDamping = false;
  controls.minDistance = 12;
  controls.maxDistance = 420;
  controls.minZoom = .25;
  controls.maxZoom = 8;
  controls.addEventListener('change', invalidate);
  controls.update();
}

function changeMode(next) {
  if (!controls || next === mode) return;
  const target = controls.target.clone();
  const offset = camera.position.clone().sub(target);
  const tangent = Math.tan(THREE.MathUtils.degToRad(perspective.fov / 2));
  const shownSpan = mode === 'science' ? span / orthographic.zoom : 2 * offset.length() * tangent;
  mode = next;
  camera = mode === 'science' ? orthographic : perspective;
  if (mode === 'science') orthographic.zoom = span / shownSpan;
  camera.position.copy(target).add(offset.setLength(shownSpan / (2 * tangent)));
  camera.updateProjectionMatrix();
  setControls(target);
  document.body.dataset.mode = mode;
  $('science').setAttribute('aria-pressed', String(mode === 'science'));
  $('presentation').setAttribute('aria-pressed', String(mode === 'presentation'));
  $('scale').hidden = mode !== 'science';
  updateAppearance();
}

function fitFirstFrame(root) {
  const bounds = new THREE.Box3().setFromObject(root);
  const sphere = bounds.getBoundingSphere(new THREE.Sphere());
  span = Math.max(48, sphere.radius * 2.48);
  const unit = new THREE.Vector3(.32, .44, 1).normalize();
  const distance = span / (2 * Math.tan(THREE.MathUtils.degToRad(perspective.fov / 2)));
  camera.position.copy(sphere.center).addScaledVector(unit, distance);
  controls.target.copy(sphere.center);
  controls.update();
  resize();
}

function disposeFrame(record) {
  for (const mesh of record.meshes) {
    mesh.geometry.dispose();
    mesh.material.dispose();
  }
}

function trimCache() {
  for (const [frame, record] of cache) {
    if (cache.size <= CACHE_SIZE) break;
    if (record === visible || frame === targetFrame) continue;
    cache.delete(frame);
    disposeFrame(record);
  }
}

function wants(frame) {
  return frame === targetFrame || prefetchWanted.has(frame);
}

async function parseFrame(frame, data) {
  const { scene: root } = await loader.parseAsync(data, DATA);
  root.name = 'SegCell frame ' + frame;
  const meshes = [];
  const originals = new Set();
  root.traverse((mesh) => {
    if (!mesh.isMesh) return;
    mesh.userData.cell = mesh.userData.name ?? mesh.name;
    mesh.geometry.computeVertexNormals();
    originals.add(mesh.material);
    mesh.material = new THREE.MeshStandardMaterial({ roughness: .85, metalness: 0 });
    meshes.push(mesh);
  });
  for (const material of originals) material.dispose();
  const record = { frame, root, meshes };
  if (meshes.length !== byFrame.get(frame).n_cells) {
    disposeFrame(record);
    throw new Error('帧 ' + frame + ' 的网格数与索引不一致');
  }
  return record;
}

function loadFrame(frame) {
  if (cache.has(frame)) {
    const record = cache.get(frame);
    cache.delete(frame);
    cache.set(frame, record);
    return Promise.resolve(record);
  }
  if (pending.has(frame)) return pending.get(frame);
  const job = (async () => {
    const { file, bytes } = byFrame.get(frame);
    const response = await fetch(DATA + file);
    if (!response.ok) throw new Error('帧 ' + frame + ' 加载失败（' + response.status + '）');
    const data = await response.arrayBuffer();
    if (data.byteLength !== bytes) throw new Error('帧 ' + frame + ' 的数据长度与索引不一致');
    if (frame === debugFrame && debugMs) await new Promise((done) => setTimeout(done, debugMs));
    if (!wants(frame)) return null;
    const record = await parseFrame(frame, data);
    if (!wants(frame)) {
      disposeFrame(record);
      return null;
    }
    cache.set(frame, record);
    trimCache();
    return record;
  })().finally(() => pending.delete(frame));
  pending.set(frame, job);
  return job;
}

function stopPrefetch() {
  clearTimeout(prefetchTimer);
  prefetchWanted = new Set();
}

function schedulePrefetch() {
  stopPrefetch();
  if (dragging || !visible || visible.frame !== targetFrame) return;
  prefetchTimer = setTimeout(() => {
    const current = visible.frame;
    prefetchWanted = new Set([current + 1, current - 1, current + 2, current - 2].filter((f) => byFrame.has(f)));
    for (const f of prefetchWanted) void loadFrame(f).catch(() => {});
  }, 130);
}

function replaceNuclei() {
  if (nucleiMesh) {
    scene.remove(nucleiMesh);
    nucleiMesh.dispose();
    nucleiMesh = undefined;
  }
  nucleusRows = index.nuclei[String(visible.frame)] ?? [];
  if (!nucleusRows.length) return;
  nucleiMesh = new THREE.InstancedMesh(nucleusGeometry, nucleusMaterial, nucleusRows.length);
  nucleiMesh.name = 'Nuclei frame ' + visible.frame;
  const matrix = new THREE.Matrix4();
  for (const [i, [, x, y, z]] of nucleusRows.entries()) {
    nucleiMesh.setMatrixAt(i, matrix.makeTranslation(x, y, z));
  }
  nucleiMesh.instanceMatrix.needsUpdate = true;
  nucleiMesh.renderOrder = 10;
  nucleiMesh.visible = $('nuclei').checked;
  scene.add(nucleiMesh);
}

function showFrame(record) {
  if (visible) scene.remove(visible.root);
  visible = record;
  scene.add(record.root);
  if (firstView) {
    firstView = false;
    fitFirstFrame(record.root);
  }
  replaceNuclei();
  const frame = byFrame.get(record.frame);
  $('frame-readout').textContent = '帧 ' + frame.frame + ' · ' + frame.t_min.toFixed(2) + ' 分钟 · ' + frame.n_cells + ' 个细胞';
  $('target').textContent = '';
  $('view-status').hidden = true;
  tooltip.hidden = true;
  updateAppearance();
  updateSelection();
  trimCache();
  schedulePrefetch();
}

async function requestFrame(frame) {
  if (!byFrame.has(frame)) return;
  const request = ++requestNumber;
  targetFrame = frame;
  slider.value = String(frame);
  slider.setAttribute('aria-valuetext', '帧 ' + frame);
  stopPrefetch();
  $('view-status').hidden = Boolean(visible);
  $('view-status').textContent = '正在加载分割…';
  $('target').textContent = visible?.frame === frame ? '' : '→ 目标帧 ' + frame;
  try {
    const record = await loadFrame(frame);
    if (request !== requestNumber || !record) return;
    showFrame(record);
    schedulePlay();
  } catch (error) {
    if (request !== requestNumber) return;
    setPlaying(false);
    $('target').textContent = '';
    $('view-status').textContent = error.message;
    $('view-status').hidden = false;
  }
}

function groupOf(name) {
  return index.cells[name]?.group ?? 'unnamed';
}

function addShell(mesh, material, order) {
  const copy = new THREE.Mesh(mesh.geometry, material);
  copy.matrixAutoUpdate = false;
  copy.matrix.copy(mesh.matrixWorld);
  copy.renderOrder = order;
  ornament.add(copy);
}

function updateAppearance() {
  ornament.clear();
  const cut = Number(clip.value);
  const cutting = cut < Number(clip.max);
  clipPlanes.length = 0;
  if (cutting) clipPlanes.push(clipping);
  clipping.constant = cut;
  $('clip-value').textContent = cutting ? 'DV ≤ ' + cut + ' µm' : '关闭';
  const seeThrough = $('translucent').checked;
  for (const shader of [outline, ...glow, nucleusMaterial]) shader.clippingPlanes = clipPlanes;
  if (nucleiMesh) nucleiMesh.visible = $('nuclei').checked;
  if (visible) {
    visible.root.updateMatrixWorld(true);
    for (const mesh of visible.meshes) {
      const name = mesh.userData.cell;
      const candidate = groupOf(name);
      const group = Object.hasOwn(PALETTE, candidate) ? candidate : 'unnamed';
      const active = name === selected;
      const material = mesh.material;
      material.color.set(PALETTE[group]);
      if (mode === 'presentation') material.color.lerp(tint, .42);
      material.emissive.set(active ? (mode === 'presentation' ? '#b9ffc1' : '#366b60') : '#000000');
      material.emissiveIntensity = active ? (mode === 'presentation' ? .26 : .22) : 0;
      if (material.transparent !== seeThrough) {
        material.transparent = seeThrough;
        material.depthWrite = !seeThrough;
        material.needsUpdate = true;
      }
      material.opacity = seeThrough ? (active ? .54 : .32) : 1;
      material.clippingPlanes = clipPlanes;
      if (mode === 'presentation') {
        addShell(mesh, outline, 1);
        if (active) glow.forEach((shell, i) => addShell(mesh, shell, 4 - i));
      }
    }
  }
  tooltip.hidden = true;
  invalidate();
}

function updateSelection() {
  const info = selected ? index.cells[selected] ?? {} : {};
  $('selection-name').textContent = selected ?? '点击网格选中细胞';
  $('cell-fields').hidden = !selected;
  $('cell-group').textContent = selected ? groupOf(selected) : '—';
  $('cell-mother').textContent = info.mother ?? '—';
  $('cell-birth').textContent = info.birth_frame ?? '—';
  $('cell-end').textContent = info.end_frame ?? '—';
  const division = divisionsByMother.get(selected);
  const time = $('division-time');
  const state = $('selection-state');
  time.textContent = '';
  state.textContent = '';
  if (!selected || !visible) return;
  const labeled = visible.meshes.some((mesh) => mesh.userData.cell === selected);
  if (division && visible.frame >= division.birth_frame) {
    state.textContent = '已分裂为 ' + division.daughters.join('、');
    time.textContent = '子核第 ' + division.birth_frame + ' 帧出现 · 分裂中点 ' + division.t_div_min.toFixed(3) + ' 分钟';
    if (labeled) time.textContent += '。本帧分割仍保留母细胞标签。';
  } else if (!labeled) {
    state.textContent = info.birth_frame > visible.frame ? '此时尚未出生' : '此帧无该细胞标签';
  }
}

const ray = new THREE.Raycaster();
const pointer = new THREE.Vector2();

function pointerRay(event) {
  const bounds = renderer.domElement.getBoundingClientRect();
  pointer.set(2 * (event.clientX - bounds.left) / bounds.width - 1, 1 - 2 * (event.clientY - bounds.top) / bounds.height);
  camera.updateMatrixWorld();
  ray.setFromCamera(pointer, camera);
  return bounds;
}

function kept(hit) {
  return !clipPlanes.length || clipping.distanceToPoint(hit.point) >= -1e-6;
}

function hoverNucleus(event) {
  tooltip.hidden = true;
  if (!nucleiMesh?.visible || event.buttons) return;
  const bounds = pointerRay(event);
  const hit = ray.intersectObject(nucleiMesh).find(kept);
  if (!hit) return;
  const [name, x, y, z] = nucleusRows[hit.instanceId];
  tooltip.textContent = name + ' · (' + [x, y, z].map((value) => value.toFixed(2)).join(', ') + ') µm';
  tooltip.hidden = false;
  tooltip.style.left = Math.min(event.clientX - bounds.left + 10, Math.max(0, bounds.width - tooltip.offsetWidth - 8)) + 'px';
  tooltip.style.top = Math.max(4, event.clientY - bounds.top - tooltip.offsetHeight - 9) + 'px';
}

function listenCanvas() {
  const canvas = renderer.domElement;
  let down;
  canvas.addEventListener('pointerdown', (event) => {
    down = event.button === 0 ? [event.clientX, event.clientY] : undefined;
  });
  canvas.addEventListener('pointercancel', () => { down = undefined; });
  canvas.addEventListener('pointerup', (event) => {
    const click = down && event.button === 0 && Math.hypot(event.clientX - down[0], event.clientY - down[1]) <= 4;
    down = undefined;
    if (!click || !visible) return;
    pointerRay(event);
    const hit = ray.intersectObjects(visible.meshes, false).find(kept);
    if (!hit) return;
    selected = hit.object.userData.cell;
    updateSelection();
    updateAppearance();
  });
  canvas.addEventListener('pointermove', hoverNucleus);
  canvas.addEventListener('pointerleave', () => { tooltip.hidden = true; });
}

function schedulePlay() {
  clearTimeout(playTimer);
  if (!playing || dragging || !visible || visible.frame !== targetFrame) return;
  playTimer = setTimeout(() => {
    const next = visible.frame + 1;
    if (byFrame.has(next)) void requestFrame(next);
    else setPlaying(false);
  }, 1000 / Number($('rate').value));
}

function setPlaying(active) {
  playing = active;
  play.textContent = active ? '暂停' : '播放';
  if (active && visible?.frame === Number(slider.max)) void requestFrame(Number(slider.min));
  else schedulePlay();
}

function bindControls() {
  slider.addEventListener('pointerdown', () => {
    dragging = true;
    stopPrefetch();
    setPlaying(false);
  });
  const release = () => {
    if (!dragging) return;
    dragging = false;
    schedulePrefetch();
  };
  window.addEventListener('pointerup', release);
  window.addEventListener('pointercancel', release);
  slider.addEventListener('input', () => {
    setPlaying(false);
    void requestFrame(Number(slider.value));
  });
  play.addEventListener('click', () => setPlaying(!playing));
  $('rate').addEventListener('change', schedulePlay);
  $('science').addEventListener('click', () => changeMode('science'));
  $('presentation').addEventListener('click', () => changeMode('presentation'));
  $('nuclei').addEventListener('change', updateAppearance);
  $('translucent').addEventListener('change', updateAppearance);
  clip.addEventListener('input', updateAppearance);
}

async function start() {
  const choices = query.getAll('embryo');
  const embryo = choices[0] ?? 'Sample04';
  if (choices.length > 1 || !EMBRYOS.has(embryo)) throw new Error('可查看的胚胎为 Sample04');
  const response = await fetch(DATA + 'index.json');
  if (!response.ok) throw new Error('Sample04 数据索引未加载');
  index = await response.json();
  if (index.embryo !== embryo || !index.frames.length) throw new Error('Sample04 数据索引不匹配');
  for (const entry of index.frames) {
    const frame = entry.frame;
    const expected = 'frame_' + String(frame).padStart(3, '0') + '.glb';
    if (!Number.isInteger(frame) || frame < 1 || frame > 999 || byFrame.has(frame) || entry.file !== expected) {
      throw new Error('索引包含不受支持的帧');
    }
    byFrame.set(frame, entry);
  }
  renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.autoClear = false;
  renderer.localClippingEnabled = true;
  renderer.domElement.setAttribute('aria-label', '三维细胞网格，可旋转、缩放、平移和点选');
  view.prepend(renderer.domElement);
  camera.position.set(36, 37, 86);
  setControls(new THREE.Vector3());
  new ResizeObserver(resize).observe(view);
  resize();
  listenCanvas();

  const first = Math.min(...byFrame.keys());
  const last = Math.max(...byFrame.keys());
  slider.min = String(first);
  slider.max = String(last);
  $('frame-total').textContent = '共 ' + byFrame.size + ' 帧';
  const divisionCounts = new Map();
  for (const division of index.divisions) {
    divisionsByMother.set(division.mother, division);
    const f = division.birth_frame;
    divisionCounts.set(f, (divisionCounts.get(f) ?? 0) + 1);
  }
  for (const [frame, count] of divisionCounts) {
    const tick = document.createElement('i');
    tick.style.left = (100 * (frame - first) / Math.max(1, last - first)) + '%';
    tick.style.setProperty('--height', Math.min(9, 4 + count) + 'px');
    $('division-ticks').append(tick);
  }
  bindControls();
  slider.disabled = false;
  play.disabled = false;
  await requestFrame(first);
}

start().catch((error) => {
  $('view-status').textContent = error.message;
  $('view-status').hidden = false;
  console.error(error);
});
