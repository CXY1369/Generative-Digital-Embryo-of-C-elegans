import * as THREE from 'three';
import { OrbitControls } from './vendor/three-0.170.0/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from './vendor/three-0.170.0/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from './vendor/three-0.170.0/examples/jsm/environments/RoomEnvironment.js';
import { Section } from './section.js';
import { GLOW_LAYER, NUCLEUS_LAYER, OCCLUSION_DEFAULT, ShadowEffects } from './shadow-effects.js';

const EMBRYOS = new Set(['Sample04']);
const SURFACES = new Set(['K1', 'K2', 'K3', 'smooth']);
const CACHE_SIZE = 24;
const PROXY_CACHE_SIZE = 8;
const PROXY_CACHE_TTL = 5000;
const COMPASS = 98;
const SCIENCE_LIGHT = { ambient: 2.2, key: 2.4, fill: .9 };
const ENVIRONMENT_INTENSITY = .35;
const PRESENTATION_LIGHT_SCALE = .75;
const PRESENTATION_ROUGHNESS = .55;
const PRESENTATION_TINT = .16;
const SHADOW_MAP_SIZE = 768;
const SHADOW_FRUSTUM_PADDING = 1.2;
const SHADOW_INTENSITY = .34;
const SHADOW_DEPTH_BIAS = -.001;
const $ = (id) => document.getElementById(id);
const view = $('view');
const slider = $('timeline');
const clip = $('clip');
const ab8Toggle = $('ab8');
const play = $('play');
const tooltip = $('tooltip');
const query = new URLSearchParams(location.search);
const surface = query.get('surface');
const RAW_DATA = './data/Sample04/';
const DATA = SURFACES.has(surface) ? './data/Sample04_' + surface + '/' : RAW_DATA;
const debug = /^([0-9]{1,3}):([0-9]{1,5})$/.exec(query.get('debugDelay') ?? '');
const debugFrame = debug ? Number(debug[1]) : 0;
const debugMs = debug ? Math.min(Number(debug[2]), 10_000) : 0;

const scene = new THREE.Scene();
scene.name = 'SegCell';
const orthographic = new THREE.OrthographicCamera(-40, 40, 40, -40, .1, 800);
const perspective = new THREE.PerspectiveCamera(35, 1, .1, 800);
for (const camera of [orthographic, perspective]) {
  camera.layers.enable(GLOW_LAYER);
  camera.layers.enable(NUCLEUS_LAYER);
}
const compassScene = new THREE.Scene();
const compassCamera = new THREE.OrthographicCamera(-13, 13, 13, -13, .1, 100);
const loader = new GLTFLoader();
const clipping = new THREE.Plane(new THREE.Vector3(0, -1, 0), Number(clip.max));
const clipPlanes = [];
const section = new Section(scene, clipping, clipPlanes);
const ambient = new THREE.HemisphereLight('#ffffff', '#9caeaa', SCIENCE_LIGHT.ambient);
const light = new THREE.DirectionalLight('#fff8eb', SCIENCE_LIGHT.key);
const fill = new THREE.DirectionalLight('#c7effa', SCIENCE_LIGHT.fill);
light.position.set(-25, 65, 55);
fill.position.set(45, 10, -45);
light.shadow.mapSize.setScalar(SHADOW_MAP_SIZE);
light.shadow.intensity = SHADOW_INTENSITY;
light.shadow.bias = SHADOW_DEPTH_BIAS;
light.shadow.autoUpdate = false;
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
      'attribute vec3 normalFlat;',
      'void main() {',
      '  vec4 mvPosition = modelViewMatrix * vec4(position + normalFlat * width, 1.0);',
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

const outline = shellMaterial('#3d6368', .065, .55);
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
const cache = new Map();
const pending = new Map();
const proxyCache = new Map();
const proxyPending = new Map();
const byFrame = new Map();
const divisionsByMother = new Map();
let index;
let frames;
let sparseFrames;
let palette;
let abPrefixes;
let renderer;
let environment;
let shadowEffects;
let occlusionActive = false;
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
let proxyByFrame;
let proxyPointerId;
let proxyCleanupTimer;
let playing = false;
let prefetchTimer;
let playTimer;
let drawQueued = false;
let prefetchWanted = new Set();
let width;
let height;
let surfaceNotice;
let surfaceNoticeText;
let smoothNotice;
let rawSurfaceLink;
let surfaceMetrics;
let surfaceFooterText;
let rawFooter;
let smoothFooter;

function addSurfaceNotice(method) {
  surfaceNotice = document.createElement('p');
  surfaceNotice.id = 'surface-notice';
  surfaceNotice.hidden = true;
  smoothNotice = '平滑显示 · ' + method + ' · 不能据此判断接触或测量形状 ';
  surfaceNoticeText = document.createTextNode(smoothNotice);
  rawSurfaceLink = document.createElement('a');
  rawSurfaceLink.id = 'raw-surface';
  rawSurfaceLink.textContent = '回到原始网格';
  surfaceNotice.append(surfaceNoticeText, rawSurfaceLink);
  view.append(surfaceNotice);
  const footer = document.querySelector('footer');
  rawFooter = footer.textContent;
  smoothFooter = rawFooter.replace('表面经降采样，每个细胞单独提取；',
    '每个细胞单独提取并平滑显示。偏差指标是带半个体素死区的代理量，无法发现被抹掉的细小突起。');
  footer.textContent = smoothFooter;
  surfaceFooterText = footer.firstChild;
  if (surface === 'smooth') {
    surfaceMetrics = document.createElement('div');
    surfaceMetrics.id = 'surface-metrics';
    surfaceMetrics.hidden = true;
    footer.prepend(surfaceMetrics);
  }
}

function updateSurfaceNotice(failed = false) {
  let notice = smoothNotice;
  if (visible?.proxy) {
    if (failed) notice = '原始粗网格 ';
    else if (proxyPointerId !== undefined) notice = '拖动中 · 显示原始粗网格 · 松手后换成平滑网格 ';
    else notice = '原始粗网格 · 等待平滑网格 ';
  }
  surfaceNoticeText.data = notice;
}

function updateTarget() {
  const target = $('target');
  if (visible?.proxy && proxyPointerId === undefined) {
    target.textContent = '→ 第 ' + targetFrame + ' 帧平滑网格加载中';
  } else {
    target.textContent = visible?.frame === targetFrame ? '' : '→ 目标帧 ' + targetFrame;
  }
}

function updateSurfaceMetrics(frame) {
  const summary = index.surface.frames[frame];
  const change = 100 * (summary.volume_ratio_median - 1);
  const percent = (change > 0 ? '+' : '') + change.toFixed(2) + '%';
  surfaceMetrics.textContent = '表面经平滑显示（' + index.surface.method + '）。体积变化中位 ' + percent
    + '；偏差指标：各细胞 95% 分位的中位 ' + summary.dev_p95_um_median.toFixed(3)
    + ' µm，所有顶点的最大值 ' + summary.dev_max_um_max.toFixed(3) + ' µm（指标含义见说明）。';
}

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
  if (occlusionActive) {
    shadowEffects ??= new ShadowEffects(renderer, scene, perspective);
    shadowEffects.render(nucleiMesh?.visible);
  } else {
    renderer.render(scene, camera);
  }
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
  shadowEffects?.setSize(width, height);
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
  if (mode === 'presentation' && !environment) {
    const room = new RoomEnvironment();
    const pmrem = new THREE.PMREMGenerator(renderer);
    try {
      environment = pmrem.fromScene(room, .04);
    } finally {
      room.dispose();
      pmrem.dispose();
    }
  }
  scene.environment = mode === 'presentation' ? environment.texture : null;
  scene.environmentIntensity = mode === 'presentation' ? ENVIRONMENT_INTENSITY : 1;
  const lightScale = mode === 'presentation' ? PRESENTATION_LIGHT_SCALE : 1;
  ambient.intensity = SCIENCE_LIGHT.ambient * lightScale;
  light.intensity = SCIENCE_LIGHT.key * lightScale;
  fill.intensity = SCIENCE_LIGHT.fill * lightScale;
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
  light.updateMatrixWorld();
  light.shadow.updateMatrices(light);
  const shadowCamera = light.shadow.camera;
  const center = sphere.center.clone().applyMatrix4(shadowCamera.matrixWorldInverse);
  const radius = sphere.radius * SHADOW_FRUSTUM_PADDING;
  shadowCamera.left = center.x - radius;
  shadowCamera.right = center.x + radius;
  shadowCamera.bottom = center.y - radius;
  shadowCamera.top = center.y + radius;
  shadowCamera.near = Math.max(.1, -center.z - radius);
  shadowCamera.far = -center.z + radius;
  shadowCamera.updateProjectionMatrix();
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

function trimProxyCache(limit) {
  for (const [frame, record] of proxyCache) {
    if (proxyCache.size <= limit) break;
    if (limit && record === visible) continue;
    proxyCache.delete(frame);
    // At expiry, a proxy still on screen becomes the responsibility of showFrame.
    if (record !== visible) disposeFrame(record);
  }
}

function wants(frame) {
  return proxyPointerId === undefined && (frame === targetFrame || prefetchWanted.has(frame));
}

function smoothNormals(geometry) {
  const flat = geometry.getAttribute('normal');
  geometry.setAttribute('normalFlat', flat);
  const original = flat.array;
  const indices = geometry.index.array;
  const visited = new Set();
  const edges = [];
  for (let face = 0; face < indices.length; face += 3) {
    for (let corner = 0; corner < 3; corner++) {
      const a = indices[face + corner];
      const b = indices[face + (corner + 1) % 3];
      const key = Math.min(a, b) * flat.count + Math.max(a, b);
      if (a === b || visited.has(key)) continue;
      visited.add(key);
      const i = 3 * a, j = 3 * b;
      const dot = original[i] * original[j] + original[i + 1] * original[j + 1] + original[i + 2] * original[j + 2];
      if (dot > 0) edges.push(i, j, dot * dot);
    }
  }
  let current = original;
  const sum = new Float64Array(original.length);
  const smooth = new Float32Array(original.length);
  for (let iteration = 0; iteration < 3; iteration++) {
    sum.set(current);
    for (let edge = 0; edge < edges.length; edge += 3) {
      const i = edges[edge], j = edges[edge + 1], weight = edges[edge + 2];
      for (let axis = 0; axis < 3; axis++) {
        sum[i + axis] += weight * current[j + axis];
        sum[j + axis] += weight * current[i + axis];
      }
    }
    // Finish all neighbor sums before writing the next set of normals.
    for (let i = 0; i < sum.length; i += 3) {
      const length = Math.hypot(sum[i], sum[i + 1], sum[i + 2]);
      for (let axis = 0; axis < 3; axis++) {
        smooth[i + axis] = length < 1e-6 ? original[i + axis] : sum[i + axis] / length;
      }
    }
    current = smooth;
  }
  geometry.setAttribute('normalSmooth', new THREE.BufferAttribute(smooth, 3));
}

async function parseFrame(frame, data, proxy, wanted) {
  const { scene: root } = await loader.parseAsync(data, proxy ? RAW_DATA : DATA);
  const keep = wanted();
  root.name = 'SegCell frame ' + frame;
  const meshes = [];
  const originals = new Set();
  root.traverse((mesh) => {
    if (!mesh.isMesh) return;
    originals.add(mesh.material);
    if (!keep) {
      mesh.geometry.dispose();
      return;
    }
    mesh.userData.cell = mesh.userData.name ?? mesh.name;
    mesh.geometry.computeVertexNormals();
    smoothNormals(mesh.geometry);
    mesh.material = new THREE.MeshStandardMaterial({ roughness: .85, metalness: 0 });
    meshes.push(mesh);
  });
  for (const material of originals) material.dispose();
  if (!keep) return null;
  const record = { frame, root, meshes, proxy };
  if (meshes.length !== byFrame.get(frame).n_cells) {
    disposeFrame(record);
    throw new Error('帧 ' + frame + ' 的网格数与索引不一致');
  }
  return record;
}

async function fetchFrame(frame, directory, { file, bytes }) {
  const response = await fetch(directory + file);
  if (!response.ok) throw new Error('帧 ' + frame + ' 加载失败（' + response.status + '）');
  const data = await response.arrayBuffer();
  if (data.byteLength !== bytes) throw new Error('帧 ' + frame + ' 的数据长度与索引不一致');
  return data;
}

function loadFrame(frame) {
  if (cache.has(frame)) {
    const record = cache.get(frame);
    cache.delete(frame);
    cache.set(frame, record);
    return Promise.resolve(record);
  }
  if (pending.has(frame)) return pending.get(frame);
  const wanted = () => wants(frame);
  const job = (async () => {
    const data = await fetchFrame(frame, DATA, byFrame.get(frame));
    if (frame === debugFrame && debugMs) await new Promise((done) => setTimeout(done, debugMs));
    if (!wanted()) return null;
    const record = await parseFrame(frame, data, false, wanted);
    if (!record) return null;
    if (!wanted()) {
      disposeFrame(record);
      return null;
    }
    cache.set(frame, record);
    trimCache();
    return record;
  })().finally(() => {
    if (pending.get(frame) === job) pending.delete(frame);
  });
  pending.set(frame, job);
  return job;
}

function loadProxyFrame(frame, request) {
  const cached = proxyCache.get(frame);
  if (cached) {
    proxyCache.delete(frame);
    proxyCache.set(frame, cached);
    return Promise.resolve(cached);
  }
  // A later visit to the same frame needs its own job if the first visit expired.
  const wanted = () => proxyPointerId !== undefined && frame === targetFrame && request === requestNumber;
  const job = (async () => {
    const data = await fetchFrame(frame, RAW_DATA, proxyByFrame.get(frame));
    if (!wanted()) return null;
    const record = await parseFrame(frame, data, true, wanted);
    if (!record) return null;
    if (!wanted()) {
      disposeFrame(record);
      return null;
    }
    proxyCache.set(frame, record);
    trimProxyCache(PROXY_CACHE_SIZE);
    return record;
  })().finally(() => {
    if (proxyPending.get(frame) === job) proxyPending.delete(frame);
  });
  proxyPending.set(frame, job);
  return job;
}

function stopPrefetch() {
  clearTimeout(prefetchTimer);
  prefetchWanted = new Set();
}

function showsTarget() {
  return visible && !visible.proxy && visible.frame === targetFrame;
}

function schedulePrefetch() {
  stopPrefetch();
  if (sparseFrames || dragging || !showsTarget()) return;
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
  nucleiMesh.layers.set(NUCLEUS_LAYER);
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
  const previous = visible;
  if (previous) scene.remove(previous.root);
  visible = record;
  scene.add(record.root);
  light.shadow.needsUpdate = true;
  if (firstView) {
    firstView = false;
    fitFirstFrame(record.root);
  }
  replaceNuclei();
  const frame = byFrame.get(record.frame);
  $('frame-readout').textContent = '帧 ' + frame.frame + ' · ' + frame.t_min.toFixed(2) + ' 分钟 · ' + frame.n_cells + ' 个细胞';
  if (surfaceNotice) {
    const raw = new URL(location.href);
    raw.searchParams.delete('surface');
    raw.searchParams.set('frame', String(record.frame));
    rawSurfaceLink.href = raw.href;
    surfaceNotice.hidden = false;
    if (surfaceMetrics) {
      updateSurfaceNotice();
      surfaceFooterText.data = record.proxy ? rawFooter : smoothFooter;
      surfaceMetrics.hidden = record.proxy;
      if (!record.proxy) updateSurfaceMetrics(record.frame);
    }
  }
  updateTarget();
  $('view-status').hidden = true;
  tooltip.hidden = true;
  updateLegend();
  updateAppearance();
  updateSelection();
  if (previous?.proxy && previous !== record && proxyCache.get(previous.frame) !== previous) {
    disposeFrame(previous);
  }
  trimCache();
  schedulePrefetch();
}

async function requestFrame(frame, proxy = false) {
  if (!byFrame.has(frame)) return;
  const request = ++requestNumber;
  targetFrame = frame;
  slider.value = String(sparseFrames ? frames.indexOf(frame) : frame);
  slider.setAttribute('aria-valuetext', '帧 ' + frame);
  stopPrefetch();
  $('view-status').hidden = Boolean(visible);
  $('view-status').textContent = '正在加载分割…';
  if (visible?.proxy) updateSurfaceNotice();
  updateTarget();
  try {
    const record = await (proxy ? loadProxyFrame(frame, request) : loadFrame(frame));
    if (request !== requestNumber || !record) return;
    showFrame(record);
    schedulePlay();
  } catch (error) {
    if (request !== requestNumber) return;
    $('target').textContent = '';
    if (proxy) return;
    setPlaying(false);
    let message = error.message;
    if (surface === 'smooth') {
      updateSurfaceNotice(true);
      const current = visible ? '当前显示第 ' + visible.frame + ' 帧' + (visible.proxy ? '原始粗网格' : '平滑网格') : '尚无画面';
      message = current + ' · 目标第 ' + frame + ' 帧平滑网格加载失败 · ' + message;
    }
    $('view-status').textContent = message;
    $('view-status').hidden = false;
  }
}

function groupOf(name) {
  return index.cells[name]?.group ?? 'unnamed';
}

function abBranchOf(name) {
  return ab8Toggle.checked ? abPrefixes.find((prefix) => name.startsWith(prefix)) : undefined;
}

function updateLegend() {
  const legend = $('lineage-legend');
  const showAB = !ab8Toggle.checked || visible?.meshes.some((mesh) => {
    const name = mesh.userData.cell;
    return groupOf(name) === 'AB' && !abBranchOf(name);
  });
  const entries = Object.entries(palette.founder).filter(([group]) => showAB || group !== 'AB');
  if (ab8Toggle.checked) entries.push(...Object.entries(palette.ab8));
  const groups = entries.map(([group]) => group).join(' ');
  if (legend.dataset.groups !== groups) {
    legend.dataset.groups = groups;
    legend.replaceChildren(...entries.map(([group, color]) => {
      const entry = document.createElement('li');
      const swatch = document.createElement('i');
      swatch.style.setProperty('--swatch', color);
      entry.append(swatch, group);
      return entry;
    }));
  }
  $('legend-note').hidden = !ab8Toggle.checked;
}

function addShell(mesh, material, order, layer = 0) {
  const copy = new THREE.Mesh(mesh.geometry, material);
  copy.layers.set(layer);
  copy.matrixAutoUpdate = false;
  copy.matrix.copy(mesh.matrixWorld);
  copy.renderOrder = order;
  ornament.add(copy);
}

function updateShadows(cutting, seeThrough) {
  let status;
  if (mode === 'science') status = '科学模式关闭';
  else if (cutting) status = '因剖切关闭';
  else if (seeThrough) status = '因半透明关闭';
  const eligible = status === undefined;
  renderer.shadowMap.enabled = eligible;
  light.castShadow = eligible;
  occlusionActive = eligible && OCCLUSION_DEFAULT;
  const label = '柔和阴影：' + (status ?? (occlusionActive ? '开' : '默认关闭'));
  if ($('shadow-status').textContent !== label) $('shadow-status').textContent = label;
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
  updateShadows(cutting, seeThrough);
  $('clip-note').hidden = !seeThrough;
  for (const shader of [outline, ...glow, nucleusMaterial]) shader.clippingPlanes = clipPlanes;
  if (nucleiMesh) nucleiMesh.visible = $('nuclei').checked;
  if (visible) {
    visible.root.updateMatrixWorld(true);
    for (const mesh of visible.meshes) {
      const name = mesh.userData.cell;
      mesh.castShadow = mesh.receiveShadow = light.castShadow;
      mesh.geometry.setAttribute('normal', mesh.geometry.getAttribute(mode === 'science' ? 'normalFlat' : 'normalSmooth'));
      const branch = abBranchOf(name);
      const active = name === selected;
      const material = mesh.material;
      material.color.set(branch ? palette.ab8[branch] : palette.founder[groupOf(name)] ?? palette.founder.unnamed);
      material.roughness = mode === 'presentation' ? PRESENTATION_ROUGHNESS : .85;
      if (mode === 'presentation') material.color.lerp(tint, PRESENTATION_TINT);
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
        if (!occlusionActive) addShell(mesh, outline, 1);
        if (active) glow.forEach((shell, i) => addShell(mesh, shell, 4 - i, GLOW_LAYER));
      }
    }
    section.update(visible, cutting && !seeThrough);
  }
  tooltip.hidden = true;
  invalidate();
}

function updateSelection() {
  const info = selected ? index.cells[selected] ?? {} : {};
  $('selection-name').textContent = selected ?? '点击网格选中细胞';
  $('cell-fields').hidden = !selected;
  const branch = selected && abBranchOf(selected);
  const group = selected ? groupOf(selected) : '—';
  $('cell-group').textContent = branch ? group + ' · ' + branch + ' 支' : group;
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
ray.layers.enable(NUCLEUS_LAYER);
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
    let name;
    if (section.enabled) {
      const overlays = nucleiMesh ? [ornament, nucleiMesh] : [ornament];
      name = section.pick(renderer, camera, event, overlays);
    } else {
      pointerRay(event);
      name = ray.intersectObjects(visible.meshes, false).find(kept)?.object.userData.cell;
    }
    if (!name) return;
    selected = name;
    updateSelection();
    updateAppearance();
  });
  canvas.addEventListener('pointermove', hoverNucleus);
  canvas.addEventListener('pointerleave', () => { tooltip.hidden = true; });
}

function schedulePlay() {
  clearTimeout(playTimer);
  if (!playing || dragging || !showsTarget()) return;
  playTimer = setTimeout(() => {
    const next = visible.frame + 1;
    if (byFrame.has(next)) void requestFrame(next);
    else setPlaying(false);
  }, 1000 / Number($('rate').value));
}

function setPlaying(active) {
  playing = active && !sparseFrames;
  play.textContent = playing ? '暂停' : '播放';
  const canWrap = surface !== 'smooth' || (!dragging && showsTarget());
  if (playing && canWrap && visible?.frame === Number(slider.max)) void requestFrame(Number(slider.min));
  else schedulePlay();
}

function bindControls() {
  slider.addEventListener('pointerdown', (event) => {
    if (proxyByFrame) {
      if (!event.isPrimary || event.button !== 0 || proxyPointerId !== undefined) return;
      proxyPointerId = event.pointerId;
      ++requestNumber;
      clearTimeout(proxyCleanupTimer);
      if (visible?.proxy && $('view-status').hidden) {
        updateSurfaceNotice();
        updateTarget();
      }
    }
    dragging = true;
    stopPrefetch();
    setPlaying(false);
  });
  const release = (event) => {
    if (!dragging) return;
    if (proxyByFrame) {
      if (event.type !== 'blur' && event.pointerId !== proxyPointerId) return;
      proxyPointerId = undefined;
      dragging = false;
      proxyCleanupTimer = setTimeout(() => trimProxyCache(0), PROXY_CACHE_TTL);
      void requestFrame(targetFrame);
      return;
    }
    dragging = false;
    schedulePrefetch();
  };
  window.addEventListener('pointerup', release);
  window.addEventListener('pointercancel', release);
  if (proxyByFrame) window.addEventListener('blur', release);
  slider.addEventListener('input', () => {
    setPlaying(false);
    const value = Number(slider.value);
    void requestFrame(sparseFrames ? frames[value] : value, proxyPointerId !== undefined);
  });
  play.addEventListener('click', () => setPlaying(!playing));
  $('rate').addEventListener('change', schedulePlay);
  $('science').addEventListener('click', () => changeMode('science'));
  $('presentation').addEventListener('click', () => changeMode('presentation'));
  $('nuclei').addEventListener('change', updateAppearance);
  $('translucent').addEventListener('change', updateAppearance);
  ab8Toggle.addEventListener('change', () => {
    updateLegend();
    updateSelection();
    updateAppearance();
  });
  clip.addEventListener('input', updateAppearance);
}

async function loadProxyIndex() {
  try {
    const response = await fetch(RAW_DATA + 'index.json');
    if (!response.ok) throw new Error('索引加载失败（' + response.status + '）');
    const rawIndex = await response.json();
    if (rawIndex.embryo !== index.embryo || rawIndex.frames.length !== byFrame.size) {
      throw new Error('胚胎或帧集合与平滑索引不一致');
    }
    const entries = new Map();
    for (const { frame, n_cells, file, bytes } of rawIndex.frames) {
      const smooth = byFrame.get(frame);
      if (!smooth || smooth.n_cells !== n_cells || entries.has(frame) || file !== smooth.file
          || !Number.isInteger(bytes) || bytes <= 0) {
        throw new Error('原始索引的帧 ' + frame + ' 无效或与平滑索引不一致');
      }
      entries.set(frame, { file, bytes });
    }
    proxyByFrame = entries;
  } catch (error) {
    console.info('拖动代理未启用 · ' + error.message);
  }
}

async function start() {
  const choices = query.getAll('embryo');
  const embryo = choices[0] ?? 'Sample04';
  if (choices.length > 1 || !EMBRYOS.has(embryo)) throw new Error('可查看的胚胎为 Sample04');
  if (query.getAll('surface').length > 1 || (surface !== null && !SURFACES.has(surface))) {
    throw new Error('可查看的平滑表面为 K1、K2、K3、smooth');
  }
  const [response, colors] = await Promise.all([fetch(DATA + 'index.json'), fetch('./palette.json')]);
  if (!response.ok) throw new Error('Sample04 数据索引未加载');
  if (!colors.ok) throw new Error('谱系色表未加载');
  palette = await colors.json();
  abPrefixes = Object.keys(palette.ab8);
  index = await response.json();
  if (index.embryo !== embryo || !index.frames.length) throw new Error('Sample04 数据索引不匹配');
  for (const entry of index.frames) {
    const frame = entry.frame;
    const expected = 'frame_' + String(frame).padStart(3, '0') + '.glb';
    if (!Number.isInteger(frame) || frame < 1 || frame > 999 || byFrame.has(frame) || entry.file !== expected) {
      throw new Error('索引包含不受支持的帧');
    }
    if (surface === 'smooth') {
      const summary = index.surface?.frames?.[frame];
      if (!index.surface?.method || ![summary?.volume_ratio_median, summary?.dev_p95_um_median,
        summary?.dev_max_um_max].every(Number.isFinite)) {
        throw new Error('帧 ' + frame + ' 的平滑指标未加载');
      }
    }
    byFrame.set(frame, entry);
  }
  if (surface === 'smooth') await loadProxyIndex();
  renderer = new THREE.WebGLRenderer({ antialias: true, stencil: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.autoClear = false;
  renderer.localClippingEnabled = true;
  renderer.domElement.setAttribute('aria-label', '三维细胞网格，可旋转、缩放、平移和点选');
  view.prepend(renderer.domElement);
  camera.position.set(36, 37, 86);
  setControls(new THREE.Vector3());
  new ResizeObserver(resize).observe(view);
  resize();
  listenCanvas();

  frames = [...byFrame.keys()].sort((a, b) => a - b);
  const first = frames[0];
  const last = frames.at(-1);
  sparseFrames = frames.length !== last - first + 1;
  slider.min = String(sparseFrames ? 0 : first);
  slider.max = String(sparseFrames ? frames.length - 1 : last);
  $('frame-total').textContent = '共 ' + byFrame.size + ' 帧';
  const divisionCounts = new Map();
  for (const division of index.divisions) {
    divisionsByMother.set(division.mother, division);
    const f = division.birth_frame;
    divisionCounts.set(f, (divisionCounts.get(f) ?? 0) + 1);
  }
  for (const [frame, count] of divisionCounts) {
    const position = sparseFrames ? frames.indexOf(frame) : frame - first;
    if (position < 0) continue;
    const tick = document.createElement('i');
    tick.style.left = (100 * position / Math.max(1, Number(slider.max) - Number(slider.min))) + '%';
    tick.style.setProperty('--height', Math.min(9, 4 + count) + 'px');
    $('division-ticks').append(tick);
  }
  if (surface !== null) {
    addSurfaceNotice(index.surface?.method ?? surface);
  }
  bindControls();
  slider.disabled = false;
  play.disabled = sparseFrames;
  $('rate').disabled = sparseFrames;
  const initial = Number(query.get('frame'));
  await requestFrame(byFrame.has(initial) ? initial : first);
}

start().catch((error) => {
  $('view-status').textContent = error.message;
  $('view-status').hidden = false;
  console.error(error);
});
