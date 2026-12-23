import * as THREE from 'three';
import { GLTFLoader } from '/vendor/three-0.170.0/examples/jsm/loaders/GLTFLoader.js';
import { OrbitControls } from '/vendor/three-0.170.0/examples/jsm/controls/OrbitControls.js';

const byId = id => document.getElementById(id);
const slider = byId('frame');
const play = byId('play');
const status = byId('status');
const loader = new GLTFLoader();
const camera = new THREE.OrthographicCamera(-34, 34, 34, -34, 0.1, 500);
camera.position.set(5, 9, 95);

const colors = { AB: 0x63b8e7, MS: 0xec9460, E: 0x70ca81, C: 0xb991ed, D: 0xecb94f,
  P: 0xe887a7, Z: 0xe887a7 };
const materials = new Map();
const palettes = Object.keys(colors);
let panels;
let frames;
let request = 0;
let playing = false;
let timer;

function initializePanel(arm) {
  const article = byId(arm);
  const mount = article.querySelector('.view');
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.domElement.setAttribute('aria-label', article.querySelector('h2').textContent);
  mount.append(renderer.domElement);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enablePan = false;
  controls.minZoom = 0.7;
  controls.maxZoom = 4;
  controls.addEventListener('change', draw);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x192733);
  scene.add(new THREE.HemisphereLight(0xe4f4ff, 0x4c463f, 2.4));
  const light = new THREE.DirectionalLight(0xfff0d6, 2.1);
  light.position.set(-30, 45, 70);
  scene.add(light);
  return { arm, mount, renderer, scene, note: article.querySelector('p'), root: null };
}

function draw() {
  for (const { mount, renderer, scene } of panels ?? []) {
    const aspect = mount.clientWidth / mount.clientHeight;
    if (!aspect) continue;
    const scale = 31 / Math.min(1, aspect);
    camera.left = -scale * aspect;
    camera.right = scale * aspect;
    camera.bottom = -scale;
    camera.top = scale;
    camera.updateProjectionMatrix();
    renderer.setSize(mount.clientWidth, mount.clientHeight, false);
    renderer.render(scene, camera);
  }
}

function release(root) {
  root.traverse(mesh => {
    if (mesh.isMesh) {
      mesh.geometry.dispose();
      if (!mesh.material.userData.shared) mesh.material.dispose();
    }
  });
}

function colorize(root) {
  root.traverse(mesh => {
    if (!mesh.isMesh) return;
    const color = colors[palettes.find(prefix => mesh.name.startsWith(prefix))] ?? 0x8197aa;
    if (!materials.has(color)) {
      const material = new THREE.MeshStandardMaterial({ color, roughness: .6 });
      material.userData.shared = true;
      materials.set(color, material);
    }
    mesh.material.dispose();
    mesh.material = materials.get(color);
    mesh.geometry.computeVertexNormals();
  });
}

async function show(index) {
  const token = ++request;
  const entry = frames[index];
  status.textContent = '正在加载同一帧的三组网格…';
  const loaded = await Promise.allSettled(panels.map(
    ({ arm }) => loader.loadAsync('/r1/' + entry.arms[arm].glb)
  ));
  if (token !== request || loaded.some(result => result.status === 'rejected')) {
    for (const result of loaded) {
      if (result.status === 'fulfilled') release(result.value.scene);
    }
    if (token === request) {
      playing = false;
      play.textContent = '播放';
      status.textContent = `第 ${entry.frame} 帧加载失败。拖动时间轴可重试。`;
    }
    return false;
  }
  for (const [i, panel] of panels.entries()) {
    if (panel.root) {
      panel.scene.remove(panel.root);
      release(panel.root);
    }
    panel.root = loaded[i].value.scene;
    colorize(panel.root);
    panel.scene.add(panel.root);
    const info = entry.arms[panel.arm];
    const notes = [`${info.mesh_count} 个细胞网格`];
    if (info.status === 'not_converged') notes.push('分区未收敛');
    if (info.missing_scheduled_cells.length) notes.push(`缺 ${info.missing_scheduled_cells.length} 个日程细胞`);
    panel.note.textContent = notes.join(' · ');
  }
  byId('readout').textContent = `帧 ${entry.frame} · ${entry.t_min.toFixed(2)} 分钟 · ${entry.n_nuclei} 核`;
  byId('readout').dataset.frame = entry.frame;
  status.textContent = '';
  draw();
  return true;
}

function stop() {
  playing = false;
  clearTimeout(timer);
  play.textContent = '播放';
}

async function advance() {
  if (!playing) return;
  slider.value = (Number(slider.value) + 1) % frames.length;
  if (await show(Number(slider.value)) && playing) timer = setTimeout(advance, 330);
}

async function initialize() {
  try {
    const response = await fetch('/r1/index.json');
    if (!response.ok) throw new Error('尚无 R1 输出');
    const index = await response.json();
    frames = index.frames;
    panels = index.arms.map(initializePanel);
    byId('sample').textContent = index.embryo;
    byId('notice').textContent = index.disclaimer;
    slider.max = frames.length - 1;
    slider.disabled = false;
    slider.addEventListener('input', () => {
      stop();
      void show(Number(slider.value));
    });
    play.addEventListener('click', () => {
      if (playing) {
        stop();
      } else {
        playing = true;
        play.textContent = '暂停';
        void advance();
      }
    });
    const resize = new ResizeObserver(draw);
    panels.forEach(({ mount }) => resize.observe(mount));
    if (await show(0)) play.disabled = false;
  } catch (error) {
    status.textContent = error.message;
  }
}

void initialize();
