import * as THREE from 'three';
import { EffectComposer } from './vendor/three-0.170.0/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from './vendor/three-0.170.0/examples/jsm/postprocessing/RenderPass.js';
import { GTAOPass } from './vendor/three-0.170.0/examples/jsm/postprocessing/GTAOPass.js';
import { OutputPass } from './vendor/three-0.170.0/examples/jsm/postprocessing/OutputPass.js';

const CELL_LAYER = 0;
export const GLOW_LAYER = 1;
export const NUCLEUS_LAYER = 2;
export const OCCLUSION_DEFAULT = true;
const OCCLUSION_RADIUS = 2.5;
const OCCLUSION_INTENSITY = .24;

class CellGTAOPass extends GTAOPass {
  renderOverride(renderer, ...args) {
    const cameraMask = this.camera.layers.mask;
    const background = this.scene.background;
    this.camera.layers.set(CELL_LAYER);
    this.scene.background = null;
    try {
      super.renderOverride(renderer, ...args);
    } finally {
      this.camera.layers.mask = cameraMask;
      this.scene.background = background;
    }
  }
}

export class ShadowEffects {
  constructor(renderer, scene, camera) {
    this.renderer = renderer;
    this.scene = scene;
    this.camera = camera;
    this.background = new THREE.Color();
    this.composer = new EffectComposer(renderer);
    const gl = renderer.getContext();
    const samples = gl.getParameter(gl.SAMPLES);
    this.composer.renderTarget1.samples = samples;
    this.composer.renderTarget2.samples = samples;

    const color = new RenderPass(scene, camera);
    // The scene background clears the bound target in its working color space.
    color.clear = false;
    this.gtao = new CellGTAOPass(scene, camera);
    this.gtao.updateGtaoMaterial({
      radius: OCCLUSION_RADIUS, screenSpaceRadius: false, thickness: 1.1, samples: 12,
    });
    this.gtao.blendIntensity = OCCLUSION_INTENSITY;
    this.composer.addPass(color);
    this.composer.addPass(this.gtao);
    this.composer.addPass(new OutputPass());
  }

  setSize(width, height) {
    this.composer.setSize(width, height);
  }

  render(showNuclei) {
    const { camera, scene, renderer } = this;
    const cameraMask = camera.layers.mask;
    const background = scene.background;
    try {
      camera.layers.disable(NUCLEUS_LAYER);
      scene.background = renderer.getClearColor(this.background);
      this.composer.render();
      scene.background = background;
      if (showNuclei) {
        camera.layers.set(NUCLEUS_LAYER);
        renderer.render(scene, camera);
      }
    } finally {
      scene.background = background;
      camera.layers.mask = cameraMask;
    }
  }
}
