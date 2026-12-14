import * as THREE from 'three';

function stencilMaterial(side, operation, clippingPlanes) {
  return new THREE.MeshBasicMaterial({
    side, clippingPlanes, colorWrite: false, depthWrite: false, depthTest: false,
    stencilWrite: true, stencilFunc: THREE.AlwaysStencilFunc, stencilZPass: operation,
  });
}

function capMaterial() {
  return new THREE.MeshBasicMaterial({
    side: THREE.DoubleSide, stencilWrite: true, stencilFunc: THREE.NotEqualStencilFunc,
    stencilRef: 0, stencilWriteMask: 0xff, stencilFail: THREE.ReplaceStencilOp,
    stencilZFail: THREE.ReplaceStencilOp, stencilZPass: THREE.ReplaceStencilOp,
  });
}

function setIdColor(material, id) {
  // The ID target stores linear bytes. Zero is reserved for the background.
  material.color.setRGB((id & 0xff) / 255, ((id >> 8) & 0xff) / 255, ((id >> 16) & 0xff) / 255);
  material.toneMapped = false;
}

export class Section {
  constructor(scene, plane, clippingPlanes) {
    this.scene = scene;
    this.plane = plane;
    this.clippingPlanes = clippingPlanes;
    this.group = new THREE.Group();
    this.group.name = 'Cell sections';
    scene.add(this.group);
    this.back = stencilMaterial(THREE.BackSide, THREE.IncrementWrapStencilOp, clippingPlanes);
    this.front = stencilMaterial(THREE.FrontSide, THREE.DecrementWrapStencilOp, clippingPlanes);
    this.quad = new THREE.PlaneGeometry(1, 1);
    this.transform = new THREE.Object3D();
    this.transform.rotation.x = -Math.PI / 2;
    this.caps = new Map();
    this.surfaceIds = [];
    this.pixel = new Uint8Array(4);
  }

  reset(record) {
    this.group.clear();
    for (const mesh of this.record?.meshes ?? []) mesh.renderOrder = 0;
    for (const { cap, idMaterial } of this.caps.values()) {
      cap.material.dispose();
      idMaterial?.dispose();
    }
    for (const material of this.surfaceIds) material.dispose();
    this.caps.clear();
    this.surfaceIds = [];
    this.record = record;
    this.bounds = undefined;
  }

  makeCap(mesh, order) {
    const back = new THREE.Mesh(mesh.geometry, this.back);
    const front = new THREE.Mesh(mesh.geometry, this.front);
    const cap = new THREE.Mesh(this.quad, capMaterial());
    for (const [pass, object] of [back, front, cap].entries()) {
      object.matrixAutoUpdate = false;
      object.frustumCulled = false;
      // Keep the three passes consecutive, after surfaces and before nuclei.
      object.renderOrder = 1 + (3 * order + pass) / (3 * this.record.meshes.length);
    }
    back.matrix.copy(mesh.matrixWorld);
    front.matrix.copy(mesh.matrixWorld);
    cap.onAfterRender = (renderer) => renderer.clearStencil();
    return { back, front, cap };
  }

  update(record, enabled) {
    if (record !== this.record) this.reset(record);
    this.enabled = enabled;
    this.group.clear();
    if (!enabled) {
      for (const mesh of record.meshes) mesh.renderOrder = 0;
      return;
    }
    if (!this.bounds) {
      const bounds = new THREE.Box3().setFromObject(record.root);
      const size = bounds.getSize(new THREE.Vector3());
      bounds.getCenter(this.transform.position);
      this.transform.scale.set(size.x + 2, size.z + 2, 1);
      this.bounds = record.meshes.map((mesh) => {
        mesh.geometry.computeBoundingBox();
        return mesh.geometry.boundingBox.clone().applyMatrix4(mesh.matrixWorld);
      });
    }
    this.transform.position.y = this.plane.constant;
    this.transform.updateMatrix();
    for (const [i, mesh] of record.meshes.entries()) {
      mesh.renderOrder = i - record.meshes.length;
      if (!this.bounds[i].intersectsPlane(this.plane)) continue;
      if (!this.caps.has(mesh)) this.caps.set(mesh, this.makeCap(mesh, i));
      const { back, front, cap } = this.caps.get(mesh);
      cap.matrix.copy(this.transform.matrix);
      cap.matrixWorldNeedsUpdate = true;
      // Shade in linear light using the current surface's lineage color.
      cap.material.color.copy(mesh.material.color).multiplyScalar(.88);
      this.group.add(back, front, cap);
    }
  }

  pick(renderer, camera, event, overlays) {
    const canvas = renderer.domElement;
    const bounds = canvas.getBoundingClientRect();
    const x = Math.floor((event.clientX - bounds.left) * canvas.width / bounds.width);
    const y = canvas.height - 1 - Math.floor((event.clientY - bounds.top) * canvas.height / bounds.height);
    if (x < 0 || x >= canvas.width || y < 0 || y >= canvas.height) return;

    if (!this.target) {
      this.target = new THREE.WebGLRenderTarget(canvas.width, canvas.height, {
        depthBuffer: true, stencilBuffer: true, samples: 0,
      });
      this.target.scissorTest = true;
    }
    this.target.setSize(canvas.width, canvas.height);
    // Evaluate only the requested pixel, with the same viewport and projection.
    this.target.scissor.set(x, y, 1, 1);
    const oldTarget = renderer.getRenderTarget();
    const oldClearColor = renderer.getClearColor(new THREE.Color());
    const oldClearAlpha = renderer.getClearAlpha();
    const oldVisibility = overlays.map((object) => object.visible);
    const shaded = [];
    try {
      for (const overlay of overlays) overlay.visible = false;
      for (const [i, mesh] of this.record.meshes.entries()) {
        const id = i + 1;
        if (!this.surfaceIds[i]) {
          this.surfaceIds[i] = new THREE.MeshBasicMaterial({ clippingPlanes: this.clippingPlanes });
          setIdColor(this.surfaceIds[i], id);
        }
        shaded.push([mesh, mesh.material]);
        mesh.material = this.surfaceIds[i];
        const section = this.caps.get(mesh);
        if (section?.cap.parent !== this.group) continue;
        if (!section.idMaterial) {
          section.idMaterial = capMaterial();
          setIdColor(section.idMaterial, id);
        }
        shaded.push([section.cap, section.cap.material]);
        section.cap.material = section.idMaterial;
      }
      renderer.setRenderTarget(this.target);
      renderer.setClearColor(0, 1);
      renderer.clear();
      renderer.render(this.scene, camera);
      renderer.readRenderTargetPixels(this.target, x, y, 1, 1, this.pixel);
    } finally {
      renderer.setRenderTarget(oldTarget);
      renderer.setClearColor(oldClearColor, oldClearAlpha);
      for (const [i, overlay] of overlays.entries()) overlay.visible = oldVisibility[i];
      for (const [mesh, material] of shaded) mesh.material = material;
    }
    const id = this.pixel[0] | (this.pixel[1] << 8) | (this.pixel[2] << 16);
    return this.record.meshes[id - 1]?.userData.cell;
  }
}
