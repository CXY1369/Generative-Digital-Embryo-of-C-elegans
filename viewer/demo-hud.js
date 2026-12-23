import * as THREE from 'three';

const FONT = '"PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", system-ui, sans-serif';
const MARGIN = 12;
const PADDING = 12;

function wrap(context, text, width) {
  const lines = [];
  let line = '';
  for (const character of text) {
    if (line && context.measureText(line + character).width > width) {
      lines.push(line);
      line = '';
    }
    line += character;
  }
  if (line) lines.push(line);
  return lines;
}

export class DemoHud {
  constructor() {
    this.canvas = document.createElement('canvas');
    this.context = this.canvas.getContext('2d');
    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.minFilter = THREE.LinearFilter;
    this.texture.generateMipmaps = false;
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 2);
    this.camera.position.z = 1;
    this.scene = new THREE.Scene();
    const material = new THREE.MeshBasicMaterial({
      map: this.texture, transparent: true, depthTest: false, depthWrite: false, toneMapped: false,
    });
    this.scene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material));
  }

  resize(width, height, pixelRatio) {
    this.width = width;
    this.height = height;
    this.canvas.width = Math.floor(width * pixelRatio);
    this.canvas.height = Math.floor(height * pixelRatio);
    this.context.setTransform(this.canvas.width / width, 0, 0, this.canvas.height / height, 0, 0);
  }

  paint(title, labels, status) {
    const context = this.context;
    context.clearRect(0, 0, this.width, this.height);
    const width = Math.min(this.width - 2 * MARGIN, 730);
    if (width <= 2 * PADDING) return 0;
    const narrow = width < 430;
    const rows = [
      { text: title, font: `700 ${narrow ? 15 : 18}px ${FONT}`, height: narrow ? 22 : 26, color: '#133f3a' },
      ...labels.map(text => ({ text, font: `${narrow ? 12 : 13}px ${FONT}`, height: 18, color: '#334d49' })),
      ...status.map(text => ({ text, font: `650 ${narrow ? 12 : 13}px ${FONT}`, height: 19, color: '#175b51' })),
    ].filter(row => row.text);
    for (const row of rows) {
      context.font = row.font;
      row.lines = wrap(context, row.text, width - 2 * PADDING);
    }
    const height = 2 * PADDING + rows.reduce((total, row) => total + row.lines.length * row.height, 0);
    context.beginPath();
    context.roundRect(MARGIN, MARGIN, width, height, 10);
    context.fillStyle = 'rgba(250, 254, 253, 0.95)';
    context.fill();
    context.strokeStyle = '#bbcec9';
    context.stroke();
    context.textBaseline = 'top';
    let y = MARGIN + PADDING;
    for (const row of rows) {
      context.font = row.font;
      context.fillStyle = row.color;
      for (const line of row.lines) {
        context.fillText(line, MARGIN + PADDING, y);
        y += row.height;
      }
    }
    return MARGIN + height;
  }

  paintCompass(axes, camera, size, inset) {
    const context = this.context;
    context.textBaseline = 'middle';
    context.textAlign = 'center';
    context.font = 'bold 10px ui-monospace, monospace';
    for (const { label, direction, color } of axes) {
      const point = direction.clone().multiplyScalar(13).project(camera);
      context.fillStyle = color;
      context.fillText(label, inset + (1 + point.x) * size / 2, this.height - inset - (1 + point.y) * size / 2);
    }
    context.textAlign = 'start';
  }

  render(renderer) {
    this.texture.needsUpdate = true;
    renderer.setViewport(0, 0, this.width, this.height);
    renderer.render(this.scene, this.camera);
  }
}
