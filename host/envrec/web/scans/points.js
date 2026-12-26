// Point clouds for the 3D Scans tab: reads the binary PLY of the PC pipeline (NVBLOX dots) and
// draws it as round dots of a size in metres, coloured by photo or height, with Eye-Dome
// Lighting: a screen pass that darkens each pixel by how much its neighbours are in front of it,
// so surfaces and edges read without normals. Also picks the point under the mouse.

import * as THREE from 'three';

const PLY_SIZES = {
  char: 1, uchar: 1, int8: 1, uint8: 1, short: 2, ushort: 2, int16: 2, uint16: 2,
  int: 4, uint: 4, int32: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8,
};
const PLY_READ = {
  char: 'getInt8', int8: 'getInt8', uchar: 'getUint8', uint8: 'getUint8',
  short: 'getInt16', int16: 'getInt16', ushort: 'getUint16', uint16: 'getUint16',
  int: 'getInt32', int32: 'getInt32', uint: 'getUint32', uint32: 'getUint32',
  float: 'getFloat32', float32: 'getFloat32', double: 'getFloat64', float64: 'getFloat64',
};

// Binary little-endian PLY with a vertex element: x y z (float or double) and optionally
// red green blue (uchar, or float 0..1). Returns positions (Float32Array) and colours (Uint8Array).
export function parsePly(bytes) {
  const head = new TextDecoder().decode(bytes.subarray(0, Math.min(bytes.length, 65536)));
  const end = head.indexOf('end_header');
  if (!head.startsWith('ply') || end < 0) throw new Error('Not a PLY file');
  const dataStart = head.indexOf('\n', end) + 1;
  let element = null;
  let count = 0;
  const props = [];
  let before = 0; // bytes of elements before the vertices: not supported, only counted to refuse
  for (const raw of head.slice(0, end).split('\n')) {
    const w = raw.trim().split(/\s+/);
    if (w[0] === 'format' && w[1] !== 'binary_little_endian') throw new Error(`PLY format ${w[1]} is not supported`);
    if (w[0] === 'element') {
      element = w[1];
      if (element === 'vertex') count = Number(w[2]);
      else if (!props.length) before += Number(w[2]);
    }
    if (w[0] === 'property' && element === 'vertex') {
      if (w[1] === 'list') throw new Error('PLY vertex lists are not supported');
      props.push({ type: w[1], name: w[2] });
    }
  }
  if (before) throw new Error('PLY files with other elements before the vertices are not supported');
  let stride = 0;
  for (const p of props) {
    if (!PLY_SIZES[p.type]) throw new Error(`PLY type ${p.type} is not supported`);
    p.offset = stride;
    stride += PLY_SIZES[p.type];
  }
  const find = (name) => props.find((p) => p.name === name);
  const [px, py, pz] = ['x', 'y', 'z'].map(find);
  if (!px || !py || !pz) throw new Error('The PLY file has no x y z');
  if (bytes.length < dataStart + count * stride) throw new Error('The PLY file is cut off');
  const view = new DataView(bytes.buffer, bytes.byteOffset + dataStart, count * stride);
  const positions = new Float32Array(count * 3);
  const colors = new Uint8Array(count * 3);
  const rgb = ['red', 'green', 'blue'].map(find);
  const fast = stride === 15 && px.type === 'float' && px.offset === 0 && py.offset === 4 && pz.offset === 8
    && rgb.every((c, i) => c && c.type === 'uchar' && c.offset === 12 + i);
  if (fast) {
    // the pipeline's layout: float x y z, uchar r g b
    for (let i = 0, o = 0; i < count; i++, o += 15) {
      positions[3 * i] = view.getFloat32(o, true);
      positions[3 * i + 1] = view.getFloat32(o + 4, true);
      positions[3 * i + 2] = view.getFloat32(o + 8, true);
      colors[3 * i] = view.getUint8(o + 12);
      colors[3 * i + 1] = view.getUint8(o + 13);
      colors[3 * i + 2] = view.getUint8(o + 14);
    }
  } else {
    const get = (p) => {
      const fn = view[PLY_READ[p.type]].bind(view);
      return (o) => fn(o + p.offset, true);
    };
    const [gx, gy, gz] = [px, py, pz].map(get);
    const gc = rgb.every(Boolean) ? rgb.map(get) : null;
    const scale = gc && rgb[0].type.startsWith('float') ? 255 : 1;
    for (let i = 0, o = 0; i < count; i++, o += stride) {
      positions[3 * i] = gx(o);
      positions[3 * i + 1] = gy(o);
      positions[3 * i + 2] = gz(o);
      for (let c = 0; c < 3; c++) colors[3 * i + c] = gc ? gc[c](o) * scale : 200;
    }
  }
  return { positions, colors, count };
}

// points.bin of the scene analysis: uint16 segment per point, then uint16 "first seen" per point
// (0..65535 along the camera path). null if it doesn't fit the cloud.
export function parseSegments(bytes, count) {
  if (bytes.length !== count * 4) return null;
  const all = new Uint16Array(bytes.slice().buffer);
  return { segments: all.slice(0, count), seen: all.slice(count) };
}

// Random order, so that "points shown" below 100 % thins out the whole model evenly
export function shuffle({ positions, colors, count, segments, seen }) {
  let s = 0x9e3779b9;
  const random = () => {
    s ^= s << 13; s ^= s >>> 17; s ^= s << 5;
    return (s >>> 0) / 4294967296;
  };
  for (let i = count - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    for (let c = 0; c < 3; c++) {
      const a = 3 * i + c;
      const b = 3 * j + c;
      const p = positions[a]; positions[a] = positions[b]; positions[b] = p;
      const q = colors[a]; colors[a] = colors[b]; colors[b] = q;
    }
    for (const list of [segments, seen]) {
      if (list) [list[i], list[j]] = [list[j], list[i]];
    }
  }
}

const REACH = 5;                // m, at least so far go the colours for the distance
export const COLOR_MODES = { photo: 0, height: 1, parts: 2, distance: 3 };
// Segments of the scene analysis: the first are parts of the room, objects come after them
export const PARTS = { other: 0, floor: 1, wall: 2, ceiling: 3 };
export const FIRST_OBJECT = 10;
const PALETTE = 256;

const POINT_VERTEX = /* glsl */ `
  attribute vec3 rgb;
  uniform float uSize;     // dot diameter in m
  uniform float uScale;    // pixels per m at 1 m distance
  uniform float uMinPx;
  attribute float segment;
  attribute float seen;    // 0..1 along the camera path
  uniform int uMode;       // 0 photo, 1 height, 2 parts and objects, 3 distance from the camera
  uniform sampler2D uPalette;
  uniform float uSelected; // segment that stands out, -1: none
  uniform float uSeen;     // show what was seen up to here, above 1: all
  uniform vec4 uBox;       // cutting box: centre x y, cos and sin of its angle
  uniform vec3 uBoxHalf;   // half its size in x y, 0: off
  uniform vec2 uBoxZ;
  uniform vec2 uRamp;      // heights of the colour ramp
  uniform vec2 uReach;     // distances of the colour ramp
  uniform vec2 uClip;      // visible heights
  varying vec3 vColor;

  // Turbo colour map (Google), polynomial approximation
  vec3 turbo(float x) {
    x = clamp(x, 0.0, 1.0);
    vec4 v4 = vec4(1.0, x, x * x, x * x * x);
    vec2 v2 = v4.zw * v4.z;
    return vec3(
      dot(v4, vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234)) + dot(v2, vec2(-152.94239396, 59.28637943)),
      dot(v4, vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333)) + dot(v2, vec2(4.27729857, 2.82956604)),
      dot(v4, vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771)) + dot(v2, vec2(-89.90310912, 27.34824973)));
  }

  void main() {
    vec4 world = modelMatrix * vec4(position, 1.0);
    bool hide = world.z < uClip.x || world.z > uClip.y || seen > uSeen;
    if (uBoxHalf.x > 0.0) {
      vec2 d = world.xy - uBox.xy;
      vec2 b = vec2(d.x * uBox.z + d.y * uBox.w, d.y * uBox.z - d.x * uBox.w);
      hide = hide || abs(b.x) > uBoxHalf.x || abs(b.y) > uBoxHalf.y || world.z < uBoxZ.x || world.z > uBoxZ.y;
    }
    if (hide) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);  // outside the view: dropped
      gl_PointSize = 0.0;
      return;
    }
    vec4 mv = viewMatrix * world;
    gl_Position = projectionMatrix * mv;
    gl_PointSize = clamp(uSize * uScale / max(-mv.z, 1e-3), uMinPx, 96.0);
    vColor = uMode == 1 ? turbo((world.z - uRamp.x) / max(uRamp.y - uRamp.x, 1e-3)) : rgb;
    if (uMode == 3) {
      // red is near. A bit of the photo's brightness stays, or surfaces would look flat
      vColor = turbo(1.0 - (distance(world.xyz, cameraPosition) - uReach.x) / max(uReach.y - uReach.x, 1e-3));
      vColor *= 0.75 + 0.35 * dot(rgb, vec3(0.3, 0.59, 0.11));
    }
    if (uMode == 2) {
      // the photo's brightness stays a little, or surfaces would look flat
      vec3 part = texture2D(uPalette, vec2((mod(segment, ${PALETTE}.0) + 0.5) / ${PALETTE}.0, 0.5)).rgb;
      vColor = part * (0.65 + 0.5 * dot(rgb, vec3(0.3, 0.59, 0.11)));
    }
    if (uSelected >= 0.0) {
      if (abs(segment - uSelected) < 0.5) vColor = mix(vColor, vec3(1.0, 0.85, 0.4), 0.25);
      else vColor *= 0.35;
    }
    // during the build-up, what has just been seen lights up
    if (uSeen < 1.0) vColor = mix(vColor, vec3(0.45, 0.75, 1.0), 0.7 * smoothstep(uSeen - 0.02, uSeen, seen));
  }`;

const POINT_FRAGMENT = /* glsl */ `
  varying vec3 vColor;
  void main() {
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    if (dot(c, c) > 1.0) discard;
    gl_FragColor = vec4(vColor, 1.0);
  }`;

const EDL_FRAGMENT = /* glsl */ `
  uniform sampler2D tColor;
  uniform sampler2D tDepth;
  uniform vec2 uTexel;
  uniform float uNear;
  uniform float uFar;
  uniform float uStrength;
  uniform float uRadius;
  uniform float uDot;      // dot size in m: depth steps smaller than this are the dots themselves
  uniform vec3 uBackground;
  varying vec2 vUv;

  float linearDepth(float d) {
    float z = d * 2.0 - 1.0;
    return 2.0 * uNear * uFar / (uFar + uNear - z * (uFar - uNear));
  }

  float logDepth(vec2 uv) {
    float d = texture2D(tDepth, uv).x;
    if (d >= 1.0) return log2(uFar);  // background counts as far away: outlines the silhouette
    return log2(linearDepth(d));
  }

  void main() {
    float d = texture2D(tDepth, vUv).x;
    if (d >= 1.0) {
      gl_FragColor = vec4(uBackground, 1.0);
      return;
    }
    float center = logDepth(vUv);
    // Overlapping dots of one surface lie up to about a dot apart in depth: without this margin
    // every dot gets its own outline. log2(1 + s / z) is about 1.44 s / z.
    float margin = 1.44 * 1.5 * uDot / linearDepth(d);
    float sum = 0.0;
    for (int i = 0; i < 8; i++) {
      float a = float(i) * 0.78539816;
      vec2 offset = vec2(cos(a), sin(a)) * uRadius * uTexel;
      sum += max(0.0, center - logDepth(vUv + offset) - margin);
    }
    float shade = exp(-sum / 8.0 * 300.0 * uStrength);
    gl_FragColor = vec4(texture2D(tColor, vUv).rgb * shade, 1.0);
  }`;

// Colour of a segment as [r, g, b] 0..255: quiet ones for the room, clear ones for objects
export function segmentColor(segment) {
  if (segment < FIRST_OBJECT) return [[118, 124, 134], [176, 150, 120], [150, 172, 196], [112, 122, 150]][segment] || [118, 124, 134];
  const c = new THREE.Color().setHSL(((segment - FIRST_OBJECT) * 0.618034 + 0.05) % 1, 0.85, 0.66, THREE.LinearSRGBColorSpace);
  return [c.r, c.g, c.b].map((v) => Math.round(v * 255));
}

function palette() {
  const data = new Uint8Array(PALETTE * 4);
  for (let i = 0; i < PALETTE; i++) data.set([...segmentColor(i), 255], 4 * i);
  const texture = new THREE.DataTexture(data, PALETTE, 1);
  texture.needsUpdate = true;
  return texture;
}

export class PointCloud {
  constructor({ positions, colors, count, segments, seen }) {
    this.positions = positions;
    this.colors = colors;
    this.segments = segments || null;
    this.seen = seen || null;
    this.count = count;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('rgb', new THREE.BufferAttribute(colors, 3, true));
    // without the analysis every point is "other" and seen from the start
    geometry.setAttribute('segment', new THREE.BufferAttribute(segments || new Uint8Array(count), 1));
    geometry.setAttribute('seen', new THREE.BufferAttribute(seen || new Uint8Array(count), 1, true));
    geometry.computeBoundingBox();
    geometry.computeBoundingSphere();
    this.material = new THREE.ShaderMaterial({
      vertexShader: POINT_VERTEX,
      fragmentShader: POINT_FRAGMENT,
      uniforms: {
        uSize: { value: 0.025 },
        uScale: { value: 500 },
        uMinPx: { value: 1.5 },
        uMode: { value: 0 },
        uRamp: { value: new THREE.Vector2(0, 2.5) },
        uReach: { value: new THREE.Vector2(0, REACH) },
        uClip: { value: new THREE.Vector2(-1e9, 1e9) },
        uPalette: { value: palette() },
        uSelected: { value: -1 },
        uSeen: { value: 2 },
        uBox: { value: new THREE.Vector4(0, 0, 1, 0) },
        uBoxHalf: { value: new THREE.Vector3() },
        uBoxZ: { value: new THREE.Vector2() },
      },
    });
    this.object = new THREE.Points(geometry, this.material);
    this.object.frustumCulled = false;
    this.shown = count;
  }

  get box() { return this.object.geometry.boundingBox; }

  set size(m) { this.material.uniforms.uSize.value = m; }
  get size() { return this.material.uniforms.uSize.value; }
  set mode(name) { this.material.uniforms.uMode.value = COLOR_MODES[name] ?? 0; }
  setRamp(lo, hi) { this.material.uniforms.uRamp.value.set(lo, hi); }
  setClip(lo, hi) { this.material.uniforms.uClip.value.set(lo, hi); }
  get clip() { return this.material.uniforms.uClip.value; }

  set selected(segment) { this.material.uniforms.uSelected.value = segment ?? -1; }
  // 0..1 along the camera path: only what was seen by then. null: everything
  set seenUntil(value) { this.material.uniforms.uSeen.value = value ?? 2; }

  // Cutting box {x, y, yaw, half: [x, y], z: [low, high]} or null
  setBox(box) {
    const u = this.material.uniforms;
    if (!box) {
      u.uBoxHalf.value.set(0, 0, 0);
      return;
    }
    u.uBox.value.set(box.x, box.y, Math.cos(box.yaw), Math.sin(box.yaw));
    u.uBoxHalf.value.set(box.half[0], box.half[1], 1);
    u.uBoxZ.value.set(box.z[0], box.z[1]);
  }

  // The same decision as in the shader, for picking
  visible(i) {
    const u = this.material.uniforms;
    const [x, y, z] = [this.positions[3 * i], this.positions[3 * i + 1], this.positions[3 * i + 2]];
    if (z < u.uClip.value.x || z > u.uClip.value.y) return false;
    if (this.seen && this.seen[i] / 65535 > u.uSeen.value) return false;
    const half = u.uBoxHalf.value;
    if (half.x > 0) {
      const b = u.uBox.value;
      const [dx, dy] = [x - b.x, y - b.y];
      if (Math.abs(dx * b.z + dy * b.w) > half.x || Math.abs(dy * b.z - dx * b.w) > half.y
        || z < u.uBoxZ.value.x || z > u.uBoxZ.value.y) return false;
    }
    return true;
  }

  // fraction of the (shuffled) points to draw
  setShown(fraction) {
    this.shown = Math.max(1, Math.round(this.count * fraction));
    this.object.geometry.setDrawRange(0, this.shown);
  }

  // per frame: dot size in pixels depends on the canvas height and the field of view
  updateScale(camera, bufferHeight, pixelRatio) {
    this.material.uniforms.uScale.value = bufferHeight / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2));
    this.material.uniforms.uMinPx.value = 1.5 * pixelRatio;
  }

  // per frame: nearest and farthest distance of the colour ramp from the camera. Inside the model always
  // the same, so that a colour keeps its meaning on the way; from outside it starts at the model
  updateReach(camera) {
    const { x, y, z } = camera.position, { min, max } = this.box;
    const far = Math.hypot(Math.max(max.x - x, x - min.x), Math.max(max.y - y, y - min.y), Math.max(max.z - z, z - min.z));
    const lo = this.box.distanceToPoint(camera.position);
    return this.material.uniforms.uReach.value.set(lo, Math.max(lo + 0.5, Math.min(far, lo + Math.max(REACH, lo))));
  }

  // The visible point at a pixel, see pickIndex. null: none
  pick(...args) {
    const i = this.pickIndex(...args);
    return i < 0 ? null : new THREE.Vector3(...this.positions.subarray(3 * i, 3 * i + 3));
  }

  // The number of the visible point closest to the camera within its own radius (at least minPx) of the
  // pixel (x, y) in CSS pixels of a canvas of width x height. -1: none.
  pickIndex(camera, x, y, width, height, minPx = 5) {
    camera.updateMatrixWorld();
    const m = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).elements;
    const p = this.positions;
    const perMetre = height / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2)) * this.size / 2;
    let best = -1;
    let bestW = Infinity;
    for (let i = 0; i < this.shown; i++) {
      const px = p[3 * i];
      const py = p[3 * i + 1];
      const pz = p[3 * i + 2];
      const w = m[3] * px + m[7] * py + m[11] * pz + m[15];
      if (w < camera.near || w >= bestW) continue;
      const sx = ((m[0] * px + m[4] * py + m[8] * pz + m[12]) / w * 0.5 + 0.5) * width;
      const sy = (0.5 - (m[1] * px + m[5] * py + m[9] * pz + m[13]) / w * 0.5) * height;
      const r = Math.max(minPx, perMetre / w);
      const dx = sx - x;
      const dy = sy - y;
      if (dx * dx + dy * dy <= r * r && this.visible(i)) {
        best = i;
        bestW = w;
      }
    }
    return best;
  }

  dispose() {
    this.object.geometry.dispose();
    this.material.uniforms.uPalette.value.dispose();
    this.material.dispose();
  }
}

// Draws a scene into a target with a depth texture, then onto the screen with EDL shading.
// Colours pass through unchanged: the photo colours are sRGB bytes already.
export class EdlPass {
  constructor(renderer) {
    this.renderer = renderer;
    this.target = new THREE.WebGLRenderTarget(1, 1, {
      minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter,
      depthTexture: new THREE.DepthTexture(1, 1),
    });
    this.material = new THREE.ShaderMaterial({
      vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
      fragmentShader: EDL_FRAGMENT,
      uniforms: {
        tColor: { value: this.target.texture },
        tDepth: { value: this.target.depthTexture },
        uTexel: { value: new THREE.Vector2(1, 1) },
        uNear: { value: 0.02 },
        uFar: { value: 500 },
        uStrength: { value: 1 },
        uRadius: { value: 1.4 },
        uDot: { value: 0.02 },
        uBackground: { value: new THREE.Vector3() },
      },
      depthTest: false,
      depthWrite: false,
    });
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.material);
    this.quad.frustumCulled = false;
    this.quadScene = new THREE.Scene();
    this.quadScene.add(this.quad);
    this.quadCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.size = new THREE.Vector2();
  }

  set strength(value) { this.material.uniforms.uStrength.value = value; }
  set dotSize(m) { this.material.uniforms.uDot.value = m; }

  // background as sRGB hex, written as it is (no colour management in this pass)
  set background(hex) {
    this.material.uniforms.uBackground.value.set(((hex >> 16) & 255) / 255, ((hex >> 8) & 255) / 255, (hex & 255) / 255);
  }

  render(scene, camera) {
    const r = this.renderer;
    r.getDrawingBufferSize(this.size);
    if (this.target.width !== this.size.x || this.target.height !== this.size.y) {
      this.target.setSize(this.size.x, this.size.y);
    }
    const u = this.material.uniforms;
    u.uTexel.value.set(1 / this.size.x, 1 / this.size.y);
    u.uNear.value = camera.near;
    u.uFar.value = camera.far;
    // the radius in pixels grows with the pixel ratio, so outlines look alike on all screens
    u.uRadius.value = 1.4 * Math.max(1, r.getPixelRatio());
    r.setRenderTarget(this.target);
    r.render(scene, camera);
    r.setRenderTarget(null);
    r.render(this.quadScene, this.quadCamera);
  }

  dispose() {
    this.target.dispose();
    this.material.dispose();
    this.quad.geometry.dispose();
  }
}
