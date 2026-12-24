// What the PC's scene analysis (env_reconstruction/host/envrec/scene.py) adds to a model:
// identified objects in 3D boxes with labels, a cutting box, the robot during the build-up, and
// a floor plan. Everything is in the map frame like the points.

import * as THREE from 'three';
import { FIRST_OBJECT, PARTS, segmentColor } from './points.js';

const HANDLE_COLOR = 0xffffff;
const CUT_COLOR = 0x4d8bf5;
const MIN_CUT = 0.2; // m, smallest side of the cutting box

export const css = (rgb, alpha = 1) => `rgba(${rgb.join(', ')}, ${alpha})`;

function metres(m) {
  return m < 1 ? `${Math.round(m * 100)} cm` : `${m.toFixed(2)} m`;
}

// Width x depth x height, the longer side first
export function sizeText(size) {
  const [a, b] = [Math.max(size[0], size[1]), Math.min(size[0], size[1])];
  return [a, b, size[2]].map((v) => (v < 0.995 ? v.toFixed(2) : v.toFixed(1))).join(' × ') + ' m';
}

// "Picture 2" is one of the pictures
export const kindOf = (name) => name.replace(/\s+\d+$/, '') || name;

// Objects of one kind together, in the order of the first of each: [{kind, objects}]
export function groupObjects(objects) {
  const groups = new Map();
  for (const object of objects) {
    const kind = kindOf(object.name);
    const key = kind.toLowerCase();
    if (!groups.has(key)) groups.set(key, { kind, objects: [] });
    groups.get(key).objects.push(object);
  }
  return [...groups.values()];
}

function boxMatrix({ center, size, yaw }) {
  return new THREE.Matrix4().compose(new THREE.Vector3(...center),
    new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), yaw), new THREE.Vector3(...size));
}

const CUBE = new THREE.BoxGeometry(1, 1, 1);
const EDGES = new THREE.EdgesGeometry(CUBE);

// ------------------------------------------------------------------------------ objects

// The boxes and labels of the identified objects
export class ObjectBoxes {
  constructor(overlay, labels) {
    this.group = new THREE.Group();
    overlay.add(this.group);
    this.labels = labels; // element that holds the labels
    this.items = [];
    this.selected = null;
  }

  set(objects) {
    this.clear();
    for (const object of objects) {
      const rgb = segmentColor(object.segment);
      const material = new THREE.LineBasicMaterial({
        color: new THREE.Color().setRGB(...rgb.map((v) => v / 255), THREE.SRGBColorSpace), transparent: true, depthTest: false,
      });
      const lines = new THREE.LineSegments(EDGES, material);
      lines.matrixAutoUpdate = false;
      lines.matrix.copy(boxMatrix(object));
      lines.renderOrder = 12;
      // a light tint: thin edges alone are hard to see in front of the points
      const fill = new THREE.Mesh(CUBE, new THREE.MeshBasicMaterial({ color: material.color, transparent: true, depthTest: false, depthWrite: false }));
      fill.renderOrder = 11;
      lines.add(fill);
      this.group.add(lines);
      const label = document.createElement('div');
      label.className = 'scans-object-label';
      label.style.setProperty('--object', css(rgb));
      label.textContent = object.name;
      this.labels.append(label);
      const top = new THREE.Vector3(object.center[0], object.center[1], object.center[2] + object.size[2] / 2);
      this.items.push({ object, lines, fill, label, top });
    }
    this.select(null);
  }

  clear() {
    for (const { lines, fill, label } of this.items) {
      this.group.remove(lines);
      fill.material.dispose();
      lines.material.dispose();
      label.remove();
    }
    this.items = [];
    this.selected = null;
  }

  select(segment) {
    this.selected = segment;
    for (const { object, lines, fill, label } of this.items) {
      const mine = object.segment === segment;
      lines.material.opacity = segment == null ? 0.9 : mine ? 1 : 0.15;
      fill.material.opacity = segment == null ? 0.07 : mine ? 0.1 : 0;
      label.dataset.active = String(mine);
      label.textContent = mine ? `${object.name} · ${sizeText(object.size)}` : object.name;
    }
  }

  // per frame. shown: draw boxes at all; kept: sure enough to be shown; until: 0..1 while the model builds up, or null
  place(camera, width, height, { shown, kept, appeared, inside }) {
    const taken = [];
    // the selected one first, then from near to far: a label that would cover another one is left out
    const order = this.items.map((item) => ({ item, distance: item.top.distanceTo(camera.position) }))
      .sort((a, b) => (b.item.object.segment === this.selected) - (a.item.object.segment === this.selected) || a.distance - b.distance);
    for (const { item } of order) {
      const mine = item.object.segment === this.selected;
      const visible = (shown || mine) && kept(item.object) && appeared(item.object) && inside(item.object);
      item.lines.visible = visible;
      const seen = item.top.clone().project(camera);
      const x = (seen.x * 0.5 + 0.5) * width;
      const y = (0.5 - seen.y * 0.5) * height;
      const w = 7 * item.label.textContent.length + 18;
      const free = mine || taken.every((t) => Math.abs(t.x - x) > (t.w + w) / 2 || Math.abs(t.y - y) > 22);
      const show = visible && free && seen.z < 1 && Math.abs(seen.x) < 1 && Math.abs(seen.y) < 1;
      item.label.hidden = !show;
      if (!show) continue;
      taken.push({ x, y, w });
      item.label.style.transform = `translate(-50%, -100%) translate(${x.toFixed(1)}px, ${(y - 6).toFixed(1)}px)`;
    }
  }
}

// ------------------------------------------------------------------------------ photos

// A photo with the outline of the object found in it. view: {photo, label, score, outline: polygons
// with x, y as 0..1 of the photo}
export function photoFrame(base, view, segment) {
  const frame = document.createElement('div');
  frame.className = 'scans-photo-frame';
  frame.style.setProperty('--object', css(segmentColor(segment)));
  const img = document.createElement('img');
  img.alt = `Photo with ${view.label}, ${Math.round(view.score * 100)} % sure`;
  img.src = `${base}/photo_${String(view.photo).padStart(4, '0')}.jpg`;
  img.addEventListener('error', () => { frame.replaceChildren('Photo missing'); });
  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', '0 0 1 1');
  svg.setAttribute('preserveAspectRatio', 'none');
  for (const line of view.outline) {
    const polygon = document.createElementNS(NS, 'polygon');
    polygon.setAttribute('points', line.map((p) => p.join(',')).join(' '));
    svg.append(polygon);
  }
  frame.append(img, svg);
  return frame;
}

// The part of the photo around the object, for a thumbnail
export function photoCrop(base, view, segment) {
  const crop = document.createElement('div');
  crop.className = 'scans-photo-crop';
  const frame = photoFrame(base, view, segment);
  const [xs, ys] = [0, 1].map((k) => view.outline.flat().map((p) => p[k]));
  const [x0, x1, y0, y1] = xs.length ? [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)] : [0, 1, 0, 1];
  const part = Math.min(1, Math.max(0.2, 1.5 * Math.max(x1 - x0, y1 - y0)));
  const start = (a, b) => Math.min(1 - part, Math.max(0, (a + b - part) / 2));
  const percent = (v) => `${(100 * v / part).toFixed(2)}%`;
  Object.assign(frame.style, { width: percent(1), height: percent(1), left: percent(-start(x0, x1)), top: percent(-start(y0, y1)) });
  crop.append(frame);
  return crop;
}

// ------------------------------------------------------------------------------ cutting box

// A box around the part of the model to show, with a handle on each side to drag
export class CutBox {
  constructor(overlay, onChange) {
    this.onChange = onChange;
    this.box = null; // {x, y, yaw, half: [x, y], z: [low, high]}
    this.group = new THREE.Group();
    this.group.visible = false;
    overlay.add(this.group);
    this.lines = new THREE.LineSegments(EDGES, new THREE.LineBasicMaterial({ color: CUT_COLOR, depthTest: false, transparent: true }));
    this.lines.matrixAutoUpdate = false;
    this.lines.renderOrder = 14;
    this.group.add(this.lines);
    this.handles = [];
    for (const axis of [0, 1, 2]) {
      for (const sign of [-1, 1]) {
        const mesh = new THREE.Mesh(new THREE.SphereGeometry(1, 18, 12),
          new THREE.MeshBasicMaterial({ color: HANDLE_COLOR, depthTest: false, transparent: true }));
        mesh.renderOrder = 15;
        this.group.add(mesh);
        this.handles.push({ axis, sign, mesh });
      }
    }
    this.drag = null;
  }

  get on() { return this.group.visible; }

  // bounds: THREE.Box3 of the model, yaw: direction of the walls
  show(bounds, yaw) {
    const c = bounds.getCenter(new THREE.Vector3());
    const s = bounds.getSize(new THREE.Vector3());
    const [cos, sin] = [Math.abs(Math.cos(yaw)), Math.abs(Math.sin(yaw))];
    this.box = {
      x: c.x, y: c.y, yaw,
      half: [(s.x * cos + s.y * sin) / 2 + 0.05, (s.x * sin + s.y * cos) / 2 + 0.05],
      z: [bounds.min.z - 0.1, bounds.max.z + 0.1],
    };
    this.group.visible = true;
    this.update();
  }

  hide() {
    this.group.visible = false;
    this.box = null;
    this.drag = null;
    this.onChange(null);
  }

  contains([x, y, z]) {
    const b = this.box;
    if (!b) return true;
    const [dx, dy, c, s] = [x - b.x, y - b.y, Math.cos(b.yaw), Math.sin(b.yaw)];
    return Math.abs(dx * c + dy * s) <= b.half[0] && Math.abs(dy * c - dx * s) <= b.half[1] && z >= b.z[0] && z <= b.z[1];
  }

  axis(k) {
    const { yaw } = this.box;
    return [new THREE.Vector3(Math.cos(yaw), Math.sin(yaw), 0), new THREE.Vector3(-Math.sin(yaw), Math.cos(yaw), 0),
      new THREE.Vector3(0, 0, 1)][k];
  }

  update() {
    const b = this.box;
    const middle = new THREE.Vector3(b.x, b.y, (b.z[0] + b.z[1]) / 2);
    const half = [b.half[0], b.half[1], (b.z[1] - b.z[0]) / 2];
    this.lines.matrix.copy(boxMatrix({ center: middle.toArray(), size: half.map((v) => 2 * v), yaw: b.yaw }));
    for (const { axis, sign, mesh } of this.handles) mesh.position.copy(middle).addScaledVector(this.axis(axis), sign * half[axis]);
    this.onChange(b);
  }

  // per frame: handles of constant size on screen
  place(camera, height) {
    if (!this.on) return;
    const perPx = 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2) / (height || 1);
    for (const handle of this.handles) {
      handle.mesh.scale.setScalar(7 * perPx * Math.max(0.05, handle.mesh.position.distanceTo(camera.position)));
      handle.mesh.material.color.set(this.drag?.handle === handle ? CUT_COLOR : HANDLE_COLOR);
    }
  }

  // The handle within radius px of (x, y) in the canvas
  handleAt(camera, x, y, width, height, radius) {
    if (!this.on) return null;
    let best = null;
    for (const handle of this.handles) {
      const at = handle.mesh.position.clone().project(camera);
      if (at.z > 1) continue;
      const d = Math.hypot((at.x * 0.5 + 0.5) * width - x, (0.5 - at.y * 0.5) * height - y);
      if (d <= radius && (!best || d < best.d)) best = { handle, d };
    }
    return best?.handle || null;
  }

  // Where on the handle's axis the mouse points: the point of the axis closest to its ray
  along(handle, ray) {
    const direction = this.axis(handle.axis);
    const b = this.box;
    const from = new THREE.Vector3(b.x, b.y, (b.z[0] + b.z[1]) / 2).sub(ray.origin);
    const across = direction.dot(ray.direction);
    const bottom = 1 - across * across;
    if (bottom < 0.02) return null; // looking along the axis: no way to tell
    return (ray.direction.dot(from) * across - direction.dot(from)) / bottom;
  }

  startDrag(handle, ray) {
    const at = this.along(handle, ray);
    if (at == null) return false;
    const b = this.box;
    this.drag = { handle, origin: { ...b, half: [...b.half], z: [...b.z] }, at };
    return true;
  }

  moveDrag(ray) {
    const { handle: { axis, sign }, origin, at, handle } = this.drag;
    const b = this.box;
    // measured from the box as it was: its middle moves along while dragging
    Object.assign(b, { ...origin, half: [...origin.half], z: [...origin.z] });
    const now = this.along(handle, ray);
    if (now == null) return;
    if (axis === 2) {
      const k = sign < 0 ? 0 : 1;
      b.z[k] += now - at;
      if (b.z[1] - b.z[0] < MIN_CUT) b.z[k] = b.z[1 - k] + sign * MIN_CUT;
    } else {
      const grow = Math.max(sign * (now - at), MIN_CUT - 2 * origin.half[axis]);
      const direction = this.axis(axis);
      b.half[axis] = origin.half[axis] + grow / 2;
      b.x = origin.x + direction.x * sign * grow / 2;
      b.y = origin.y + direction.y * sign * grow / 2;
    }
    this.update();
  }

  endDrag() { this.drag = null; }
}

// ------------------------------------------------------------------------------ robot

// The robot during the build-up: a small body and what its camera sees
export function robotMarker() {
  const group = new THREE.Group();
  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.13, 0.13, 0.1, 28),
    new THREE.MeshBasicMaterial({ color: 0x4d8bf5, depthTest: false, transparent: true, opacity: 0.9 }));
  body.rotation.x = Math.PI / 2;
  body.position.z = -0.05;
  const [d, w, h] = [0.9, 0.62, 0.36]; // the camera sees about 69 x 42 degrees
  const corners = [[d, w, h], [d, -w, h], [d, -w, -h], [d, w, -h]].map((c) => new THREE.Vector3(...c));
  const rays = [];
  corners.forEach((c, i) => rays.push(new THREE.Vector3(), c, c, corners[(i + 1) % 4]));
  const cone = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(rays),
    new THREE.LineBasicMaterial({ color: 0x9cc2ff, depthTest: false, transparent: true, opacity: 0.8 }));
  group.add(body, cone);
  group.renderOrder = 13;
  group.visible = false;
  // direction: where the camera looks
  group.point = (position, direction) => {
    group.position.copy(position);
    const yaw = Math.atan2(direction.y, direction.x);
    cone.rotation.set(0, -Math.asin(THREE.MathUtils.clamp(direction.z, -1, 1)), 0);
    group.rotation.set(0, 0, yaw);
  };
  return group;
}

// ------------------------------------------------------------------------------ floor plan

// Draws the model from above as a plan: floor in its colours, walls with their lengths, objects
// with names and sizes, a scale. Returns the canvas.
export function floorPlan({ name, cloud, scene, path }) {
  const yaw = scene?.yaw || 0;
  const [cos, sin] = [Math.cos(yaw), Math.sin(yaw)];
  const turn = (x, y) => [x * cos + y * sin, y * cos - x * sin]; // walls run straight on the paper
  const p = cloud.positions;
  const floorZ = scene?.floor?.z || 0;
  const xs = [];
  const ys = [];
  const step = Math.max(1, Math.floor(cloud.count / 40000));
  for (let i = 0; i < cloud.count; i += step) {
    if (p[3 * i + 2] - floorZ > 1.8) continue;
    const [x, y] = turn(p[3 * i], p[3 * i + 1]);
    xs.push(x);
    ys.push(y);
  }
  if (!xs.length) return null;
  xs.sort((a, b) => a - b);
  ys.sort((a, b) => a - b);
  const range = (v) => [v[Math.floor(v.length * 0.003)] - 0.3, v[Math.ceil(v.length * 0.997) - 1] + 0.3];
  const [[x0, x1], [y0, y1]] = [range(xs), range(ys)];
  const px = Math.min(2000 / (x1 - x0), 1500 / (y1 - y0), 340); // pixels per metre
  // texts for reading the whole plan on a screen, where it is about 750 pixels high
  const k = Math.max(1.2, ((y1 - y0) * px + 200) / 850);
  const [left, top, bottom] = [40, 80 * k, 70 * k];
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(760 * k, Math.round((x1 - x0) * px) + 2 * left);
  canvas.height = Math.round((y1 - y0) * px) + top + bottom;
  const offset = (canvas.width - (x1 - x0) * px) / 2;
  const at = (x, y) => {
    const [a, b] = turn(x, y);
    return [offset + (a - x0) * px, top + (y1 - b) * px];
  };
  const g = canvas.getContext('2d');
  g.fillStyle = '#fff';
  g.fillRect(0, 0, canvas.width, canvas.height);
  // the dots: floor pale in its colours, everything standing on it as grey
  const dot = Math.max(1.5, 0.024 * px);
  for (const standing of [false, true]) {
    for (let i = 0; i < cloud.count; i++) {
      const z = p[3 * i + 2] - floorZ;
      const segment = cloud.segments ? cloud.segments[i] : z < 0.05 ? PARTS.floor : PARTS.other;
      if (segment === PARTS.ceiling || z > 1.8 || (segment !== PARTS.floor) !== standing) continue;
      const [x, y] = at(p[3 * i], p[3 * i + 1]);
      if (standing) {
        g.fillStyle = segment >= FIRST_OBJECT ? css(segmentColor(segment), 0.35) : 'rgba(70, 78, 90, 0.18)';
      } else {
        const c = [0, 1, 2].map((k) => Math.round(150 + 0.41 * cloud.colors[3 * i + k]));
        g.fillStyle = css(c);
      }
      g.fillRect(x - dot / 2, y - dot / 2, dot, dot);
    }
  }
  g.lineCap = 'round';
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  const font = (size, weight = 500) => { g.font = `${weight} ${Math.round(size * k)}px Inter, system-ui, sans-serif`; };
  const text = (value, x, y, color = '#1b1f24') => { // readable on anything
    g.lineWidth = 4 * k;
    g.lineJoin = 'round';
    g.strokeStyle = 'rgba(255, 255, 255, .9)';
    g.strokeText(value, x, y);
    g.fillStyle = color;
    g.fillText(value, x, y);
  };
  if (path?.length > 1) {
    g.strokeStyle = 'rgba(37, 99, 235, .55)';
    g.lineWidth = 2;
    g.setLineDash([6, 6]);
    g.beginPath();
    for (const { pos } of path) g.lineTo(...at(pos.x, pos.y));
    g.stroke();
    g.setLineDash([]);
  }
  for (const wall of scene?.walls || []) {
    const [a, b] = [at(...wall.from), at(...wall.to)];
    g.strokeStyle = '#1b1f24';
    g.lineWidth = Math.max(4, 0.06 * px);
    g.beginPath();
    g.moveTo(...a);
    g.lineTo(...b);
    g.stroke();
  }
  for (const object of scene?.objects || []) {
    const [w, d] = object.size;
    const [c, s] = [Math.cos(object.yaw), Math.sin(object.yaw)];
    const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([i, j]) => at(
      object.center[0] + i * w / 2 * c - j * d / 2 * s, object.center[1] + i * w / 2 * s + j * d / 2 * c));
    const rgb = segmentColor(object.segment).map((v) => Math.round(v * 0.7));
    g.beginPath();
    corners.forEach((corner) => g.lineTo(...corner));
    g.closePath();
    g.fillStyle = css(rgb, 0.12);
    g.fill();
    g.strokeStyle = css(rgb);
    g.lineWidth = 2;
    g.stroke();
  }
  // texts last, the big things first; one that would cover another is left out
  const taken = [];
  const place = (lines, x, y) => {
    const w = Math.max(...lines.map(([value, size, weight]) => { font(size, weight); return g.measureText(value).width; })) + 6;
    const h = lines.length * 17 * k;
    if (taken.some((t) => Math.abs(t.x - x) < (t.w + w) / 2 && Math.abs(t.y - y) < (t.h + h) / 2)) return;
    taken.push({ x, y, w, h });
    lines.forEach(([value, size, weight, color], row) => {
      font(size, weight);
      text(value, x, y + (row - (lines.length - 1) / 2) * 17 * k, color);
    });
  };
  for (const object of [...(scene?.objects || [])].sort((a, b) => b.size[0] * b.size[1] - a.size[0] * a.size[1])) {
    const [a, b] = [Math.max(...object.size.slice(0, 2)), Math.min(...object.size.slice(0, 2))];
    const lines = [[object.name, 14, 650, '#1b1f24']];
    if (a > 0.5) lines.push([`${a.toFixed(2)} × ${b.toFixed(2)} m`, 12, 500, '#4b5563']);
    place(lines, ...at(object.center[0], object.center[1]));
  }
  for (const wall of scene?.walls || []) {
    const [a, b] = [at(...wall.from), at(...wall.to)];
    const length = Math.hypot(wall.to[0] - wall.from[0], wall.to[1] - wall.from[1]);
    if (length < 0.6) continue;
    // beside the wall, on the side away from the middle of the plan
    const [mx, my] = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    let [nx, ny] = [-(b[1] - a[1]), b[0] - a[0]];
    const long = Math.hypot(nx, ny) || 1;
    if (nx * (mx - canvas.width / 2) + ny * (my - canvas.height / 2) < 0) [nx, ny] = [-nx, -ny];
    place([[metres(length), 13, 600, '#1d4ed8']], mx + nx / long * 26 * k, my + ny / long * 16 * k);
  }
  g.textAlign = 'left';
  g.fillStyle = '#1b1f24';
  font(22, 700);
  g.fillText(name, left, 32 * k);
  font(13);
  g.fillStyle = '#4b5563';
  const facts = [`${(x1 - x0 - 0.6).toFixed(1)} × ${(y1 - y0 - 0.6).toFixed(1)} m`];
  if (scene?.floor?.area) facts.push(`${scene.floor.area.toFixed(1)} m² of floor scanned`);
  if (scene?.ceiling) facts.push(`ceiling at ${(scene.ceiling.z - floorZ).toFixed(2)} m`);
  if (scene?.objects?.length) facts.push(`${scene.objects.length} objects`);
  g.fillText(facts.join('  ·  '), left, 58 * k);
  // scale: 1 m in black and white
  const y = canvas.height - 34 * k;
  for (let part = 0; part < 4; part++) {
    g.fillStyle = part % 2 ? '#fff' : '#1b1f24';
    g.fillRect(left + part * px / 4, y, px / 4, 8);
  }
  g.strokeStyle = '#1b1f24';
  g.lineWidth = 1;
  g.strokeRect(left, y, px, 8);
  g.fillStyle = '#1b1f24';
  g.fillText('1 m', left + px + 10, y + 4);
  g.textAlign = 'right';
  g.fillStyle = '#6b7280';
  g.fillText('Parts the robot did not see are missing', canvas.width - left, y + 4);
  return canvas;
}
