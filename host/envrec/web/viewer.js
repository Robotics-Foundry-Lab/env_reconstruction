// The 3D view: dots, camera paths and object boxes. The dots and boxes are drawn by the same code as
// in the robot's 3D Scans tab: scans/ holds copies of points.js and insight.js of feature_manager.

import * as THREE from 'three';
import { ObjectModels } from './scans/furniture.js';
import { ObjectBoxes } from './scans/insight.js';
import { roomControls } from './scans/orbit.js';
import { EdlPass, FIRST_OBJECT, PARTS, PointCloud, parsePly, parseSegments, shuffle } from './scans/points.js';

const BACKGROUND = 0x0d1014;
export const PATH_COLORS = { smooth: '#4d8bf5', live: '#ff9f43', odom: '#8a94a3' };

export class Viewer {
  constructor(root, labels) {
    this.root = root;
    this.labels = labels;
    this.renderer = new THREE.WebGLRenderer({ antialias: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    root.append(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(BACKGROUND);
    this.overlay = new THREE.Scene(); // drawn on top, without depth test
    this.camera = new THREE.PerspectiveCamera(65, 1, 0.02, 500);
    this.camera.up.set(0, 0, 1);
    this.edl = new EdlPass(this.renderer);
    this.edl.background = BACKGROUND;
    this.grid = new THREE.GridHelper(40, 40, 0x3a414c, 0x22272f);
    this.grid.rotation.x = Math.PI / 2;
    this.scene.add(this.grid);
    this.boxes = new ObjectBoxes(this.overlay, labels);
    this.models = new ObjectModels(this.scene);
    this.renderer.localClippingEnabled = true;
    this.orbit = roomControls(this.camera, this.renderer.domElement);
    this.orbit.addEventListener('start', () => { this.flight = null; });
    this.cloud = null;
    this.match = null;          // merged recordings, a colour for each
    this.lines = {};
    this.shown = { cloud: true, boxes: false, models: false, paths: {} };
    this.kept = () => true;     // which objects the confidence slider leaves
    this.onPick = null;
    this.listen();
    new ResizeObserver(() => this.resize()).observe(root);
    this.resize();
    this.resetView();
    this.last = performance.now();
    this.renderer.setAnimationLoop((now) => this.frame(now));
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.root;
    if (!w || !h) return;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  // Clicks (not drags): select the object under the mouse; double-click: orbit around that point
  listen() {
    const dom = this.renderer.domElement;
    const at = (e) => {
      const rect = dom.getBoundingClientRect();
      return [this.camera, e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height];
    };
    let down = null;
    dom.addEventListener('pointerdown', (e) => { down = e.button === 0 ? [e.clientX, e.clientY] : null; });
    dom.addEventListener('pointerup', (e) => {
      const click = down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 5;
      down = null;
      if (!click) return;
      if (this.models.group.visible) this.onPick?.(this.models.hit(...at(e))?.object?.segment ?? null);
      if (!this.cloud?.object.visible) return;
      const i = this.cloud.pickIndex(...at(e));
      const segment = i >= 0 ? this.cloud.segments?.[i] : 0;
      this.onPick?.(segment >= FIRST_OBJECT ? segment : null);
    });
    dom.addEventListener('dblclick', (e) => {
      const p = this.models.group.visible ? this.models.hit(...at(e))?.point : this.dots?.object.visible && this.dots.pick(...at(e));
      if (p) this.orbit.target.copy(p);
    });
  }

  // bytes of cloud.ply and, if analysed, points.bin
  setCloud(bytes, segments) {
    if (this.cloud) {
      this.scene.remove(this.cloud.object);
      this.cloud.dispose();
      this.cloud = null;
    }
    if (!bytes) return;
    const data = parsePly(bytes);
    if (!data.count) throw new Error('The point cloud is empty');
    Object.assign(data, segments && parseSegments(segments, data.count));
    shuffle(data);
    this.found = data.segments?.slice(); // as the analysis found them, for restoring deleted objects
    this.cloud = new PointCloud(data);
    this.scene.add(this.cloud.object);
  }

  // kind: 'match' (the scans on top of each other) or 'preview' (the rough dots)
  setOther(kind, bytes) {
    if (this[kind]) {
      this.scene.remove(this[kind].object);
      this[kind].dispose();
      this[kind] = null;
    }
    if (!bytes) return;
    const data = parsePly(bytes);
    shuffle(data);
    this[kind] = new PointCloud(data);
    this.scene.add(this[kind].object);
  }

  // The dots to show now
  get dots() { return this.shown.other ? this[this.shown.other] : this.cloud; }

  // The dots of deleted objects are "other" again, as they will be on the robot
  setDeleted(deleted) {
    if (!this.found) return;
    const gone = new Set(deleted);
    const { segments } = this.cloud;
    for (let i = 0; i < segments.length; i++) segments[i] = gone.has(this.found[i]) ? PARTS.other : this.found[i];
    this.cloud.object.geometry.attributes.segment.needsUpdate = true;
  }

  // scene: scene.json, eyes: where the camera was
  setObjects(objects, scene = null, eyes = []) {
    this.boxes.set(objects);
    this.models.set(objects, this.cloud, scene, eyes);
    for (const { label, object } of this.boxes.items) label.addEventListener('click', () => this.onPick?.(object.segment));
  }

  select(segment) {
    this.boxes.select(segment);
    this.models.select(segment);
    if (this.cloud) this.cloud.selected = segment;
  }

  // {smooth, live, odom}: lists of [x, y, z]
  setPaths(paths) {
    for (const line of Object.values(this.lines)) {
      this.overlay.remove(line);
      line.geometry.dispose();
      line.material.dispose();
    }
    this.lines = {};
    for (const kind of paths ? ['odom', 'live', 'smooth'] : []) {
      const geometry = new THREE.BufferGeometry().setFromPoints(paths[kind].map((p) => new THREE.Vector3(...p)));
      const segments = []; // merged recordings: no line from the end of one to the start of the next
      const ends = new Set();
      (paths.parts || []).reduce((end, n) => { ends.add(end + n - 1); return end + n; }, 0);
      for (let i = 0; i + 1 < paths[kind].length; i++) if (!ends.has(i)) segments.push(i, i + 1);
      geometry.setIndex(segments);
      const line = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color: PATH_COLORS[kind], depthTest: false, transparent: true }));
      line.renderOrder = 10;
      this.lines[kind] = line;
      this.overlay.add(line);
    }
  }

  setHeights(lo, hi) { for (const c of [this.cloud, this.match, this.preview]) c?.setRamp(lo, hi); }

  bounds() {
    if (this.dots && this.shown.cloud) return this.dots.box.clone();
    const box = new THREE.Box3();
    for (const line of Object.values(this.lines)) box.expandByObject(line);
    return box.isEmpty() ? new THREE.Box3(new THREE.Vector3(-2, -2, 0), new THREE.Vector3(2, 2, 1)) : box;
  }

  resetView(top = false) {
    const box = this.bounds();
    const middle = box.getCenter(new THREE.Vector3());
    const r = Math.max(1, box.getSize(new THREE.Vector3()).length() / 2);
    this.flight = null;
    this.orbit.target.copy(middle);
    this.camera.position.copy(middle).add(top ? new THREE.Vector3(0, -0.001, 1.6 * r) : new THREE.Vector3(-0.8 * r, -0.8 * r, 0.9 * r));
    this.orbit.update();
  }

  // Towards an object, from the side the camera is on now
  lookAt(object) {
    const look = new THREE.Vector3(...object.center);
    const away = this.camera.position.clone().sub(look).setZ(0);
    if (away.lengthSq() < 0.01) away.set(-1, -1, 0);
    const distance = Math.max(1.2, 1.7 * Math.hypot(...object.size));
    const to = look.clone().addScaledVector(away.normalize(), distance * 0.8).add(new THREE.Vector3(0, 0, distance * 0.6));
    this.flight = { from: this.camera.position.clone(), to, lookFrom: this.orbit.target.clone(), look, t: 0 };
  }

  frame(now) {
    const dt = Math.min(0.1, (now - this.last) / 1000);
    this.last = now;
    const { clientWidth: w, clientHeight: h } = this.root;
    if (!w || !h) return; // the photos are shown instead
    if (this.flight) {
      const f = this.flight;
      f.t = Math.min(1, f.t + dt / 0.7);
      const k = f.t * f.t * (3 - 2 * f.t);
      this.camera.position.lerpVectors(f.from, f.to, k);
      this.orbit.target.lerpVectors(f.lookFrom, f.look, k);
      if (f.t >= 1) this.flight = null;
    }
    this.orbit.update();
    for (const [kind, line] of Object.entries(this.lines)) line.visible = Boolean(this.shown.paths[kind]);
    const r = this.renderer;
    const cloud = this.shown.cloud && this.dots;
    for (const c of [this.cloud, this.match, this.preview]) if (c) c.object.visible = c === cloud;
    const models = !cloud && this.shown.models && !this.shown.other;
    this.models.group.visible = models;
    if (models) this.models.place({ kept: this.kept, appeared: () => true, inside: () => true });
    this.grid.visible = !cloud && !(models && this.models.hasFloor);
    if (cloud) {
      cloud.updateScale(this.camera, r.getDrawingBufferSize(new THREE.Vector2()).y, r.getPixelRatio());
      this.edl.dotSize = cloud.size;
      this.edl.render(this.scene, this.camera);
    } else {
      r.render(this.scene, this.camera);
    }
    this.labels.hidden = !this.shown.boxes;
    this.boxes.group.visible = this.shown.boxes;
    if (this.shown.boxes) {
      this.boxes.place(this.camera, w, h, { shown: true, kept: this.kept, appeared: () => true, inside: () => true });
    }
    r.autoClear = false;
    r.render(this.overlay, this.camera);
    r.autoClear = true;
  }
}
