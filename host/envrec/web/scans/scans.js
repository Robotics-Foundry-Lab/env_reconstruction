// 3D Scans tab: lists the models built on a PC (env_reconstruction/host) from the recordings of
// Environment Recording, and shows a model to orbit around or fly through.
// Models are point clouds (NVBLOX dots, cloud.ply, see points.js). They are drawn with three.js r180,
// scoped to this folder in the import map of index.html; the 3D Map tab keeps its own three.js.
//
// Models are in the robot's map frame (x forward, y left, z up, metres), like the 3D Map tab.

import * as THREE from 'three';
import { ObjectModels } from './furniture.js';
import { CutBox, ObjectBoxes, css, groupObjects, photoCrop, photoFrame, robotMarker, sizeText } from './insight.js';
import { roomControls } from './orbit.js';
import { drawPlan, outline } from './plan.js';
import { EdlPass, PointCloud, parsePly, parseSegments, segmentColor, shuffle } from './points.js';

const SETTINGS_KEY = 'feature-manager.scans';
const POLL_MS = 5000;
// m/s when flying (W A S D, Shift: 4x) and replaying the camera path: slider range, logarithmic
const SPEEDS = [0.05, 5];
const TIMELINE_STEPS = 1000;
const TURN_AS_METRES = 0.3; // replay: turning by 1 rad takes as long as driving this far
const LOOK_SPEED = 0.0035;  // rad per pixel
const UP = new THREE.Vector3(0, 0, 1);
const BACKGROUND = 0x0d1014;
const MEASURE_COLOR = 0xffc94d;
// a press that moves less than this is a click, not a drag; a finger is never quite still
const CLICK_PX = { mouse: 5, touch: 12 };
const LONG_PRESS_MS = 500;
const CLOSE_PX = 14;        // area: a click this close to the first corner closes the polygon
const GRAB_PX = { mouse: 12, touch: 24 }; // a press this close to a corner grabs it
const EDGE_PX = { mouse: 8, touch: 18 };  // and this close to an edge of a closed polygon, the edge
const FLAT_WARN = 0.05;     // area: corners further off their common plane than this (m) are noted
const DEFAULTS = {
  boxes: true, sure: 0, list: true, mode: 'orbit', cut: null, below: null, path: true, real: false, dock: true, color: 'photo', show: 'dots', boxDots: true, size: 1.5, shading: 1, detail: 1, speed: 0.5,
};

function loadSettings() {
  try { return JSON.parse(localStorage.getItem(SETTINGS_KEY)) || {}; } catch { return {}; }
}

function formatBytes(n) {
  if (n == null) return '–';
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)} GB`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(n >= 1e8 ? 0 : 1)} MB`;
  return `${Math.max(1, Math.round(n / 1e3))} kB`;
}

function formatDuration(s) {
  if (s == null) return '';
  const m = Math.floor(s / 60);
  return m ? `${m} min ${Math.round(s % 60)} s` : `${Math.round(s)} s`;
}

function formatDate(value) {
  if (!value) return '';
  const d = typeof value === 'number' ? new Date(value * 1000) : new Date(value);
  return Number.isNaN(d.getTime()) ? String(value) : d.toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' });
}

const pointer = (e) => (e.pointerType === 'touch' ? 'touch' : 'mouse');
const TOUCH = window.matchMedia('(pointer: coarse)');
// Small screens get short texts; the same condition as in style.css (.wide, .narrow)
const PHONE = window.matchMedia('(max-width: 640px), (pointer: coarse) and (max-height: 500px)');

function formatMetres(m) {
  return Math.abs(m) < 1 ? `${Math.round(m * 100)} cm` : `${m.toFixed(2)} m`;
}

function formatArea(a) {
  return `${a.toFixed(a < 10 ? 2 : 1)}\u00a0m²`; // no line break before the unit
}

function pathLength(points) {
  return points.slice(1).reduce((sum, p, i) => sum + p.distanceTo(points[i]), 0);
}

// Area of a closed polygon in 3D: the vector area (Newell) gives the area in the polygon's own
// plane, whatever its tilt; the floor plan is the same polygon projected onto z = const.
function polygonFacts(points) {
  const n = new THREE.Vector3();
  const cross = new THREE.Vector3();
  let floor = 0;
  let perimeter = 0;
  const centroid = new THREE.Vector3();
  points.forEach((a, i) => {
    const b = points[(i + 1) % points.length];
    n.add(cross.crossVectors(a, b));
    floor += a.x * b.y - b.x * a.y;
    perimeter += a.distanceTo(b);
    centroid.add(a);
  });
  centroid.divideScalar(points.length);
  const area = n.length() / 2;
  const normal = area > 1e-9 ? n.clone().normalize() : new THREE.Vector3(0, 0, 1);
  // how far the corners are off the plane through their centroid
  const offPlane = Math.max(...points.map((p) => Math.abs(p.clone().sub(centroid).dot(normal))));
  return { area, floor: Math.abs(floor) / 2, perimeter, centroid, normal, offPlane };
}

// Triangles for the fill: the polygon laid flat in its own plane, then triangulated (also concave)
function polygonGeometry(points, normal) {
  const u = new THREE.Vector3(1, 0, 0);
  if (Math.abs(normal.dot(u)) > 0.9) u.set(0, 1, 0);
  u.sub(normal.clone().multiplyScalar(normal.dot(u))).normalize();
  const v = new THREE.Vector3().crossVectors(normal, u);
  const flat = points.map((p) => new THREE.Vector2(p.dot(u), p.dot(v)));
  const triangles = THREE.ShapeUtils.triangulateShape(flat, []);
  const geometry = new THREE.BufferGeometry().setFromPoints(points);
  geometry.setIndex(triangles.flat());
  return geometry;
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

async function api(path, init) {
  const res = await fetch(path, init);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch { /* not JSON */ }
    throw new Error(detail);
  }
  return res;
}

// Some browsers/drivers only give a context with conservative settings. No MSAA: the shading pass draws into
// its own target.
function createRenderer() {
  for (const options of [{ antialias: false }, { antialias: false, powerPreference: 'low-power' }]) {
    try {
      return new THREE.WebGLRenderer(options);
    } catch (err) {
      console.warn('WebGL context failed with', options, err);
    }
  }
  const error = new Error('This browser does not allow WebGL (3D graphics).');
  error.code = 'webgl';
  throw error;
}

// ------------------------------------------------------------------------------ fly controls

// First-person flying with z up: drag to look, WASD / arrows to move, Q/E (or C/Space) down/up,
// Shift for 4x speed, wheel changes the speed. Touch: one finger looks, two fingers move
// (drag up/down = forward/back, left/right = sideways, pinch = up/down).
class FlyControls {
  constructor(camera, dom) {
    this.camera = camera;
    this.dom = dom;
    this.enabled = false;
    this.speed = 0.8; // m/s
    this.keys = new Set();
    this.pointers = new Map();
    this.yaw = 0;
    this.pitch = 0;
    this.onUserInput = null;
    this.moveTouch = new THREE.Vector3(); // from two-finger gestures, consumed per frame

    this.onKeyDown = (e) => {
      if (!this.enabled || e.target.closest('input, textarea, select')) return;
      const k = e.code;
      if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE', 'KeyC', 'Space', 'ArrowUp', 'ArrowDown',
        'ArrowLeft', 'ArrowRight', 'ShiftLeft', 'ShiftRight', 'PageUp', 'PageDown'].includes(k)) {
        this.keys.add(k);
        e.preventDefault();
        this.userInput();
      }
    };
    this.onKeyUp = (e) => this.keys.delete(e.code);
    this.onBlur = () => this.keys.clear();
    this.onPointerDown = (e) => {
      if (!this.enabled) return;
      this.dom.setPointerCapture(e.pointerId);
      this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      this.userInput();
    };
    this.onPointerMove = (e) => {
      if (!this.enabled || !this.pointers.has(e.pointerId)) return;
      const prev = this.pointers.get(e.pointerId);
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      if (this.pointers.size === 1) {
        this.yaw -= dx * LOOK_SPEED;
        this.pitch = THREE.MathUtils.clamp(this.pitch - dy * LOOK_SPEED, -1.5, 1.5);
      } else if (this.pointers.size === 2) {
        const [a, b] = [...this.pointers.values()];
        const before = Math.hypot(a.x - b.x, a.y - b.y);
        prev.x = e.clientX; prev.y = e.clientY;
        const [c, d] = [...this.pointers.values()];
        const after = Math.hypot(c.x - d.x, c.y - d.y);
        // half per finger: both fingers report the same drag
        this.moveTouch.x += -dy * 0.004 * this.speed;
        this.moveTouch.y += -dx * 0.004 * this.speed;
        this.moveTouch.z += (after - before) * 0.003 * this.speed;
        return;
      }
      prev.x = e.clientX; prev.y = e.clientY;
    };
    this.onPointerUp = (e) => this.pointers.delete(e.pointerId);
    this.onWheel = (e) => {
      if (!this.enabled) return;
      e.preventDefault();
      this.speed = THREE.MathUtils.clamp(this.speed * (e.deltaY > 0 ? 0.85 : 1.18), ...SPEEDS);
      this.onSpeed?.(this.speed);
    };
    window.addEventListener('keydown', this.onKeyDown);
    window.addEventListener('keyup', this.onKeyUp);
    window.addEventListener('blur', this.onBlur);
    dom.addEventListener('pointerdown', this.onPointerDown);
    dom.addEventListener('pointermove', this.onPointerMove);
    dom.addEventListener('pointerup', this.onPointerUp);
    dom.addEventListener('pointercancel', this.onPointerUp);
    dom.addEventListener('wheel', this.onWheel, { passive: false });
  }

  userInput() { this.onUserInput?.(); }

  // Take over the camera's current view direction
  syncFromCamera() {
    const dir = new THREE.Vector3();
    this.camera.getWorldDirection(dir);
    this.yaw = Math.atan2(dir.y, dir.x);
    this.pitch = Math.asin(THREE.MathUtils.clamp(dir.z, -1, 1));
  }

  direction(out = new THREE.Vector3()) {
    return out.set(Math.cos(this.pitch) * Math.cos(this.yaw), Math.cos(this.pitch) * Math.sin(this.yaw), Math.sin(this.pitch));
  }

  update(dt) {
    if (!this.enabled) return;
    const k = this.keys;
    const fwd = this.direction();
    const flat = new THREE.Vector3(Math.cos(this.yaw), Math.sin(this.yaw), 0);
    const left = new THREE.Vector3(-flat.y, flat.x, 0);
    const v = new THREE.Vector3();
    if (k.has('KeyW') || k.has('ArrowUp')) v.add(fwd);
    if (k.has('KeyS') || k.has('ArrowDown')) v.sub(fwd);
    if (k.has('KeyA') || k.has('ArrowLeft')) v.add(left);
    if (k.has('KeyD') || k.has('ArrowRight')) v.sub(left);
    if (k.has('KeyE') || k.has('Space') || k.has('PageUp')) v.z += 1;
    if (k.has('KeyQ') || k.has('KeyC') || k.has('PageDown')) v.z -= 1;
    const boost = k.has('ShiftLeft') || k.has('ShiftRight') ? 4 : 1;
    if (v.lengthSq() > 0) v.normalize().multiplyScalar(this.speed * boost * dt);
    // two-finger gestures
    v.addScaledVector(flat, this.moveTouch.x).addScaledVector(left, this.moveTouch.y);
    v.z += this.moveTouch.z;
    this.moveTouch.set(0, 0, 0);
    this.camera.position.add(v);
    this.camera.lookAt(this.camera.position.clone().add(fwd));
  }
}

// ------------------------------------------------------------------------------ view

export class ScansView {
  constructor(root) {
    this.root = root;
    this.settings = { ...DEFAULTS, ...loadSettings() };
    this.data = { models: [] };
    this.running = false;
    this.model = null;      // {name, meta, info, object, cloud, scene (analysis of the PC) or null}
    this.selected = null;   // segment of the selected object
    this.loading = null;    // name being loaded
    this.tour = null;
    // while measuring: {kind: 'distance' | 'area', shapes, active}. A shape is {points: [Vector3],
    // closed}: one for a distance, any number of areas of which at most the last is still open
    this.measure = null;
    this.waypoints = false; // checkbox of the distance tool: any number of points instead of two
    this.savedAreas = [];   // finished areas while the area tool is off
    this.labels = [];       // {el, at} per value shown on the model
  }

  saveSettings() {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(this.settings));
  }

  init() {
    const $ = (sel) => this.root.querySelector(sel);
    this.el = {
      canvas: $('.scans-canvas'), overlay: $('.scans-overlay'), overlayTitle: $('.scans-overlay strong'),
      overlayText: $('.scans-overlay p'), panel: $('.scans-panel'), panelToggle: $('.scans-panel .panel-toggle'),
      models: $('.scans-models'),
      message: $('.scans-message'), progress: $('.scans-progress'), progressText: $('.scans-progress span'),
      progressBar: $('.scans-progress i'), modes: this.root.querySelectorAll('.scans-mode button'),
      play: $('.scans-play'), build: $('.scans-build'), real: $('.scans-real'), realToggle: $('.scans-real-toggle'), cutBox: $('.scans-cutbox'), plan: $('.scans-plan-open'),
      planDialog: $('.scans-plan'), planSave: $('.scans-plan-save'), planView: $('.scans-plan-view'), planObjects: $('.scans-plan-objects'),
      showBoxes: $('.scans-show-boxes'),
      boxDots: $('.scans-box-dots'),
      sure: $('.scans-sure'), sureValue: $('.scans-sure-value'), photos: $('.scans-photos'), photoDialog: $('.scans-photo'),
      photoView: $('.scans-photo-view'), photoText: $('.scans-photo-text'), photoOutline: $('.scans-photo-outline'),
      photoBack: $('.scans-photo-back'), photoNext: $('.scans-photo-next'),
      objects: $('.scans-objects'), objectsHead: $('.scans-objects-head'), objectsBox: $('.scans-objects-box'), room: $('.scans-room'), timeline: $('.scans-timeline'), time: $('.scans-time'),
      timeValue: $('.scans-time-value'), reset: $('.scans-reset'), hint: $('.scans-hint'), cut: $('.scans-cut'),
      cutValue: $('.scans-cut-value'), showPath: $('.scans-show-path'), help: $('.scans-help'),
      title: $('.scans-title'), below: $('.scans-below'), belowValue: $('.scans-below-value'),
      size: $('.scans-size'), sizeValue: $('.scans-size-value'), shading: $('.scans-shading'),
      shadingValue: $('.scans-shading-value'), detail: $('.scans-detail'), detailValue: $('.scans-detail-value'),
      shows: this.root.querySelectorAll('.scans-show button'), colors: this.root.querySelectorAll('.scans-color button'), info: $('.scans-info'),
      top: $('.scans-top'), measure: $('.scans-measure'), area: $('.scans-area'), waypoints: $('.scans-waypoints'), clear: $('.scans-clear'), undo: $('.scans-undo'), remove: $('.scans-remove'), menu: $('.scans-menu'), shot: $('.scans-shot'),
      labels: $('.scans-measure-labels'), measureValue: $('.scans-measure-value'), measureHint: $('.scans-measure-hint'), legend: $('.scans-legend'),
      speed: $('.scans-speed-input'), speedValue: $('.scans-speed-value'),
      dock: $('.scans-dock'), dockToggle: $('.scans-dock-toggle'),
    };

    this.renderer = createRenderer();
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.el.canvas.append(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(BACKGROUND);
    // drawn on top, without depth test: camera path, measurements
    this.overlay = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(65, 1, 0.02, 500);
    this.camera.up.copy(UP);
    this.camera.position.set(-4, -4, 3);
    this.edl = new EdlPass(this.renderer);
    this.edl.background = BACKGROUND;

    this.grid = new THREE.GridHelper(40, 40, 0x3a414c, 0x22272f);
    this.grid.rotation.x = Math.PI / 2;
    this.grid.material.transparent = true;
    this.grid.material.opacity = 0.5;
    this.scene.add(this.grid);
    this.pathLine = null;

    this.boxes = new ObjectBoxes(this.overlay, $('.scans-object-labels'));
    this.models = new ObjectModels(this.scene); // example objects, instead of the dots
    this.renderer.localClippingEnabled = true;
    this.cutBox = new CutBox(this.overlay, (box) => this.model?.cloud.setBox(box));
    this.robot = robotMarker();
    this.overlay.add(this.robot);

    this.measureGroup = new THREE.Group();
    this.overlay.add(this.measureGroup);

    this.orbit = roomControls(this.camera, this.renderer.domElement);
    this.orbit.screenSpacePanning = false;
    this.orbit.addEventListener('start', () => this.leavePath());
    this.fly = new FlyControls(this.camera, this.renderer.domElement);
    this.fly.onUserInput = () => this.leavePath();
    this.fly.onSpeed = (speed) => this.setSpeed(speed);

    for (const btn of this.el.modes) btn.addEventListener('click', () => this.setMode(btn.dataset.mode));
    // Camera path replay: play / pause, and a timeline to move along the path by hand
    this.tourS = 0; // position on the path in m, kept when the replay is left
    this.el.play.addEventListener('click', () => (this.tour?.playing && !this.tour.build ? this.pauseTour() : this.playTour(false)));
    this.el.build.addEventListener('click', () => (this.tour?.playing && this.tour.build ? this.pauseTour() : this.playTour(true)));
    this.realPhotos = new Map();        // number on the path -> Image
    this.el.realToggle.addEventListener('click', () => this.toggleReal());
    Object.assign(this.el.time, { min: 0, max: TIMELINE_STEPS, step: 1, value: 0 });
    this.el.time.addEventListener('input', () => this.seekTour(Number(this.el.time.value) / TIMELINE_STEPS * this.pathLength));
    // One speed for flying and replaying: slider 0..100 maps logarithmically onto SPEEDS
    if (this.settings.tourSpeed && !loadSettings().speed) this.settings.speed = this.settings.tourSpeed;
    delete this.settings.tourSpeed;
    Object.assign(this.el.speed, { min: 0, max: 100, step: 1 });
    this.el.speed.addEventListener('input', () => this.setSpeed(this.sliderToSpeed(Number(this.el.speed.value))));
    this.setSpeed(this.settings.speed);
    // During the replay the wheel sets the speed instead of zooming (which would leave the
    // replay). Caught on the way down, before the controls on the canvas see it.
    this.el.canvas.addEventListener('wheel', (e) => {
      if (!this.tour || this.tour.build) return; // the build-up is watched from outside: zoom
      e.preventDefault();
      e.stopPropagation();
      this.setSpeed(this.settings.speed * (e.deltaY > 0 ? 0.85 : 1.18));
    }, { capture: true, passive: false });
    this.el.reset.addEventListener('click', () => this.resetView());
    this.el.panelToggle.addEventListener('click', () => this.setPanelOpen(this.el.panel.dataset.open !== 'true'));
    this.setPanelOpen(!window.matchMedia('(max-width: 640px)').matches);

    this.el.showPath.checked = this.settings.path;
    this.el.showPath.addEventListener('change', () => {
      this.settings.path = this.el.showPath.checked;
      this.saveSettings();
      if (this.pathLine) this.pathLine.visible = this.settings.path;
    });
    this.el.cut.addEventListener('input', () => this.applyCut());
    this.el.below.addEventListener('input', () => this.applyCut());
    for (const input of [this.el.cut, this.el.below, this.el.size, this.el.shading, this.el.detail]) {
      input.addEventListener('change', () => this.saveSettings());
    }
    Object.assign(this.el.size, { min: 0.5, max: 4, step: 0.1, value: this.settings.size });
    Object.assign(this.el.shading, { min: 0, max: 2, step: 0.1, value: this.settings.shading });
    Object.assign(this.el.detail, { min: 0.05, max: 1, step: 0.05, value: this.settings.detail });
    this.el.size.addEventListener('input', () => this.applyLook());
    this.el.shading.addEventListener('input', () => this.applyLook());
    this.el.detail.addEventListener('input', () => this.applyLook());
    for (const btn of this.el.colors) {
      btn.addEventListener('click', () => {
        this.settings.color = btn.dataset.color;
        this.saveSettings();
        this.applyLook();
      });
    }
    for (const btn of this.el.shows) {
      btn.addEventListener('click', () => {
        this.settings.show = btn.dataset.show;
        this.saveSettings();
        this.applyLook();
      });
    }
    if (!['photo', 'height', 'distance', 'parts'].includes(this.settings.color)) this.settings.color = 'photo';
    this.el.dockToggle.addEventListener('click', () => {
      this.settings.dock = !this.settings.dock;
      this.saveSettings();
      this.setDockOpen(this.settings.dock);
    });
    this.setDockOpen(this.settings.dock);
    this.el.top.addEventListener('click', () => this.topView());
    for (const [button, kind] of [[this.el.measure, 'distance'], [this.el.area, 'area']]) {
      button.addEventListener('click', () => (this.measure?.kind === kind ? this.stopMeasure() : this.startMeasure(kind)));
    }
    this.el.clear.addEventListener('click', () => this.resetMeasure());
    const waypoints = this.el.waypoints.querySelector('input');
    waypoints.checked = this.waypoints; // some browsers restore it on reload
    waypoints.addEventListener('change', () => {
      this.waypoints = waypoints.checked;
      this.updateMeasure();
    });
    this.el.undo.addEventListener('click', () => this.undoPoint());
    this.el.remove.addEventListener('click', () => this.deleteShape(this.measure.active));
    this.el.shot.addEventListener('click', () => { this.wantShot = true; });
    this.el.cutBox.addEventListener('click', () => this.toggleCutBox());
    this.el.plan.addEventListener('click', () => this.showPlan());
    this.el.planDialog.addEventListener('click', (e) => {
      if (e.target === this.plan) { // larger, around the clicked spot: to read it on a phone
        const view = this.el.planView;
        const before = this.plan.getBoundingClientRect();
        const [x, y] = [(e.clientX - before.left) / before.width, (e.clientY - before.top) / before.height];
        view.classList.toggle('scans-plan-zoomed');
        view.scrollTo(x * this.plan.clientWidth - view.clientWidth / 2, y * this.plan.clientHeight - view.clientHeight / 2);
      }
      if (e.target === this.el.planDialog || e.target.closest('.scans-plan-close')) this.el.planDialog.close();
    });
    this.el.planSave.addEventListener('click', () => this.savePlan());
    this.el.planObjects.addEventListener('change', () => this.drawPlan());
    this.el.showBoxes.checked = this.settings.boxes;
    this.el.showBoxes.addEventListener('change', () => {
      this.settings.boxes = this.el.showBoxes.checked;
      this.saveSettings();
    });
    this.el.boxDots.checked = this.settings.boxDots;
    this.el.boxDots.addEventListener('change', () => {
      this.settings.boxDots = this.el.boxDots.checked;
      this.saveSettings();
      this.applyLook();
    });
    this.el.objectsBox.open = this.settings.list;
    this.el.objectsBox.addEventListener('toggle', () => {
      this.settings.list = this.el.objectsBox.open;
      this.saveSettings();
    });
    this.el.sure.value = this.settings.sure;
    this.el.sure.addEventListener('input', () => {
      this.settings.sure = Number(this.el.sure.value);
      this.saveSettings();
      this.applySure();
    });
    this.el.photoDialog.addEventListener('click', (e) => {
      if (e.target === this.el.photoDialog || e.target.closest('.scans-photo-close')) this.el.photoDialog.close();
    });
    this.el.photoDialog.addEventListener('keydown', (e) => {
      const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
      if (step) this.showPhoto(this.photo + step);
    });
    this.el.photoBack.addEventListener('click', () => this.showPhoto(this.photo - 1));
    this.el.photoNext.addEventListener('click', () => this.showPhoto(this.photo + 1));
    this.el.photoOutline.addEventListener('change', () => { this.el.photoView.dataset.outline = String(this.el.photoOutline.checked); });
    this.listenForCutBox(); // before the others: its handles lie on top
    this.listenForClicks();
    this.listenForCorners();
    this.listenForMenu();

    const host = window.location.host || 'ROBOT:8080';
    for (const code of this.el.help.querySelectorAll('code[data-template]')) {
      code.textContent = code.dataset.template.replaceAll('{robot}', host);
    }

    this.setMode(this.settings.mode);
    this.applyLook();
    this.setLoaded(false);
    new ResizeObserver(() => this.resize()).observe(this.el.canvas);
    this.resize();
  }

  // Clicks (not drags) on the model: measure; double-click: look at / orbit around that point
  listenForClicks() {
    const dom = this.renderer.domElement;
    let down = null;
    dom.addEventListener('pointerdown', (e) => {
      down = e.isPrimary && e.button === 0 ? { x: e.clientX, y: e.clientY } : null;
    });
    dom.addEventListener('pointerup', (e) => {
      if (!down || !e.isPrimary) return;
      const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y);
      down = null;
      if (moved >= CLICK_PX[pointer(e)] || this.longPressed) return;
      if (this.measure) this.addMeasurePoint(this.pickAt(e), e);
      else if (this.model?.scene) this.selectObject(this.boxes.labelAt(e)?.segment ?? this.objectAt(e));
    });
    dom.addEventListener('pointermove', (e) => {
      // the cursor shows that a label can be clicked
      this.el.canvas.dataset.label = String(!e.buttons && !this.measure && !!this.boxes.labelAt(e));
    });
    dom.addEventListener('dblclick', (e) => {
      if (this.measure) {
        if (this.measure.kind === 'area') this.closePolygon();
        return;
      }
      const labelled = this.boxes.labelAt(e);
      if (labelled) {
        this.lookAtObject(labelled);
        return;
      }
      const p = this.pickAt(e);
      if (p) this.focusOn(p);
    });
    window.addEventListener('keydown', (e) => {
      if (!this.measure || !this.running || e.target.closest?.('input:not([type="checkbox"]), textarea, select')) return;
      if (!this.el.menu.hidden) {
        if (e.key === 'Escape') this.closeMenu();
        return; // the other keys belong to the menu
      }
      if (e.key === 'Delete') this.deleteShape(this.measure.active);
      // Esc removes the unfinished or selected shape; with none left it leaves the tool
      else if (e.key === 'Escape') this.measure.shapes.length ? this.deleteShape(this.measure.active) : this.stopMeasure();
      else if (this.measure.kind === 'area' && e.key === 'Enter') {
        e.preventDefault(); // the Area button may still have the focus: Enter would press it
        this.closePolygon();
      } else if (e.key === 'Backspace' && this.growingShape()) {
        e.preventDefault();
        this.undoPoint();
      }
    });
  }

  // The handles of the cutting box. Like the corners below they go before the camera controls.
  listenForCutBox() {
    const box = this.el.canvas;
    const dom = this.renderer.domElement;
    const ray = (e) => {
      const rect = dom.getBoundingClientRect();
      const caster = new THREE.Raycaster();
      caster.setFromCamera(new THREE.Vector2((e.clientX - rect.left) / rect.width * 2 - 1, 1 - (e.clientY - rect.top) / rect.height * 2), this.camera);
      return caster.ray;
    };
    const handleAt = (e) => {
      const rect = dom.getBoundingClientRect();
      return this.cutBox.handleAt(this.camera, e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height, GRAB_PX[pointer(e)]);
    };
    let id = null;
    box.addEventListener('pointerdown', (e) => {
      if (id != null) { // a second finger while dragging
        e.stopImmediatePropagation();
        return;
      }
      if (!e.isPrimary || e.button !== 0) return;
      const handle = handleAt(e);
      if (!handle || !this.cutBox.startDrag(handle, ray(e))) return;
      e.stopImmediatePropagation();
      id = e.pointerId;
      box.dataset.handle = 'drag';
    }, { capture: true });
    window.addEventListener('pointermove', (e) => {
      if (id == null) {
        if (this.cutBox.on && this.running && e.target === dom && !e.buttons && handleAt(e)) box.dataset.handle = 'over';
        else delete box.dataset.handle;
      } else if (e.pointerId === id && this.cutBox.drag) this.cutBox.moveDrag(ray(e));
    });
    const end = (e) => {
      if (e.pointerId !== id) return;
      id = null;
      this.cutBox.endDrag();
      delete box.dataset.handle;
    };
    window.addEventListener('pointerup', end);
    window.addEventListener('pointercancel', end);
  }

  // Corners of a measurement can be dragged over the model. Caught on the way down to the canvas,
  // so that the camera controls don't turn the view meanwhile.
  listenForCorners() {
    const box = this.el.canvas;
    const dom = this.renderer.domElement;
    // {m, shape, i, id, x, y: where it was pressed, dx, dy: from there to the corner, insert, moved, last}
    let drag = null;
    const alive = () => this.measure === drag.m && drag.m.shapes.includes(drag.shape);
    // pressed on an edge: once it moves (on an area also when let go) the edge gets a corner there
    const insert = () => {
      if (!drag.insert || !alive()) return;
      drag.shape.points.splice(drag.i, 0, drag.insert);
      drag.insert = null;
      this.updateMeasure();
    };
    const move = () => {
      if (!drag?.last) return;
      const { shape, i, last } = drag;
      drag.last = null;
      if (!alive()) return; // deleted with Esc meanwhile
      const p = this.pickAt({ clientX: last.x + drag.dx, clientY: last.y + drag.dy });
      if (!p) return; // no model there: the corner waits at its last place
      shape.points[i] = p;
      this.updateMeasure();
    };
    box.addEventListener('pointerdown', (e) => {
      if (drag) { // a second finger: leave the camera alone while a corner moves
        e.stopPropagation();
        return;
      }
      if (!this.measure || !e.isPrimary || e.button !== 0) return;
      const by = pointer(e);
      // while drawing, the edges of other areas don't get in the way
      const corner = this.cornerAt(e, GRAB_PX[by]) || (this.openShape() ? null : this.edgeAt(e, EDGE_PX[by]));
      if (!corner) return;
      e.stopPropagation();
      drag = {
        m: this.measure, shape: corner.shape, i: corner.i, insert: corner.insert, id: e.pointerId, x: e.clientX, y: e.clientY,
        dx: corner.x - e.clientX, dy: corner.y - e.clientY, moved: false, last: null,
      };
    }, { capture: true });
    window.addEventListener('pointermove', (e) => {
      if (!drag) {
        // the cursor shows what can be grabbed
        const free = this.measure && this.running && e.target === dom && !e.buttons;
        if (free && this.cornerAt(e, GRAB_PX.mouse)) box.dataset.corner = 'over';
        else if (free && !this.openShape() && this.edgeAt(e, EDGE_PX.mouse)) box.dataset.corner = 'edge';
        else delete box.dataset.corner;
        return;
      }
      if (e.pointerId !== drag.id) return;
      if (this.longPressed) return; // the menu is open
      if (!drag.moved && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < CLICK_PX[pointer(e)]) return;
      if (!drag.moved && !this.openShape() && alive()) this.measure.active = drag.shape;
      drag.moved = true;
      insert();
      box.dataset.corner = 'drag';
      // at most one search for the point under the mouse per drawn frame
      if (!drag.last) requestAnimationFrame(move);
      drag.last = { x: e.clientX, y: e.clientY };
    });
    const end = (e) => {
      if (!drag || e.pointerId !== drag.id) return;
      if (this.longPressed) {
        drag = null;
        return;
      }
      if (e.type === 'pointerup' && !this.isRoute()) insert();
      move();
      const { shape, i, moved } = drag;
      const there = alive();
      drag = null;
      delete box.dataset.corner;
      if (e.type !== 'pointerup' || moved || !there) return;
      // Only pressed, not moved: a click. On the shape being drawn as anywhere (its first corner
      // closes it); on another area it takes over that corner exactly, so areas can share corners;
      // with nothing being drawn it selects the area.
      // On a route with waypoints it adds the next point, as anywhere.
      const open = this.growingShape();
      if (open === shape) this.addMeasurePoint(this.pickAt(e), e);
      else if (open) this.addMeasurePoint(shape.points[i].clone(), e);
      else {
        this.measure.active = shape;
        this.updateMeasure();
      }
    };
    window.addEventListener('pointerup', end);
    window.addEventListener('pointercancel', end);
  }

  // Right-click (not right-drag, that pans) or a long press while measuring: delete a corner or area
  listenForMenu() {
    const dom = this.renderer.domElement;
    let down = null;
    let press = null; // a finger that rests: {x, y, timer}
    const endPress = () => {
      clearTimeout(press?.timer);
      press = null;
    };
    window.addEventListener('pointermove', (e) => {
      if (press && e.isPrimary && Math.hypot(e.clientX - press.x, e.clientY - press.y) >= CLICK_PX.touch) endPress();
    }, { capture: true });
    window.addEventListener('pointerup', endPress, { capture: true });
    window.addEventListener('pointercancel', endPress, { capture: true });
    dom.addEventListener('contextmenu', (e) => { if (this.measure) e.preventDefault(); });
    window.addEventListener('pointerdown', (e) => {
      endPress(); // also for a second finger: that is a gesture for the camera
      if (e.isPrimary) this.longPressed = false;
      if (e.pointerType === 'touch' && e.isPrimary && e.target === dom && this.el.menu.hidden && this.measure?.shapes.length) {
        const at = { clientX: e.clientX, clientY: e.clientY, pointerType: 'touch' };
        const held = { x: e.clientX, y: e.clientY };
        press = held;
        const open = () => {
          if (press !== held) return; // lifted or moved
          press = null;
          if (!this.measure?.shapes.length) return;
          this.longPressed = true; // lifting the finger is no tap then
          navigator.vibrate?.(15);
          this.openMenu(at);
        };
        // On a slow phone the finger may be up already with the event still waiting. Two frames
        // later it has arrived.
        held.timer = setTimeout(() => requestAnimationFrame(() => requestAnimationFrame(open)), LONG_PRESS_MS);
      }
      if (!this.el.menu.hidden && !this.el.menu.contains(e.target)) {
        this.closeMenu();
        if (e.target === dom && e.button === 0) e.stopPropagation(); // this click only closes the menu
      }
      down = e.target === dom && e.button === 2 ? { x: e.clientX, y: e.clientY } : null;
    }, { capture: true });
    window.addEventListener('pointerup', (e) => {
      if (!down || e.button !== 2) return;
      const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y);
      down = null;
      if (moved < CLICK_PX.mouse && this.measure?.shapes.length) this.openMenu(e);
    });
  }

  openMenu(e) {
    const m = this.measure;
    const area = m.kind === 'area';
    const items = [];
    const corner = this.cornerAt(e, GRAB_PX[pointer(e)]);
    const edge = corner ? null : this.edgeAt(e, EDGE_PX[pointer(e)]);
    const shape = (corner || edge)?.shape || this.areaAt(e) || (m.shapes.length === 1 ? m.shapes[0] : null);
    if (corner) items.push([area ? 'Delete corner' : 'Delete point', () => this.deleteCorner(corner.shape, corner.i)]);
    if (edge) {
      items.push([area ? 'Add corner here' : 'Add point here', () => {
        edge.shape.points.splice(edge.i, 0, edge.insert);
        this.updateMeasure();
      }]);
    }
    if (shape) {
      items.push([area ? 'Delete area' : 'Delete measurement', () => this.deleteShape(shape)]);
      if (!this.openShape() && m.active !== shape) { // show which one is meant
        m.active = shape;
        this.updateMeasure();
      }
    }
    if (m.shapes.length > 1) items.push(['Delete all areas', () => this.resetMeasure()]);
    this.el.menu.replaceChildren(...items.map(([text, action]) => {
      const button = el('button', '', text);
      button.type = 'button';
      button.setAttribute('role', 'menuitem');
      button.addEventListener('click', () => {
        this.closeMenu();
        if (this.measure === m) action();
      });
      return button;
    }));
    this.el.menu.hidden = false;
    // at the mouse, but inside the view
    const rect = this.renderer.domElement.getBoundingClientRect();
    const { offsetWidth: w, offsetHeight: h } = this.el.menu;
    this.el.menu.style.left = `${Math.max(0, Math.min(e.clientX - rect.left, rect.width - w - 4))}px`;
    let top = e.clientY - rect.top;
    if (pointer(e) === 'touch') top = top > h + 28 ? top - h - 24 : top + 24; // not under the finger
    this.el.menu.style.top = `${Math.max(0, Math.min(top, rect.height - h - 4))}px`;
    this.el.menu.firstChild.focus();
  }

  closeMenu() {
    this.el.menu.hidden = true;
  }

  deleteCorner(shape, i) {
    const m = this.measure;
    shape.points.splice(i, 1);
    if (!shape.points.length) {
      this.deleteShape(shape);
      return;
    }
    if (shape.closed && shape.points.length < 3) {
      // Two corners are no area: go on drawing it, if no other one is being drawn
      if (this.openShape()) {
        this.deleteShape(shape);
        return;
      }
      shape.closed = false;
      m.shapes.push(...m.shapes.splice(m.shapes.indexOf(shape), 1)); // the open one is the last
      m.active = shape;
    }
    this.updateMeasure();
  }

  deleteShape(shape) {
    const m = this.measure;
    m.shapes = m.shapes.filter((other) => other !== shape);
    if (!m.shapes.includes(m.active)) m.active = m.shapes[m.shapes.length - 1] || null;
    this.updateMeasure();
  }

  // The area being drawn, or null
  openShape() {
    return this.measure?.kind === 'area' ? this.measure.shapes.find((shape) => !shape.closed) || null : null;
  }

  // Measuring a distance along waypoints?
  isRoute() {
    return this.measure?.kind === 'distance' && this.waypoints;
  }

  // The shape that the next click extends: the area being drawn or the route, or null
  growingShape() {
    return this.isRoute() ? this.measure.shapes[0] || null : this.openShape();
  }

  // Removes the last point set
  undoPoint() {
    const shape = this.growingShape();
    if (shape) this.deleteCorner(shape, shape.points.length - 1);
  }

  // Corners of a shape on the page: [{x, y, depth: in m before the camera}]
  onScreen(shape) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    return shape.points.map((point) => {
      const at = point.clone().project(this.camera);
      return {
        x: (at.x * 0.5 + 0.5) * rect.width + rect.left,
        y: (0.5 - at.y * 0.5) * rect.height + rect.top,
        depth: -point.clone().applyMatrix4(this.camera.matrixWorldInverse).z,
      };
    });
  }

  // The finished area under a mouse event, the latest first
  areaAt(e) {
    return [...(this.measure?.shapes || [])].reverse().find((shape) => {
      if (!shape.closed) return false;
      const c = this.onScreen(shape);
      if (c.some((at) => at.depth < this.camera.near)) return false; // partly behind the camera
      let inside = false;
      for (let i = 0, j = c.length - 1; i < c.length; j = i++) {
        if ((c[i].y > e.clientY) !== (c[j].y > e.clientY)
          && e.clientX < (c[j].x - c[i].x) * (e.clientY - c[i].y) / (c[j].y - c[i].y) + c[i].x) inside = !inside;
      }
      return inside;
    }) || null;
  }

  // The corner closest to a mouse event, within radius pixels: {shape, i, x, y (on the page), d} or
  // null. Where two areas share a corner, the selected one goes first.
  cornerAt(e, radius) {
    const m = this.measure;
    let best = null;
    for (const shape of [...(m?.shapes || [])].sort((a, b) => (b === m.active) - (a === m.active))) {
      this.onScreen(shape).forEach(({ x, y, depth }, i) => {
        const d = Math.hypot(e.clientX - x, e.clientY - y);
        if (depth >= this.camera.near && d <= radius && (!best || d < best.d - 0.01)) best = { shape, i, x, y, d };
      });
    }
    return best;
  }

  // The edge of a finished area or of a route under a mouse event, within radius pixels. Returned like a corner:
  // i is where the new corner goes in the list, insert its place on the edge in 3D
  edgeAt(e, radius) {
    const m = this.measure;
    let best = null;
    for (const shape of [...(m?.shapes || [])].sort((a, b) => (b === m.active) - (a === m.active))) {
      if (!shape.closed && !this.isRoute()) continue;
      const seen = this.onScreen(shape);
      seen.forEach((a, i) => {
        if (!shape.closed && i === seen.length - 1) return; // a route doesn't lead back
        const j = (i + 1) % seen.length;
        const b = seen[j];
        if (a.depth < this.camera.near || b.depth < this.camera.near) return; // behind the camera
        const [ux, uy] = [b.x - a.x, b.y - a.y];
        const f = THREE.MathUtils.clamp(((e.clientX - a.x) * ux + (e.clientY - a.y) * uy) / Math.max(ux * ux + uy * uy, 1e-6), 0, 1);
        const [x, y] = [a.x + f * ux, a.y + f * uy];
        const d = Math.hypot(e.clientX - x, e.clientY - y);
        if (d > radius || (best && d >= best.d - 0.01)) return;
        // the share of the edge on screen is not that in 3D: the far half looks shorter
        const t = f * a.depth / ((1 - f) * b.depth + f * a.depth);
        best = { shape, i: i + 1, x, y, d, insert: shape.points[i].clone().lerp(shape.points[j], t) };
      });
    }
    return best;
  }

  // The settings of the point cloud and the measuring tools only show together with a model
  setLoaded(loaded) {
    this.root.dataset.loaded = String(loaded);
    this.el.measure.disabled = !loaded;
    this.el.area.disabled = !loaded;
    if (!loaded) this.stopMeasure();
    this.el.plan.disabled = !loaded;
    this.el.cutBox.disabled = !loaded;
  }

  // The floating controls at the bottom fold into one small button
  setDockOpen(open) {
    this.el.dock.dataset.open = String(open);
    this.el.dockToggle.setAttribute('aria-expanded', String(open));
    this.el.dockToggle.textContent = open ? 'Hide' : 'Controls';
    this.el.dockToggle.title = open ? 'Hide the controls' : 'Show the controls';
  }

  setPanelOpen(open) {
    this.el.panel.dataset.open = String(open);
    this.el.panelToggle.textContent = open ? 'Hide' : 'Show';
  }

  // ------------------------------------------------------------ lists

  async refresh() {
    try {
      const res = await api('api/reconstruction');
      this.data = await res.json();
      this.renderLists();
      this.pickInitialModel();
    } catch (err) {
      this.message(`Could not read the scans: ${err.message}`, 'bad');
    }
  }

  message(text, tone) {
    this.el.message.textContent = text || '';
    this.el.message.dataset.tone = tone || '';
  }

  renderLists() {
    const { models } = this.data;
    const items = models.map((m) => {
      const li = el('li', 'maps-item scans-item');
      li.dataset.active = String(this.model?.name === m.name || this.loading === m.name);
      const thumb = el(m.preview ? 'img' : 'div', 'maps-thumb scans-thumb');
      if (m.preview) {
        thumb.src = `api/reconstruction/models/${encodeURIComponent(m.name)}/preview.jpg?${Math.round(m.modified)}`;
        thumb.alt = '';
      }
      const text = el('div', 'maps-text');
      text.append(el('strong', '', m.name));
      const facts = [m.points ? `${(m.points / 1e6).toFixed(2)} M points` : null, formatBytes(m.size)];
      text.append(el('span', '', facts.filter(Boolean).join(' · ')));
      text.append(el('span', '', [m.recording ? `from ${m.recording}` : '', formatDate(m.created || m.modified)].filter(Boolean).join(' · ')));
      const actions = el('div', 'maps-actions');
      const show = el('button', 'btn primary', this.model?.name === m.name ? 'Shown' : 'Show');
      show.type = 'button';
      show.disabled = this.model?.name === m.name || this.loading === m.name;
      show.addEventListener('click', () => this.loadModel(m.name));
      const del = el('button', 'btn danger', 'Delete');
      del.type = 'button';
      del.addEventListener('click', () => this.deleteModel(m.name));
      // the cloud as it is, for CloudCompare, MeshLab or Open3D
      const get = el('a', 'btn wide', 'Download');
      get.href = `api/reconstruction/models/${encodeURIComponent(m.name)}/${m.file}?download=1`;
      get.download = `${m.name}.ply`;
      get.title = 'The point cloud as PLY, e.g. for CloudCompare or MeshLab';
      actions.append(show, get, del);
      li.append(thumb, text, actions);
      return li;
    });
    if (!items.length) {
      items.push(el('li', 'maps-empty', 'No models yet. Record a scan with Environment Recording, then build it on a PC with an NVIDIA GPU (below).'));
    }
    this.el.models.replaceChildren(...items);
  }

  async deleteModel(name) {
    if (!window.confirm(`Delete the model "${name}"?`)) return;
    try {
      await api(`api/reconstruction/models/${encodeURIComponent(name)}`, { method: 'DELETE' });
      if (this.model?.name === name) this.unloadModel();
      this.message(`Model ${name} deleted.`, 'ok');
    } catch (err) {
      this.message(err.message, 'bad');
    }
    this.refresh();
  }

  pickInitialModel() {
    if (this.model || this.loading || this.triedInitial) return;
    const { models } = this.data;
    if (!models.length) {
      this.showOverlay('No 3D model yet', 'Record a scan with Environment Recording and build it on a PC, see the panel.');
      return;
    }
    this.triedInitial = true;
    const wanted = models.find((m) => m.name === this.settings.model) || models[0];
    this.loadModel(wanted.name);
  }

  showOverlay(title, text) {
    this.el.overlay.hidden = !title;
    this.el.overlayTitle.textContent = title || '';
    this.el.overlayText.textContent = text || '';
  }

  // ------------------------------------------------------------ model

  unloadModel() {
    this.stopTour();
    this.stopMeasure();
    this.savedAreas = []; // they belong to this model
    this.toggleCutBox(false);
    this.setScene(null);
    this.models.set([], null, null);
    this.models.group.visible = false;
    if (this.model) {
      this.scene.remove(this.model.object);
      this.model.cloud.dispose();
    }
    if (this.pathLine) {
      this.overlay.remove(this.pathLine);
      this.pathLine.geometry.dispose();
      this.pathLine = null;
    }
    this.model = null;
    this.realPhotos.clear();
    this.placeReal();
    this.curve = null;
    this.pathLength = 0;
    this.updateTimeline();
    this.grid.visible = true;
    this.el.title.textContent = '';
    this.el.info.textContent = '';
    this.setLoaded(false);
  }

  // Point cloud from the PLY file
  makePoints(bytes, segments) {
    const data = parsePly(bytes);
    if (!data.count) throw new Error('The point cloud is empty');
    const parts = segments && parseSegments(segments, data.count);
    Object.assign(data, parts);
    shuffle(data);
    const cloud = new PointCloud(data);
    return { cloud, object: cloud.object, analysed: Boolean(parts) };
  }

  async loadModel(name) {
    const info = this.data.models.find((m) => m.name === name);
    if (!info || this.loading) return;
    this.loading = name;
    this.renderLists();
    this.showOverlay();
    const base = `api/reconstruction/models/${encodeURIComponent(name)}`;
    try {
      const meta = await (await api(`${base}/meta.json`)).json();
      const bytes = await this.download(`${base}/${info.file}`, info.size, name);
      const analysis = info.scene ? await this.loadScene(base) : null;
      this.progress(`Preparing ${name}…`, 1);
      // let the progress bar paint before the parsing blocks for a moment
      await new Promise((resolve) => { setTimeout(resolve, 30); });
      const made = this.makePoints(bytes, analysis?.segments);
      this.unloadModel();
      this.scene.add(made.object);
      this.grid.visible = false; // the dots cover the floor
      this.model = { name, meta, info, ...made, scene: made.analysed ? analysis.scene : null };
      this.settings.model = name;
      this.saveSettings();
      this.setLoaded(true);
      this.el.title.textContent = name;
      this.el.info.textContent = this.describe();
      this.setScene(this.model.scene);
      this.buildPath(meta);
      this.models.set(this.model.scene?.objects || [], this.model.cloud, this.model.scene, (meta.path || []).filter((_, i, all) => i % Math.ceil(all.length / 200) === 0));
      this.setupCut(meta);
      this.applyLook();
      this.resetView();
      this.message('');
    } catch (err) {
      console.error(err);
      this.message(`Could not load ${name}: ${err.message}`, 'bad');
    } finally {
      this.loading = null;
      this.progress(null);
      this.renderLists();
    }
  }

  // The scene analysis of the PC. A model can be shown without it.
  async loadScene(base) {
    try {
      const [scene, segments] = await Promise.all([
        api(`${base}/scene.json`).then((res) => res.json()),
        api(`${base}/points.bin`).then((res) => res.arrayBuffer()),
      ]);
      return { scene, segments: new Uint8Array(segments) };
    } catch (err) {
      console.warn('No scene analysis:', err);
      return null;
    }
  }

  // Shows the identified objects, or none
  setScene(scene) {
    this.root.dataset.scene = String(Boolean(scene));
    this.selected = null;
    this.showPhotos(null);
    const objects = scene?.objects || [];
    this.boxes.set(objects);
    const row = (object) => {
      const li = el('li');
      const button = el('button', 'scans-object');
      button.type = 'button';
      button.dataset.segment = object.segment;
      button.title = `Seen in ${object.photos} photos, ${Math.round(object.score * 100)} % sure`;
      const chip = el('i');
      chip.style.background = css(segmentColor(object.segment));
      button.append(chip, el('span', '', object.name), el('output', '', sizeText(object.size)),
        el('output', 'scans-object-sure', `${Math.round(object.score * 100)} %`));
      button.addEventListener('click', () => {
        const again = this.selected === object.segment;
        this.selectObject(again ? null : object.segment);
        if (!again) this.lookAtObject(object);
      });
      li.append(button);
      return li;
    };
    // several of a kind are folded into one row
    this.el.objects.replaceChildren(...groupObjects(objects).map(({ kind, objects: some }) => {
      if (some.length === 1) return row(some[0]);
      const li = el('li', 'scans-group');
      const head = el('button', 'scans-object scans-kind');
      head.type = 'button';
      head.append(el('span', '', kind), el('output'));
      const list = el('ul');
      list.hidden = true;
      list.append(...some.map(row));
      head.setAttribute('aria-expanded', 'false');
      head.addEventListener('click', () => this.unfold(li, list.hidden));
      li.append(head, list);
      return li;
    }));
    this.applySure();
    if (scene && !objects.length) this.el.objects.append(el('li', 'maps-empty', 'No object was identified in this scan.'));
    const facts = [];
    if (scene?.floor?.area) facts.push(`${scene.floor.area.toFixed(1)} m² of floor scanned`);
    if (scene?.walls?.length) facts.push(`${scene.walls.length} walls, ${scene.walls.reduce((sum, w) => sum + w.area, 0).toFixed(0)} m²`);
    if (scene?.ceiling) facts.push(`ceiling at ${(scene.ceiling.z - scene.floor.z).toFixed(2)} m`);
    this.el.room.textContent = facts.join(' · ');
  }

  // Opens or folds the objects of one kind in the list
  unfold(group, open) {
    group.querySelector('ul').hidden = !open;
    group.querySelector('.scans-kind').setAttribute('aria-expanded', String(open));
  }

  // Is the detector sure enough of this object for the slider "Min. confidence"?
  isSure(object) { return object.score >= this.settings.sure - 1e-6; }

  // Hides the objects below the chosen confidence: boxes (see render), list and selection
  applySure() {
    const { sure } = this.settings;
    this.el.sureValue.textContent = sure ? `${Math.round(sure * 100)} %` : 'Off';
    const objects = this.model?.scene?.objects || [];
    const kept = new Set(objects.filter((object) => this.isSure(object)).map((object) => object.segment));
    this.el.objectsHead.textContent = kept.size < objects.length ? `Objects (${kept.size} of ${objects.length})` : `Objects (${objects.length})`;
    for (const button of this.el.objects.querySelectorAll('[data-segment]')) {
      button.parentElement.hidden = !kept.has(Number(button.dataset.segment));
    }
    for (const group of this.el.objects.querySelectorAll('.scans-group')) {
      const left = group.querySelectorAll('li:not([hidden])').length;
      group.hidden = !left;
      group.querySelector('output').textContent = left;
    }
    if (this.selected != null && !kept.has(this.selected)) this.selectObject(null);
  }

  // The photos an object was found in, as thumbnails
  showPhotos(object) {
    const views = object?.views || []; // none in models analysed before there were photos
    this.photosOf = object;
    this.el.photos.hidden = !views.length;
    if (!views.length) {
      this.el.photos.querySelector('div').replaceChildren();
      return;
    }
    this.el.photos.querySelector('strong').textContent = object.name;
    this.el.photos.querySelector('header span').textContent = `${Math.round(object.score * 100)} % sure · in ${object.photos} photos`;
    this.el.photos.querySelector('div').replaceChildren(...views.map((view, i) => {
      const button = el('button');
      button.type = 'button';
      button.title = 'Show the whole photo';
      button.append(photoCrop(this.modelUrl(), view, object.segment), el('span', '', `${Math.round(view.score * 100)} %${i ? ` · ${view.turn}° apart` : ''}`));
      button.addEventListener('click', () => this.showPhoto(i));
      return button;
    }));
  }

  // One of these photos in full
  showPhoto(i) {
    const { views, name, segment } = this.photosOf;
    this.photo = (i + views.length) % views.length;
    const view = views[this.photo];
    this.el.photoView.replaceChildren(photoFrame(this.modelUrl(), view, segment));
    this.el.photoText.textContent = `${name} · photo ${this.photo + 1} of ${views.length} · detected as “${view.label}”, ${Math.round(view.score * 100)} % sure`;
    this.el.photoBack.hidden = this.el.photoNext.hidden = views.length < 2;
    if (!this.el.photoDialog.open) this.el.photoDialog.showModal();
  }

  modelUrl() { return `api/reconstruction/models/${encodeURIComponent(this.model.name)}`; }

  selectObject(segment) {
    this.selected = segment ?? null;
    this.boxes.select(this.selected);
    if (this.model) this.model.cloud.selected = this.selected;
    this.models.select(this.selected);
    this.showPhotos(this.model?.scene?.objects.find((object) => object.segment === this.selected));
    for (const button of this.el.objects.querySelectorAll('[data-segment]')) {
      const mine = Number(button.dataset.segment) === this.selected;
      button.setAttribute('aria-pressed', String(mine));
      const group = mine && button.closest('.scans-group');
      if (group) this.unfold(group, true); // selected in the model: show it in the list
    }
  }

  // The object under a mouse event, or null
  objectAt(e) {
    const { cloud } = this.model;
    if (!this.dotsShown) return this.modelAt(e)?.object?.segment ?? null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const i = cloud.pickIndex(this.camera, e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height);
    const object = i >= 0 && this.model.scene.objects.find((o) => o.segment === cloud.segments[i]);
    return object && this.isSure(object) ? object.segment : null;
  }

  // Moves the camera towards an object: from the side it looks from now, a bit from above
  lookAtObject(object) {
    this.stopTour();
    const target = new THREE.Vector3(...object.center);
    const away = this.camera.position.clone().sub(target).setZ(0);
    if (away.lengthSq() < 0.01) away.set(-1, -1, 0);
    const distance = Math.max(1.2, 1.7 * Math.hypot(...object.size));
    const to = target.clone().addScaledVector(away.normalize(), distance * 0.8).add(new THREE.Vector3(0, 0, distance * 0.6));
    if (this.settings.mode === 'fly') this.setMode('orbit');
    this.flight = { from: this.camera.position.clone(), to, lookFrom: this.orbit.target.clone(), look: target, t: 0 };
  }

  updateFlight(dt) {
    const f = this.flight;
    f.t = Math.min(1, f.t + dt / 0.9);
    const k = f.t * f.t * (3 - 2 * f.t);
    this.camera.position.lerpVectors(f.from, f.to, k);
    this.orbit.target.lerpVectors(f.lookFrom, f.look, k);
    if (f.t >= 1) this.flight = null;
  }

  toggleCutBox(on = !this.cutBox.on) {
    if (on && this.model) this.cutBox.show(this.bounds(), this.model.scene?.yaw || 0);
    else if (this.cutBox.on) this.cutBox.hide();
    this.el.cutBox.setAttribute('aria-pressed', String(this.cutBox.on));
    if (on) this.el.hint.textContent = 'Drag the white dots to cut the model open · Cut box again: show everything';
    else this.updateHint();
  }

  showPlan() {
    if (!this.model) return;
    this.pauseTour();
    const { cloud, scene } = this.model;
    this.model.plan ??= outline(cloud.positions, this.path.map(({ pos }) => [pos.x, pos.y]), scene?.floor?.z || 0);
    this.el.planObjects.closest('label').hidden = !this.model.plan || !scene?.objects.length;
    this.el.planSave.hidden = !this.model.plan;
    if (this.model.plan) this.drawPlan();
    else this.el.planView.textContent = 'No floor plan: the scan shows too little of the walls between 1.0 and 1.5 m height.';
    this.el.planView.classList.remove('scans-plan-zoomed');
    this.el.planDialog.showModal();
  }

  drawPlan() {
    const { name, scene, plan } = this.model;
    const sure = scene && { ...scene, objects: scene.objects.filter((object) => this.isSure(object)) };
    this.plan = drawPlan({ name, plan, scene: sure, objects: this.el.planObjects.checked });
    this.plan.setAttribute('role', 'img');
    this.plan.setAttribute('aria-label', `Floor plan of ${this.model.name}`);
    this.el.planView.replaceChildren(this.plan);
  }

  savePlan() {
    this.plan?.toBlob((blob) => blob && this.saveBlob(blob, `${this.model?.name || 'Scan'} floor plan.png`), 'image/png');
  }

  // fetch with a progress bar: models are tens of MB over the robot's Wi-Fi
  async download(url, size, name) {
    const res = await api(url);
    const total = Number(res.headers.get('Content-Length')) || size || 0;
    if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
    const reader = res.body.getReader();
    const out = new Uint8Array(total);
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (got + value.length > out.length) throw new Error('The file is larger than announced');
      out.set(value, got);
      got += value.length;
      this.progress(`Loading ${name}: ${formatBytes(got)} of ${formatBytes(total)}`, got / total);
    }
    return got === total ? out : out.subarray(0, got);
  }

  progress(text, fraction) {
    this.el.progress.hidden = !text;
    if (!text) return;
    this.el.progressText.textContent = text;
    this.el.progressBar.style.width = `${Math.round((fraction || 0) * 100)}%`;
  }

  // The camera path of the recording, as line and for the tour
  buildPath(meta) {
    const path = (meta.path || []).filter((p) => p.length >= 6);
    this.path = path.map((p) => ({ pos: new THREE.Vector3(p[0], p[1], p[2]), dir: new THREE.Vector3(p[3], p[4], p[5]).normalize() }));
    this.tourS = 0;
    if (this.path.length < 2) {
      this.curve = null;
      this.pathLength = 0;
      this.updateTimeline();
      return;
    }
    this.curve = new THREE.CatmullRomCurve3(this.path.map((p) => p.pos), false, 'centripetal');
    // Per photo of the path: metres driven, and the position on the timeline, where turning on the
    // spot counts too. Otherwise the robot's turns would pass in a blink.
    this.metres = [0];
    this.steps = [0];
    for (let i = 1; i < this.path.length; i++) {
      const [a, b] = [this.path[i - 1], this.path[i]];
      const way = a.pos.distanceTo(b.pos);
      this.metres.push(this.metres[i - 1] + way);
      this.steps.push(this.steps[i - 1] + way + TURN_AS_METRES * a.dir.angleTo(b.dir) + 1e-6);
    }
    this.pathLength = this.steps[this.steps.length - 1];
    this.updateTimeline();
    const geometry = new THREE.BufferGeometry().setFromPoints(this.curve.getSpacedPoints(Math.min(2000, this.path.length * 8)));
    this.pathLine = new THREE.Line(geometry, new THREE.LineBasicMaterial({ color: 0x4d8bf5, transparent: true, opacity: 0.8, depthTest: false }));
    this.pathLine.renderOrder = 10;
    this.pathLine.visible = this.settings.path;
    this.overlay.add(this.pathLine);
  }

  // One line about the shown model: size, spacing of the dots, poses
  describe() {
    const { meta, cloud } = this.model;
    const size = this.bounds().getSize(new THREE.Vector3());
    const facts = [`${size.x.toFixed(1)} × ${size.y.toFixed(1)} × ${size.z.toFixed(1)} m`];
    facts.unshift(`${(cloud.count / 1e6).toFixed(2)} M points`);
    if (meta.voxel) facts.push(`${formatMetres(meta.voxel)} apart`);
    if (meta.poses) facts.push(meta.poses);
    return facts.join(' · ');
  }

  bounds() {
    const b = this.model?.meta?.bounds;
    if (b && b.min && b.max) return new THREE.Box3(new THREE.Vector3(...b.min), new THREE.Vector3(...b.max));
    if (this.model) return this.model.cloud.box.clone();
    return new THREE.Box3(new THREE.Vector3(-2, -2, 0), new THREE.Vector3(2, 2, 2));
  }

  // Height sliders: "hide above" (to look into rooms from above) and "hide
  // below" (to lift furniture off the floor). Their ends mean off.
  setupCut(meta) {
    const box = this.bounds();
    const floor = meta.floor_z ?? 0;
    const lo = Math.min(box.min.z, floor);
    this.cutRange = { min: floor + 0.1, max: Math.max(box.max.z, floor + 0.5) };
    this.belowRange = { min: lo, max: this.cutRange.max - 0.1 };
    this.ramp = { min: floor, max: Math.max(box.max.z, floor + 0.5) };
    Object.assign(this.el.cut, { min: this.cutRange.min, max: this.cutRange.max, step: 0.05 });
    Object.assign(this.el.below, { min: this.belowRange.min, max: this.belowRange.max, step: 0.05 });
    const clamp = (v, r, off) => (v == null ? off : THREE.MathUtils.clamp(v, r.min, r.max));
    this.el.cut.value = clamp(this.settings.cut, this.cutRange, this.cutRange.max);
    this.el.below.value = clamp(this.settings.below, this.belowRange, this.belowRange.min);
    this.applyCut();
  }

  applyCut() {
    const value = Number(this.el.cut.value);
    const off = !this.cutRange || value >= this.cutRange.max - 1e-6;
    this.settings.cut = off ? null : value;
    this.el.cutValue.textContent = off ? 'Off' : `${value.toFixed(2)} m`;
    const below = Number(this.el.below.value);
    const belowOff = !this.belowRange || below <= this.belowRange.min + 1e-6;
    this.settings.below = belowOff ? null : below;
    this.el.belowValue.textContent = belowOff ? 'Off' : `${below.toFixed(2)} m`;
    this.model?.cloud.setClip(belowOff ? -1e9 : below, off ? 1e9 : value);
    this.models.setClip(belowOff ? -1e9 : below, off ? 1e9 : value);
  }

  // What is drawn: 'dots', the 'boxes' (with or without the dots), or 'models' in place of the dots
  get show() { return this.model?.scene && ['boxes', 'models'].includes(this.settings.show) ? this.settings.show : 'dots'; }

  get dotsShown() { return this.show === 'dots' || this.show === 'boxes' && this.settings.boxDots; }

  // Colour, dot size, shading and the share of points drawn
  applyLook() {
    const s = this.settings;
    s.size = Number(this.el.size.value);
    s.shading = Number(this.el.shading.value);
    s.detail = Number(this.el.detail.value);
    for (const btn of this.el.colors) btn.setAttribute('aria-pressed', String(btn.dataset.color === s.color));
    for (const btn of this.el.shows) btn.setAttribute('aria-pressed', String(btn.dataset.show === this.show));
    this.root.dataset.show = this.show;
    this.root.dataset.dots = this.dotsShown;
    const voxel = this.model?.meta?.voxel || 0.02;
    this.el.sizeValue.textContent = formatMetres(voxel * s.size);
    this.el.shadingValue.textContent = s.shading ? `${s.shading.toFixed(1)}×` : 'Off';
    this.el.detailValue.textContent = `${Math.round(s.detail * 100)} %`;
    this.edl.strength = s.shading;
    const cloud = this.model?.cloud;
    if (cloud) {
      cloud.size = voxel * s.size;
      cloud.mode = s.color === 'parts' && !this.model.scene ? 'photo' : s.color;
      cloud.setShown(s.detail);
      const dots = this.dotsShown;
      cloud.object.visible = dots;
      this.models.group.visible = !dots;
      this.grid.visible = !dots && !this.models.hasFloor;
      if (this.ramp) cloud.setRamp(this.ramp.min, this.ramp.max);
      if (!PHONE.matches) this.el.detailValue.textContent += ` · ${(cloud.shown / 1e6).toFixed(2)} M`;
    }
    // colour scale for "Height" and "Distance"
    const legend = cloud && this.dotsShown && (s.color === 'distance' || s.color === 'height' && this.ramp);
    this.el.legend.hidden = !legend;
    this.el.legend.dataset.ramp = s.color;
    this.el.legend.setAttribute('aria-label', s.color === 'distance' ? 'Distance colours' : 'Height colours');
    if (legend && s.color === 'height') this.showLegend(this.ramp.min, this.ramp.max);
    if (legend && s.color === 'distance') this.updateDistance();
  }

  showLegend(...metres) {
    this.el.legend.querySelectorAll('span').forEach((span, i) => {
      const text = `${metres[i].toFixed(1)} m`;
      if (span.textContent !== text) span.textContent = text;
    });
  }

  // The colours for the distance follow the camera, also along the path
  updateDistance() {
    const { x, y } = this.model.cloud.updateReach(this.camera);
    this.showLegend(x, y);
  }

  // The example object, floor or wall under a mouse event, or null
  modelAt(e) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    return this.models.hit(this.camera, e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height);
  }

  // The model point under a mouse event, or null
  pickAt(e) {
    const cloud = this.model?.cloud;
    if (!cloud) return null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    if (!this.dotsShown) return this.modelAt(e)?.point || null;
    return cloud.pick(this.camera, e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height);
  }

  // Double-click: orbit around the point, or in fly mode turn towards it
  focusOn(p) {
    this.stopTour();
    if (this.settings.mode === 'fly') {
      this.camera.lookAt(p);
      this.fly.syncFromCamera();
    } else {
      this.orbit.target.copy(p);
      this.orbit.update();
    }
  }

  startMeasure(kind = 'distance') {
    if (!this.model?.cloud) return;
    this.stopMeasure(); // keeps the areas, if any
    this.stopTour();
    const shapes = kind === 'area' ? this.savedAreas : [];
    this.measure = { kind, shapes, active: shapes[shapes.length - 1] || null };
    this.el.measure.setAttribute('aria-pressed', String(kind === 'distance'));
    this.el.area.setAttribute('aria-pressed', String(kind === 'area'));
    this.el.waypoints.hidden = kind !== 'distance';
    this.el.canvas.dataset.measure = 'true';
    this.updateMeasure();
  }

  // Clears everything measured, the tool stays on
  resetMeasure() {
    if (!this.measure) return;
    this.measure.shapes = [];
    this.measure.active = null;
    this.updateMeasure();
  }

  stopMeasure() {
    if (!this.measure) return;
    // finished areas come back when the area tool is switched on again
    if (this.measure.kind === 'area') this.savedAreas = this.measure.shapes.filter((shape) => shape.closed);
    this.measure = null;
    this.el.measure.setAttribute('aria-pressed', 'false');
    this.el.area.setAttribute('aria-pressed', 'false');
    this.el.waypoints.hidden = true;
    delete this.el.canvas.dataset.measure;
    this.updateMeasure();
  }

  // Distance: two clicks, a third starts a new one; with waypoints every click adds a point. Area: one click per corner, a click on the
  // first corner closes the polygon. After that a click beside the areas starts another one, a
  // click on an area selects it.
  addMeasurePoint(p, e) {
    const m = this.measure;
    if (!m) return;
    let shape = m.kind === 'area' ? this.openShape() : m.shapes[0];
    if (m.kind === 'area') {
      if (shape?.points.length >= 3) {
        const corner = this.cornerAt(e, CLOSE_PX);
        if (corner?.shape === shape && corner.i === 0) {
          this.closePolygon();
          return;
        }
      }
      const hit = shape ? null : this.areaAt(e);
      if (hit) {
        m.active = hit;
        this.updateMeasure();
        return;
      }
    }
    if (!p) {
      this.el.measureHint.textContent = 'No point there: click on the model.';
      return;
    }
    if (m.kind === 'distance' && !this.waypoints && shape?.points.length >= 2) {
      m.shapes = [];
      shape = null;
    }
    if (!shape) {
      shape = { points: [], closed: false };
      m.shapes.push(shape);
    }
    m.active = shape;
    // a double-click picks the same point twice
    const { points } = shape;
    if (points.length && points[points.length - 1].distanceToSquared(p) < 1e-8) return;
    points.push(p);
    this.updateMeasure();
  }

  closePolygon() {
    const shape = this.openShape();
    if (!shape) return;
    if (shape.points.length < 3) {
      this.el.measureHint.textContent = `An area needs at least 3 corners (${shape.points.length} so far).`;
      return;
    }
    shape.closed = true;
    this.updateMeasure();
  }

  // Draws one shape: corners, lines, and for a finished area its fill, edge handles and label
  drawShape(shape) {
    const { points, closed } = shape;
    const { kind, active } = this.measure;
    const add = (object, order = 20) => {
      object.renderOrder = order;
      this.measureGroup.add(object);
      return object;
    };
    const ball = (material, at, size) => {
      const dot = add(new THREE.Mesh(new THREE.SphereGeometry(1, 16, 10), material));
      dot.position.copy(at);
      dot.userData.dot = size;
    };
    if (!this.measureMaterials) {
      const make = (color, opacity, more) => new THREE.MeshBasicMaterial({ color, opacity, transparent: true, depthTest: false, ...more });
      this.measureMaterials = {
        dot: make(MEASURE_COLOR, 1),
        handle: make(0xffffff, 0.85),
        line: new THREE.LineBasicMaterial({ color: MEASURE_COLOR, depthTest: false, transparent: true }),
        fill: make(MEASURE_COLOR, 0.15, { side: THREE.DoubleSide }),
        fillActive: make(MEASURE_COLOR, 0.35, { side: THREE.DoubleSide }),
      };
    }
    const materials = this.measureMaterials;
    // the first corner of an unfinished area is bigger: click it to close
    points.forEach((p, i) => ball(materials.dot, p, kind === 'area' && !closed && i === 0 && points.length >= 3 ? 1.8 : 1));
    if (points.length >= 2) {
      const geometry = new THREE.BufferGeometry().setFromPoints(points);
      add(closed ? new THREE.LineLoop(geometry, materials.line) : new THREE.Line(geometry, materials.line));
    }
    if (closed) {
      const facts = polygonFacts(points);
      add(new THREE.Mesh(polygonGeometry(points, facts.normal), shape === active ? materials.fillActive : materials.fill), 19);
      // small handles in the middle of the edges: there a new corner can be pulled out
      points.forEach((p, i) => ball(materials.handle, p.clone().lerp(points[(i + 1) % points.length], 0.5), 0.65));
      this.addLabel(formatArea(facts.area), facts.centroid, shape === active);
    } else if (kind === 'distance' && points.length === 2) {
      this.addLabel(formatMetres(points[0].distanceTo(points[1])), points[0].clone().lerp(points[1], 0.5), true);
    } else if (kind === 'distance' && points.length > 2) {
      points.slice(1).forEach((p, i) => this.addLabel(formatMetres(points[i].distanceTo(p)), points[i].clone().lerp(p, 0.5), false));
      this.addLabel(`Total ${formatMetres(pathLength(points))}`, points[points.length - 1], true);
    }
    if (this.isRoute()) points.slice(1).forEach((p, i) => ball(materials.handle, points[i].clone().lerp(p, 0.5), 0.65));
  }

  addLabel(text, at, active) {
    const label = el('div', 'scans-measure-label', text);
    label.dataset.active = String(active);
    this.el.labels.append(label);
    this.labels.push({ el: label, at });
  }

  updateMeasure() {
    this.closeMenu();
    for (const child of [...this.measureGroup.children]) {
      this.measureGroup.remove(child);
      child.geometry.dispose();
    }
    this.labels = [];
    this.el.labels.replaceChildren();
    const m = this.measure;
    const count = m?.shapes.length || 0;
    this.el.clear.hidden = !count;
    this.el.undo.hidden = !this.growingShape();
    this.el.undo.lastElementChild.textContent = m?.kind === 'distance' ? ' point' : ' corner';
    this.el.remove.hidden = !(count > 1 && m.active?.closed); // the only one: Reset does the same
    this.el.clear.textContent = count > 1 ? 'Reset all' : 'Reset';
    for (const shape of m?.shapes || []) this.drawShape(shape);
    const [value, hint] = !m ? ['', ''] : m.kind === 'area' ? this.areaText() : this.distanceText();
    this.el.measureValue.textContent = value;
    this.el.measureHint.textContent = hint;
  }

  // What the tools card says: [value, what to do next]
  distanceText() {
    const points = this.measure.shapes[0]?.points || [];
    const touch = TOUCH.matches;
    if (this.waypoints || points.length > 2) return this.routeText(points, touch);
    const [a, b] = points;
    if (!a) return ['', touch ? 'Tap two points' : 'Click two points of the model · Esc to stop'];
    if (b && PHONE.matches) return [`${formatMetres(a.distanceTo(b))} · height ${formatMetres(Math.abs(b.z - a.z))}`, ''];
    if (!b) return ['', touch ? 'Tap the second point' : 'Click the second point · Esc to discard'];
    return [`${formatMetres(a.distanceTo(b))} · horizontal ${formatMetres(Math.hypot(b.x - a.x, b.y - a.y))}`
      + ` · height ${b.z >= a.z ? '+' : '−'}${formatMetres(Math.abs(b.z - a.z))}`,
    touch ? 'Drag a point to move it, tap for a new one' : 'Drag a point to move it, click for a new one · Esc to discard'];
  }

  routeText(points, touch) {
    const next = this.waypoints
      ? (touch ? 'Tap the next point' : 'Click the next point · drag a point or line · Backspace removes the last · Esc to discard')
      : (touch ? 'Tap for a new distance' : 'Click for a new distance · Esc to discard');
    if (!points.length) return ['', touch ? 'Tap the points in order' : 'Click the points of the route in order · Esc to stop'];
    if (points.length < 2) return ['', next];
    const [a, b] = [points[0], points[points.length - 1]];
    const total = `Total ${formatMetres(pathLength(points))}`;
    if (PHONE.matches) return [`${total} · ${points.length} points`, ''];
    return [`${total} · ${points.length} points · start to end ${formatMetres(a.distanceTo(b))} straight`
      + ` · height ${b.z >= a.z ? '+' : '−'}${formatMetres(Math.abs(b.z - a.z))}`, next];
  }

  areaText() {
    const { shapes, active } = this.measure;
    const touch = TOUCH.matches;
    if (!active) return ['', touch ? 'Tap the corners' : 'Click the corners of the area on the model · Esc to stop'];
    const { points } = active;
    if (!active.closed) {
      return [`${points.length} corner${points.length > 1 ? 's' : ''} · ${formatMetres(pathLength(points))} so far`,
        touch ? (points.length >= 3 ? 'Tap the first corner to close' : 'Tap the next corner') : `${points.length >= 3 ? 'Click the first corner, double-click or Enter to close' : 'Click the next corner'}`
        + ' · Backspace removes the last · Esc to discard'];
    }
    const f = polygonFacts(points);
    if (PHONE.matches) { // the areas themselves are on the model
      const total = shapes.reduce((sum, shape) => sum + polygonFacts(shape.points).area, 0);
      const facts = [shapes.length > 1 ? `Total ${formatArea(total)}` : formatArea(f.area)];
      if (shapes.length === 1) facts.push(`perimeter ${formatMetres(f.perimeter)}`);
      if (f.offPlane > FLAT_WARN) facts.push('not flat');
      return [facts.join(' · '), ''];
    }
    let value = `${formatArea(f.area)} · floor plan ${formatArea(f.floor)} · perimeter ${formatMetres(f.perimeter)}`;
    if (shapes.length > 1) {
      const total = shapes.filter((shape) => shape.closed).reduce((sum, shape) => sum + polygonFacts(shape.points).area, 0);
      value = `${shapes.length} areas, total ${formatArea(total)} · selected: ${value}`;
    }
    if (f.offPlane > FLAT_WARN) value += ` · not flat: corners up to ${formatMetres(f.offPlane)} off their plane`;
    return [value, touch ? 'Tap beside it for another area · drag corners or edges · hold a finger on it to delete' : 'Click beside it for another area · drag corners or edges · right-click to delete · Esc deletes this one'];
  }

  // per frame: dots of constant size on screen, labels at the middle of their line or area
  placeMeasure() {
    if (!this.measure?.shapes.length) return;
    const { clientWidth: w, clientHeight: h } = this.el.canvas;
    const perPx = 2 * Math.tan(THREE.MathUtils.degToRad(this.camera.fov) / 2) / (h || 1);
    for (const dot of this.measureGroup.children) {
      if (dot.userData.dot) dot.scale.setScalar(4 * dot.userData.dot * perPx * Math.max(0.05, dot.position.distanceTo(this.camera.position)));
    }
    for (const { el: label, at } of this.labels) {
      const seen = at.clone().project(this.camera);
      label.hidden = !(seen.z < 1 && Math.abs(seen.x) < 1.2 && Math.abs(seen.y) < 1.2);
      label.style.left = `${(seen.x * 0.5 + 0.5) * w}px`;
      label.style.top = `${(0.5 - seen.y * 0.5) * h}px`;
    }
  }

  // ------------------------------------------------------------ camera

  setMode(mode) {
    this.settings.mode = mode === 'fly' ? 'fly' : 'orbit';
    this.saveSettings();
    for (const btn of this.el.modes) btn.setAttribute('aria-pressed', String(btn.dataset.mode === this.settings.mode));
    const flying = this.settings.mode === 'fly';
    if (flying) {
      this.fly.syncFromCamera();
    } else {
      // orbit around the point the camera looked at, 2 m ahead
      const dir = new THREE.Vector3();
      this.camera.getWorldDirection(dir);
      this.orbit.target.copy(this.camera.position).addScaledVector(dir, 2);
    }
    this.orbit.enabled = !flying;
    this.fly.enabled = flying;
    this.el.canvas.dataset.mode = this.settings.mode;
    this.updateHint();
  }

  // On a phone the speed shows only when it matters: flying or replaying the path
  updateMoving() {
    this.el.dock.dataset.moving = String(this.settings.mode === 'fly' || Boolean(this.tour));
  }

  updateHint() {
    this.updateMoving();
    this.el.hint.textContent = this.settings.mode === 'fly'
      ? `Drag to look · W A S D to move · Q / E down / up · Shift 4× faster · wheel or slider: speed ${this.settings.speed.toFixed(2)} m/s`
      : 'Drag to rotate · right-drag to pan · wheel to zoom · double-click a point to orbit around it';
  }

  // Straight down onto the whole model, x to the right (like the map)
  topView() {
    this.stopTour();
    if (this.settings.mode === 'fly') this.setMode('orbit');
    const box = this.bounds();
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const tan = Math.tan(THREE.MathUtils.degToRad(this.camera.fov) / 2);
    const height = 0.7 * Math.max(size.y, size.x / this.camera.aspect, 2) / tan;
    center.z = Math.min(box.min.z, 0);
    // a hair south of the centre: exactly overhead, "up" would be undefined
    this.camera.position.set(center.x, center.y - 1e-3 * height, box.max.z + height);
    this.orbit.target.copy(center);
    this.camera.lookAt(center);
  }

  // Overview from a corner above the model; in fly mode at the start of the camera path
  resetView() {
    this.stopTour();
    if (this.settings.mode === 'fly' && this.path?.length) {
      const start = this.path[0];
      this.camera.position.copy(start.pos);
      this.camera.lookAt(start.pos.clone().add(start.dir));
      this.fly.syncFromCamera();
      return;
    }
    this.placeOverview();
    if (this.settings.mode === 'fly') this.fly.syncFromCamera();
  }

  placeOverview() {
    const box = this.bounds();
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const r = Math.max(size.x, size.y, 2);
    this.camera.position.set(center.x - 0.55 * r, center.y - 0.55 * r, box.max.z + 0.5 * r);
    this.camera.lookAt(center);
    this.orbit.target.copy(center);
  }

  sliderToSpeed(v) {
    const [lo, hi] = SPEEDS;
    return lo * (hi / lo) ** (v / 100);
  }

  speedToSlider(speed) {
    const [lo, hi] = SPEEDS;
    return Math.round(100 * Math.log(speed / lo) / Math.log(hi / lo));
  }

  // The one speed of flying (W A S D) and of the replay, from the slider or the wheel
  setSpeed(speed) {
    this.settings.speed = THREE.MathUtils.clamp(speed, ...SPEEDS);
    this.fly.speed = this.settings.speed;
    this.el.speed.value = this.speedToSlider(this.settings.speed);
    this.el.speedValue.textContent = `${this.settings.speed.toFixed(2)} m/s`;
    clearTimeout(this.speedSave);
    this.speedSave = setTimeout(() => this.saveSettings(), 500);
    if (this.tour) this.updateTimeline();
    else if (this.settings.mode === 'fly') this.updateHint();
  }

  // Puts the camera on the path (paused at the current position) if it is not there yet
  // build: watched from outside, the model appears as the robot sees it. Otherwise the camera rides
  // along the path.
  enterTour(build = Boolean(this.tour?.build)) {
    if (!this.curve) {
      this.message('This model has no camera path.', 'bad');
      return false;
    }
    if (!this.tour) {
      this.stopMeasure();
      this.tour = { playing: false, shown: 0 };
      this.tourDir = null;
    }
    if (this.tour.build !== build) {
      this.tour.build = build;
      this.flight = null;
      if (build) {
        this.selectObject(null);
        this.setMode('orbit');
        this.placeOverview();
        this.tour.spin = true; // the view turns slowly until someone takes hold of it
      }
      this.robot.visible = build;
      this.model.cloud.seenUntil = null;
    }
    return true;
  }

  playTour(build) {
    if (!this.enterTour(build)) return;
    if (this.tourS >= this.pathLength - 1e-3) this.tourS = 0; // at the end: from the start
    this.tour.playing = true;
    this.updateTimeline();
  }

  pauseTour() {
    if (!this.tour) return;
    this.tour.playing = false;
    this.updateTimeline();
  }

  // Timeline: jump to s metres along the path; the replay keeps playing if it was
  seekTour(s) {
    if (!this.enterTour()) return;
    this.tourS = THREE.MathUtils.clamp(s, 0, this.pathLength);
    this.tourDir = null; // look straight in the recorded direction, no smoothing lag
    this.updateTimeline();
  }

  // Along the path: what the robot's camera saw, or the model from the same place
  toggleReal() {
    const riding = this.tour && !this.tour.build;
    this.settings.real = !(this.settings.real && riding);
    this.saveSettings();
    if (this.settings.real && !riding) this.playTour(false);
    this.updateTimeline();
  }

  // The photo taken nearest to where the ride is. The next ones are loaded before they are needed
  placeReal() {
    const on = Boolean(this.settings.real && this.model?.meta.photos && this.tour && !this.tour.build);
    if (on) {
      const { i, f } = this.pathAt(this.tourS);
      const now = f < 0.5 ? i : i + 1;
      for (let k = now; k < Math.min(now + 8, this.path.length); k++) {
        if (this.realPhotos.has(k)) continue;
        const image = new Image();
        image.src = `${this.modelUrl()}/photo_${String(k).padStart(4, '0')}.jpg?${encodeURIComponent(this.model.meta.created || '')}`;
        this.realPhotos.set(k, image);
      }
      for (const k of this.realPhotos.keys()) if (k < now - 20 || k > now + 20) this.realPhotos.delete(k);
      const photo = this.realPhotos.get(now);
      const shown = this.el.real.querySelector('img');
      // until it is loaded the one before stays
      if (photo.complete && photo.naturalWidth && shown.src !== photo.src) shown.src = photo.src;
      this.el.real.hidden = !shown.src;
    } else if (!this.el.real.hidden) {
      this.el.real.hidden = true;
      this.el.real.querySelector('img').removeAttribute('src');
    }
    this.root.dataset.real = String(on && !this.el.real.hidden);
  }

  // Leaves the replay: the camera stays where it is, free to move again
  stopTour() {
    this.flight = null;
    if (!this.tour) return;
    const { build } = this.tour;
    this.tour = null;
    this.robot.visible = false;
    if (this.model) this.model.cloud.seenUntil = null;
    if (build) {
      this.updateTimeline();
      this.updateHint();
      return;
    }
    if (this.settings.mode === 'fly') this.fly.syncFromCamera();
    else this.setMode('orbit');
    this.updateTimeline();
    this.updateHint();
  }

  // Someone takes hold of the camera: ends the ride along the path, but not the build-up
  leavePath() {
    this.flight = null;
    if (this.tour?.build) this.tour.spin = false;
    else this.stopTour();
  }

  updateTimeline() {
    const len = this.pathLength || 0;
    this.updateMoving();
    this.el.timeline.hidden = !this.curve;
    if (!this.curve) return;
    const running = Boolean(this.tour?.playing);
    const playing = running && !this.tour.build;
    const building = running && this.tour.build;
    this.el.build.hidden = !this.model?.cloud.seen;
    this.el.build.replaceChildren(building ? '❚❚' : '▶', el('span', 'wide', building ? ' Pause' : ' Build up'), el('span', 'narrow', building ? '' : ' Build'));
    this.el.build.setAttribute('aria-label', building ? 'Pause' : 'Build up the model');
    this.el.build.setAttribute('aria-pressed', String(Boolean(this.tour?.build)));
    const real = Boolean(this.model?.meta.photos);
    this.el.realToggle.disabled = !real;
    this.el.realToggle.title = real ? 'Along the path, show the photos of the robot instead of the model'
      : 'This model has no photos of the path: build the point cloud again on the PC, or find its objects again';
    this.el.realToggle.setAttribute('aria-pressed', String(real && this.settings.real));
    this.el.play.replaceChildren(playing ? '❚❚' : '▶', el('span', 'wide', playing ? ' Pause' : ' Play path'));
    this.el.play.setAttribute('aria-label', playing ? 'Pause' : 'Play path');
    this.el.play.setAttribute('aria-pressed', String(Boolean(this.tour && !this.tour.build)));
    if (document.activeElement !== this.el.time || running) {
      this.el.time.value = Math.round(TIMELINE_STEPS * this.tourS / Math.max(len, 1e-6));
    }
    const { i, f } = this.pathAt(this.tourS);
    const driven = this.metres[i] + f * (this.metres[i + 1] - this.metres[i]);
    this.el.timeValue.textContent = `${driven.toFixed(1)} / ${this.metres[this.metres.length - 1].toFixed(1)} m`;
    if (this.tour) {
      const left = (len - this.tourS) / this.settings.speed;
      this.el.hint.textContent = this.tour.build
        ? `The model as the robot saw it · ${running ? `${formatDuration(left)} left at ${this.settings.speed.toFixed(2)} m/s` : 'paused'} · turn and zoom as you like`
        : `Camera path · ${playing ? `${formatDuration(left)} left at ` : 'paused · '}`
        + `${this.settings.speed.toFixed(2)} m/s · timeline: move along the path · wheel or slider: speed`
        + ' · drag the view to leave the path';
    }
  }

  // Where s on the timeline lies: between photo i and i + 1 of the path, at the share f
  pathAt(s) {
    let i = 0;
    while (i < this.steps.length - 2 && this.steps[i + 1] < s) i++;
    return { i, f: THREE.MathUtils.clamp((s - this.steps[i]) / (this.steps[i + 1] - this.steps[i]), 0, 1) };
  }

  updateTour(dt) {
    const t = this.tour;
    if (t.playing) {
      this.tourS += this.settings.speed * dt;
      if (this.tourS >= this.pathLength) {
        this.tourS = this.pathLength; // stays at the end: the timeline can take it back
        t.playing = false;
        this.updateTimeline();
      }
      t.shown += dt;
      if (t.shown > 0.1) {
        t.shown = 0;
        this.updateTimeline();
      }
    }
    const { i, f } = this.pathAt(this.tourS);
    const u = (i + f) / (this.path.length - 1);
    const pos = this.curve.getPoint(u);
    // view direction: the recorded camera directions, blended between the two nearest keyframes
    const dir = this.path[i].dir.clone().lerp(this.path[i + 1].dir, f).normalize();
    if (t.build) {
      this.robot.point(pos, dir);
      const done = this.tourS >= this.pathLength;
      this.model.cloud.seenUntil = done ? null : u;
      if (this.settings.mode === 'fly') {
        this.fly.update(dt);
        return;
      }
      if (t.spin && t.playing) {
        const from = this.camera.position.clone().sub(this.orbit.target).applyAxisAngle(UP, 0.12 * dt);
        this.camera.position.copy(this.orbit.target).add(from);
      }
      this.orbit.update();
      return;
    }
    // smoothed while playing, the robot turned in jerks
    this.tourDir = this.tourDir && t.playing ? this.tourDir.lerp(dir, Math.min(1, dt * 3)).normalize() : dir;
    this.camera.position.copy(pos);
    this.camera.lookAt(pos.clone().add(this.tourDir));
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.el.canvas;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  frame = (now) => {
    if (!this.running) return;
    this.raf = requestAnimationFrame(this.frame);
    const dt = Math.min(0.1, (now - (this.lastFrame || now)) / 1000);
    this.lastFrame = now;
    if (this.flight) this.updateFlight(dt);
    if (this.tour) this.updateTour(dt);
    else if (this.settings.mode === 'fly') this.fly.update(dt);
    else this.orbit.update();
    this.render();
    this.placeReal();
    if (this.wantShot) {
      this.wantShot = false;
      this.screenshot(); // right after drawing: the canvas is cleared once the frame is shown
    }
  };

  render() {
    const r = this.renderer;
    const cloud = this.dotsShown && this.model?.cloud;
    this.placeObjects();
    if (cloud) {
      const size = r.getDrawingBufferSize(new THREE.Vector2());
      cloud.updateScale(this.camera, size.y, r.getPixelRatio());
      if (this.settings.color === 'distance') this.updateDistance();
      this.edl.dotSize = cloud.size;
      this.edl.render(this.scene, this.camera);
    } else {
      r.render(this.scene, this.camera);
    }
    this.placeMeasure();
    const { clientWidth: w, clientHeight: h } = this.el.canvas;
    this.cutBox.place(this.camera, h);
    r.autoClear = false;
    r.render(this.overlay, this.camera);
    r.autoClear = true;
  }

  // The boxes and names, and the example objects
  placeObjects() {
    const { clientWidth: w, clientHeight: h } = this.el.canvas;
    const { show } = this;
    const until = this.tour?.build && this.tourS < this.pathLength ? this.pathAt(this.tourS) : null;
    const now = until ? (until.i + until.f) / (this.path.length - 1) : 1;
    const which = {
      kept: (object) => this.isSure(object),
      appeared: (object) => !until || (object.seen ?? 0) <= now,
      inside: (object) => this.cutBox.contains(object.center),
    };
    this.models.place(show === 'models' ? which : { ...which, kept: () => false });
    const clear = (!this.tour || this.tour.build) && !this.measure;
    this.boxes.place(this.camera, w, h, {
      ...which, shown: show === 'boxes' || this.settings.boxes && clear, outlines: show !== 'models',
    });
  }

  screenshot() {
    const name = (this.model?.name || '3D scan').replace(/[^\w .()-]+/g, '_');
    if (!this.el.real.hidden) {         // the photo that is shown
      fetch(this.el.real.querySelector('img').src).then((res) => res.blob()).then((blob) => this.saveBlob(blob, `${name}.jpg`))
        .catch(() => this.message('The photo could not be saved.', 'bad'));
      return;
    }
    this.renderer.domElement.toBlob((blob) => {
      if (!blob) {
        this.message('The browser gave no picture of the view.', 'bad');
        return;
      }
      this.saveBlob(blob, `${name}.png`);
    }, 'image/png');
  }

  saveBlob(blob, name) {
    const a = el('a');
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  }

  // ------------------------------------------------------------ lifecycle

  start() {
    if (!this.renderer) this.init();
    if (this.running) return;
    this.running = true;
    this.lastFrame = 0;
    this.resize();
    this.refresh();
    this.poll = setInterval(() => this.refresh(), POLL_MS);
    this.raf = requestAnimationFrame(this.frame);
  }

  stop() {
    this.running = false;
    cancelAnimationFrame(this.raf);
    clearInterval(this.poll);
    this.stopTour();
    this.stopMeasure();
    if (this.fly) this.fly.keys.clear();
  }
}
