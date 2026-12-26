// Example models in place of the scanned objects: a chair where a chair was found. They are made of
// simple shapes here, no files to load. Size and place come from the object's box, the colour from its
// dots, and the side it faces from where its high dots are (a backrest) or where the robot looked from.

import * as THREE from 'three';
import { FIRST_OBJECT, PARTS } from './points.js';
import { kindOf } from './insight.js';

const TILE = 0.1;           // m, the floor is drawn in squares of this size
const STANDS = 0.6;         // m, what stands on the floor and ends less than this above it reaches down to it
const TWINS = 0.45;         // of their width, closer together two chairs are one that was found twice
const DARK = '#2b2d33';
const METAL = '#9aa1ab';
const WOOD = '#a5794f';
const WHITE = '#eceae5';
const GLASS = '#9fc4dc';
const GREEN = '#4f8a4a';
const SKIN = '#d9ae8f';

// ------------------------------------------------------------------------------ shapes

const linear = (color) => (color.isColor ? color : new THREE.Color(color));
const shade = (color, by) => linear(color).clone().multiplyScalar(by);

// Collects shapes into one geometry with a colour per corner: one object is one draw call.
// x: to the right, y: to the front, z: up from the lower side; 0, 0 is the middle
class Shape {
  constructor() { this.parts = []; }

  add(geometry, color, matrix) {
    const g = geometry.index ? geometry.toNonIndexed() : geometry;
    g.applyMatrix4(matrix);
    this.parts.push([g, linear(color)]);
    return this;
  }

  // centre x y, lower side z, size
  box(color, x, y, z, w, d, h) {
    return this.add(new THREE.BoxGeometry(Math.max(w, 1e-3), Math.max(d, 1e-3), Math.max(h, 1e-3)), color, new THREE.Matrix4().makeTranslation(x, y, z + h / 2));
  }

  // upright, r: radius below, top: above
  tube(color, x, y, z, r, h, top = r, sides = 16) {
    const m = new THREE.Matrix4().makeTranslation(x, y, z + h / 2).multiply(new THREE.Matrix4().makeRotationX(Math.PI / 2));
    return this.add(new THREE.CylinderGeometry(top, r, h, sides), color, m);
  }

  // from a to b
  rod(color, a, b, r) {
    const [p, q] = [new THREE.Vector3(...a), new THREE.Vector3(...b)];
    const way = q.clone().sub(p);
    const turn = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), way.clone().normalize());
    return this.add(new THREE.CylinderGeometry(r, r, way.length(), 8), color,
      new THREE.Matrix4().compose(p.add(q).multiplyScalar(0.5), turn, new THREE.Vector3(1, 1, 1)));
  }

  // middle and half sizes
  ball(color, x, y, z, a, b = a, c = a) {
    return this.add(new THREE.SphereGeometry(1, 16, 12), color,
      new THREE.Matrix4().compose(new THREE.Vector3(x, y, z), new THREE.Quaternion(), new THREE.Vector3(a, b, c)));
  }

  geometry() {
    const count = this.parts.reduce((n, [g]) => n + g.attributes.position.count, 0);
    const [position, normal, color] = [0, 1, 2].map(() => new Float32Array(3 * count));
    let at = 0;
    for (const [g, c] of this.parts) {
      position.set(g.attributes.position.array, 3 * at);
      normal.set(g.attributes.normal.array, 3 * at);
      for (let i = 0; i < g.attributes.position.count; i++) c.toArray(color, 3 * (at + i));
      at += g.attributes.position.count;
      g.dispose();
    }
    const out = new THREE.BufferGeometry();
    out.setAttribute('position', new THREE.BufferAttribute(position, 3));
    out.setAttribute('normal', new THREE.BufferAttribute(normal, 3));
    out.setAttribute('color', new THREE.BufferAttribute(color, 3));
    return out;
  }
}

// ------------------------------------------------------------------------------ models

const { min, max, round, cos, sin, PI } = Math;

function legs(s, color, w, d, h, r) {
  for (const x of [-1, 1]) for (const y of [-1, 1]) s.box(color, x * (w / 2 - r), y * (d / 2 - r), 0, 2 * r, 2 * r, h);
}

function fronts(s, c, w, d, z, h, columns, rows, knob = METAL) {
  const [a, b] = [w / columns, h / rows];
  for (let i = 0; i < columns; i++) {
    for (let j = 0; j < rows; j++) {
      const x = -w / 2 + (i + 0.5) * a;
      s.box(shade(c, 1.12), x, d / 2 - 0.005, z + j * b + 0.008, a - 0.016, 0.02, b - 0.016);
      if (rows > 1) s.box(knob, x, d / 2 + 0.012, z + (j + 0.5) * b, min(0.14, a / 3), 0.015, 0.012);
      else s.box(knob, x + (i % 2 ? -1 : 1) * (a / 2 - 0.05), d / 2 + 0.012, z + b * 0.45, 0.012, 0.015, min(0.16, b / 4));
    }
  }
}

function chair(s, c, w, d, h) {
  const seat = h * 0.52;
  legs(s, shade(c, 0.6), w * 0.9, d * 0.9, seat, 0.018);
  s.box(c, 0, 0, seat, w * 0.94, d * 0.94, 0.05);
  s.box(c, 0, -d * 0.44, seat + 0.05, w * 0.9, 0.04, h - seat - 0.05);
}

function swivelChair(s, c, w, d, h) {
  const [seat, r] = [h * 0.5, min(w, d) * 0.45];
  for (let i = 0; i < 5; i++) {
    const a = 2 * PI * i / 5 + PI / 2;
    s.rod(DARK, [0, 0, 0.1], [r * cos(a), r * sin(a), 0.03], 0.018).ball(DARK, r * cos(a), r * sin(a), 0.025, 0.025);
  }
  s.tube(METAL, 0, 0, 0.08, 0.025, seat - 0.08);
  s.box(c, 0, 0, seat, w * 0.8, d * 0.78, 0.07);
  s.box(c, 0, -d * 0.38, seat + 0.1, w * 0.74, 0.06, h - seat - 0.1);
  for (const x of [-1, 1]) s.box(DARK, x * w * 0.43, -d * 0.02, seat + 0.18, 0.04, d * 0.45, 0.03).box(DARK, x * w * 0.43, -d * 0.1, seat, 0.03, 0.04, 0.18);
}

function sofa(s, c, w, d, h) {
  const [seat, arm] = [h * 0.5, min(0.18, w * 0.14)];
  const back = min(0.24, d * 0.28);
  s.box(shade(c, 0.8), 0, 0, 0.05, w, d, seat * 0.6);
  s.box(c, 0, -d / 2 + back / 2, seat * 0.6, w, back, h - seat * 0.6);
  for (const x of [-1, 1]) s.box(shade(c, 0.92), x * (w - arm) / 2, 0, 0.05, arm, d, h * 0.72);
  const n = max(1, round((w - 2 * arm) / 0.75));
  const a = (w - 2 * arm) / n;
  for (let i = 0; i < n; i++) s.box(shade(c, 1.12), -w / 2 + arm + (i + 0.5) * a, back / 2, seat * 0.6 + 0.05, a - 0.015, d - back - 0.02, seat * 0.4);
}

function stool(s, c, w, d, h) {
  legs(s, shade(c, 0.6), w * 0.8, d * 0.8, h - 0.04, 0.016);
  s.box(c, 0, 0, h - 0.05, w, d, 0.05);
}

const pouf = (s, c, w, d, h) => s.box(shade(c, 0.6), 0, 0, 0, w * 0.85, d * 0.85, 0.05).box(c, 0, 0, 0.05, w, d, h * 0.65).box(shade(c, 1.12), 0, 0, h * 0.65 + 0.05, w * 0.97, d * 0.97, max(0.02, h * 0.35 - 0.05));

function table(s, c, w, d, h) {
  legs(s, shade(c, 0.5), w * 0.94, d * 0.92, h - 0.04, 0.025);
  s.box(c, 0, 0, h - 0.04, w, d, 0.04);
}

function desk(s, c, w, d, h) {
  table(s, c, w, d, h);
  const a = min(0.42, w * 0.35);
  s.box(shade(c, 0.85), w / 2 - a / 2 - 0.03, 0, h * 0.25, a, d * 0.85, h * 0.75 - 0.04);
  const t = new Shape();
  fronts(t, shade(c, 0.85), a, d * 0.85, h * 0.25, h * 0.75 - 0.04, 1, 3);
  for (const [g, color] of t.parts) s.add(g, color, new THREE.Matrix4().makeTranslation(w / 2 - a / 2 - 0.03, 0, 0));
}

function bed(s, c, w, d, h) {
  // the longer side is where one lies: w is the narrow one here, see LONG
  const top = min(0.55, h * 0.6);
  s.box(WOOD, 0, 0, 0.08, w, d, top * 0.5).box(WOOD, 0, -d / 2 + 0.03, 0, w, 0.06, h);
  s.box(WHITE, 0, 0.02, 0.08 + top * 0.5, w * 0.96, d * 0.95, top * 0.4);
  s.box(c, 0, d * 0.13, top * 0.9 + 0.08, w * 0.98, d * 0.7, 0.06);
  const n = w > 1.2 ? 2 : 1;
  for (let i = 0; i < n; i++) s.box('#ffffff', (i - (n - 1) / 2) * w * 0.47, -d * 0.36, top * 0.9 + 0.08, min(0.7, w / n * 0.8), 0.36, 0.1);
}

function cabinet(s, c, w, d, h) {
  s.box(c, 0, 0, 0.04, w, d - 0.01, h - 0.04).box(DARK, 0, 0, 0, w * 0.96, d * 0.9, 0.04);
  fronts(s, c, w, d, 0.05, h - 0.07, max(1, round(w / 0.5)), h > 1.3 || h < 0.75 ? 1 : 2);
}

function drawers(s, c, w, d, h) {
  s.box(c, 0, 0, 0.04, w, d - 0.01, h - 0.04).box(DARK, 0, 0, 0, w * 0.96, d * 0.9, 0.04);
  fronts(s, c, w, d, 0.05, h - 0.07, max(1, round(w / 0.8)), max(2, round(h / 0.25)));
}

function shelf(s, c, w, d, h) {
  const t = 0.025;
  for (const x of [-1, 1]) s.box(c, x * (w - t) / 2, 0, 0, t, d, h);
  s.box(shade(c, 0.75), 0, -d / 2 + 0.005, 0, w, 0.01, h);
  const n = max(1, round(h / 0.35));
  for (let i = 0; i <= n; i++) s.box(c, 0, 0, i * (h - t) / n, w, d, t);
  // some books, the same ones each time
  const colors = ['#8a3b3b', '#3f5f8a', '#c9a24b', '#4c7a5a', '#6b4f7d', '#d5d0c4'];
  let k = 7;
  const next = () => { k = (k * 48271) % 2147483647; return k / 2147483647; };
  for (let i = 0; i < n; i++) {
    const room = (h - t) / n - t;
    if (room < 0.12) break;
    const end = -w / 2 + t + (w - 2 * t) * (0.35 + 0.5 * next());
    for (let x = -w / 2 + t + 0.01; x < end;) {
      const a = 0.02 + 0.03 * next();
      s.box(colors[Math.floor(next() * colors.length)], x + a / 2, -d * 0.08, i * (h - t) / n + t, a - 0.002, d * 0.7, min(0.3, room * (0.65 + 0.3 * next())));
      x += a;
    }
  }
}

const fridge = (s, c, w, d, h) => s.box(WHITE, 0, 0, 0.02, w, d - 0.03, h - 0.02).box('#f7f6f3', 0, d / 2 - 0.02, h * 0.36, w - 0.01, 0.04, h * 0.63).box('#f7f6f3', 0, d / 2 - 0.02, 0.04, w - 0.01, 0.04, h * 0.31).box(METAL, -w * 0.4, d / 2 + 0.02, h * 0.42, 0.02, 0.03, 0.35).box(METAL, -w * 0.4, d / 2 + 0.02, h * 0.18, 0.02, 0.03, 0.15);

function oven(s, c, w, d, h) {
  s.box(METAL, 0, 0, 0, w, d - 0.02, h).box(DARK, 0, d / 2 - 0.01, h * 0.12, w * 0.9, 0.02, h * 0.6).box(WHITE, 0, d / 2 + 0.015, h * 0.75, w * 0.8, 0.02, 0.02);
  for (const x of [-0.3, -0.1, 0.1, 0.3]) s.ball(DARK, x * w, d / 2, h * 0.88, 0.018);
}

function washer(s, c, w, d, h) {
  s.box(WHITE, 0, 0, 0, w, d - 0.02, h).box(DARK, w * 0.2, d / 2, h * 0.87, w * 0.4, 0.01, h * 0.07);
  s.rod(METAL, [0, d / 2 - 0.02, h * 0.45], [0, d / 2 + 0.01, h * 0.45], min(w, h) * 0.32).rod(GLASS, [0, d / 2 - 0.02, h * 0.45], [0, d / 2 + 0.018, h * 0.45], min(w, h) * 0.24);
}

function lamp(s, c, w, d, h, { hangs }) {
  const r = min(w, d) / 2;
  const shadeAt = h > 0.45 ? h - min(0.35, h * 0.4) : h * 0.3;
  if (hangs) {
    s.tube('#f6e7bf', 0, 0, 0, r, h * 0.7, r * 0.5).tube(DARK, 0, 0, h * 0.7, 0.006, h * 0.3);
    return;
  }
  s.tube(DARK, 0, 0, 0, r * 0.7, 0.02).tube(METAL, 0, 0, 0.02, 0.012, shadeAt).tube('#f6e7bf', 0, 0, shadeAt, r, h - shadeAt, r * 0.65);
}

function plant(s, c, w, d, h) {
  const [r, pot] = [min(w, d) / 2, min(0.35, h * 0.3)];
  s.tube('#b5673f', 0, 0, 0, min(r, pot) * 0.55, pot, min(r, pot) * 0.75).tube('#3e2c20', 0, 0, pot, min(r, pot) * 0.68, 0.005);
  for (let i = 0; i < 11; i++) {
    const [a, k] = [i * 2.4, (i + 1) / 11];
    const [x, y, z] = [cos(a) * w * 0.34 * (1.1 - k * 0.6), sin(a) * d * 0.34 * (1.1 - k * 0.6), pot + (h - pot) * (0.25 + 0.65 * k)];
    s.rod('#5d6b3a', [0, 0, pot], [x, y, z], 0.005).ball(shade(GREEN, 0.8 + 0.5 * (i % 3) / 2), x, y, z, w * 0.17, d * 0.17, (h - pot) * 0.13);
  }
}

function screen(s, c, w, d, h, { stands }) {
  const foot = stands ? h * 0.12 : 0;
  if (foot) s.box(DARK, 0, 0, 0, w * 0.35, max(d, 0.14), 0.015).box(DARK, 0, 0, 0, 0.05, 0.03, foot + 0.05);
  s.box(DARK, 0, 0, foot, w, 0.04, h - foot).box('#10151d', 0, 0.021, foot + 0.015, w - 0.03, 0.004, h - foot - 0.03);
}

function laptop(s, c, w, d, h) {
  s.box(METAL, 0, 0, 0, w, d, 0.018).box(DARK, 0, -d * 0.1, 0.018, w * 0.85, d * 0.45, 0.002);
  s.box(METAL, 0, -d / 2, 0.01, w, 0.012, max(h, 0.15)).box('#10151d', 0, -d / 2 + 0.008, 0.025, w * 0.94, 0.004, max(h, 0.15) - 0.03);
}

function frame(s, w, h, color, inside, bar = 0.03, deep = 0.03) {
  for (const x of [-1, 1]) s.box(color, x * (w - bar) / 2, 0, 0, bar, deep, h);
  s.box(color, 0, 0, 0, w, deep, bar).box(color, 0, 0, h - bar, w, deep, bar);
  s.box(inside, 0, 0, bar / 2, w - bar, deep * 0.4, h - bar);
}

const picture = (s, c, w, d, h) => { frame(s, w, h, DARK, WHITE, min(0.03, w * 0.1)); s.box(c, 0, 0.008, h * 0.16, w * 0.68, 0.006, h * 0.68); };
const mirror = (s, c, w, d, h) => frame(s, w, h, WOOD, '#c9dbe4', min(0.04, w * 0.1));

function windowPane(s, c, w, d, h) {
  const n = max(1, round(w / 0.9));
  frame(s, w, h, WHITE, GLASS, 0.06, 0.07);
  for (let i = 1; i < n; i++) s.box(WHITE, -w / 2 + i * w / n, 0, 0, 0.07, 0.07, h);
  for (let i = 0; i < n; i++) s.box(METAL, -w / 2 + (i + 1) * w / n - 0.05, 0.045, h * 0.45, 0.02, 0.03, 0.1);
}

const door = (s, c, w, d, h) => { frame(s, w, h, WHITE, shade(WHITE, 0.9), 0.07, 0.09); s.box(METAL, w / 2 - 0.16, 0.05, h * 0.5, 0.12, 0.03, 0.02).box(shade(WHITE, 0.78), 0, 0.02, h * 0.12, w * 0.55, 0.01, h * 0.3).box(shade(WHITE, 0.78), 0, 0.02, h * 0.55, w * 0.55, 0.01, h * 0.34); };
const doorway = (s, c, w, d, h) => { for (const x of [-1, 1]) s.box(WHITE, x * (w / 2 - 0.035), 0, 0, 0.07, 0.12, h); s.box(WHITE, 0, 0, h - 0.07, w, 0.12, 0.07); };

function curtain(s, c, w, d, h) {
  s.rod(METAL, [-w / 2, 0, h - 0.02], [w / 2, 0, h - 0.02], 0.012);
  const n = max(3, round(w / 0.09));
  for (let i = 0; i < n; i++) s.tube(shade(c, i % 2 ? 0.88 : 1.1), -w / 2 + (i + 0.5) * w / n, i % 2 ? 0.015 : -0.015, 0, w / n * 0.56, h - 0.03, w / n * 0.5, 8);
}

function radiator(s, c, w, d, h) {
  const n = max(3, round(w / 0.07));
  for (let i = 0; i < n; i++) s.box(WHITE, -w / 2 + (i + 0.5) * w / n, 0, h * 0.08, w / n * 0.7, min(d, 0.1), h * 0.9);
  for (const z of [0.12, 0.84]) s.box(WHITE, 0, 0, h * z, w, 0.04, h * 0.06);
}

const rug = (s, c, w, d) => s.box(c, 0, 0, 0, w, d, 0.012).box(shade(c, 1.3), 0, 0, 0.012, w * 0.86, d * 0.86, 0.002).box(c, 0, 0, 0.014, w * 0.8, d * 0.8, 0.002);

function open(s, c, w, d, h) {
  const t = 0.015;
  s.box(c, 0, 0, 0, w, d, t);
  for (const x of [-1, 1]) s.box(c, x * (w - t) / 2, 0, 0, t, d, h).box(c, 0, x * (d - t) / 2, 0, w, t, h).box(shade(c, 0.6), x * w * 0.5, 0, h * 0.72, 0.006, min(0.1, d / 3), 0.03);
}

const crate = (s, c, w, d, h) => s.box(c, 0, 0, 0, w * 0.96, d * 0.96, h * 0.88).box(shade(c, 0.75), 0, 0, h * 0.88, w, d, h * 0.12);
const carton = (s, c, w, d, h) => s.box('#b98f5f', 0, 0, 0, w, d, h).box('#d8c29a', 0, 0, h - 0.001, min(0.06, w / 4), d + 0.002, 0.003).box('#8f6c45', 0, 0, h - 0.002, w * 0.99, 0.004, 0.005);
const bin = (s, c, w, d, h) => { const r = min(w, d) / 2; s.tube(c, 0, 0, 0, r * 0.78, h * 0.9, r).tube(DARK, 0, 0, h * 0.9, r, h * 0.06, r * 0.85); };

function suitcase(s, c, w, d, h) {
  s.box(c, 0, 0, 0.04, w, d, h * 0.85 - 0.04);
  for (const x of [-0.3, 0, 0.3]) s.box(shade(c, 0.75), x * w, 0, 0.04, 0.02, d + 0.01, h * 0.85 - 0.04);
  for (const x of [-1, 1]) s.box(METAL, x * w * 0.2, 0, h * 0.85, 0.015, 0.015, h * 0.15).ball(DARK, x * w * 0.4, 0, 0.025, 0.025);
  s.box(DARK, 0, 0, h * 0.97, w * 0.42, 0.025, h * 0.03);
}

function backpack(s, c, w, d, h) {
  s.ball(c, 0, 0, h * 0.5, w / 2, d * 0.42, h / 2).box(c, 0, 0, 0, w * 0.86, d * 0.7, h * 0.55);
  s.box(shade(c, 0.75), 0, d * 0.38, h * 0.08, w * 0.6, d * 0.2, h * 0.36);
  for (const x of [-1, 1]) s.rod(DARK, [x * w * 0.25, -d * 0.36, h * 0.1], [x * w * 0.2, -d * 0.44, h * 0.85], 0.015);
}

function bag(s, c, w, d, h) {
  s.box(c, 0, 0, 0, w, d, h * 0.68);
  for (const y of [-1, 1]) for (const x of [-1, 1]) s.rod(shade(c, 0.6), [x * w * 0.25, y * d * 0.4, h * 0.66], [x * w * 0.1, y * d * 0.15, h], 0.01);
}

function clothes(s, c, w, d, h) {
  if (h < 0.7 * max(w, d)) {     // a pile
    for (let i = 0; i < 4; i++) s.box(shade(c, [1, 0.75, 1.25, 0.9][i]), (i % 2 - 0.5) * w * 0.05, 0, i * h / 4, w * (0.95 - i * 0.05), d * (0.95 - i * 0.05), h / 4 - 0.004);
    return;
  }
  const deep = min(d, 0.12);      // on a hanger
  s.box(c, 0, 0, 0, w * 0.62, deep, h * 0.86);
  for (const x of [-1, 1]) s.rod(c, [x * w * 0.27, 0, h * 0.8], [x * w * 0.44, 0, h * 0.35], min(w * 0.08, deep * 0.55));
  s.rod(METAL, [-w * 0.3, 0, h * 0.87], [0, 0, h * 0.94], 0.006).rod(METAL, [w * 0.3, 0, h * 0.87], [0, 0, h * 0.94], 0.006).rod(METAL, [0, 0, h * 0.94], [0, 0, h], 0.005);
}

function shoes(s, c, w, d, h) {
  for (const x of [-1, 1]) {
    const a = w * 0.42;
    s.box(shade(c, 0.5), x * w * 0.26, 0, 0, a, d, h * 0.15).ball(c, x * w * 0.26, d * 0.2, h * 0.3, a / 2, d * 0.3, h * 0.3).box(c, x * w * 0.26, -d * 0.22, h * 0.15, a * 0.85, d * 0.5, h * 0.85);
  }
}

const pillow = (s, c, w, d, h) => s.ball(c, 0, 0, h / 2, w * 0.5, d * 0.5, h / 2).box(c, 0, 0, h * 0.3, w * 0.86, d * 0.86, h * 0.4);

function bear(s, c, w, d, h) {
  const light = shade(c, 1.35);
  const r = min(w, h * 0.7) / 2;
  s.ball(c, 0, 0, h * 0.32, r * 0.72, min(d / 2, r * 0.7), h * 0.32).ball(light, 0, min(d / 2, r * 0.7) * 0.35, h * 0.32, r * 0.45, min(d / 2, r * 0.7) * 0.7, h * 0.22);
  s.ball(c, 0, 0, h * 0.75, r * 0.6, min(d / 2, r * 0.6), h * 0.2).ball(light, 0, min(d / 2, r * 0.6) * 0.8, h * 0.7, r * 0.22, r * 0.2, h * 0.07);
  for (const x of [-1, 1]) {
    s.ball(c, x * r * 0.45, 0, h * 0.93, r * 0.2, r * 0.1, h * 0.065).ball(DARK, x * r * 0.2, min(d / 2, r * 0.6) * 0.9, h * 0.79, h * 0.018);
    s.ball(c, x * r * 0.8, r * 0.15, h * 0.42, r * 0.2, r * 0.2, h * 0.15).ball(c, x * r * 0.5, r * 0.55, h * 0.1, r * 0.24, r * 0.4, h * 0.1);
  }
}

function person(s, c, w, d, h) {
  const r = min(0.11, h * 0.07);
  if (h < 1.1) {                  // sits
    s.box(c, 0, -d * 0.15, h * 0.12, min(w, 0.42), min(d, 0.24), h * 0.55).ball(SKIN, 0, -d * 0.15, h * 0.85, r, r, h * 0.13);
    for (const x of [-1, 1]) s.rod('#3b4660', [x * 0.1, -d * 0.1, h * 0.14], [x * 0.1, d * 0.42, h * 0.12], 0.06);
    return;
  }
  for (const x of [-1, 1]) s.rod('#3b4660', [x * 0.09, 0, 0], [x * 0.09, 0, h * 0.48], 0.07).rod(c, [x * 0.2, 0, h * 0.8], [x * 0.25, 0.03, h * 0.45], 0.04);
  s.box(c, 0, 0, h * 0.46, 0.36, 0.2, h * 0.37).ball(SKIN, 0, 0, h * 0.92, r, r, h * 0.08);
}

const toilet = (s, c, w, d, h) => s.box(WHITE, 0, -d * 0.4, h * 0.45, w, d * 0.2, h * 0.55).box(WHITE, 0, -d * 0.05, 0, w * 0.55, d * 0.6, h * 0.4).ball(WHITE, 0, d * 0.08, h * 0.42, w * 0.46, d * 0.4, h * 0.14).ball(shade(WHITE, 0.8), 0, d * 0.08, h * 0.52, w * 0.33, d * 0.28, h * 0.05);
const basin = (s, c, w, d, h) => { open(s, WHITE, w, d, h); s.rod(METAL, [0, -d * 0.4, h], [0, -d * 0.4, h + 0.15], 0.012).rod(METAL, [0, -d * 0.4, h + 0.15], [0, -d * 0.1, h + 0.13], 0.012); };
const speaker = (s, c, w, d, h) => { s.box(DARK, 0, 0, 0, w, d - 0.01, h); for (const [z, r] of [[0.32, 0.38], [0.76, 0.2]]) s.rod('#565b64', [0, d / 2 - 0.02, h * z], [0, d / 2 + 0.004, h * z], min(w, h * 0.6) * r); };
const printer = (s, c, w, d, h) => s.box(WHITE, 0, 0, 0, w, d, h * 0.8).box(DARK, 0, 0, h * 0.8, w * 0.96, d * 0.9, h * 0.2).box(DARK, 0, d / 2, h * 0.2, w * 0.7, 0.01, h * 0.2).box('#ffffff', 0, d / 2 + 0.04, h * 0.2, w * 0.55, 0.12, 0.006);
const toaster = (s, c, w, d, h) => s.box(METAL, 0, 0, h * 0.06, w, d, h * 0.9).box(DARK, 0, d * 0.18, h * 0.95, w * 0.75, d * 0.14, h * 0.02).box(DARK, 0, -d * 0.18, h * 0.95, w * 0.75, d * 0.14, h * 0.02).box(DARK, w / 2, 0, h * 0.6, 0.02, d * 0.25, h * 0.08);
const hood = (s, c, w, d, h) => s.box(METAL, 0, 0, 0, w, d, h * 0.2).box(METAL, 0, -d * 0.2, h * 0.2, w * 0.35, d * 0.5, h * 0.8);

function bicycle(s, c, w, d, h) {
  const r = min(h * 0.33, w * 0.2);
  const [a, b] = [-w / 2 + r, w / 2 - r];
  for (const x of [a, b]) {
    s.add(new THREE.TorusGeometry(r - 0.02, 0.018, 8, 28), DARK, new THREE.Matrix4().makeTranslation(x, 0, r).multiply(new THREE.Matrix4().makeRotationX(PI / 2)));
    for (let i = 0; i < 4; i++) s.rod(METAL, [x - r * cos(i * PI / 4), 0, r - r * sin(i * PI / 4)], [x + r * cos(i * PI / 4), 0, r + r * sin(i * PI / 4)], 0.002);
  }
  const [m, p, q] = [[a + (b - a) * 0.45, 0, r], [a + (b - a) * 0.32, 0, h * 0.85], [b - r * 0.45, 0, h * 0.85]];
  for (const [i, j] of [[[a, 0, r], m], [m, p], [p, q], [m, q], [[a, 0, r], p], [q, [b, 0, r]]]) s.rod(c, i, j, 0.014);
  s.box(DARK, p[0], 0, h * 0.88, 0.22, 0.1, 0.04).rod(DARK, [q[0], -0.25, h * 0.97], [q[0], 0.25, h * 0.97], 0.012).rod(METAL, q, [q[0], 0, h * 0.97], 0.012);
}

const wreath = (s, c, w, d, h) => { const r = min(w, h) / 2; s.add(new THREE.TorusGeometry(r * 0.75, r * 0.25, 10, 24), GREEN, new THREE.Matrix4().makeTranslation(0, 0, h / 2).multiply(new THREE.Matrix4().makeRotationX(PI / 2))); s.ball('#b23a3a', 0, r * 0.25, h / 2 - r * 0.75, r * 0.18); };
const stocking = (s, c, w, d, h) => s.box(WHITE, 0, 0, h * 0.82, w * 0.6, min(d, 0.06), h * 0.18).box(c, 0, 0, h * 0.2, w * 0.5, min(d, 0.05), h * 0.64).ball(c, w * 0.15, 0, h * 0.18, w * 0.4, min(d, 0.06) / 2, h * 0.17);
const block = (s, c, w, d, h) => s.box(c, 0, 0, 0, w, d, h);

// words: [model, what is special]. floor: stands on it. seat: its high dots are the back. free: stands at
// any angle, not along the walls. flat: against a
// wall, at most so thick. long: the front is a short side.
// The first line with a word that ends the object's name counts ("glass cabinet" is a cabinet)
const MODELS = [
  ['office chair, swivel chair, desk chair', swivelChair, { floor: true, seat: true, free: true }],
  ['sofa, couch, armchair, recliner chair, recliner, loveseat', sofa, { floor: true, seat: true }],
  ['chair', chair, { floor: true, seat: true, free: true }],
  ['stool', stool, { floor: true }], ['footstool, pouf, ottoman', pouf, { floor: true }],
  ['desk', desk, { floor: true }], ['table', table, { floor: true }],
  ['pet bed', pillow, { floor: true }], ['bed', bed, { floor: true, long: true, seat: true }],
  ['chest of drawers, nightstand, dresser, drawer, drawers', drawers, {}],
  ['shelf, bookshelf, bookcase, rack', shelf, {}],
  ['wardrobe, cabinet, cupboard, sideboard', cabinet, {}],
  ['refrigerator, fridge, freezer', fridge, { floor: true }], ['oven, stove, microwave, dishwasher', oven, {}],
  ['washing machine, dryer', washer, { floor: true }],
  ['lamp, light, lamp shade, lampshade, chandelier', lamp, {}], ['plant, flower, tree, bush', plant, {}],
  ['tv, monitor, screen, television', screen, { flat: 0.2 }], ['laptop, notebook', laptop, {}],
  ['picture, poster, calendar, painting, photo', picture, { flat: 0.03 }], ['mirror', mirror, { flat: 0.03 }],
  ['window', windowPane, { flat: 0.08 }], ['doorway', doorway, { flat: 0.12, floor: true }], ['door', door, { flat: 0.1, floor: true }],
  ['curtain, blind', curtain, { flat: 0.1 }], ['radiator', radiator, { flat: 0.12 }], ['rug, carpet, mat', rug, { floor: true, low: true }],
  ['trash bin, bucket, bin, vase', bin, {}], ['cardboard box, carton, package', carton, {}], ['storage box, box, crate', crate, {}],
  ['basket, tray', open, {}], ['suitcase', suitcase, {}], ['backpack', backpack, {}], ['bag', bag, {}],
  ['stocking, sock', stocking, {}], ['clothes, apron, towel, shorts, tie, blanket, jacket, shirt', clothes, {}],
  ['shoes, high heel, boots, shoe', shoes, {}], ['pillow, cushion', pillow, {}],
  ['toy, mouse, moose, hamster, cat, dog, bear, animal, horse, doll', bear, {}], ['person', person, { floor: true }],
  ['toilet', toilet, { floor: true }], ['sink, bathtub', basin, {}], ['speaker', speaker, {}], ['printer', printer, {}],
  ['toaster', toaster, {}], ['hood', hood, {}], ['bicycle, bike', bicycle, { floor: true }], ['wreath', wreath, { flat: 0.12 }],
].flatMap(([words, make, how]) => words.split(', ').map((word) => ({ word, make, how })));

const modelFor = (object) => {
  const name = kindOf(object.name).toLowerCase();     // a new name counts, too
  for (const text of [name, (object.label || '').toLowerCase()]) {
    const found = MODELS.filter(({ word }) => text === word || text.endsWith(` ${word}`)).sort((a, b) => b.word.length - a.word.length)[0];
    if (found) return found;
  }
  return { make: block, how: {} };
};

// ------------------------------------------------------------------------------ in the scan

export class ObjectModels {
  constructor(scene) {
    this.group = new THREE.Group();
    this.group.visible = false;
    scene.add(this.group);
    const sun = new THREE.DirectionalLight(0xffffff, 1.7);
    sun.position.set(-2, -3, 5);
    this.group.add(new THREE.HemisphereLight(0xffffff, 0x8d8a86, 1.9), sun);
    this.clip = [new THREE.Plane(new THREE.Vector3(0, 0, -1), 1e9), new THREE.Plane(new THREE.Vector3(0, 0, 1), 1e9)];
    this.items = [];
    this.room = [];
    this.selected = null;
  }

  material(more) {
    return new THREE.MeshLambertMaterial({ clippingPlanes: this.clip, ...more });
  }

  // Heights to show
  setClip(low, high) {
    this.clip[0].constant = high;
    this.clip[1].constant = -low;
  }

  // cloud: PointCloud with segments. scene: scene.json. eyes: places [x, y, z] the robot looked from
  set(objects, cloud, scene, eyes = []) {
    this.clear();
    if (!scene) return;
    const floor = scene.floor?.z ?? 0;
    const dots = cloud?.segments ? this.read(objects, cloud, floor) : { looks: new Map(), tiles: new Map() };
    this.addRoom(scene, floor, dots);
    for (const object of objects) {
      const { make, how } = modelFor(object);
      const look = dots.looks.get(object.segment);
      const { matrix, w, d, h, hangs, stands } = this.fit(object, how, look, floor, scene, eyes);
      const color = look?.n ? natural(look) : new THREE.Color(0x9a958c);
      const shape = new Shape();
      make(shape, color, w, d, h, { hangs, stands });
      const mesh = new THREE.Mesh(shape.geometry(), this.material({ vertexColors: true, side: THREE.DoubleSide }));
      mesh.matrixAutoUpdate = false;
      mesh.matrix.copy(matrix);
      mesh.userData.object = object;
      this.group.add(mesh);
      const twins = !how.free ? [] : this.items.filter((i) => i.free && Math.hypot(i.object.center[0] - object.center[0],
        i.object.center[1] - object.center[1]) < TWINS * Math.max(object.size[0], object.size[1]));
      this.items.push({ object, mesh, twins, free: how.free });
    }
    this.select(this.selected);
  }

  // One pass over all dots: per object their mean colour and where the high ones are, and the floor
  read(objects, { positions, colors, segments, count }, floor) {
    const looks = new Map(objects.map((o) => [o.segment, { n: 0, r: 0, g: 0, b: 0, high: 0, x: 0, y: 0, low: 0, lx: 0, ly: 0, over: o.center[2] + 0.2 * o.size[2], tall: o.size[2] }]));
    const tiles = new Map();
    for (let i = 0; i < count; i++) {
      const segment = segments[i];
      const j = 3 * i;
      if (segment === PARTS.floor) {
        const key = `${Math.floor(positions[j] / TILE)},${Math.floor(positions[j + 1] / TILE)}`;
        if (Math.abs(positions[j + 2] - floor) < 0.1) tiles.set(key, (tiles.get(key) || 0) + 1);
      }
      if (segment < FIRST_OBJECT) continue;
      const look = looks.get(segment);
      if (!look) continue;
      look.n++;
      look.r += colors[j]; look.g += colors[j + 1]; look.b += colors[j + 2];
      if (positions[j + 2] > look.over) { look.high++; look.x += positions[j]; look.y += positions[j + 1]; }
      else if (positions[j + 2] > look.over - 0.45 * look.tall) { look.low++; look.lx += positions[j]; look.ly += positions[j + 1]; }
    }
    return { looks, tiles };
  }

  addRoom(scene, floor, { tiles }) {
    const outline = roomShapes(scene.walls || []);
    if (outline.length) {
      const mesh = new THREE.Mesh(new THREE.ShapeGeometry(outline), this.material({ color: 0x8f867b, side: THREE.DoubleSide }));
      mesh.position.z = floor;
      this.room.push(mesh);
    }
    const places = outline.length ? [] : [...tiles].filter(([, n]) => n >= 3).map(([key]) => key.split(',').map(Number));
    if (places.length) {
      const mesh = new THREE.InstancedMesh(new THREE.PlaneGeometry(TILE, TILE), this.material({ color: 0x8f867b }), places.length);
      places.forEach(([x, y], i) => mesh.setMatrixAt(i, new THREE.Matrix4().makeTranslation((x + 0.5) * TILE, (y + 0.5) * TILE, floor)));
      mesh.frustumCulled = false;
      this.room.push(mesh);
    }
    for (const { from, to, z } of scene.walls || []) {
      const way = [to[0] - from[0], to[1] - from[1]];
      const wall = new THREE.Mesh(new THREE.PlaneGeometry(Math.hypot(...way), z[1] - floor),
        this.material({ color: 0xcfd6df, transparent: true, opacity: 0.22, depthWrite: false, side: THREE.DoubleSide }));
      wall.position.set((from[0] + to[0]) / 2, (from[1] + to[1]) / 2, (floor + z[1]) / 2);
      wall.rotation.set(Math.PI / 2, Math.atan2(way[1], way[0]), 0);
      wall.renderOrder = 2;
      this.room.push(wall);
    }
    this.hasFloor = places.length + outline.length > 0;
    if (this.room.length) this.group.add(...this.room);
  }

  // Place, size and direction of the model in its box
  fit({ center: [x, y, z], size, yaw }, how, look, floor, scene, eyes) {
    let [low, high] = [z - size[2] / 2, z + size[2] / 2];
    if (how.floor && low - floor < STANDS) low = floor;
    if (how.low) high = low + 0.02;
    // to where it should face: away from its high part, or to where the robot saw it from
    let [fx, fy] = [0, 0];
    if (how.seat && look?.high > 20) {
      const [sx, sy] = look.low > 20 ? [look.lx / look.low, look.ly / look.low] : [x, y];     // the seat
      [fx, fy] = [sx - look.x / look.high, sy - look.y / look.high];
    }
    const known = Math.hypot(fx, fy) >= 0.06 * Math.max(size[0], size[1]);
    if (!known) {
      [fx, fy] = [0, 0];
      for (const eye of eyes) {
        const [a, b] = [eye[0] - x, eye[1] - y];
        const far = Math.max(0.3, Math.hypot(a, b));
        if (far < 5) { fx += a / far ** 3; fy += b / far ** 3; }
      }
    }
    let best = null;
    for (let k = 0; k < 4; k++) {
      const turn = yaw + k * Math.PI / 2;
      const [w, d] = k % 2 ? [size[1], size[0]] : [size[0], size[1]];
      let value = -Math.sin(turn) * fx + Math.cos(turn) * fy;
      const size_ = 10 * Math.hypot(fx, fy) + 1;
      if (how.flat && d > w || how.long && w > 1.1 * d) value -= size_;
      if (!how.flat && !how.long && !how.seat && d > 1.6 * w) value -= size_;   // cupboards open at a long side
      if (!best || value > best.value + 1e-9) best = { value, turn, w, d };
    }
    if (how.free && known) {
      // turned in its box: a smaller square with the same box around it
      const turn = Math.atan2(-fx, fy);
      const wide = Math.abs(Math.cos(turn - yaw)) + Math.abs(Math.sin(turn - yaw));
      const side = Math.max(0.4, (size[0] + size[1]) / 2 / wide);
      best = { turn, w: Math.min(side, 0.7), d: Math.min(side, 0.7) };
    }
    const { turn, w, d } = best;
    const deep = how.flat ? Math.min(d, how.flat) : d;
    const ceiling = scene.ceiling?.z;
    return {
      matrix: new THREE.Matrix4().makeRotationZ(turn).setPosition(x, y, low),
      w: Math.max(w, 0.04), d: Math.max(deep, 0.02), h: Math.max(high - low, 0.01),
      hangs: ceiling != null && ceiling - high < 0.5 && low - floor > 1, stands: size[2] < 0.6,
    };
  }

  clear() {
    for (const { mesh } of this.items) this.drop(mesh);
    for (const mesh of this.room) this.drop(mesh);
    this.items = [];
    this.room = [];
    this.hasFloor = false;
  }

  drop(mesh) {
    this.group.remove(mesh);
    mesh.geometry.dispose();
    mesh.material.dispose();
    mesh.dispose?.();
  }

  select(segment) {
    this.selected = segment;
    for (const { object, mesh } of this.items) mesh.material.color.setScalar(segment == null || object.segment === segment ? 1 : 0.3);
  }

  // per frame, as ObjectBoxes.place
  place({ kept, appeared, inside }) {
    for (const { object, mesh, twins } of this.items) {
      mesh.visible = kept(object) && appeared(object) && inside(object) && !twins.some((t) => t.mesh.visible);
    }
  }

  // What is at a pixel: {point, object}, object null for floor and walls. null: nothing
  hit(camera, x, y, width, height) {
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(x / width * 2 - 1, 1 - y / height * 2), camera);
    const shown = (h) => this.clip.every((plane) => plane.distanceToPoint(h.point) >= 0);
    const all = ray.intersectObjects([...this.items.map((i) => i.mesh), ...this.room].filter((m) => m.visible), false).filter(shown);
    const first = all.find((h) => h.object.userData.object) || all[0];
    return first ? { point: first.point.clone(), object: first.object.userData.object || null } : null;
  }
}

// The floor between the outer walls, which run with the inside on their left: around each room, and the
// other way around what is not part of it. []: a scan without closed walls
function roomShapes(walls) {
  const rest = walls.filter((w) => w.outer);
  const loops = [];
  while (rest.length) {
    const loop = [rest.shift()];
    for (;;) {
      const end = loop[loop.length - 1].to;
      const next = rest.findIndex((w) => Math.hypot(w.from[0] - end[0], w.from[1] - end[1]) < 0.02);
      if (next < 0) break;
      loop.push(rest.splice(next, 1)[0]);
    }
    if (loop.length > 3) loops.push(loop.map((w) => new THREE.Vector2(...w.from)));
  }
  const holes = loops.filter((l) => THREE.ShapeUtils.area(l) < 0);
  return loops.filter((l) => THREE.ShapeUtils.area(l) > 0).map((l) => {
    const shape = new THREE.Shape(l);
    shape.holes = holes.map((h) => new THREE.Path(h));
    return shape;
  });
}

// The mean colour of the dots, not too dark: the photos were taken in shadow, too
function natural({ n, r, g, b }) {
  const top = Math.max(r, g, b) / n;
  const by = Math.min(2.2, Math.max(1, 120 / Math.max(top, 1))) / n / 255;
  return new THREE.Color().setRGB(Math.min(1, r * by), Math.min(1, g * by), Math.min(1, b * by), THREE.SRGBColorSpace);
}
