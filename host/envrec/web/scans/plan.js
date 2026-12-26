// The outline of the rooms from a horizontal slice of the point cloud, with few straight edges.
//
// 1. Cut out the slice between 1.0 and 1.5 m: above most furniture, below sloped ceilings.
// 2. Turn it so that the walls run along x and y.
// 3. From every place of the camera path, look around until the first dots: what lies before them
//    is room. All these views together are the area of the rooms.
// 4. Find the few lines along x and y on which the border of this area runs. They cut the plan into
//    rectangles, and a rectangle that is mostly room belongs to it. So the outline is always
//    closed, has right angles only, and no edge shorter than the lines are apart.

import { css } from './insight.js';
import { segmentColor } from './points.js';

const SLICE = [1.0, 1.5];  // m above the floor
const CELL = 0.04;         // m, size of a cell of the grid
const REACH = 8;           // m, how far a view goes
const APART = 0.3;         // m between two parallel wall lines
const BORDER = 0.12;       // m2 that a metre of border on the line counts
const UPRIGHT = 5;         // of 16 layers of the slice that a wall fills at least
const WORTH = 0.35;        // m2 that a line must put right, or the plan is simpler without it
const OPEN = 0.2;          // edges with dots along less than this share are drawn dashed
const PARALLEL = 20 * Math.PI / 180; // objects turned less than this against the walls are straightened
const MAX_SHIFT = 0.6;     // m that an object is moved at most to be inside
const WALL = 0.04;         // m, half the thickness of a drawn wall
const NEAR = 0.14;         // m: dots this close to an edge confirm it

// The angle (rad) in which the dots pile up in the sharpest lines: that of the walls
function wallAngle(points) {
  const step = Math.max(1, Math.floor(points.length / 12000));
  const some = points.filter((_, i) => i % step === 0);
  const sharpness = (angle) => {
    const [c, s] = [Math.cos(angle), Math.sin(angle)];
    let sum = 0;
    for (const along of [(p) => p[0] * c + p[1] * s, (p) => p[1] * c - p[0] * s]) {
      const count = new Map();
      for (const p of some) {
        const bin = Math.round(along(p) / 0.03);
        count.set(bin, (count.get(bin) || 0) + 1);
      }
      for (const n of count.values()) sum += n * n;
    }
    return sum;
  };
  const best = (from, to, by) => {
    let [angle, top] = [from, -1];
    for (let a = from; a <= to; a += by) {
      const value = sharpness(a);
      if (value > top) [angle, top] = [a, value];
    }
    return angle;
  };
  const deg = Math.PI / 180;
  const rough = best(-45 * deg, 44 * deg, deg);
  return best(rough - deg, rough + deg, 0.1 * deg);
}

// positions: x y z of every dot, eyes: [[x, y]] along the camera path.
// Returns {angle, loops: [[[x, y], ...]], edges: [{from, to, seen}], inner: [{from, to}], area}
// in coordinates turned by angle, or null
export function outline(positions, eyes, floorZ = 0) {
  const slice = [];
  for (let i = 0; i < positions.length; i += 3) {
    const z = positions[i + 2] - floorZ;
    if (z >= SLICE[0] && z < SLICE[1]) slice.push([positions[i], positions[i + 1], z]);
  }
  if (slice.length < 200 || !eyes.length) return null;
  const angle = wallAngle(slice);
  const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
  const turn = ([x, y]) => [x * cos + y * sin, y * cos - x * sin];
  const dots = slice.map((dot) => [...turn(dot), dot[2]]);
  const every = Math.ceil(eyes.length / 120); // enough for long scans
  const from = eyes.filter((_, i) => i % every === 0).map(turn);

  // the grid
  let [x0, y0, x1, y1] = [Infinity, Infinity, -Infinity, -Infinity];
  for (const [x, y] of [...dots, ...from]) {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x);
    y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  [x0, y0, x1, y1] = [x0 - 0.5, y0 - 0.5, x1 + 0.5, y1 + 0.5];
  const [w, h] = [Math.ceil((x1 - x0) / CELL), Math.ceil((y1 - y0) / CELL)];
  // Only what stands upright is a wall: dots at many heights above each other. A sloped ceiling or a
  // table top has them at one or two
  const heights = new Uint32Array(w * h);
  const layer = (SLICE[1] - SLICE[0]) / 16;
  for (const [x, y, z] of dots) heights[Math.floor((y - y0) / CELL) * w + Math.floor((x - x0) / CELL)] |= 1 << Math.floor((z - SLICE[0]) / layer);
  const upright = heights.map((bits) => {
    let n = 0;
    for (let b = bits; b; b &= b - 1) n++;
    return n >= UPRIGHT ? 1 : 0;
  });
  const wall = (cx, cy) => cx >= 0 && cy >= 0 && cx < w && cy < h && upright[cy * w + cx] === 1;

  // what the camera sees from each place
  const room = new Uint8Array(w * h);
  const RAYS = 720;
  for (const [ex, ey] of from) {
    const hits = [];
    for (let k = 0; k < RAYS; k++) {
      const [dx, dy] = [Math.cos(2 * Math.PI * k / RAYS), Math.sin(2 * Math.PI * k / RAYS)];
      for (let r = 0.1; r < REACH; r += CELL / 2) {
        const [cx, cy] = [Math.floor((ex + dx * r - x0) / CELL), Math.floor((ey + dy * r - y0) / CELL)];
        if (wall(cx, cy)) { hits.push([ex + dx * r, ey + dy * r]); break; }
      }
    }
    if (hits.length < RAYS / 4) continue;
    fill(hits, (cx, cy) => { room[cy * w + cx] = 1; });
  }
  // even-odd filling of a polygon; directions without dots are bridged by a straight edge
  function fill(polygon, paint) {
    for (let cy = 0; cy < h; cy++) {
      const y = y0 + (cy + 0.5) * CELL;
      const cuts = [];
      for (let i = 0; i < polygon.length; i++) {
        const [a, b] = [polygon[i], polygon[(i + 1) % polygon.length]];
        if ((a[1] > y) !== (b[1] > y)) cuts.push(a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0]));
      }
      cuts.sort((a, b) => a - b);
      for (let i = 0; i + 1 < cuts.length; i += 2) {
        const last = Math.min(w - 1, Math.floor((cuts[i + 1] - x0) / CELL));
        for (let cx = Math.max(0, Math.ceil((cuts[i] - x0) / CELL)); cx <= last; cx++) paint(cx, cy);
      }
    }
  }

  // Lines on which the border of the room could run, the best supported first
  const at = (cx, cy) => (cx >= 0 && cy >= 0 && cx < w && cy < h ? room[cy * w + cx] : 0);
  const candidates = (n, border) => {
    const support = new Float64Array(n + 1);
    border(support);
    const smooth = Array.from(support, (_, i) => [-2, -1, 0, 1, 2].reduce((sum, d) => sum + (support[i + d] || 0) * (3 - Math.abs(d)) / 3, 0));
    return smooth.map((v, i) => [i, v]).filter(([i, v]) => v > 0 && v >= (smooth[i - 1] || 0) && v >= (smooth[i + 1] || 0));
  };
  const options = [
    candidates(w, (s) => { for (let cy = 0; cy < h; cy++) for (let cx = 0; cx <= w; cx++) if (at(cx - 1, cy) !== at(cx, cy)) s[cx]++; }),
    candidates(h, (s) => { for (let cx = 0; cx < w; cx++) for (let cy = 0; cy <= h; cy++) if (at(cx, cy - 1) !== at(cx, cy)) s[cy]++; }),
  ];
  // cells of the room up to (cx, cy), to count them in any rectangle at once
  const sums = new Int32Array((w + 1) * (h + 1));
  for (let cy = 0; cy < h; cy++) for (let cx = 0; cx < w; cx++) {
    sums[(cy + 1) * (w + 1) + cx + 1] = room[cy * w + cx] + sums[cy * (w + 1) + cx + 1] + sums[(cy + 1) * (w + 1) + cx] - sums[cy * (w + 1) + cx];
  }
  const cells = (i0, j0, i1, j1) => sums[j1 * (w + 1) + i1] - sums[j0 * (w + 1) + i1] - sums[j1 * (w + 1) + i0] + sums[j0 * (w + 1) + i0];
  // m2 that are wrong if every rectangle between the lines is all room or none, less what the lines
  // gain by running along real borders
  const cost = ([gx, gy]) => {
    let wrong = 0;
    const [ax, ay] = [[0, ...gx.map((o) => o[0]), w], [0, ...gy.map((o) => o[0]), h]];
    for (let j = 0; j + 1 < ay.length; j++) for (let i = 0; i + 1 < ax.length; i++) {
      const [n, all] = [cells(ax[i], ay[j], ax[i + 1], ay[j + 1]), (ax[i + 1] - ax[i]) * (ay[j + 1] - ay[j])];
      wrong += Math.min(n, all - n);
    }
    const on = [...gx, ...gy].reduce((sum, o) => sum + o[1], 0);
    return wrong * CELL * CELL + WORTH * (gx.length + gy.length) - BORDER * on * CELL;
  };
  // add the most useful line, or take away a needless one, until nothing gets better
  const gap = APART / CELL;
  let chosen = [[], []];
  let now = cost(chosen);
  for (let round = 0; round < 80; round++) {
    let better = null;
    const attempt = (lines) => {
      const value = cost(lines);
      if (value < now - 1e-6 && (!better || value < better.value)) better = { lines, value };
    };
    // with this line, which replaces those closer than APART
    const plus = (list, option) => [...list.filter((o) => o !== option && Math.abs(o[0] - option[0]) >= gap), option].sort((a, b) => a[0] - b[0]);
    for (const k of [0, 1]) {
      const swap = (list) => (k ? [chosen[0], list] : [list, chosen[1]]);
      for (const option of options[k]) if (!chosen[k].includes(option)) attempt(swap(plus(chosen[k], option)));
      for (const o of chosen[k]) attempt(swap(chosen[k].filter((other) => other !== o)));
    }
    if (!better) { // a niche needs two new lines at once
      const [best0, best1] = options.map((list) => [...list].sort((a, b) => b[1] - a[1]).slice(0, 30));
      for (const o0 of best0) for (const o1 of best1) attempt([plus(chosen[0], o0), plus(chosen[1], o1)]);
    }
    if (!better) break;
    chosen = better.lines;
    now = better.value;
  }
  const [xs, ys] = chosen.map((list) => list.map((o) => o[0]));
  if (xs.length < 2 || ys.length < 2) return null;

  // the rectangles between them
  const [nx, ny] = [xs.length - 1, ys.length - 1];
  const inside = Array.from({ length: ny }, (_, j) => Array.from({ length: nx }, (__, i) => {
    let sum = 0;
    for (let cy = ys[j]; cy < ys[j + 1]; cy++) for (let cx = xs[i]; cx < xs[i + 1]; cx++) sum += room[cy * w + cx];
    return sum > 0.5 * (xs[i + 1] - xs[i]) * (ys[j + 1] - ys[j]);
  }));
  const isIn = (i, j) => i >= 0 && j >= 0 && i < nx && j < ny && inside[j][i];
  // only the largest connected part, and no holes (something tall in the middle of the room)
  const parts = (value) => {
    const seen = new Set();
    const all = [];
    for (let j = -1; j <= ny; j++) for (let i = -1; i <= nx; i++) {
      if (Boolean(isIn(i, j)) !== value) continue;
      if (seen.has(`${i},${j}`)) continue;
      const part = [];
      const todo = [[i, j]];
      seen.add(`${i},${j}`);
      while (todo.length) {
        const [a, b] = todo.pop();
        part.push([a, b]);
        for (const [c, d] of [[a + 1, b], [a - 1, b], [a, b + 1], [a, b - 1]]) {
          if (c < -1 || d < -1 || c > nx || d > ny || seen.has(`${c},${d}`) || Boolean(isIn(c, d)) !== value) continue;
          seen.add(`${c},${d}`);
          todo.push([c, d]);
        }
      }
      all.push(part);
    }
    return all;
  };
  const size = (part) => part.reduce((sum, [i, j]) => sum + (xs[i + 1] - xs[i]) * (ys[j + 1] - ys[j]), 0);
  const rooms = parts(true).sort((a, b) => size(b) - size(a));
  if (!rooms.length) return null;
  for (const part of rooms.slice(1)) for (const [i, j] of part) inside[j][i] = false;
  for (const part of parts(false)) {
    if (!part.some(([i, j]) => i < 0 || j < 0 || i >= nx || j >= ny)) for (const [i, j] of part) inside[j][i] = true;
  }

  // walk around the border, the room on the left; straight runs become one edge
  const next = new Map();
  const add = (a, b) => { const key = a.join(); next.set(key, [...(next.get(key) || []), b]); };
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    if (!isIn(i, j)) continue;
    if (!isIn(i, j - 1)) add([i, j], [i + 1, j]);
    if (!isIn(i + 1, j)) add([i + 1, j], [i + 1, j + 1]);
    if (!isIn(i, j + 1)) add([i + 1, j + 1], [i, j + 1]);
    if (!isIn(i - 1, j)) add([i, j + 1], [i, j]);
  }
  const X = (i) => x0 + xs[i] * CELL;
  const Y = (j) => y0 + ys[j] * CELL;
  const loops = [];
  while (next.size) {
    const start = next.keys().next().value;
    const loop = [];
    let key = start;
    let came = null;
    do {
      const ways = next.get(key);
      const here = key.split(',').map(Number);
      // where two rooms touch at a corner: turn left, that stays in the same room
      let pick = 0;
      if (ways.length > 1 && came) pick = ways.findIndex((b) => came[0] * (b[1] - here[1]) - came[1] * (b[0] - here[0]) > 0);
      const [to] = ways.splice(Math.max(0, pick), 1);
      if (!ways.length) next.delete(key);
      const way = [Math.sign(to[0] - here[0]), Math.sign(to[1] - here[1])];
      if (!came || came[0] !== way[0] || came[1] !== way[1]) loop.push(here);
      came = way;
      key = to.join();
    } while (key !== start);
    if (loop.length > 2) { // the start may lie in the middle of an edge
      const [a, b, c] = [loop[loop.length - 1], loop[0], loop[1]];
      if ((a[0] === b[0] && b[0] === c[0]) || (a[1] === b[1] && b[1] === c[1])) loop.shift();
    }
    loops.push(loop.map(([i, j]) => [X(i), Y(j)]));
  }

  // how much of an edge has dots next to it
  const near = Math.round(NEAR / CELL);
  const covered = (a, b) => {
    const steps = Math.max(1, Math.round(Math.hypot(b[0] - a[0], b[1] - a[1]) / CELL));
    const vertical = Math.abs(b[0] - a[0]) < 1e-6;
    const out = [];
    for (let s = 0; s < steps; s++) {
      const [cx, cy] = [0, 1].map((k) => Math.floor((a[k] + (b[k] - a[k]) * (s + 0.5) / steps - [x0, y0][k]) / CELL));
      let any = false;
      for (let d = -near; d <= near && !any; d++) any = vertical ? wall(cx + d, cy) : wall(cx, cy + d);
      out.push(any);
    }
    return out;
  };
  const edges = loops.flatMap((loop) => loop.map((a, i) => {
    const b = loop[(i + 1) % loop.length];
    const c = covered(a, b);
    return { from: a, to: b, length: Math.hypot(b[0] - a[0], b[1] - a[1]), seen: c.filter(Boolean).length / c.length };
  }));

  // Walls between rooms: straight rows of dots of at least 0.8 m inside the outline, not beside one of
  // its edges, and with room on both sides. The longest first; the other face of the same wall is dropped
  const rows = [];
  const inRoom = (cx, cy) => {
    const [i, j] = [xs.findIndex((x, k) => cx >= x && cx < xs[k + 1]), ys.findIndex((y, k) => cy >= y && cy < ys[k + 1])];
    return isIn(i, j);
  };
  const side = Math.round(APART / CELL);
  for (const upward of [true, false]) {
    const [lines, along] = upward ? [w, h] : [h, w];
    const cell = (f, line, a) => (upward ? f(line, a) : f(a, line));
    for (let line = 0; line < lines; line++) {
      let [begin, end, free] = [-1, -1, 0];
      for (let a = 0; a <= along; a++) {
        const hit = a < along && cell(inRoom, line, a) && [-1, 0, 1].some((d) => cell(wall, line + d, a));
        if (hit) {
          if (begin < 0) [begin, free] = [a, 0];
          end = a;
          if (cell(at, line - side, a) && cell(at, line + side, a)) free++;
        } else if (begin >= 0 && (a - end) * CELL > 0.2) {
          const length = (end + 1 - begin) * CELL;
          if (length >= 0.8 && free * CELL > 0.6 * length) rows.push({ upward, line, begin, end: end + 1, length });
          begin = -1;
        }
      }
    }
  }
  rows.sort((a, b) => b.length - a.length);
  const inner = [];
  for (const r of rows) {
    if (inner.some((o) => o.upward === r.upward && Math.abs(o.line - r.line) < side && o.begin < r.end && r.begin < o.end)) continue;
    const point = (a) => (r.upward ? [x0 + (r.line + 0.5) * CELL, y0 + a * CELL] : [x0 + a * CELL, y0 + (r.line + 0.5) * CELL]);
    inner.push({ ...r, from: point(r.begin), to: point(r.end) });
  }
  let area = 0;
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) if (isIn(i, j)) area += (X(i + 1) - X(i)) * (Y(j + 1) - Y(j));
  return { angle, loops, edges, inner, area };
}

// Is a point inside the outline? All edges are upright or level
const within = (loops) => {
  const upright = loops.flatMap((loop) => loop.map((a, i) => [a, loop[(i + 1) % loop.length]])).filter(([a, b]) => a[1] !== b[1]);
  return ([x, y]) => upright.filter(([a, b]) => (a[1] > y) !== (b[1] > y) && a[0] > x).length % 2 === 1;
};

// An object where it fits into the plan. The walls of the plan are simplified and the boxes are not
// exact, so things at a wall would stick through it. Boxes along the walls, except for a few
// degrees, are turned parallel to them; each moves the shortest way into the room, but not if only a
// small part of it is outside: that is cut off. Null if it isn't in the room: seen through a window
// or in a mirror
function fitObject({ name, segment, center, size: [w, d], yaw }, angle, inRoom) {
  const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
  const [x, y] = [center[0] * cos + center[1] * sin, center[1] * cos - center[0] * sin];
  const quarter = Math.PI / 2;
  const straight = Math.round((yaw - angle) / quarter) * quarter;
  const turned = Math.abs(yaw - angle - straight) < PARALLEL ? straight : yaw - angle;
  const [c, s] = [Math.cos(turned), Math.sin(turned)];
  const point = (dx, dy, margin = 0) => (a, b) => {
    const [u, v] = [a * (w + margin), b * (d + margin)];
    return [x + dx + u * c - v * s, y + dy + u * s + v * c];
  };
  const steps = [-0.5, -0.375, -0.25, -0.125, 0, 0.125, 0.25, 0.375, 0.5];
  let best = null;
  const try_ = (dx, dy) => {
    const way = Math.hypot(dx, dy);
    if (way > MAX_SHIFT || (best && way >= best.cost)) return;
    const spot = point(dx, dy, 2 * WALL); // with room for the thickness of the wall
    let out = 0;
    for (const a of steps) for (const b of steps) if (!inRoom(spot(a, b))) out++;
    const outside = out / steps.length ** 2;
    if (!best || way + outside < best.cost) best = { cost: way + outside, outside, dx, dy };
  };
  const reach = Math.round(MAX_SHIFT / 0.03);
  try_(0, 0);
  for (let i = -reach; i <= reach; i++) for (let j = -reach; j <= reach; j++) try_(i * 0.03, j * 0.03);
  return best.outside > 0.5 ? null : { name, segment, w, d, point: point(best.dx, best.dy) };
}

// Draws the outline as a floor plan: the room, its walls with their lengths, a scale. With objects:
// the boxes and names of those in the room too. Returns the canvas
export function drawPlan({ name, plan, scene, objects = false }) {
  const { angle, loops, edges, inner, area } = plan;
  const corners = loops.flat();
  const [xs, ys] = [0, 1].map((k) => corners.map((c) => c[k]));
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const px = Math.min(1500 / (x1 - x0), 1100 / (y1 - y0), 300); // pixels per metre
  const k = Math.max(1, ((y1 - y0) * px + 300) / 850); // texts readable with the whole plan on a screen
  const [side, top, bottom] = [80 * k, 125 * k, 95 * k];
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(Math.max(620 * k, (x1 - x0) * px + 2 * side));
  canvas.height = Math.round((y1 - y0) * px + top + bottom);
  const offset = (canvas.width - (x1 - x0) * px) / 2;
  const at = ([x, y]) => [offset + (x - x0) * px, top + (y1 - y) * px];
  const g = canvas.getContext('2d');
  const font = (size, weight = 500) => { g.font = `${weight} ${Math.round(size * k)}px Inter, system-ui, sans-serif`; };
  g.fillStyle = '#fff';
  g.fillRect(0, 0, canvas.width, canvas.height);

  g.beginPath();
  for (const loop of loops) {
    loop.forEach((corner, i) => g[i ? 'lineTo' : 'moveTo'](...at(corner)));
    g.closePath();
  }
  g.fillStyle = '#f1f4f8';
  g.fill('evenodd');

  const taken = [];
  const label = (value, x, y, size, weight, color) => { // left out if it would cover another one
    font(size, weight);
    const [w, h] = [g.measureText(value).width + 8, size * k * 1.35];
    if (taken.some((t) => Math.abs(t.x - x) < (t.w + w) / 2 && Math.abs(t.y - y) < (t.h + h) / 2)) return;
    taken.push({ x, y, w, h });
    g.fillStyle = color;
    g.fillText(value, x, y);
  };
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  if (objects) {
    const inRoom = within(loops);
    // big ones first: the small ones on top of them stay visible
    const placed = (scene?.objects || []).map((o) => fitObject(o, angle, inRoom)).filter(Boolean)
      .sort((a, b) => b.w * b.d - a.w * a.d);
    g.save();
    g.beginPath();
    for (const loop of loops) {
      loop.forEach((corner, i) => g[i ? 'lineTo' : 'moveTo'](...at(corner)));
      g.closePath();
    }
    g.clip('evenodd'); // a rug around a corner
    for (const o of placed) {
      const rgb = segmentColor(o.segment).map((v) => Math.round(v * 0.7));
      g.beginPath();
      for (const [a, b] of [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]) g.lineTo(...at(o.point(a, b)));
      g.closePath();
      g.fillStyle = css(rgb, 0.12);
      g.fill();
      g.strokeStyle = css(rgb, 0.8);
      g.lineWidth = 1.5 * k;
      g.stroke();
    }
    g.restore();
    for (const o of placed) {
      font(12, 600);
      // the name in the middle of its box, or as far beside it as it needs to stay off the walls
      const half = g.measureText(o.name).width / 2 / px + 0.08;
      const [x, y] = o.point(0, 0);
      const fits = (d) => [-1, -0.5, 0, 0.5, 1].every((e) => inRoom([x + d + e * half, y]));
      const shift = Array.from({ length: 61 }, (_, n) => (n % 2 ? 1 : -1) * Math.ceil(n / 2) * 0.04).find(fits);
      if (shift !== undefined) label(o.name, ...at([x + shift, y]), 12, 600, '#1b1f24');
    }
  }

  const thick = Math.max(5 * k, 0.07 * px);
  g.strokeStyle = '#1b1f24';
  g.lineWidth = thick;
  g.lineCap = 'square';
  const line = (from, to) => { g.beginPath(); g.moveTo(...at(from)); g.lineTo(...at(to)); g.stroke(); };
  const open = edges.filter((e) => e.seen < OPEN);
  for (const e of [...edges.filter((o) => o.seen >= OPEN), ...inner]) line(e.from, e.to);
  g.save(); // nothing seen there: a passage, or beyond the camera's reach
  g.strokeStyle = '#94a3b8';
  g.lineWidth = 2 * k;
  g.lineCap = 'butt';
  g.setLineDash([8 * k, 7 * k]);
  for (const e of open) line(e.from, e.to);
  g.restore();

  // lengths outside, beside the middle of each edge: the room is on the left of an edge
  for (const e of [...edges].sort((a, b) => b.length - a.length)) {
    if (e.length < 0.4) continue;
    const [a, b] = [at(e.from), at(e.to)];
    const [dx, dy] = [Math.sign(Math.round(b[0] - a[0])), Math.sign(Math.round(b[1] - a[1]))];
    const away = thick / 2 + (dx ? 14 : 31) * k;
    label(`${e.length.toFixed(2)} m`, (a[0] + b[0]) / 2 - dy * away, (a[1] + b[1]) / 2 + dx * away, 13, 600, e.seen < OPEN ? '#64748b' : '#1d4ed8');
  }

  g.textAlign = 'left';
  g.fillStyle = '#1b1f24';
  font(22, 700);
  g.fillText(name, 28 * k, 34 * k);
  font(13);
  g.fillStyle = '#4b5563';
  const facts = [`${area.toFixed(1)} m²`, `${(x1 - x0).toFixed(2)} × ${(y1 - y0).toFixed(2)} m`];
  if (scene?.ceiling) facts.push(`ceiling at ${(scene.ceiling.z - (scene.floor?.z || 0)).toFixed(2)} m`);
  g.fillText(facts.join('  ·  '), 28 * k, 60 * k);
  // scale: 1 m
  const y = canvas.height - 30 * k;
  g.fillStyle = '#1b1f24';
  g.fillRect(28 * k, y - 2 * k, px, 4 * k);
  g.fillText('1 m', 28 * k + px + 10 * k, y);
  if (open.length) {
    g.textAlign = 'right';
    g.fillStyle = '#64748b';
    g.fillText('dashed: no wall seen', canvas.width - 28 * k, y);
  }
  return canvas;
}
