// The page of ./envrec.sh gui: the steps on the left, what they made in the middle, the objects to
// check on the right. The server (envrec/gui.py) runs the steps and stores the changes.

import { css, groupObjects, photoCrop, photoFrame, sizeText } from './scans/insight.js';
import { segmentColor } from './scans/points.js';
import { PATH_COLORS, Viewer } from './viewer.js';

const $ = (selector, root = document) => root.querySelector(selector);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};
const percent = (v) => `${Math.round(v * 100)} %`;
const cm = (m) => (m < 1 ? `${(m * 100).toFixed(1)} cm` : `${m.toFixed(2)} m`);
const gigabytes = (n) => (n >= 1e9 ? `${(n / 1e9).toFixed(2)} GB` : `${Math.round(n / 1e6)} MB`);
const ICONS = {
  pen: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 20l1-5L16 4l4 4L9 19z"/></svg>',
  trash: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/></svg>',
};

// job: what the server runs for the step. needs: the step before it
const STEPS = [
  { id: 'download', job: 'download', title: 'Recording', run: 'Download' },
  { id: 'preview', job: 'preview', needs: 'download', title: 'Quick preview', run: 'Make a preview' },
  { id: 'path', job: 'path', needs: 'download', title: 'Camera path', run: 'Compute the path' },
  { id: 'cloud', job: 'cloud', needs: 'download', title: 'Point cloud', run: 'Build the point cloud' },
  { id: 'objects', job: 'objects', needs: 'cloud', title: 'Find objects', run: 'Find the objects' },
  { id: 'check', needs: 'objects', title: 'Check objects' },
  { id: 'upload', job: 'upload', needs: 'cloud', title: 'Upload', run: 'Upload to the robot' },
];
// A merged scan has no recording of its own, but the match of several
const MERGED = [
  { id: 'match', job: 'match', title: 'Match the scans', run: 'Find the match' },
  ...STEPS.filter((s) => s.id !== 'download').map((s) => (s.needs === 'download' ? { ...s, needs: 'match' } : s)),
];
const steps = () => (current()?.merged ? MERGED : STEPS);
const titleOf = (job) => [...STEPS, MERGED[0]].find((s) => s.job === job)?.title;
// What the 3D view shows when a step is opened; it can be changed there
const LOOKS = {
  download: { cloud: true, color: 'photo', boxes: false, paths: [] },
  match: { cloud: true, color: 'photo', boxes: false, paths: [] },
  preview: { cloud: true, color: 'photo', boxes: false, paths: [] },
  path: { cloud: false, color: 'photo', boxes: false, paths: ['smooth', 'live', 'odom'] },
  cloud: { cloud: true, color: 'photo', boxes: false, paths: ['smooth'] },
  objects: { cloud: true, color: 'parts', boxes: false, paths: [] },
  check: { cloud: true, color: 'photo', boxes: true, paths: [] },
  upload: { cloud: true, color: 'photo', boxes: true, paths: [] },
};
// Clouds of their own, which these steps show instead of the finished one: <step>.ply
const OTHERS = ['match', 'preview'];
const runAll = () => [current()?.merged ? 'match' : 'download', 'path', 'cloud', 'objects'];
// The fastest way to the robot: without the objects. The point cloud computes the path itself
const quickUpload = () => [...[current()?.merged ? 'match' : 'download', 'cloud'].filter((s) => !current().done[s]), 'upload'];

const state = {
  recordings: [], robot: '', rec: null, step: 'download', look: { ...LOOKS.download },
  job: { step: null, todo: [], lines: [] }, seen: 0, run: -1,
  loaded: {},             // what the view holds: 'recording version' per kind
  path: null, scene: null,
  names: {}, deleted: [], undo: [], selected: null, sure: 0, renaming: null,
  open: new Set(), folded: false,   // kinds of objects unfolded in the list; the list minimized
  finds: [], given: [], photo: null, findView: 'photos',
  options: { voxel: 0.02, max_depth: 4, infrared: false, objects: '', names: true, arrange: true, every: 1, name: null, with_objects: true },
  page: 'steps',
  models: true,           // example objects in the boxes while the dots are hidden
};

let viewer = null;
try {
  viewer = new Viewer($('#canvas'), $('#labels'));
} catch (err) {
  console.error(err);
}

// ------------------------------------------------------------------------------ server

async function ask(url, body) {
  const init = body && { method: 'POST', headers: { 'X-Envrec': '1', 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
  let res;
  try {
    res = await fetch(url, init);
  } catch {
    throw new Error('No answer. Is ./envrec.sh gui still running?');
  }
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
  return res;
}

function message(text) { $('#message').textContent = text || ''; }

const current = () => state.recordings.find((r) => r.id === state.rec);
const fileUrl = (name) => `files/${encodeURIComponent(state.rec)}/${name}`;
const busy = () => state.job.step != null;
const busyHere = () => busy() && state.job.recording === state.rec;

let asking = 0; // the newest question: an older answer may come later, without a scan made since
async function refresh() {
  const mine = ++asking;
  // first what is on this PC: the robot may take seconds, or be switched off
  if (!state.recordings.length) take(await (await ask('api/state?local')).json(), false);
  const data = await (await ask('api/state')).json();
  if (mine === asking) take(data, true);
}

function take(data, asked) {
  state.recordings = data.recordings;
  state.robot = data.robot;
  const field = $('#robot input');
  if (document.activeElement !== field) field.value = data.robot;
  const status = $('#robot-state');
  status.textContent = !data.robot ? 'Not set' : !asked ? 'Connecting…' : data.robot_error ? 'Not reachable' : 'Connected';
  status.title = data.robot_error || '';
  status.dataset.tone = !data.robot || !asked ? '' : data.robot_error ? 'bad' : 'ok';
  if (!current()) {
    const wanted = decodeURIComponent(location.hash.slice(1));
    const next = state.recordings.find((r) => r.id === wanted);
    if (next || state.recordings.length) choose((next || state.recordings[0]).id);
    state.guessed = !next;
  } else if (asked && state.guessed) {  // nobody chose this one: the robot may have a newer one
    state.guessed = false;
    if (!busy() && state.recordings[0].id !== state.rec) choose(state.recordings[0].id);
  }
  renderRecordings();
  render();
  load();
}

// ------------------------------------------------------------------------------ recordings

function choose(id) {
  Object.assign(state, { rec: id, path: null, scene: null, names: {}, deleted: [], undo: [], selected: null, renaming: null, finds: [], given: [], photo: null, loaded: {} });
  state.options.name = null;
  message('');
  viewer?.setCloud(null);
  for (const kind of OTHERS) viewer?.setOther(kind, null);
  viewer?.setPaths(null);
  viewer?.setObjects([]);
  history.replaceState(null, '', `#${encodeURIComponent(id)}`);
  const { done } = current();
  open(done.objects ? 'check' : done.cloud ? 'cloud' : done.path ? 'path' : steps()[0].id);
}

function renderRecordings() {
  const select = $('#recording');
  select.replaceChildren(...state.recordings.map((r) => {
    const where = !r.done.download ? 'on the robot' : r.on_robot ? 'here and on the robot' : 'on this PC';
    const what = r.merged && r.merged.sources.map((s) => s.split('_')[0]).join(' + ');
    const option = el('option', '', what ? `Merged ${what} (${r.id.slice(7)})` : `${r.id} (${where})`);
    option.value = r.id;
    return option;
  }));
  if (!state.recordings.length) select.append(el('option', '', 'No recordings: enter the address of the robot'));
  select.value = state.rec ?? '';
}

// ------------------------------------------------------------------------------ loading results

let loading = false;
async function load() {
  if (loading || !state.rec) return;
  loading = true;
  const { rec } = state;
  const same = () => state.rec === rec;
  try {
    const { done: { ...done }, version, edited, edits } = current();
    if (done.path && state.loaded.path !== version.path) {
      const path = await (await ask(fileUrl('path.json'))).json();
      if (!same()) return;
      state.path = path;
      state.loaded.path = version.path;
      viewer?.setPaths(path);
      if (state.step === 'path') viewer?.resetView();
    }
    for (const kind of OTHERS) {
      if (!done[kind] && state.loaded[kind]) {      // a new match has removed the preview
        state.loaded[kind] = null;
        viewer?.setOther(kind, null);
      }
      if (!done[kind] || state.loaded[kind] === version[kind] || (busyHere() && state.job.step === kind)) continue;
      const cloud = await (await ask(fileUrl(`${kind}.ply`))).arrayBuffer();
      if (!same()) return;
      state.loaded[kind] = version[kind];
      viewer?.setOther(kind, new Uint8Array(cloud));
      setupHeights();
      if (state.step === kind) {
        renderView();
        viewer?.resetView();
      }
    }
    // while a step writes these files they may not fit together
    const step = busyHere() && state.job.step;
    if (step === 'objects') done.objects = false;
    const writing = step === 'cloud' || (step === 'objects' && state.loaded.cloud?.startsWith(`${version.cloud} `));
    const wanted = `${version.cloud} ${done.objects ? version.objects : 0}`;
    if (done.cloud && !writing && state.loaded.cloud !== wanted) {
      const from = edited ? 'found/' : '';  // the original; the changes are applied here
      const [cloud, scene, points] = await Promise.all([
        ask(fileUrl('cloud.ply')).then((r) => r.arrayBuffer()),
        done.objects ? ask(fileUrl(`${from}scene.json`)).then((r) => r.json()) : null,
        done.objects ? ask(fileUrl(`${from}points.bin`)).then((r) => r.arrayBuffer()) : null,
      ]);
      if (!same()) return;
      const first = !state.loaded.cloud;
      state.loaded.cloud = wanted;
      state.scene = scene;
      state.names = { ...edits?.names };
      state.deleted = [...edits?.deleted || []];
      state.undo = [];
      state.selected = null;
      viewer?.setCloud(new Uint8Array(cloud), points && new Uint8Array(points));
      setupHeights();
      applyEdits();
      if (first && !OTHERS.includes(state.step)) viewer?.resetView();
    }
    if (done.objects && !state.finds.length) await loadFinds();
  } catch (err) {
    if (same()) message(err.message);
  } finally {
    loading = false;
    if (!same()) load();
    render();
  }
}

// The detections per photo and the names, one per line; grows while the step runs
async function loadFinds() {
  const { rec } = state;
  let text;
  try { text = await (await ask(fileUrl('steps/steps.jsonl'))).text(); } catch { return; } // none yet
  if (state.rec !== rec) return;
  const lines = text.slice(0, text.lastIndexOf('\n') + 1).trim().split('\n').filter(Boolean).map((l) => JSON.parse(l));
  state.finds = lines.filter((l) => l.photo != null);
  state.given = lines.filter((l) => l.guess);
  if (state.photo != null && !state.finds.some((f) => f.photo === state.photo)) state.photo = null;
  renderFinds();
}

// ------------------------------------------------------------------------------ steps

function stepState({ id, job, needs }) {
  const rec = current();
  if (!rec) return 'locked';
  if (busyHere() && job) {
    if (state.job.step === job) return 'running';
    if (state.job.todo.includes(job)) return 'waiting';
  }
  if (job && !busy() && state.job.recording === rec.id && state.job.failed === job) return 'failed';
  if (id === 'check') return rec.done.objects && (state.deleted.length || Object.keys(state.names).length) ? 'done' : rec.done.objects ? 'open' : 'locked';
  if (rec.done[id]) return 'done';
  return needs && !rec.done[needs] ? 'locked' : 'open';
}

function stepFact({ id }, how) {
  const rec = current();
  if (!rec) return '';
  if (how === 'running') return progress().text || 'Running…';
  if (how === 'waiting') return 'Waiting';
  if (how === 'failed') return state.job.canceled ? 'Stopped' : 'Failed, see the log';
  const objects = kept().length;
  switch (id) {
    case 'download': return rec.done.download ? `On this PC · ${gigabytes(rec.size)}` : rec.on_robot ? `On the robot · ${gigabytes(rec.size)}` : 'Not here';
    case 'match': return rec.done.match ? `${rec.merged.recordings.length} of ${rec.merged.sources.length} scans fit together` : `${rec.merged.sources.length} scans`;
    case 'preview': return rec.done.preview ? 'Rough dots, ready' : 'Optional: rough dots in seconds';
    case 'path': return rec.done.path ? (state.path ? `${state.path.length.toFixed(1)} m` : 'Done') : rec.done.cloud ? 'Compute it again to see it' : 'Join odometry and loop closures';
    case 'cloud': return rec.done.cloud ? `${(rec.meta.points / 1e6).toFixed(2)} M dots, ${cm(rec.meta.voxel)} apart` : 'Fuse the depth images';
    case 'objects': return rec.done.objects ? `${state.scene?.objects.length ?? ''} objects, ${state.scene?.walls.length ?? ''} walls${state.scene?.every > 1 ? `, from 1 in ${state.scene.every} photos` : ''}` : 'Floor, walls, objects';
    case 'check': return rec.done.objects ? (how === 'done' ? `${objects} left, ${state.deleted.length} deleted, ${Object.keys(state.names).length} renamed` : 'Rename or delete') : 'After finding the objects';
    default: return rec.uploaded ? (rec.uploaded.changed ? 'Changed since the last upload' : `On the robot as “${rec.uploaded.name}”${rec.done.objects && rec.uploaded.objects === false ? ', only the dots' : ''}`) : 'Not uploaded';
  }
}

function facts(pairs) {
  const dl = el('dl');
  for (const [name, value] of pairs) if (value != null) dl.append(el('dt', '', name), el('dd', '', value));
  return dl;
}

function field(label, key, attributes = {}, wide = false) {
  const row = el('label', wide ? 'wide' : '', label);
  const input = el('input');
  input.name = key;
  Object.assign(input, attributes);
  if (input.type === 'checkbox') input.checked = state.options[key];
  else input.value = state.options[key] ?? '';
  input.addEventListener('change', () => {
    state.options[key] = input.type === 'checkbox' ? input.checked : input.type === 'number' ? Number(input.value) : input.value;
  });
  row.append(input);
  return row;
}

function choice(label, key, options) {
  const row = el('label', '', label);
  const select = el('select');
  select.name = key;
  for (const [value, text] of options) select.append(Object.assign(el('option', '', text), { value }));
  select.value = state.options[key];
  select.addEventListener('change', () => { state.options[key] = Number(select.value); select.blur(); render(); });
  row.append(select);
  return row;
}

// Fitted boxes, or as they were found. Both are kept, so it can be switched back and forth
function arrangeSwitch() {
  const row = el('label', '', 'Fit the boxes to each other and to the walls');
  const input = el('input');
  Object.assign(input, { type: 'checkbox', name: 'fitted', checked: state.arranging ?? Boolean(state.scene?.arranged), disabled: busyHere() || state.arranging != null || !state.scene });
  input.addEventListener('change', () => { const on = input.checked; input.blur(); arrange(on); });
  row.append(input);
  return row;
}

// The search before the last one is kept with its changes: the two can be swapped back and forth
function restoreButton(rec) {
  if (!rec.previous) return [];
  const { time, objects, changes } = rec.previous;
  const when = new Date(time * 1000).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' });
  const button = el('button', 'btn sm', rec.done.objects ? 'Swap with the earlier result' : 'Bring back the earlier result');
  Object.assign(button, { type: 'button', name: 'restore', disabled: busyHere() || state.restoring || state.arranging != null });
  button.addEventListener('click', restore);
  return [el('p', '', `Earlier result, from ${when}: ${objects} objects${changes ? `, ${changes} of them changed by you` : ''}.`), button];
}

async function restore() {
  const { rec } = state;
  message('');
  state.restoring = true;
  render();
  const work = saved.then(() => ask(`api/restore/${encodeURIComponent(rec)}`, {}));
  saved = work.catch(() => {});       // a run or a save waits for this
  try {
    await work;
    if (state.rec === rec) Object.assign(state, { finds: [], given: [], photo: null });
    await refresh();
  } catch (err) {
    if (state.rec === rec) message(err.message);
  } finally {
    state.restoring = false;
    render();
  }
}

async function arrange(on) {
  const { rec } = state;
  message('');
  state.arranging = on;
  render();
  // a run or a save waits for this
  const work = saved.then(() => ask(`api/arrange/${encodeURIComponent(rec)}`, { on }));
  saved = work.catch(() => {});
  try {
    await work;
    await refresh();
  } catch (err) {
    if (state.rec === rec) message(err.message);
  } finally {
    state.arranging = null;
    render();
  }
}

// How complete a search of only some photos was, compared with all of them (two flats)
const QUICK = { 2: 'Takes about half as long and misses few objects.', 3: 'Misses some of the small objects.', 5: 'Finds about 8 of 10 objects in under half the time.', 10: 'For a first look: finds about half of the objects, with less exact boxes.' };

function stepBody({ id }) {
  const rec = current();
  const say = (text) => el('p', '', text);
  switch (id) {
    case 'download': return [facts([['Started', rec.started?.replace('T', ' ')], ['Length', rec.duration && `${Math.round(rec.duration)} s`], ['Size', gigabytes(rec.size)]])];
    case 'match': {
      const { recordings, sources, left_out: left, matches } = rec.merged;
      const list = el('ul', 'parts');
      for (const id of sources) {
        const part = recordings.find((r) => r.id === id);
        const li = el('li');
        li.dataset.out = String(left.includes(id));
        if (part) {
          const chip = el('i');
          chip.style.setProperty('--part', `rgb(${part.color.map((c) => Math.round(255 * c)).join(' ')})`);
          li.append(chip);
        }
        li.append(el('span', '', left.includes(id) ? `${id}: matches none of the others, left out` : id));
        list.append(li);
      }
      const pairs = el('div', 'matches');
      for (const m of matches) {
        const box = el('div');
        const names = [m.a, m.b].map((s) => s.split('_')[0]).join(' and ');
        box.append(el('span', '', `${names}: ${percent(m.agree)} the same where they overlap, ${m.by === 'photos' ? `${m.pairs} matching pairs of photos` : 'matched by the shape of the walls'}`));
        if (m.picture) {
          const link = el('a');
          Object.assign(link, { href: `${fileUrl(m.picture)}?${rec.version.match}`, target: '_blank', rel: 'noopener', title: 'Open the picture' });
          const img = el('img');
          Object.assign(img, { src: link.href, alt: `Details found in photos of both ${names}` });
          link.append(img);
          box.append(link);
        }
        pairs.append(box);
      }
      const gone = el('button', 'btn sm danger', 'Remove this merge');
      gone.type = 'button';
      gone.disabled = busyHere();
      gone.addEventListener('click', removeMerge);
      return [say(rec.done.match ? 'Each scan has its own colour. Where they fit, walls and furniture lie on top of each other.' : 'Looks for the same details in the photos of the scans, then moves their surfaces onto each other.'), list, pairs, gone];
    }
    case 'preview': return [say('Shows in seconds what the scan covers: about 10 s for a flat, under a minute for a long drive. Walls are thicker, and outdoors things may be doubled. “Point cloud” makes the exact dots and does not need this step.'),
      field('Use depth up to, in m', 'max_depth', { type: 'number', min: 1, max: 10, step: 0.5 })];
    case 'path': return [say('The live path jumps when the SLAM closes a loop. The corrected path applies every loop closure to the past, without jumps.'),
      ...(state.path ? [facts([['Way', `${state.path.length.toFixed(1)} m in ${Math.round(state.path.seconds)} s`], ['Loops closed', state.path.loops ? 'Yes' : 'No SLAM data recorded'],
        ['Jumps over 2 cm in the live path', state.path.jumps], ['Corrected by, median', cm(state.path.moved.median)], ['Corrected by, at most', cm(state.path.moved.max)]])] : [])];
    case 'cloud': return [say('NVBLOX fuses the depth images along the corrected path; the photos give the colours.'),
      field('Dot spacing in m', 'voxel', { type: 'number', min: 0.01, max: 0.1, step: 0.005 }), field('Use depth up to, in m', 'max_depth', { type: 'number', min: 1, max: 10, step: 0.5 }),
      ...(rec.infrared ? [field('Distances from the infrared pictures', 'infrared', { type: 'checkbox' }),
        say('Sharper edges and no holes, but not more exact. Takes 2 to 3 minutes more per minute of recording, the first time.')] : []),
      ...(rec.done.cloud ? [facts([['Depth images', rec.meta.depth_images], ['Distances', rec.meta.distances === 'infrared' ? 'Infrared pictures' : 'Camera'], ['Photos', rec.meta.images], ['Poses', rec.meta.poses]])] : [])];
    case 'objects': return [say('Finds and outlines objects in each photo, joins them in 3D, names them and fits the boxes. Takes about 7 minutes for a flat.'),
      choice('Photos to search', 'every', [[1, 'All'], [2, 'Every 2nd'], [3, 'Every 3rd'], [5, 'Every 5th'], [10, 'Every 10th']]),
      ...(QUICK[state.options.every] ? [say(QUICK[state.options.every])] : []),
      field('Only look for (English, with commas)', 'objects', { placeholder: 'everything usual' }, true), field('Check the names with the language model', 'names', { type: 'checkbox' }),
      field('Fit the boxes to each other and to the walls', 'arrange', { type: 'checkbox' }), ...restoreButton(rec)];
    case 'check': return [say(rec.done.objects ? 'Select an object on the right or in the model. Changes are saved at once and can be undone; the robot gets them with the next upload.' : 'Find the objects first.'),
      ...(rec.done.objects ? [arrangeSwitch(), say('Closes the walls to square rooms, puts windows and pictures flat on them and removes doubles. Untick it if that looks wrong, for example under a sloping roof.')] : [])];
    default: {
      const out = [field('Name on the robot', 'name', { placeholder: rec.name, maxLength: 60 }, true),
        ...(rec.done.objects ? [field('With the objects: boxes, names, photos', 'with_objects', { type: 'checkbox' })] : []),
        say(state.robot ? `Goes to ${state.robot}. A model of the same name there is replaced, with its objects.` : 'Enter the address of the robot at the top.')];
      if (rec.uploaded && state.robot) {
        const link = el('a', '', 'Open the 3D Scans tab');
        Object.assign(link, { href: `http://${rec.uploaded.robot}/#scans`, target: '_blank', rel: 'noopener' });
        out.push(link);
      }
      return out;
    }
  }
}

function render() {
  const rec = current();
  const focus = document.activeElement?.closest('#steps') && document.activeElement;
  // don't replace a field while someone types in it
  if (!(focus && focus.matches('input, select'))) {
    const at = focus && [...$('#steps').querySelectorAll('button')].indexOf(focus);
    $('#steps').replaceChildren(...steps().map((step, i) => {
      const how = stepState(step);
      const li = el('li', 'step');
      li.dataset.state = how;
      li.dataset.step = step.id;
      li.dataset.open = String(state.step === step.id);
      const head = el('button', 'step-head');
      head.type = 'button';
      head.setAttribute('aria-expanded', String(state.step === step.id));
      head.append(el('b', '', how === 'done' ? '✓' : how === 'failed' ? '!' : i + 1), el('strong', '', step.title), el('small', '', stepFact(step, how)));
      head.addEventListener('click', () => { state.follow = false; open(step.id); });
      li.append(head);
      if (rec && state.step === step.id) {
        const body = el('div', 'step-body');
        body.append(...stepBody(step));
        if (step.job) {
          const button = el('button', `btn${rec.done[step.id] ? '' : ' primary'}`, rec.done[step.id] && step.id !== 'upload' ? 'Run again' : step.run);
          button.type = 'button';
          button.disabled = busy() || (step.needs && !rec.done[step.needs]) || (['download', 'upload'].includes(step.id) && !state.robot)
            || (step.id === 'download' && !rec.on_robot);
          button.addEventListener('click', () => run([step.job]));
          body.append(button);
        }
        li.append(body);
      }
      return li;
    }));
    if (at >= 0) $('#steps').querySelectorAll('button')[at]?.focus();
  }
  const all = runAll();
  const missing = rec ? all.filter((s) => !rec.done[s]) : [];
  $('#run-all').hidden = busy() || !missing.length;
  // says what comes out; the steps before it that are missing run too
  $('#run-all').textContent = missing.includes('cloud') ? 'Build and find objects' : steps().find((s) => s.job === missing.at(-1))?.run ?? '';
  $('#run-all').disabled = missing.includes('download') && !rec?.on_robot;
  // with objects, or once it is on the robot, the step Upload has the choice
  $('#quick').hidden = busy() || !rec || rec.done.objects || rec.done.upload;
  if (!$('#quick').hidden) {
    $('#quick').textContent = rec.done.cloud ? 'Upload now, without objects' : 'Build and upload, without objects';
    $('#quick').disabled = !state.robot || (!rec.merged && !rec.done.download && !rec.on_robot);
  }
  $('#cancel').hidden = !busy();
  $('#merge-open').disabled = busy();
  renderView();
  renderObjects();
  renderPage();
}

// The steps, or the robot's 3D view of the result (view.html). It is only there while it is shown: a
// large cloud takes a lot of memory
function renderPage() {
  const rec = current();
  const ready = Boolean(rec?.done.cloud);
  const on = state.page === 'view' && ready;
  for (const b of $('#page').children) {
    b.setAttribute('aria-pressed', String((b.dataset.page === 'view') === on));
    if (b.dataset.page === 'view') b.disabled = !ready;
  }
  $('main').hidden = on;
  const frame = $('#robot-view');
  frame.hidden = !on;
  // while a step writes the files they may not fit together
  if (on && busyHere() && ['cloud', 'objects'].includes(state.job.step)) return;
  const wanted = on ? `${rec.id} ${rec.version.cloud} ${rec.done.objects ? rec.version.objects : 0}` : '';
  if (frame.dataset.shows === wanted || (!on && !frame.dataset.shows)) return;
  frame.dataset.shows = wanted;
  // a new address each time, or the browser would only jump to the new #...
  frame.src = on ? `view.html?${encodeURIComponent(wanted)}#${encodeURIComponent(rec.id)}` : 'about:blank';
}

function open(id) {
  if (state.step !== id || !state.opened) {
    state.look = { ...LOOKS[id], paths: [...LOOKS[id].paths] };
    if (id === 'objects') state.findView = 'photos';
  }
  const was = state.step;
  state.opened = true;
  state.step = id;
  if (!['check', 'upload'].includes(id) && state.selected != null) {
    state.selected = null;
    viewer?.select(null);
    showPhotos();
  }
  render();
  // the preview lies where the point cloud is: the view stays, to compare them
  if (id === 'path' || was === 'match' || id === 'match' || ([was, id].includes('preview') && !viewer?.cloud)) viewer?.resetView();
}

// ------------------------------------------------------------------------------ merging scans

function chooseMerge() {
  const dialog = $('#merge');
  $('[role="alert"]', dialog).textContent = '';
  const here = current()?.merged ? current().merged.sources : [state.rec];
  $('ul', dialog).replaceChildren(...state.recordings.filter((r) => !r.merged).map((r) => {
    const li = el('li');
    const label = el('label');
    const box = el('input');
    Object.assign(box, { type: 'checkbox', value: r.id, disabled: !r.done.download, checked: r.done.download && here.includes(r.id) });
    li.dataset.off = String(!r.done.download);
    label.append(box, el('span', '', r.id), el('small', '', r.done.download ? gigabytes(r.size) : 'Download it first'));
    li.append(label);
    return li;
  }));
  dialog.showModal();
}

async function startMerge(e) {
  e.preventDefault();
  const dialog = $('#merge');
  const recordings = [...dialog.querySelectorAll('input:checked')].map((box) => box.value);
  try {
    if (recordings.length < 2) throw new Error('Choose at least two recordings.');
    const { recording } = await (await ask('api/merge', { recordings })).json();
    dialog.close();
    asking += 1;
    take(await (await ask('api/state?local')).json(), false); // without waiting for the robot
    state.guessed = false;
    choose(recording);
    renderRecordings();
    showPhotos();
    renderFinds();
    state.follow = true;
    await poll();
  } catch (err) {
    $('[role="alert"]', dialog).textContent = err.message;
  }
}

async function removeMerge() {
  if (!confirm('Remove this merged scan from this PC, with its point cloud and objects? The recordings stay.')) return;
  try {
    await ask(`api/unmerge/${encodeURIComponent(state.rec)}`, {});
    state.rec = null;
    asking += 1;
    take(await (await ask('api/state?local')).json(), false);
    await refresh();
  } catch (err) {
    message(err.message);
  }
}

async function run(steps, options = {}) {
  const rec = current();
  const edits = state.deleted.length + Object.keys(state.names).length;
  if (steps.some((s) => ['match', 'cloud', 'objects'].includes(s)) && rec.done.objects) {
    const lost = edits ? `your ${edits} changes to the objects` : steps.includes('objects') ? null : 'the objects that were found';
    const kept = steps.includes('objects') && !steps.some((s) => ['match', 'cloud'].includes(s)) && 'previous' in rec;
    if (lost && !confirm(kept ? `This replaces the objects and ${lost}. They are kept as the earlier result until the search after this one. Continue?` : `This removes ${lost}. Continue?`)) return;
  }
  message('');
  try {
    await saved;
    await ask('api/run', { recording: state.rec, steps, options: { ...state.options, ...options, name: state.options.name || rec.name } });
    if (steps.includes('objects')) Object.assign(state, { finds: [], given: [], photo: null });
    state.follow = true;
    await poll();
  } catch (err) {
    message(err.message);
  }
}

// ------------------------------------------------------------------------------ running

// The newest "3 of 53", or megabytes, in the log of the running step
function progress() {
  for (let i = state.job.lines.length - 1; i >= Math.max(0, state.job.lines.length - 40); i--) {
    const line = state.job.lines[i];
    if (line.includes(' INFO == ')) break;
    const m = line.match(/(depth image|photo|object) (\d+) of (\d+)$/) || line.match(/: ()(\d+) \/ (\d+) MB/);
    if (m && Number(m[3])) { // a small file is "0 / 0 MB"
      const what = { 'depth image': 'Depth image', photo: 'Photo', object: 'Naming object' }[m[1]];
      return { value: Number(m[2]) / Number(m[3]), text: what ? `${what} ${m[2]} of ${m[3]}` : `${m[2]} of ${m[3]} MB` };
    }
  }
  return {};
}

// One question after the other, or lines of the log would come twice
let polling = null;
let asked = Promise.resolve();
const poll = () => { asked = asked.then(askJob); return asked; };

async function askJob() {
  clearTimeout(polling);
  try {
    let data = await (await ask(`api/job?since=${state.seen}`)).json();
    // a short run may begin and end between two questions
    const fresh = state.run >= 0 && data.run !== state.run;
    if (data.run !== state.run) {   // a new run: its log starts again
      state.run = data.run;
      state.job.lines = [];
      if (state.seen) data = await (await ask('api/job?since=0')).json();
    }
    const before = state.job;
    const lines = before.lines.concat(data.lines);
    state.seen = data.next;
    state.job = { ...data, lines };
    const moved = fresh || before.step !== data.step;
    if (data.lines.length || moved) renderLog();
    if (data.step === 'objects' && busyHere()) await loadFinds();
    if (moved) {
      if (data.failed) {
        message(data.canceled ? '' : `“${titleOf(data.failed)}” failed: ${reason(lines)}`);
        if (!data.canceled) $('#log').open = true;
      }
      if (data.recording === state.rec && state.follow) {
        if (data.step) open(data.step);
        else if (!data.failed && state.step === 'objects') open('check');
      }
      await refresh();
    } else if (busy()) render();
  } catch (err) {
    message(err.message);
  }
  clearTimeout(polling);
  polling = setTimeout(poll, busy() ? 700 : 3000);
}

// The last line of a Python error, or of the log
function reason(lines) {
  const text = lines.filter((l) => l.trim() && !/^\s| INFO | Container /.test(l));
  return (text.at(-1) || lines.at(-1) || 'no output').slice(0, 300);
}

function renderLog() {
  const pre = $('#log pre');
  const end = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 30;
  pre.textContent = state.job.lines.join('\n');
  if (end) pre.scrollTop = pre.scrollHeight;
  const step = titleOf(state.job.step);
  const { value, text } = progress();
  $('#log-title').textContent = step ? `${step}: ${text || state.job.lines.at(-1)?.replace(/^\S+ INFO /, '').slice(0, 110) || 'starting…'}` : 'Log';
  const bar = $('#progress');
  bar.hidden = !step;
  if (value == null) bar.removeAttribute('value');
  else bar.value = value;
}

// ------------------------------------------------------------------------------ 3D view

function setupHeights() {
  const boxes = [viewer?.cloud, viewer?.match, viewer?.preview].filter(Boolean).map((c) => c.box);
  if (!boxes.length) return;
  const box = boxes.reduce((all, b) => all.union(b), boxes[0].clone());
  Object.assign($('#above'), { min: box.min.z + 0.1, max: box.max.z + 0.05 });
  $('#above').value = $('#above').max;
  viewer.setHeights(0, box.max.z);
}

function renderView() {
  const rec = current();
  const { look, step } = state;
  const finding = step === 'objects';
  const photos = finding && state.findView === 'photos';
  $('#find-view').hidden = !finding;
  for (const b of $('#find-view').children) b.setAttribute('aria-pressed', String(b.dataset.view === state.findView));
  $('#finder').hidden = !photos;
  $('#view').hidden = photos;
  $('#side').hidden = !(finding || (['check', 'upload'].includes(step) && state.scene));
  $('#names').hidden = !finding;
  if (finding) $('#side').dataset.folded = 'false';
  $('#objects').hidden = finding;
  const matching = step === 'match';
  const other = OTHERS.includes(step) ? step : null;
  const cloud = viewer?.[other || 'cloud'];
  $('#paths').hidden = !state.path;
  for (const label of document.querySelectorAll('[data-need]')) label.hidden = { cloud: !cloud, dots: !cloud || !look.cloud, objects: !state.scene }[label.dataset.need];
  for (const box of document.querySelectorAll('[data-path]')) box.checked = look.paths.includes(box.dataset.path);
  $('#show-cloud').checked = look.cloud;
  $('#show-boxes').checked = look.boxes;
  $('#show-models').checked = state.models;
  $('#show-models').disabled = look.cloud || Boolean(other);      // they are in place of the dots
  $('#show-models').parentElement.title = $('#show-models').disabled ? 'Untick Dots to see an example object in each box' : 'An example object of the same kind in each box';
  for (const b of $('#color').children) {
    b.setAttribute('aria-pressed', String(b.dataset.color === look.color));
    b.disabled = b.dataset.color === 'parts' && (!state.scene || Boolean(other));
    if (b.dataset.color === 'photo') b.textContent = matching ? 'Scans' : 'Photo';
  }
  let empty = '';
  if (!viewer) empty = 'The 3D view needs WebGL: turn on hardware acceleration in the browser settings.';
  else if (!rec) empty = 'Enter the address of the robot at the top to see its recordings.';
  else if (step === 'path' && !state.path) empty = rec.done.download ? 'The camera path is not computed yet.' : 'Download the recording first.';
  else if (matching && !cloud) empty = busyHere() ? 'Comparing the scans…' : rec.done.match ? 'Loading…' : 'The scans are not matched yet.';
  else if (other && !cloud) empty = busyHere() && state.job.step === other ? 'Making the preview…' : rec.done[other] ? 'Loading…' : 'There is no preview yet.';
  else if (step !== 'path' && !cloud) empty = rec.done.cloud ? 'Loading…' : 'There is no point cloud yet.';
  $('#empty').hidden = !empty;
  $('#empty p').textContent = empty;
  if (!viewer) return;
  viewer.shown = { other, cloud: look.cloud, boxes: look.boxes && Boolean(state.scene), models: state.models && Boolean(state.scene), paths: Object.fromEntries(look.paths.map((p) => [p, true])) };
  viewer.kept = isSure;
  if (!cloud) return;
  const above = $('#above');
  const off = Number(above.value) >= Number(above.max) - 0.06;
  $('#above-value').textContent = off ? 'Off' : `${Number(above.value).toFixed(2)} m`;
  cloud.setClip(-1e9, off ? 1e9 : Number(above.value));
  viewer.models.setClip(-1e9, off ? 1e9 : Number(above.value));
  cloud.size = (other ? 0.035 : rec.meta.voxel || 0.02) * Number($('#size').value);
  cloud.mode = look.color === 'parts' && !state.scene ? 'photo' : look.color;
}

// ------------------------------------------------------------------------------ photos of the search

const hue = (label) => [...label].reduce((h, c) => (h * 31 + c.charCodeAt(0)) % 360, 7);

function renderFinds() {
  const { finds } = state;
  const strip = $('#strip');
  while (strip.children.length > finds.length) strip.lastChild.remove();
  finds.forEach((find, i) => {
    let button = strip.children[i];
    if (button?.dataset.photo !== String(find.photo) || button.dataset.rec !== state.rec) {
      const made = el('button');
      made.type = 'button';
      made.dataset.photo = find.photo;
      made.dataset.rec = state.rec;
      made.title = find.found.map((f) => f.label).join(', ') || 'Nothing found';
      const img = el('img');
      Object.assign(img, { src: photoUrl(find), alt: `Photo ${find.photo}`, loading: 'lazy' });
      made.append(img, el('span', '', find.found.length));
      made.addEventListener('click', () => { state.photo = find.photo; renderFinds(); });
      if (button) button.replaceWith(made); else strip.append(made);
      button = made;
    }
  });
  // the newest one while searching, until someone picks one
  const live = state.photo == null;
  const shown = finds.find((f) => f.photo === state.photo) || (busyHere() ? finds.at(-1) : finds[0]);
  for (const button of strip.children) button.setAttribute('aria-pressed', String(button.dataset.photo === String(shown?.photo)));
  if (live && busyHere()) strip.scrollLeft = strip.scrollWidth;
  const big = $('#big');
  const key = shown ? `${state.rec} ${shown.photo} ${shown.found.length}` : '';
  if (big.dataset.key !== key || !key) {
    big.dataset.key = key;
    big.replaceChildren(shown ? foundPhoto(shown) : el('p', '', state.job.step === 'objects' ? 'Loading the models…' : 'The photos appear here while the objects are searched.'));
  }
  $('#names ul').replaceChildren(...state.given.map((g) => {
    const li = el('li');
    li.dataset.nothing = String(!g.name);
    li.append(el('strong', '', g.name ? `${g.name}${g.piece ? ' (a part of one)' : ''}` : 'Not an object'), el('span', '', percent(g.sure)), el('small', '', `Detected as ${g.guess.join(', ')}`));
    return li;
  }));
}

const photoUrl = (find) => fileUrl(`steps/photo_${String(find.photo).padStart(4, '0')}.jpg`);

function foundPhoto(find) {
  const frame = el('div', 'found');
  const img = el('img');
  img.alt = `Photo ${find.photo}: ${find.found.map((f) => f.label).join(', ') || 'nothing found'}`;
  img.addEventListener('load', () => frame.style.setProperty('--ratio', img.naturalWidth / img.naturalHeight));
  img.src = photoUrl(find);
  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', '0 0 1 1');
  svg.setAttribute('preserveAspectRatio', 'none');
  frame.append(img, svg);
  for (const found of find.found) {
    const color = `hsl(${hue(found.label)} 85% 62%)`;
    for (const line of found.outline) {
      const polygon = document.createElementNS(NS, 'polygon');
      polygon.setAttribute('points', line.map((p) => p.join(',')).join(' '));
      polygon.style.setProperty('--object', color);
      svg.append(polygon);
    }
    const points = found.outline.flat();
    if (!points.length) continue;
    const middle = (k) => { const v = points.map((p) => p[k]); return (Math.min(...v) + Math.max(...v)) / 2; };
    const tag = el('span', 'tag', `${found.label} ${percent(found.score)}`);
    tag.style.setProperty('--object', color);
    tag.style.left = `${100 * Math.min(0.93, Math.max(0.07, middle(0)))}%`;
    tag.style.top = `${100 * middle(1)}%`;
    frame.append(tag);
  }
  return frame;
}

// ------------------------------------------------------------------------------ objects

const isSure = (object) => object.score >= state.sure - 1e-6;
// The objects that are not deleted, with their new names
function kept() {
  return (state.scene?.objects || []).filter((o) => !state.deleted.includes(o.segment))
    .map((o) => ({ ...o, name: state.names[o.segment] ?? o.name }));
}

function applyEdits() {
  viewer?.setDeleted(state.deleted);
  const eyes = (state.path?.smooth || []).filter((_, i, all) => i % Math.ceil(all.length / 200) === 0);
  viewer?.setObjects(kept(), state.scene, eyes);
  if (!kept().some((o) => o.segment === state.selected)) state.selected = null;
  viewer?.select(state.selected);
}

// Each save waits for the one before it, so the last one wins
let saved = Promise.resolve();
function save() {
  const { rec } = state;
  const body = { names: { ...state.names }, deleted: [...state.deleted] };
  const status = $('#saved');
  status.dataset.tone = '';
  status.textContent = 'Saving…';
  saved = saved.then(() => ask(`api/edits/${encodeURIComponent(rec)}`, body)).then(async () => {
    status.textContent = 'Saved. Upload to update the robot.';
    const mine = state.recordings.find((r) => r.id === rec);
    if (mine) {
      Object.assign(mine, { edited: true, edits: body });
      if (mine.uploaded) mine.uploaded.changed = true;
      mine.done.upload = false;
    }
    render();
  }).catch((err) => {
    status.dataset.tone = 'bad';
    status.textContent = `Not saved: ${err.message}`;
  });
}

function change(make) {
  if (state.arranging != null || state.restoring) return;
  if (busyHere()) { message('Wait until the running step has finished.'); return; }
  state.undo.push({ names: { ...state.names }, deleted: [...state.deleted] });
  make();
  changed();
}

function changed() {
  state.renaming = null;
  applyEdits();
  render();
  showPhotos();
  save();
}

function undo() {
  if (busyHere() || state.arranging != null) return;
  const last = state.undo.pop();
  if (!last) return;
  Object.assign(state, last);
  changed();
}

function remove(segments) { change(() => { state.deleted = [...new Set([...state.deleted, ...segments])]; }); }

function rename(object, name) {
  name = name.trim().replace(/\s+/g, ' ');
  state.renaming = null;
  if (!name || name === object.name) { render(); return; }
  change(() => {
    const original = state.scene.objects.find((o) => o.segment === object.segment).name;
    const { [object.segment]: _, ...others } = state.names;
    state.names = name === original ? others : { ...others, [object.segment]: name };
  });
}

function select(segment, look = false) {
  const object = kept().find((o) => o.segment === segment && isSure(o));
  state.selected = object?.segment ?? null;
  state.renaming = null;
  viewer?.select(state.selected);
  if (object && look) viewer?.lookAt(object);
  render();
  showPhotos();
  $('.object[data-selected="true"]')?.scrollIntoView({ block: 'nearest' });
}

function renderObjects() {
  if ($('#objects').hidden || state.renaming === 'open') return;
  const all = kept();
  const shown = all.filter(isSure);
  $('#objects h2').textContent = shown.length < all.length ? `Objects (${shown.length} of ${all.length})` : `Objects (${all.length})`;
  $('#side').dataset.folded = String(state.folded);
  $('#fold').setAttribute('aria-expanded', String(!state.folded));
  $('#fold').title = state.folded ? 'Show the list' : 'Minimize the list';
  $('#undo').disabled = !state.undo.length || busyHere();
  $('#sure-value').textContent = state.sure ? percent(state.sure) : 'Off';
  $('#delete-hidden').hidden = shown.length === all.length;
  $('#delete-hidden').textContent = `Delete the ${all.length - shown.length} hidden by this`;
  const list = $('#object-list');
  const focused = list.contains(document.activeElement);
  const kind = document.activeElement?.dataset.kind;
  const icon = (what, title, act) => {
    const button = el('button', `icon ${what}`);
    Object.assign(button, { type: 'button', title: title.split(' ')[0], innerHTML: ICONS[what] });
    button.setAttribute('aria-label', title);
    button.addEventListener('click', act);
    return button;
  };
  const row = (object) => {
    const li = el('li', 'object');
    li.dataset.segment = object.segment;
    li.dataset.selected = String(object.segment === state.selected);
    if (state.renaming === object.segment) {
      const form = el('form');
      const input = el('input');
      Object.assign(input, { value: object.name, maxLength: 40, name: 'name' });
      input.setAttribute('aria-label', `New name of ${object.name}`);
      form.append(input);
      let over = false; // Enter also takes the focus away: only one of them counts
      const end = (name) => { if (!over) { over = true; rename(object, name); } };
      form.addEventListener('submit', (e) => { e.preventDefault(); end(input.value); });
      input.addEventListener('blur', () => end(input.value));
      input.addEventListener('keydown', (e) => { if (e.key === 'Escape') { e.stopPropagation(); end(''); } });
      li.append(form);
      return li;
    }
    const pick = el('button', 'pick');
    pick.type = 'button';
    pick.setAttribute('aria-pressed', String(object.segment === state.selected));
    const chip = el('i');
    chip.style.background = css(segmentColor(object.segment));
    pick.append(chip, el('span', '', object.name), el('output', '', percent(object.score)), el('small', '', sizeText(object.size)));
    pick.addEventListener('click', () => select(object.segment, true));
    pick.addEventListener('dblclick', () => startRename(object.segment));
    li.append(pick, icon('pen', `Rename ${object.name}`, () => startRename(object.segment)), icon('trash', `Delete ${object.name}`, () => remove([object.segment])));
    return li;
  };
  // several of a kind are folded into one row; it is open while one of them is selected
  list.replaceChildren(...groupObjects(shown).map(({ kind: name, objects }) => {
    if (objects.length === 1) return row(objects[0]);
    const mine = objects.some((o) => o.segment === state.selected);
    const open = mine || state.open.has(name.toLowerCase());
    const li = el('li');
    const head = el('div', 'object kind');
    const pick = el('button', 'pick');
    Object.assign(pick, { type: 'button' });
    pick.dataset.kind = name;
    pick.setAttribute('aria-expanded', String(open));
    pick.append(el('span', '', name), el('output', '', objects.length));
    pick.addEventListener('click', () => {
      state.open[open ? 'delete' : 'add'](name.toLowerCase());
      if (open && mine) select(null);
      else renderObjects();
    });
    head.append(pick, icon('trash', `Delete all ${objects.length} of “${name}”`, () => remove(objects.map((o) => o.segment))));
    li.append(head);
    if (open) {
      const ul = el('ul');
      ul.append(...objects.map(row));
      li.append(ul);
    }
    return li;
  }));
  if (state.renaming != null) {
    const input = $('input', list);
    state.renaming = 'open'; // the list stays as it is until the name is entered
    input?.focus();
    input?.select();
  } else if (kind) [...list.querySelectorAll('[data-kind]')].find((b) => b.dataset.kind === kind)?.focus({ preventScroll: true });
  else if (focused) $('.object[data-selected="true"] .pick', list)?.focus({ preventScroll: true });
  const gone = (state.scene?.objects || []).filter((o) => state.deleted.includes(o.segment));
  const box = $('#deleted');
  box.hidden = !gone.length;
  $('summary', box).textContent = `Deleted (${gone.length})`;
  $('ul', box).replaceChildren(...gone.map((object) => {
    const li = el('li', '', state.names[object.segment] ?? object.name);
    const back = el('button', 'btn sm', 'Restore');
    back.type = 'button';
    back.addEventListener('click', () => change(() => { state.deleted = state.deleted.filter((s) => s !== object.segment); }));
    li.append(back);
    return li;
  }));
}

function startRename(segment) {
  if (busyHere()) return;
  if (state.selected !== segment) select(segment);
  state.folded = false;
  state.renaming = segment;
  renderObjects();
}

// ------------------------------------------------------------------------------ photos of an object

function showPhotos() {
  const object = kept().find((o) => o.segment === state.selected);
  const views = object?.views || [];
  $('#photos').hidden = !views.length;
  if (!views.length) return;
  $('#photos strong').textContent = object.name;
  $('#photos header span').textContent = `${percent(object.score)} sure · in ${object.photos} photos`;
  const base = `files/${encodeURIComponent(state.rec)}`;
  const dialog = $('#photo');
  const show = (i) => {
    const view = views[i];
    $('.scans-photo-view', dialog).replaceChildren(photoFrame(base, view, object.segment));
    $('p', dialog).textContent = `${object.name} · photo ${i + 1} of ${views.length} · detected as “${view.label}”, ${percent(view.score)} sure`;
    dialog.step = (by) => show((i + by + views.length) % views.length);
    if (!dialog.open) dialog.showModal();
  };
  $('#photos .scans-photos-row').replaceChildren(...views.map((view, i) => {
    const button = el('button');
    button.type = 'button';
    button.title = 'Show the whole photo';
    button.append(photoCrop(base, view, object.segment), el('span', '', `${percent(view.score)}${i ? ` · ${view.turn}° apart` : ''}`));
    button.addEventListener('click', () => show(i));
    return button;
  }));
}

// ------------------------------------------------------------------------------ events

$('#recording').addEventListener('change', (e) => { state.guessed = false; choose(e.target.value); showPhotos(); renderFinds(); load(); });
$('#robot').addEventListener('submit', async (e) => {
  e.preventDefault();
  try {
    message('');
    $('#robot-state').textContent = 'Connecting…';
    await ask('api/robot', { robot: e.target.address.value });
    document.activeElement?.blur();
    await refresh();
  } catch (err) {
    message(err.message);
  }
});
for (const b of $('#page').children) {
  b.addEventListener('click', async () => {
    try {
      await saved;                    // renamed or deleted just now
    } catch { /* shown already */ }
    state.page = b.dataset.page;
    render();
  });
}
$('#robot-view').addEventListener('load', (e) => { if (!e.target.hidden) e.target.contentWindow.focus(); }); // W A S D
$('#run-all').addEventListener('click', () => run(runAll().filter((s) => !current().done[s])));
$('#quick').addEventListener('click', () => run(quickUpload(), { with_objects: false }));
$('#merge-open').addEventListener('click', chooseMerge);
$('#merge form').addEventListener('submit', startMerge);
$('#merge [data-close]').addEventListener('click', () => $('#merge').close());
$('#cancel').addEventListener('click', () => ask('api/cancel', {}).then(poll).catch((err) => message(err.message)));
for (const [kind, color] of Object.entries(PATH_COLORS)) $(`[data-path="${kind}"] + i`).style.setProperty('--line', color);
for (const box of document.querySelectorAll('[data-path]')) {
  box.addEventListener('change', () => {
    const { paths } = state.look;
    state.look.paths = box.checked ? [...paths, box.dataset.path] : paths.filter((p) => p !== box.dataset.path);
    renderView();
  });
}
$('#show-cloud').addEventListener('change', (e) => { state.look.cloud = e.target.checked; renderView(); });
$('#show-models').addEventListener('change', (e) => { state.models = e.target.checked; renderView(); });
$('#show-boxes').addEventListener('change', (e) => { state.look.boxes = e.target.checked; renderView(); });
for (const b of $('#color').children) b.addEventListener('click', () => { state.look.color = b.dataset.color; state.look.cloud = true; renderView(); });
for (const id of ['#size', '#above']) $(id).addEventListener('input', renderView);
$('#view-top').addEventListener('click', () => viewer?.resetView(true));
$('#view-reset').addEventListener('click', () => viewer?.resetView());
for (const b of $('#find-view').children) b.addEventListener('click', () => { state.findView = b.dataset.view; renderView(); });
$('#undo').addEventListener('click', undo);
$('#fold').addEventListener('click', () => { state.folded = !state.folded; renderObjects(); });
$('#sure').addEventListener('input', (e) => {
  state.sure = Number(e.target.value);
  if (state.selected != null && !kept().some((o) => o.segment === state.selected && isSure(o))) select(null);
  else renderObjects();
});
$('#delete-hidden').addEventListener('click', () => remove(kept().filter((o) => !isSure(o)).map((o) => o.segment)));
$('#photo').addEventListener('click', (e) => {
  const step = e.target.closest('[data-step]');
  if (step) $('#photo').step(Number(step.dataset.step));
  else if (e.target === $('#photo') || e.target.closest('[data-close]')) $('#photo').close();
});
$('#photo').addEventListener('keydown', (e) => {
  const by = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
  if (by) $('#photo').step(by);
});
if (viewer) viewer.onPick = (segment) => { if (['check', 'upload'].includes(state.step)) select(segment); };

window.addEventListener('keydown', (e) => {
  if ($('main').hidden || $('#photo').open || $('#merge').open || $('#objects').hidden || $('#side').hidden || e.target.matches?.('input:not([type="checkbox"]):not([type="range"]), select')) return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey || e.target.matches?.('input[type="range"]')) return;
  const shown = groupObjects(kept().filter(isSure)).flatMap((g) => g.objects); // as listed
  const at = shown.findIndex((o) => o.segment === state.selected);
  if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
    const next = shown[at < 0 ? 0 : at + (e.key === 'ArrowDown' ? 1 : -1)];
    if (next) { e.preventDefault(); select(next.segment, true); }
  } else if (at < 0) return;
  else if (e.key === 'F2') { e.preventDefault(); startRename(state.selected); } else if (e.key === 'Delete') {
    remove([state.selected]);
    if (!busyHere()) select((shown[at + 1] || shown[at - 1])?.segment, true); // on to the next one
  } else if (e.key === 'Escape') select(null);
});

renderFinds();
render();
poll().then(refresh).catch((err) => message(err.message));
