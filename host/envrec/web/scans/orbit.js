// OrbitControls for walking through a room. By itself each step is a share of the distance to the
// point it orbits around: close to that point zooming and panning come to a standstill, and the
// view never gets past it. Here that point moves on ahead of the camera instead.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const REACH = 1.5; // m: closer to the point than this, the steps don't get smaller any more

export function roomControls(camera, dom) {
  const orbit = new OrbitControls(camera, dom);
  orbit.enableDamping = true;
  orbit.maxDistance = 200;
  orbit.zoomSpeed = 1.5;
  const distance = () => camera.position.distanceTo(orbit.target);
  const ahead = new THREE.Vector3();
  const moveOn = () => {
    if (!orbit.enabled || distance() >= REACH) return;
    camera.getWorldDirection(ahead);
    orbit.target.copy(camera.position).addScaledVector(ahead, REACH);
  };
  // Only zooming in moves the point: after a double-click on something close, dragging still turns
  // the view around exactly that. The listeners run after those of OrbitControls.
  dom.addEventListener('wheel', (e) => { if (e.deltaY < 0) moveOn(); }, { passive: true });
  let before = 0;
  const pan = () => {
    before = distance();
    orbit.panSpeed = Math.max(1, REACH / Math.max(before, 0.01));
  };
  dom.addEventListener('pointerdown', pan);
  dom.addEventListener('pointermove', (e) => { // two fingers, or a drag with the middle button
    if (!e.buttons) return;
    if (distance() < before - 1e-4) moveOn();
    pan();
  });
  return orbit;
}
