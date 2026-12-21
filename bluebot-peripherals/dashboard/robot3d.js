// Blue-Bot 3D view: renders the MJCF model served by /api/robot_model in this browser.
// MuJoCo is z-up; the scene keeps that convention. Shows the reference pose (all joints 0)
// until measured servo angles are connected through setJointAngles().
import * as THREE from "three";
import { OrbitControls } from "three/addons/OrbitControls.js";

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

const colour = (rgba) => new THREE.Color().setRGB(rgba[0], rgba[1], rgba[2], THREE.SRGBColorSpace);
const mjQuat = (q) => new THREE.Quaternion(q[1], q[2], q[3], q[0]);   // MuJoCo (w,x,y,z)

function labelSprite(text, color = "#ffd28a") {
  const canvas = document.createElement("canvas");
  const g = canvas.getContext("2d");
  const font = "600 34px system-ui, sans-serif";
  g.font = font;
  canvas.width = Math.ceil(g.measureText(text).width) + 20;
  canvas.height = 48;
  g.font = font;
  g.fillStyle = "rgba(12,17,22,0.78)";
  g.fillRect(0, 0, canvas.width, canvas.height);
  g.fillStyle = color;
  g.textBaseline = "middle";
  g.fillText(text, 10, 25);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }));
  const h = 0.016;
  sprite.scale.set(h * canvas.width / canvas.height, h, 1);
  sprite.renderOrder = 10;
  return sprite;
}

function geomMesh(geom) {
  const [a, b, c] = geom.size;
  let shape;
  switch (geom.type) {
    case "box": shape = new THREE.BoxGeometry(2 * a, 2 * b, 2 * c); break;
    case "sphere": shape = new THREE.SphereGeometry(a, 24, 16); break;
    case "capsule": shape = new THREE.CapsuleGeometry(a, 2 * b, 8, 20).rotateX(Math.PI / 2); break;
    case "cylinder": shape = new THREE.CylinderGeometry(a, a, 2 * b, 24).rotateX(Math.PI / 2); break;
    case "plane": shape = new THREE.PlaneGeometry(2 * a, 2 * b); break;
    default: return null;
  }
  const mat = new THREE.MeshLambertMaterial({ color: colour(geom.rgba), transparent: geom.rgba[3] < 1,
    opacity: geom.rgba[3], side: geom.type === "plane" ? THREE.DoubleSide : THREE.FrontSide });
  const mesh = new THREE.Mesh(shape, mat);
  mesh.position.fromArray(geom.pos);
  mesh.quaternion.copy(mjQuat(geom.quat));
  mesh.userData.geom = geom;
  if (geom.type === "box") {
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(shape),
      new THREE.LineBasicMaterial({ color: 0x0b0f13, transparent: true, opacity: 0.35 }));
    mesh.add(edges);
  }
  return mesh;
}

export async function createRobotView(container, overlay) {
  const reply = await fetch("/api/robot_model");
  const model = await reply.json();
  if (!reply.ok || model.error) throw new Error(model.error || `HTTP ${reply.status}`);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(window.devicePixelRatio || 1);
  renderer.domElement.style.visibility = "hidden";   // revealed once the first pose is applied
  container.append(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0c1116);
  const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 20);
  scene.add(camera);

  // Lighting after the model's <visual><headlight> and <light> (intensities scaled for three.js units).
  const amb = model.headlight?.ambient ?? [0.3, 0.3, 0.3];
  const dif = model.headlight?.diffuse ?? [0.6, 0.6, 0.6];
  scene.add(new THREE.AmbientLight(new THREE.Color(...amb), Math.PI));
  const headlight = new THREE.DirectionalLight(new THREE.Color(...dif), 1.6);
  headlight.position.set(0, 0, 1);
  camera.add(headlight);
  headlight.target.position.set(0, 0, -1);
  camera.add(headlight.target);
  for (const l of model.lights) {
    const light = new THREE.DirectionalLight(0xffffff, 0.9);
    light.position.fromArray(l.pos);
    light.target.position.set(l.pos[0] + l.dir[0], l.pos[1] + l.dir[1], l.pos[2] + l.dir[2]);
    scene.add(light, light.target);
  }

  for (const g of model.world_geoms) {
    const mesh = geomMesh(g);
    if (mesh) scene.add(mesh);
    if (g.type === "plane") {
      const grid = new THREE.GridHelper(2 * g.size[0], 2 * g.size[0] / 0.1, 0x55606c, 0x4a535e);
      grid.rotateX(Math.PI / 2);
      grid.position.set(g.pos[0], g.pos[1], g.pos[2] + 0.0005);
      scene.add(grid);
    }
  }
  const worldAxes = new THREE.AxesHelper(0.12);   // x red, y green, z blue at the world origin
  scene.add(worldAxes);

  const joints = {};          // name -> {group, base, axis}
  const axisMarks = [];
  const labels = [];
  const labelByJoint = {};
  let frontArrow = null;
  const pickable = [];
  const build = (spec, parent) => {
    const group = new THREE.Group();
    group.name = spec.name;
    group.position.fromArray(spec.pos);
    group.quaternion.copy(mjQuat(spec.quat));
    parent.add(group);
    for (const g of spec.geoms) {
      const mesh = geomMesh(g);
      if (mesh) { mesh.userData.body = spec.name; group.add(mesh); pickable.push(mesh); }
    }
    for (const j of spec.joints) {
      if (j.type !== "hinge") continue;
      const axis = new THREE.Vector3().fromArray(j.axis).normalize();
      joints[j.name] = { group, base: group.quaternion.clone(), axis, pos: j.pos, range: j.range };
      const mark = new THREE.Group();
      mark.position.fromArray(j.pos);
      const arrow = new THREE.ArrowHelper(axis, new THREE.Vector3(), 0.055, 0xffa94d, 0.014, 0.008);
      const back = new THREE.ArrowHelper(axis.clone().negate(), new THREE.Vector3(), 0.03, 0xffa94d, 0.0001, 0.0001);
      const dot = new THREE.Mesh(new THREE.SphereGeometry(0.004, 12, 8), new THREE.MeshBasicMaterial({ color: 0xffa94d }));
      mark.add(arrow, back, dot);
      for (const o of [arrow.line, arrow.cone, back.line, dot]) { o.material.depthTest = false; o.renderOrder = 5; }
      group.add(mark);
      axisMarks.push(mark);
      const label = labelSprite(j.name);
      label.position.copy(axis.clone().multiplyScalar(0.062)).add(new THREE.Vector3().fromArray(j.pos));
      group.add(label);
      labels.push(label);
      labelByJoint[j.name] = label;
    }
    for (const c of spec.children) build(c, group);
  };
  for (const b of model.bodies) build(b, scene);

  // Whole-body pose. The model's free joint (floating_base) is never simulated here: the root body keeps its
  // reference orientation unless setBodyTilt() gives a measured (or clearly-labelled estimated) pitch / roll, and
  // its height is set so the lowest foot point (the supporting sole) touches the floor plane.
  // Robot frame (IMU calibration: x forward, y left, z up) -> model frame (forward -y, right -x, up +z).
  const robotToModel = (v) => new THREE.Vector3(v[1], -v[0], v[2]);
  const roots = scene.children.filter((o) => o.isGroup && model.bodies.some((b) => b.name === o.name));
  const rootBase = roots.map((r) => ({ r, q: r.quaternion.clone(), p: r.position.clone() }));
  const floorZ = (model.world_geoms.find((g) => g.type === "plane")?.pos ?? [0, 0, 0])[2];
  const footMeshes = pickable.filter((m) => /foot/.test(m.userData.body));
  const footBodies = [...new Set(footMeshes.map((m) => m.userData.body))];
  let tilt = { q: new THREE.Quaternion(), pitch_deg: null, roll_deg: null };
  let lift = 0;
  const downFromPitchRoll = (p, r) => {   // the walker's convention: pitch = atan2(dx, -dz), roll = atan2(-dy, -dz)
    const rad = Math.PI / 180;
    return new THREE.Vector3(Math.tan(p * rad), -Math.tan(r * rad), -1).normalize().toArray();
  };
  const pitchRollFromDown = (d) => ({ pitch_deg: Math.atan2(d[0], -d[2]) * 180 / Math.PI,
                                      roll_deg: Math.atan2(-d[1], -d[2]) * 180 / Math.PI });
  const lowestFootZ = () => {
    scene.updateMatrixWorld(true);
    const b = new THREE.Box3();
    for (const m of footMeshes) b.expandByObject(m, true);
    return b.isEmpty() ? null : b.min.z;
  };
  const applyBody = () => {
    for (const { r, q, p } of rootBase) { r.quaternion.copy(tilt.q).multiply(q); r.position.copy(p); }
    const low = lowestFootZ();
    lift = low == null ? 0 : floorZ - low;
    for (const { r } of rootBase) r.position.z += lift;
  };
  // World "up" of each sole, from the current joint angles with the torso drawn upright (no tilt).
  const soleNormals = () => {
    const keep = tilt.q.clone();
    tilt.q.identity();
    for (const { r, q, p } of rootBase) { r.quaternion.copy(q); r.position.copy(p); }
    scene.updateMatrixWorld(true);
    const out = {};
    for (const name of footBodies) {
      const body = scene.getObjectByName(name);
      const wq = body.getWorldQuaternion(new THREE.Quaternion());
      out[name] = new THREE.Vector3(0, 0, 1).applyQuaternion(wq.multiply(refFootInv[name]));
    }
    tilt.q.copy(keep);
    applyBody();
    return out;
  };

  // Each foot's world orientation in the reference pose (all joints 0, torso upright): its sole lies flat there.
  scene.updateMatrixWorld(true);
  const refFootInv = {};
  for (const name of footBodies) refFootInv[name] = scene.getObjectByName(name).getWorldQuaternion(new THREE.Quaternion()).invert();
  applyBody();

  // Frame the robot.
  const box = new THREE.Box3();
  for (const m of pickable) box.expandByObject(m);
  const centre = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3()).length();
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.minDistance = 0.12;
  controls.maxDistance = 4;
  const home = () => {
    controls.target.copy(centre);
    camera.position.copy(centre).add(new THREE.Vector3(0.9, -1.1, 0.55).normalize().multiplyScalar(size * 1.6));
    controls.update();
  };
  home();

  // Render only when something changes (keeps the Mac's GPU idle while you watch other views).
  let pending = false;
  const render = () => { pending = false; renderer.render(scene, camera); };
  const request = () => { if (!pending) { pending = true; requestAnimationFrame(render); } };
  controls.addEventListener("change", request);
  const resize = () => {
    const w = container.clientWidth, h = container.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    renderer.domElement.style.width = "100%";
    renderer.domElement.style.height = "100%";
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    request();
  };
  new ResizeObserver(resize).observe(container);
  resize();

  // Hover: name the geom under the pointer.
  const ray = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  let hoverText = "";
  renderer.domElement.addEventListener("pointermove", (e) => {
    const r = renderer.domElement.getBoundingClientRect();
    pointer.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(pointer, camera);
    const hit = ray.intersectObjects(pickable, false)[0];
    hoverText = hit ? `${hit.object.userData.geom.name} (body ${hit.object.userData.body})` : "";
    overlay.dataset.hover = hoverText;
    overlay.dispatchEvent(new Event("hover"));
  });

  return {
    model,
    jointNames: Object.keys(joints),
    home: () => { home(); request(); },
    setJointLabel(name, text) {
      const old = labelByJoint[name];
      if (!old || old.userData.text === text) return;
      const fresh = labelSprite(text);
      fresh.userData.text = text;
      fresh.position.copy(old.position);
      fresh.visible = old.visible;
      fresh.material.color.copy(old.material.color);
      old.parent.add(fresh);
      old.parent.remove(old);
      labels[labels.indexOf(old)] = fresh;
      labelByJoint[name] = fresh;
      request();
    },
    // Robot-forward arrow on the ground, from the calibration frame (world vector).
    setFront(vec) {
      if (frontArrow || !vec) return;
      const dir = new THREE.Vector3().fromArray(vec).normalize();
      frontArrow = new THREE.ArrowHelper(dir, new THREE.Vector3(0, 0, 0.002), 0.25, 0x6fdc8c, 0.04, 0.025);
      frontArrow.userData.dir = dir.clone();
      const tag = labelSprite("front", "#9ff0b4");
      tag.position.copy(dir.clone().multiplyScalar(0.29)).setZ(0.02);
      frontArrow.add(tag);
      scene.add(frontArrow);
      request();
    },
    // Straight-on view from the robot's front (camera on the forward axis, looking back at the robot).
    frontView() {
      const fwd = (frontArrow ? frontArrow.userData.dir : new THREE.Vector3(0, -1, 0)).clone();
      controls.target.copy(centre);
      camera.position.copy(centre).add(fwd.multiplyScalar(size * 2.2));
      controls.update();
      request();
    },
    // Side view from the robot's right (robot front to the right of the screen): shows the forward lean.
    sideView() {
      const fwd = (frontArrow ? frontArrow.userData.dir : new THREE.Vector3(0, -1, 0)).clone();
      const right = fwd.clone().cross(new THREE.Vector3(0, 0, 1)).normalize();
      controls.target.copy(centre);
      camera.position.copy(centre).add(right.multiplyScalar(size * 2.2));
      controls.update();
      request();
    },
    // "" (not "visible") inherits, so the canvas stays hidden while Hardware Health is shown
    reveal() { renderer.domElement.style.visibility = ""; request(); },
    showAxes(on) { for (const m of axisMarks) m.visible = on; worldAxes.visible = on; request(); },
    showLabels(on) { for (const l of labels) l.visible = on; request(); },
    // Label tint per joint: "live" green, "stale" red, "reference" default amber.
    setJointState(name, state) {
      const label = labelByJoint[name];
      if (!label) return;
      label.material.color.set(state === "live" ? 0x8dff9e : state === "stale" ? 0xff7a70 : 0xffffff);
      request();
    },
    // Angles actually applied to the scene graph, read back from each body's quaternion (radians).
    renderedAngles() {
      const out = {};
      for (const [name, j] of Object.entries(joints)) {
        const rel = j.base.clone().invert().multiply(j.group.quaternion);
        const s = new THREE.Vector3(rel.x, rel.y, rel.z).dot(j.axis);
        out[name] = Math.round(2 * Math.atan2(s, rel.w) * 1e4) / 1e4;
      }
      return out;
    },
    // Measured servo angles in radians, keyed by MJCF joint name. Missing joints stay at 0 (reference).
    setJointAngles(angles) {
      for (const [name, j] of Object.entries(joints)) {
        const q = new THREE.Quaternion().setFromAxisAngle(j.axis, angles?.[name] ?? 0);
        j.group.quaternion.copy(j.base).multiply(q);   // joints in this model sit at their body origin
      }
      applyBody();
      request();
    },
    // Body orientation: {pitch_deg, roll_deg} (+pitch = leaning forward, +roll = right side down; the walker's IMU
    // convention) or null = unknown, drawn upright. Yaw is never applied. The height then follows the lowest sole.
    setBodyTilt(t) {
      if (t && Number.isFinite(t.pitch_deg) && Number.isFinite(t.roll_deg ?? 0)) {
        const down = robotToModel(downFromPitchRoll(t.pitch_deg, t.roll_deg ?? 0));
        tilt = { q: new THREE.Quaternion().setFromUnitVectors(down, new THREE.Vector3(0, 0, -1)),
                 pitch_deg: t.pitch_deg, roll_deg: t.roll_deg ?? 0 };
      } else {
        tilt = { q: new THREE.Quaternion(), pitch_deg: null, roll_deg: null };
      }
      applyBody();
      request();
    },
    // Pitch / roll that would put BOTH soles flat on the floor with the current joint angles (an estimate that
    // assumes a stationary pose with both soles flat; nothing is measured). disagreement_deg = angle between the
    // two soles' required tilts: large values mean the assumption does not hold.
    estimateFromFeet() {
      const n = soleNormals();
      const list = Object.values(n);
      if (!list.length) return null;
      const mean = list.reduce((a, v) => a.add(v), new THREE.Vector3()).normalize();
      const q = new THREE.Quaternion().setFromUnitVectors(mean, new THREE.Vector3(0, 0, 1));
      const downModel = new THREE.Vector3(0, 0, -1).applyQuaternion(q.invert());   // world down in the body frame
      const down = [-downModel.y, downModel.x, downModel.z];                          // model -> robot frame
      const pr = pitchRollFromDown(down);
      const dis = list.length > 1 ? list[0].angleTo(list[1]) * 180 / Math.PI : 0;
      return { pitch_deg: pr.pitch_deg, roll_deg: pr.roll_deg, disagreement_deg: dis, feet: Object.keys(n) };
    },
    // What is drawn (for checks): applied tilt, the lift that puts the lowest sole on the floor, that sole's z.
    bodyPose() {
      const low = lowestFootZ();
      const up = new THREE.Vector3(0, 0, 1).applyQuaternion(roots[0]?.quaternion ?? new THREE.Quaternion());
      const soleTilt = {};
      for (const name of footBodies) {
        const wq = scene.getObjectByName(name).getWorldQuaternion(new THREE.Quaternion()).multiply(refFootInv[name]);
        soleTilt[name] = new THREE.Vector3(0, 0, 1).applyQuaternion(wq).angleTo(new THREE.Vector3(0, 0, 1)) * 180 / Math.PI;
      }
      return { pitch_deg: tilt.pitch_deg, roll_deg: tilt.roll_deg, lift_m: lift, lowest_sole_z: low, floor_z: floorZ,
               torso_up: up.toArray(), sole_tilt_deg: soleTilt };
    },
  };
}
