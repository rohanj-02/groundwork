import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { activeContact, contactMarks, frameAt, SPEEDS, timeOfFrame } from "../playback.js";
import { BONES, sceneMeta, sideOf, toScene } from "../skeleton.js";

const COLOR = { left: "#4cc4ba", right: "#a892f5", mid: "#e7ebe9", reach: "#ffb347", plumb: "#ffffff" };
const VIEWS = {
  side: { label: "Side", pos: [0, -0.1, 4.4] },
  angled: { label: "Angled", pos: [2.9, 0.8, 3.3] },
  front: { label: "Front", pos: [4.4, -0.1, 0] },
};
const TARGET = new THREE.Vector3(0, -0.35, 0);
const STRIPE = 0.25;            // belt stripe spacing, leg lengths

function reducedMotion() {
  return typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
}

function floorOf(pose, meta) {
  const ys = [];
  for (const f of pose.frames) {
    const s = toScene(f, pose, meta);
    for (const n of ["l_toe", "r_toe", "l_heel", "r_heel", "l_ankle", "r_ankle"]) if (s.get(n)) ys.push(s.get(n)[1]);
  }
  ys.sort((a, b) => a - b);
  return ys.length ? ys[Math.floor(ys.length * 0.02)] : -1.1;
}

/** A three.js replay of the tracked pose: the runner on a belt moving at the measured speed, landings marked.
 *  clock, if given, is a function returning the time in seconds to show. The page that passes it owns play, pause and
 *  scrub (the demo page runs the replay from the video), and only the camera buttons are drawn here. */
export default function PoseViewer({ pose, beltSpeed, clock = null }) {
  const mount = useRef(null);
  const api = useRef(null);
  const [playing, setPlaying] = useState(() => !reducedMotion());
  const [speed, setSpeed] = useState(0.5);
  const [view, setView] = useState("side");
  const [frame, setFrame] = useState(0);
  const [failed, setFailed] = useState(false);
  const meta = useMemo(() => (pose ? sceneMeta(pose) : null), [pose]);
  const n = pose ? pose.frames.length : 0;
  const marks = useMemo(() => (pose ? contactMarks(pose.contacts, pose.fps, n) : []), [pose, n]);
  const live = useRef({ playing, speed, t: 0, seek: null });
  live.current.playing = playing;
  live.current.speed = speed;

  useEffect(() => {
    if (!pose || !meta || !mount.current) return undefined;
    const el = mount.current;
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch {
      setFailed(true);
      return undefined;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#1d2125");
    scene.add(new THREE.HemisphereLight(0xffffff, 0x334044, 2.2));
    const sun = new THREE.DirectionalLight(0xffffff, 1.4);
    sun.position.set(2, 4, 3);
    scene.add(sun);
    const camera = new THREE.PerspectiveCamera(35, 2, 0.01, 100);
    camera.position.set(...VIEWS.side.pos);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.copy(TARGET);
    controls.enableDamping = true;
    controls.enableZoom = false;       // the mouse wheel scrolls the page, not the camera
    controls.enablePan = false;
    const disposables = [];
    const keep = (x) => (disposables.push(x), x);

    // the belt, with stripes that move back at belt speed
    const floorY = floorOf(pose, meta);
    const belt = new THREE.Mesh(keep(new THREE.PlaneGeometry(7, 1.6)), keep(new THREE.MeshStandardMaterial({ color: 0x2a2f33, roughness: 0.9 })));
    belt.rotation.x = -Math.PI / 2;
    belt.position.y = floorY - 0.005;
    scene.add(belt);
    const stripePts = [];
    for (let x = -3.5; x <= 3.5 + 1e-9; x += STRIPE) stripePts.push(x, floorY, -0.8, x, floorY, 0.8);
    const stripeGeo = keep(new THREE.BufferGeometry());
    stripeGeo.setAttribute("position", new THREE.Float32BufferAttribute(stripePts, 3));
    const stripes = new THREE.LineSegments(stripeGeo, keep(new THREE.LineBasicMaterial({ color: 0x40474d })));
    scene.add(stripes);

    // bones as capsules, joints as spheres
    const boneGeo = keep(new THREE.CylinderGeometry(0.022, 0.022, 1, 10));
    const jointGeo = keep(new THREE.SphereGeometry(0.035, 12, 10));
    const mat = {};
    for (const side of ["left", "right", "mid"]) mat[side] = keep(new THREE.MeshStandardMaterial({ color: COLOR[side], roughness: 0.5 }));
    const bones = BONES.map(([a, b]) => {
      const side = sideOf(a) === sideOf(b) ? sideOf(a) : "mid";
      const m = new THREE.Mesh(boneGeo, mat[side]);
      scene.add(m);
      return { a, b, m };
    });
    const joints = pose.names.filter((nm) => nm !== "nose").map((nm) => {
      const m = new THREE.Mesh(jointGeo, mat[sideOf(nm)]);
      scene.add(m);
      return { nm, m };
    });
    const head = new THREE.Mesh(keep(new THREE.SphereGeometry(0.09, 16, 12)), mat.mid);
    scene.add(head);

    // the measurement: a plumb line through the hip, and the reach to the landing ankle
    const lineGeo = (pts) => {
      const g = keep(new THREE.BufferGeometry());
      g.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
      return g;
    };
    const plumb = new THREE.Line(lineGeo([0, 0, 0, 0, 0, 0]), keep(new THREE.LineDashedMaterial({ color: COLOR.plumb, dashSize: 0.05, gapSize: 0.04, transparent: true, opacity: 0.6 })));
    scene.add(plumb);
    const reach = new THREE.Line(lineGeo([0, 0, 0, 0, 0, 0]), keep(new THREE.LineBasicMaterial({ color: COLOR.reach })));
    scene.add(reach);

    const up = new THREE.Vector3(0, 1, 0);
    const va = new THREE.Vector3(), vb = new THREE.Vector3();
    function draw(f) {
      const s = toScene(pose.frames[f], pose, meta);
      for (const { a, b, m } of bones) {
        const pa = s.get(a), pb = s.get(b);
        m.visible = Boolean(pa && pb);
        if (!m.visible) continue;
        va.set(...pa); vb.set(...pb);
        m.position.copy(va).add(vb).multiplyScalar(0.5);
        const len = va.distanceTo(vb);
        m.scale.set(1, Math.max(len, 1e-4), 1);
        m.quaternion.setFromUnitVectors(up, vb.sub(va).normalize());
      }
      for (const { nm, m } of joints) {
        const p = s.get(nm);
        m.visible = Boolean(p);
        if (p) m.position.set(...p);
      }
      const nose = s.get("nose"), ls = s.get("l_shoulder"), rs = s.get("r_shoulder");
      head.visible = Boolean(nose && ls && rs);
      if (head.visible) head.position.set(nose[0], nose[1], nose[2]);
      const lh = s.get("l_hip"), rh = s.get("r_hip");
      const hip = lh && rh ? [(lh[0] + rh[0]) / 2, (lh[1] + rh[1]) / 2, (lh[2] + rh[2]) / 2] : null;
      plumb.visible = Boolean(hip);
      if (hip) {
        plumb.geometry.attributes.position.array.set([hip[0], hip[1] + 0.3, 0, hip[0], floorY, 0]);
        plumb.geometry.attributes.position.needsUpdate = true;
        plumb.computeLineDistances();
      }
      const hit = activeContact(f, marks, pose.fps);
      const ankles = ["l_ankle", "r_ankle"].map((k) => s.get(k)).filter(Boolean);
      reach.visible = Boolean(hit && hip && ankles.length);
      if (reach.visible) {
        const lead = ankles.reduce((p, q) => (q[0] > p[0] ? q : p));
        reach.geometry.attributes.position.array.set([hip[0], floorY + 0.01, 0, lead[0], floorY + 0.01, 0]);
        reach.geometry.attributes.position.needsUpdate = true;
      }
    }

    function resize() {
      const w = el.clientWidth, h = el.clientHeight;
      if (!w || !h) return;
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    }
    const ro = new ResizeObserver(resize);
    ro.observe(el);
    resize();

    let raf = 0, shown = -1, then = performance.now();
    const L = live.current;
    function tick() {
      raf = requestAnimationFrame(tick);
      const now = performance.now(), dt = Math.min((now - then) / 1000, 0.1);
      then = now;
      if (clock) L.t = clock();
      else if (L.seek != null) { L.t = L.seek; L.seek = null; }
      else if (L.playing) L.t += dt * L.speed;
      const f = frameAt(L.t, pose.fps, n);
      stripes.position.x = -((((L.t * (beltSpeed || 0)) % STRIPE) + STRIPE) % STRIPE);
      if (f !== shown) { draw(f); shown = f; setFrame(f); }
      controls.update();
      renderer.render(scene, camera);
    }
    tick();
    api.current = {
      view(key) { camera.position.set(...VIEWS[key].pos); controls.target.copy(TARGET); controls.update(); },
    };
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      controls.dispose();
      disposables.forEach((d) => d.dispose());
      renderer.dispose();
      renderer.domElement.remove();
      api.current = null;
    };
  }, [pose, meta, marks, n, beltSpeed, clock]);

  if (!pose || !meta || failed) {
    return (
      <div className="replay"><p className="empty">
        {failed ? "This browser could not start 3D graphics (WebGL), so the replay cannot be shown."
          : !pose ? "No body tracking was saved for this analysis. Reports from before the replay do not have it. Run the clip again to see it."
            : "The runner's hips were not tracked in this clip, so there is nothing to replay."}
      </p></div>
    );
  }
  const hit = activeContact(frame, marks, pose.fps);
  const seek = (f) => { live.current.seek = timeOfFrame(f, pose.fps); setPlaying(false); };
  return (
    <div className="replay">
      <div className="canvas" ref={mount}>
        {hit && (
          <div className="callout" aria-live="polite">
            Landing {hit.index + 1}{hit.side !== "unknown" ? `, ${hit.side} foot` : ""}: <b>{hit.reach.toFixed(2)} leg lengths</b> ahead of the hip
          </div>
        )}
        <div className="help">Drag to turn the view</div>
      </div>
      <div className="controls">
        {!clock && <><button type="button" className="play" onClick={() => setPlaying((p) => !p)} aria-label={playing ? "Pause the replay" : "Play the replay"}>
          {playing ? "Pause" : "Play"}
        </button>
        <div className="timeline">
          <input type="range" min={0} max={Math.max(0, n - 1)} value={frame} aria-label="Frame"
            onChange={(e) => seek(Number(e.target.value))} />
          <div className="ticks" aria-hidden="true">
            {marks.map((m) => (
              <i key={m.index} style={{ left: `${m.pos * 100}%`, background: m.side === "right" ? COLOR.right : m.side === "left" ? COLOR.left : "#9aa3a9" }} />
            ))}
          </div>
        </div>
        <span className="group" aria-label="Replay speed">
          {SPEEDS.map((s) => (
            <button key={s} type="button" aria-pressed={speed === s} onClick={() => setSpeed(s)}>{s === 1 ? "Real time" : `${s}×`}</button>
          ))}
        </span></>}
        <span className="group" aria-label="Camera">
          {Object.entries(VIEWS).map(([k, v]) => (
            <button key={k} type="button" aria-pressed={view === k} onClick={() => { setView(k); api.current?.view(k); }}>{v.label}</button>
          ))}
        </span>
      </div>
      {!clock && <div className="key">
        <span style={{ "--c": COLOR.left }}>leg the pose model labels left</span>
        <span style={{ "--c": COLOR.right }}>labelled right (it sometimes swaps them; the analysis does not rely on these labels)</span>
        <span style={{ "--c": COLOR.reach }}>foot ahead of hip at each landing</span>
        <span>{(frame / pose.fps).toFixed(2)} s of {(n / pose.fps).toFixed(1)} s</span>
      </div>}
    </div>
  );
}
