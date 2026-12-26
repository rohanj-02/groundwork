import { useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState } from "react";
import { FootPlacement } from "../../frontend/src/components/Info.jsx";
import PoseViewer from "../../frontend/src/components/PoseViewer.jsx";
import { activeContact, contactMarks, frameAt, SPEEDS, timeOfFrame } from "../../frontend/src/playback.js";
import copy, { fill, rich } from "./copy.jsx";

const t = copy.stage;
const COLOR = { left: "#4cc4ba", right: "#a892f5", unknown: "#9aa3a9" };
const LEG = ["hip", "knee", "ankle", "heel", "toe"];
const calm = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** The tracked legs drawn on the video, and at each landing the measurement: the line through the hip and the arrow
 *  to the front ankle, as in the app's landing photos. */
function Tracking({ pose, frame, hit }) {
  const at = (name) => pose.frames[frame][pose.names.indexOf(name)];
  const legs = ["left", "right"].map((side) => ({ side, pts: LEG.map((j) => at(`${side[0]}_${j}`)) })).filter((l) => l.pts.every(Boolean));
  const lh = at("l_hip"), rh = at("r_hip");
  const dir = pose.facing === "left" ? -1 : 1;
  let mark = null;
  if (hit && lh && rh && legs.length) {
    const hip = [(lh[0] + rh[0]) / 2, (lh[1] + rh[1]) / 2];
    const ankle = legs.map((l) => l.pts[2]).reduce((p, q) => (dir * q[0] > dir * p[0] ? q : p));
    const y = ankle[1] + 0.03 * pose.leg_px, tip = 0.05 * pose.leg_px;
    mark = (
      <>
        <line className="plumb" x1={hip[0]} x2={hip[0]} y1={hip[1] - 0.3 * pose.leg_px} y2={y} />
        <path className="reach" d={`M${hip[0]} ${y}H${ankle[0]}m${-dir * tip} ${-tip}l${dir * tip} ${tip}l${-dir * tip} ${tip}`} />
      </>
    );
  }
  return (
    <svg className="tracking" viewBox={`0 0 ${pose.width} ${pose.height}`} aria-hidden="true">
      {legs.map(({ side, pts }) => (
        <polyline key={side} points={pts.map((p) => `${p[0]},${p[1]}`).join(" ")} stroke={COLOR[side]} />
      ))}
      {mark}
    </svg>
  );
}

/** From behind: the legs, a line down from the middle of the hips, and at each landing the heel on the belt. */
function RearTracking({ pose, frame, hit }) {
  const at = (name) => pose.frames[frame][pose.names.indexOf(name)];
  const lh = at("l_hip"), rh = at("r_hip"), heels = [at("l_heel"), at("r_heel")];
  const legs = ["left", "right"].map((side) => ({ side, pts: ["hip", "knee", "ankle", "heel"].map((j) => at(`${side[0]}_${j}`)) })).filter((l) => l.pts.every(Boolean));
  const x = lh && rh && (lh[0] + rh[0]) / 2, heel = heels.every(Boolean) && heels.reduce((p, q) => (q[1] > p[1] ? q : p));
  return (
    <svg className="tracking" viewBox={`0 0 ${pose.width} ${pose.height}`} aria-hidden="true">
      {legs.map(({ side, pts }) => <polyline key={side} points={pts.map((p) => `${p[0]},${p[1]}`).join(" ")} stroke={COLOR[side]} />)}
      {x && heel && <line className="plumb" x1={x} x2={x} y1={(lh[1] + rh[1]) / 2} y2={Math.max(heels[0][1], heels[1][1]) + 12} />}
      {hit && heel && <circle className="heel" cx={heel[0]} cy={heel[1]} r="9" />}
    </svg>
  );
}

/** The video and the 3D replay side by side. The video is the only clock: `time` follows the frame on screen, and the
 *  replay, the drawing on the video and the timeline all read it. */
export default function Stage({ ref, clip, pose, beltSpeed, rear = null, video: src, poster, still, reveal }) {
  const box = useRef(null), video = useRef(null);
  const time = useRef(0);
  const target = useRef(null);          // the frame a seek is on its way to; the video's old frames are ignored until then
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState(0.5);
  const [tracking, setTracking] = useState(true);
  const [failed, setFailed] = useState(false);
  const fps = pose.fps, n = pose.frames.length;
  const marks = useMemo(() => contactMarks(pose.contacts, fps, n), [pose, fps, n]);
  const clock = useCallback(() => time.current, []);

  const show = useCallback((t) => { time.current = t; setFrame(frameAt(t, fps, n)); }, [fps, n]);
  const seek = useCallback((f) => {
    const v = video.current;
    v.pause();
    target.current = f;
    show(timeOfFrame(f, fps));
    v.currentTime = timeOfFrame(f, fps);
  }, [fps, show]);
  const landing = useCallback((index) => {
    const m = marks.find((x) => x.index === index);
    if (m) seek(m.frame);
  }, [marks, seek]);

  const bringIntoView = () => box.current.scrollIntoView({
    block: box.current.offsetHeight > window.innerHeight ? "start" : "nearest",      // the video first, if not all of it fits
    behavior: calm() ? "auto" : "smooth",
  });
  useImperativeHandle(ref, () => ({ showLanding(index) { landing(index); bringIntoView(); } }), [landing]);
  useEffect(() => { if (reveal.current) bringIntoView(); }, [reveal]);

  useEffect(() => {
    const v = video.current;
    let id = 0;
    const next = v.requestVideoFrameCallback
      ? (cb) => v.requestVideoFrameCallback((_, info) => cb(info.mediaTime + 0.5 / fps))     // the frame on screen
      : (cb) => requestAnimationFrame(() => cb(v.currentTime));
    const step = (t) => {
      if (target.current == null) show(t);
      id = next(step);
    };
    id = next(step);
    if (calm()) landing(still);
    else v.play().catch(() => {});      // a browser may refuse to autoplay; the Play button still works
    return () => { if (v.cancelVideoFrameCallback) v.cancelVideoFrameCallback(id); else cancelAnimationFrame(id); };
  }, [fps, show, landing, still]);

  useEffect(() => { video.current.defaultPlaybackRate = video.current.playbackRate = rate; }, [rate]);

  const hit = activeContact(frame, marks, fps);
  const last = marks.filter((m) => m.frame <= frame).at(-1);
  const where = last && (last.reach < 0 ? t.past : t.ownSide);
  const step = (d) => {
    const ahead = marks.filter((m) => (d > 0 ? m.frame > frame : m.frame < frame));
    const m = ahead.at(d > 0 ? 0 : -1) || marks.at(d > 0 ? 0 : -1);
    if (m) seek(m.frame);
  };
  const nearest = (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    const pos = (e.clientX - r.left) / r.width;
    seek(marks.reduce((p, q) => (Math.abs(q.pos - pos) < Math.abs(p.pos - pos) ? q : p)).frame);
  };

  return (
    <div className={`stage${rear ? " rear" : ""}`} ref={box} style={{ "--ratio": pose.width / pose.height }}>
      <div className="views">
        <div className="clip">
          <video ref={video} src={src} poster={poster} width={pose.width} height={pose.height} muted loop playsInline preload="auto"
            aria-label={fill(t.videoLabel, { clip: clip.name })}
            onPlay={() => { target.current = null; setPlaying(true); }} onPause={() => setPlaying(false)}
            onSeeked={(e) => { if (!e.currentTarget.seeking) target.current = null; }} onError={() => setFailed(true)} />
          {tracking && (rear ? <RearTracking pose={pose} frame={frame} hit={hit} /> : <Tracking pose={pose} frame={frame} hit={hit} />)}
          <button type="button" className="toggle" aria-pressed={tracking} onClick={() => setTracking((on) => !on)}>{t.tracking}</button>
          {failed && <p className="empty">{t.videoError}</p>}
        </div>
        {rear ? <div className="placement"><h3>{copy.rear.placement}</h3><FootPlacement rear={rear} current={last ? last.index : null} legend={false} /></div>
          : <PoseViewer pose={pose} beltSpeed={beltSpeed} clock={clock} />}
      </div>
      <div className="controls">
        <button type="button" className="play" onClick={() => (playing ? video.current.pause() : video.current.play().catch(() => {}))}>
          {playing ? t.pause : t.play}
        </button>
        <div className="timeline">
          <input type="range" min={0} max={n - 1} value={frame} aria-label={t.timelineLabel}
            aria-valuetext={fill(t.timelineValue, { seconds: (frame / fps).toFixed(2) })} onChange={(e) => seek(Number(e.target.value))} />
          <div className="ticks" aria-hidden="true" onClick={nearest}>
            {marks.map((m) => (
              <i key={m.index} className={hit === m ? "on" : ""} style={{ left: `${m.pos * 100}%`, background: COLOR[m.side] || COLOR.unknown }} />
            ))}
          </div>
        </div>
        <span className="group" role="group" aria-label={t.speedLabel}>
          {SPEEDS.map((s) => (
            <button key={s} type="button" aria-pressed={rate === s} onClick={() => setRate(s)}>{s === 1 ? t.realTime : fill(t.slow, { rate: s })}</button>
          ))}
        </span>
      </div>
      <div className="landing-row">
        <span className="group" role="group" aria-label={t.jumpLabel}>
          <button type="button" onClick={() => step(-1)}>{t.previous}</button>
          <button type="button" onClick={() => step(1)}>{t.next}</button>
        </span>
        <p className="readout" aria-live={playing ? "off" : "polite"}>
          {last && rear ? rich(t.rearLanding, { number: last.index + 1, side: t[last.side], distance: Math.abs(last.reach).toFixed(2), where })
            : last ? rich(t[last.side] ? t.landing : t.landingNoSide, { number: last.index + 1, side: t[last.side], distance: last.reach.toFixed(2) })
            : t.beforeFirst}
        </p>
      </div>
      <div className="key">
        <span style={{ "--c": COLOR.left }}>{t.keyLeft}</span>
        <span style={{ "--c": COLOR.right }}>{t.keyRight}</span>
        <span style={{ "--c": "#ffb347" }}>{rear ? t.keyHeel : t.keyDistance}</span>
        {rear && <span style={{ "--c": "#fff" }}>{t.keyMiddle}</span>}
        <span className="when">{fill(t.time, { seconds: (frame / fps).toFixed(2), total: (n / fps).toFixed(1) })}</span>
      </div>
    </div>
  );
}
