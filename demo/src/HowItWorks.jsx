import { useEffect, useRef, useState } from "react";
import { SignRow } from "../../frontend/src/components/Report.jsx";
import { fmt, ord } from "../../frontend/src/report.js";
import copy, { fill, rich } from "./copy.jsx";
import { kmh, mph, VerdictWord } from "./format.jsx";

const t = copy.how;
const SPAN = 1.6;                 // seconds of the clip shown in the landing chart

/** How far the front ankle is ahead of the hip in every frame, in leg lengths: the signal landings are found in. */
function frontFoot(pose) {
  const col = (name) => pose.names.indexOf(name);
  const lh = col("l_hip"), rh = col("r_hip"), ankles = [col("l_ankle"), col("r_ankle")];
  const dir = pose.facing === "left" ? -1 : 1;
  return pose.frames.map((f) => {
    if (!f[lh] || !f[rh]) return null;
    const x = (f[lh][0] + f[rh][0]) / 2, y = (f[lh][1] + f[rh][1]) / 2;
    const ahead = ankles.map((a) => f[a]).filter((p) => p && p[1] > y).map((p) => (dir * (p[0] - x)) / pose.leg_px);
    return ahead.length ? Math.max(...ahead) : null;
  });
}

function LandingChart({ f, pose, step }) {
  const box = useRef(null);
  const [W, setW] = useState(0);
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(Math.round(e.contentRect.width)));
    ro.observe(box.current);
    return () => ro.disconnect();
  }, []);
  const H = 210, pl = 34, pr = 8, pt = 30, pb = 26;
  const chart = () => {
    const n = pose.frames.length, fps = pose.fps;
    const t0 = Math.max(0, Math.min(step.t_contact - SPAN * 0.42, (n - 1) / fps - SPAN)), t1 = t0 + SPAN;
    const pts = frontFoot(pose).map((v, i) => [i / fps, v]).filter(([t, v]) => v != null && t >= t0 && t <= t1);
    const lo = Math.min(0, ...pts.map((p) => p[1])), hi = Math.max(...pts.map((p) => p[1])) * 1.05;
    const x = (t) => pl + ((t - t0) / SPAN) * (W - pl - pr), y = (v) => pt + ((hi - v) / (hi - lo)) * (H - pt - pb);
    const seen = f.steps.filter((s) => s.t_contact >= t0 && s.t_contact <= t1);
    const cx = x(step.t_contact);
    return (
      <svg width={W} height={H} role="img"
        aria-label={fill(t.find.chartAlt, { seconds: SPAN })}>
        {[0, 0.1, 0.2, 0.3, 0.4].filter((v) => v >= lo && v <= hi).map((v) => (
          <g key={v}><line x1={pl} x2={W - pr} y1={y(v)} y2={y(v)} stroke="var(--line)" /><text x={pl - 6} y={y(v) + 4} textAnchor="end">{v.toFixed(1)}</text></g>
        ))}
        <polyline points={pts.map(([t, v]) => `${x(t).toFixed(1)},${y(v).toFixed(1)}`).join(" ")} fill="none" stroke="var(--ink)" strokeWidth={1.5} />
        {pts.map(([t, v]) => <circle key={t} cx={x(t)} cy={y(v)} r={2} fill="var(--ink)" />)}
        {seen.map((s) => (
          <g key={s.index}>
            <line x1={x(s.t_contact)} x2={x(s.t_contact)} y1={y(s.reach_ic)} y2={y(lo)} stroke="var(--amber)" strokeWidth={1.5} />
            <circle cx={x(s.t_contact)} cy={y(s.reach_ic)} r={5} fill="var(--amber)" stroke="var(--paper)" strokeWidth={1.5} />
          </g>
        ))}
        <text className="strong" x={cx} y={14} textAnchor="middle">{fill(t.find.chartLanding, { number: step.index + 1 })}</text>
        <line x1={cx} x2={cx} y1={18} y2={y(step.reach_ic) - 8} stroke="var(--muted)" />
        <text x={pl} y={H - 6}>{fill(t.find.chartTime, { seconds: t0.toFixed(1) })}</text>
        <text x={W - pr} y={H - 6} textAnchor="end">{fill(t.find.chartTime, { seconds: t1.toFixed(1) })}</text>
      </svg>
    );
  };
  return <div className="landing-chart" ref={box} style={{ minHeight: H }}>{W > 0 && chart()}</div>;
}

// which of the rule's three bands a measurement falls in: a key of copy.how.verdict, and a class name
const standing = (s, v) => (s.percentile >= v.likely_percentile ? "standsOut" : s.percentile >= v.possible_percentile ? "fairlyHigh" : "notHigh");

function PercentileTrack({ v }) {
  return (
    <div className="track-table">
      {v.signs.map((s) => (
        <div className="track-row" key={s.id}>
          <div className="track-name">{s.label}</div>
          <div className="track" style={{ "--possible-at": `${v.possible_percentile}%`, "--likely-at": `${v.likely_percentile}%` }} aria-hidden="true">
            <i className={standing(s, v)} style={{ left: `${s.percentile}%` }} />
          </div>
          <div className="track-value">{rich(t.verdict.value, { percentile: ord(s.percentile), standing: t.verdict[standing(s, v)] })}</div>
        </div>
      ))}
      <div className="track-row track-axis" aria-hidden="true">
        <div className="track">{[0, v.possible_percentile, v.likely_percentile].map((p) => <span key={p} style={{ left: `${p}%` }}>{p}</span>)}</div>
      </div>
    </div>
  );
}

// why the rule gives this verdict: a key of copy.how.verdict
function reason(v) {
  const count = (band) => v.signs.filter((s) => standing(s, v) === band).length;
  if (count("standsOut")) return count("standsOut") === v.signs.length ? "bothStandOut" : "oneStandsOut";
  return ["neither", "oneFairlyHigh", "bothFairlyHigh"][count("fairlyHigh")];
}

export default function HowItWorks({ f, pose, photo }) {
  const v = f.verdict, [reach, shin] = v.signs, q = f.quality.metrics;
  // the example landing: of those with a photo, the one closest to both medians (0.05 leg lengths weighs as much as 5 degrees)
  const off = (s) => Math.abs(s.reach_ic - reach.median) / 0.05 + Math.abs(s.tibia_lr_deg - shin.median) / 5;
  const step = f.steps.filter((s) => f.key_frames.some((k) => k.step === s.index)).reduce((p, s) => (off(s) < off(p) ? s : p));
  const key = f.key_frames.find((k) => k.step === step.index);
  const ev = (id) => f.advice.evidence.find((e) => e.id === id);
  const number = step.index + 1, landings = f.summary.steps;
  const frames = (share) => fill(t.track.frames, { count: Math.round(share * q.frames), total: q.frames });
  const word = (level) => <VerdictWord level={level} />;
  const limit = (p) => ord(p).split(" ")[0];
  return (
    <section className="how">
      <h2>{t.heading}</h2>
      <ol>
        <li>
          <div className="say">
            <h3>{t.track.heading}</h3>
            <p>{rich(t.track.text)}</p>
          </div>
          <dl className="facts">
            <div><dt>{t.track.tracked}</dt><dd>{frames(q.tracked_frames)}</dd></div>
            <div><dt>{t.track.usable}</dt><dd>{frames(q.valid_leg_frames)}</dd></div>
            <div><dt>{t.track.rate}</dt><dd>{fill(t.track.rateValue, { fps: q.fps.toFixed(0) })}</dd></div>
            <div><dt>{t.track.check}</dt><dd>{f.quality.ok ? t.track.passed : t.track.refused}</dd></div>
          </dl>
        </li>
        <li>
          <div className="say">
            <h3>{t.find.heading}</h3>
            <p>{rich(t.find.text)}</p>
            <p>{rich(t.find.clip, { landings, seconds: q.duration_s.toFixed(1) })}</p>
          </div>
          <figure>
            <LandingChart f={f} pose={pose} step={step} />
            <figcaption>{t.find.chartLegend}</figcaption>
          </figure>
        </li>
        <li>
          <div className="say">
            <h3>{t.measure.heading}</h3>
            <p>{rich(t.measure.text)}</p>
            <table>
              <thead><tr><td /><th scope="col">{fill(t.measure.columnLanding, { number })}</th><th scope="col">{fill(t.measure.columnMedian, { landings: reach.n })}</th></tr></thead>
              <tbody>
                <tr><th scope="row">{t.measure.rowDistance}</th><td>{fmt(step.reach_ic, reach.unit)}</td><td>{rich(t.measure.distance, { value: fmt(reach.median, reach.unit) })}</td></tr>
                <tr><th scope="row">{t.measure.rowAngle}</th><td>{fmt(step.tibia_lr_deg, shin.unit)}°</td><td><b>{fmt(shin.median, shin.unit)}°</b></td></tr>
              </tbody>
            </table>
          </div>
          <figure className="photo">
            <img src={photo(key.file)} loading="lazy" alt={fill(t.measure.photoAlt, { number })} />
          </figure>
        </li>
        <li className="wide">
          <div className="say">
            <h3>{t.compare.heading}</h3>
            <p>{rich(t.compare.text, { kmh: kmh(f.speed.speed_ms), mph: mph(f.speed.speed_ms) })}</p>
          </div>
          <div className="signs">
            {v.signs.map((s) => <SignRow key={s.id} f={f} v={v} s={s} e={ev(s.id)} info={false} />)}
          </div>
        </li>
        <li>
          <div className="say">
            <h3>{t.verdict.heading}</h3>
            <p>{rich(t.verdict.text, { possible: word("possible"), likely: word("likely"), possibleLimit: limit(v.possible_percentile), likelyLimit: limit(v.likely_percentile) })}</p>
            <p>{rich(t.verdict[reason(v)], { verdict: word(v.level) })}</p>
          </div>
          <PercentileTrack v={v} />
        </li>
      </ol>
      <p className="legend">{rich(t.depth)}</p>
    </section>
  );
}
