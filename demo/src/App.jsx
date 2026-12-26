import { useEffect, useRef, useState } from "react";
import { Checks, InfoItems, RearResult } from "../../frontend/src/components/Info.jsx";
import { Cues, Verdict } from "../../frontend/src/components/Report.jsx";
import { fmt, LEVEL, ord } from "../../frontend/src/report.js";
import HowItWorks from "./HowItWorks.jsx";
import Stage from "./Stage.jsx";
import clips from "./clips.json";
import copy, { fill, LINKS, rich } from "./copy.jsx";
import { mph, VerdictWord } from "./format.jsx";

const file = (clip, name) => `${import.meta.env.BASE_URL}clips/${clip.slug}/${name}`;
const fromHash = () => clips.find((c) => `#${c.slug}` === window.location.hash) || clips[0];

const loaded = new Map();
async function load(clip) {
  if (!loaded.has(clip.slug)) {
    const get = async (name) => {
      const r = await fetch(file(clip, name));
      if (!r.ok) throw new Error(`${name}: ${r.status}`);
      return r.json();
    };
    const [findings, pose] = await Promise.all([get("findings.json"), get("pose.json")]);
    loaded.set(clip.slug, { findings, pose });
  }
  return loaded.get(clip.slug);
}

/** Each clip is a plain link to its own address, so it works with a keyboard, can be shared, and Back returns to it. */
function Picker({ current }) {
  const t = copy.picker;
  const group = (label, list) => (
    <div className="picker" role="group" aria-label={label}>
      {list.map((c) => (
        <a key={c.slug} href={`#${c.slug}`} aria-current={c === current ? "true" : undefined}>
          <span className="clip-name">{c.name}</span>
          <span className="clip-speed">{fill(t.speed, { mph: mph(c.speed_ms) })}</span>
          <span className="clip-verdict">{c.view === "rear" ? rich(t.rear, { answer: c.narrow }) : rich(t.verdict, { verdict: <VerdictWord level={c.level} /> })}</span>
        </a>
      ))}
    </div>
  );
  return (
    <nav aria-label={t.groupLabel}>
      <p className="group-name">{t.sideGroup}</p>
      {group(t.sideGroup, clips.filter((c) => c.view !== "rear"))}
      <p className="group-name">{t.rearGroup}</p>
      {group(t.rearGroup, clips.filter((c) => c.view === "rear"))}
    </nav>
  );
}

function Measured({ f }) {
  const t = copy.result;
  const cad = f.advice.evidence.find((e) => e.id === "cadence");
  return (
    <div className="tiles measured">
      {f.verdict.signs.map((s) => (
        <div className="tile" key={s.id}>
          <div className="k">{s.label}</div>
          <div className="n">{fmt(s.median, s.unit)} <small>{s.unit}</small></div>
          <div className="s">{fill(t.place, { percentile: ord(s.percentile) })}</div>
        </div>
      ))}
      <div className="tile">
        <div className="k">{t.stepRate}</div>
        <div className="n">{f.summary.cadence_spm.toFixed(0)} <small>{t.stepRateUnit}</small></div>
        <div className="s">{cad.placeable ? fill(t.stepRatePlaced, { low: cad.reference["10"], high: cad.reference["90"] }) : t.stepRateNotPlaced}</div>
      </div>
    </div>
  );
}

function Photos({ clip, f, onPick }) {
  const t = copy.photos;
  return (
    <section className="section">
      <h3>{t.heading}</h3>
      <div className="film">
        {f.key_frames.map((k) => {
          const v = { number: k.step + 1, seconds: k.t.toFixed(2), distance: k.reach_ic.toFixed(2) };
          return (
            <button type="button" key={k.file} onClick={() => onPick(k.step)} aria-label={fill(t.select, v)}>
              <img src={file(clip, k.file)} loading="lazy" alt={fill(t.alt, v)} />
              <span className="cap"><span>{fill(t.caption, v)}</span><span>{v.distance}</span></span>
            </button>
          );
        })}
      </div>
      <p className="legend">{t.legend}</p>
    </section>
  );
}

/** A clip from behind: narrow steps and step rate, photos and how they are measured. There is no 3D replay. */
function Rear({ clip, f, pose, stage, picked }) {
  const t = copy.rear, rear = f.rear;
  return (
    <div>
      <Stage ref={stage} clip={clip} pose={pose} rear={rear} video={file(clip, "video.mp4")} poster={file(clip, "poster.jpg")} still={0} reveal={picked} />
      <section className="result-rear" aria-label={copy.result.label}>
        <RearResult checks={rear.checks} kicker={t.kicker} note={t.summary} />
      </section>
      <section className="section">
        <h3>{t.photos}</h3>
        <div className="film">
          {rear.frames.map((k) => {
            const v = { seconds: k.t.toFixed(2), side: copy.stage[k.side] };
            const index = rear.steps.findIndex((s) => s.t === k.t);
            return (
              <button type="button" key={k.file} onClick={() => stage.current.showLanding(index)} aria-label={fill(copy.photos.select, { number: index + 1 })}>
                <img src={file(clip, k.file)} loading="lazy" alt={fill(t.photoAlt, v)} />
                <span className="cap"><span>{fill(t.photoCaption, v)}</span></span>
              </button>
            );
          })}
        </div>
        <p className="legend">{t.photosLegend} {t.mirrored}</p>
      </section>
      <section className="section how-rear">
        <h3>{t.how}</h3>
        <p className="prose">{t.find}</p>
        <p className="prose">{t.width}</p>
        <p className="prose">{t.limits}</p>
        <p className="prose">{t.range}</p>
        <p className="prose">{copy.stepRate.how}</p>
      </section>
    </div>
  );
}

export default function App() {
  const [clip, setClip] = useState(fromHash);
  const [data, setData] = useState(null);           // { slug, findings, pose } or { slug, error }
  const stage = useRef(null);
  const picked = useRef(false);                     // the visitor chose a clip, so bring it into view

  useEffect(() => {
    const go = () => { picked.current = true; setClip(fromHash()); };
    window.addEventListener("hashchange", go);
    return () => window.removeEventListener("hashchange", go);
  }, []);
  useEffect(() => {
    let old = false;
    load(clip).then((d) => { if (!old) setData({ slug: clip.slug, ...d }); })
      .catch(() => { if (!old) setData({ slug: clip.slug, error: true }); });
    return () => { old = true; };
  }, [clip]);

  const ready = data && data.slug === clip.slug ? data : null;
  const f = ready && ready.findings;
  return (
    <>
      <header className="top">
        <h1>{copy.header.name}</h1>
        <a href={LINKS.repo}>{copy.header.code}</a>
      </header>
      <main className="page">
        <div className="intro">
          <p className="lead">{rich(copy.intro.lead)}</p>
          <p>{rich(copy.intro.overstriding)}</p>
          <p>{rich(copy.intro.saved)}</p>
        </div>

        <h2 className="pick">{copy.picker.heading}</h2>
        <Picker current={clip} />
        <p className="legend">{copy.picker.names}</p>

        {ready && ready.error && <p className="load-error" role="alert">{copy.picker.loadError}</p>}
        {!ready && <div className="stage loading" role="status">{copy.picker.loading}</div>}
        {f && f.rear && <Rear key={clip.slug} clip={clip} f={f} pose={ready.pose} stage={stage} picked={picked} />}
        {f && !f.rear && (
          <div key={clip.slug}>
            <Stage ref={stage} clip={clip} pose={ready.pose} beltSpeed={f.speed.ll_per_s} video={file(clip, "video.mp4")}
              poster={file(clip, "poster.jpg")} still={f.key_frames[0].step} reveal={picked} />
            <section className="result" aria-label={copy.result.label}>
              <Verdict f={f} />
              <Measured f={f} />
            </section>
            <Photos clip={clip} f={f} onPick={(step) => stage.current.showLanding(step)} />
            <section className="section">
              <h3>{copy.next.heading}</h3>
              <Cues f={f} />
              <p className="legend">{rich(copy.next.legend, { tierB: f.rule.tiers.B, tierC: f.rule.tiers.C })}</p>
            </section>
            <section className="section">
              <h3>{copy.stepRate.heading}</h3>
              <Checks checks={f.checks} cues={f.feedback.cues} />
              <p className="legend">{copy.stepRate.how}</p>
            </section>
            <section className="section">
              <h3>{copy.extras.heading}</h3>
              <p className="legend lead">{copy.extras.note}</p>
              <InfoItems items={f.extras} />
            </section>
            <HowItWorks f={f} pose={ready.pose} photo={(name) => file(clip, name)} />
          </div>
        )}
        <section className="notes-block">
          <h2>{copy.notes.heading}</h2>
          <p>{rich(copy.notes.limits)}</p>
          <p>{rich(copy.notes.clips)}</p>
          <p>{rich(copy.notes.data)}</p>
        </section>
      </main>
      <footer className="foot">
        <a href={LINKS.repo}>{copy.footer.code}</a>
        <a href={LINKS.site}>{copy.footer.site}</a>
      </footer>
    </>
  );
}
