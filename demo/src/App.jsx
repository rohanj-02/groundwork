import { useEffect, useRef, useState } from "react";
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
  return (
    <nav className="picker" aria-label={t.groupLabel}>
      {clips.map((c) => (
        <a key={c.slug} href={`#${c.slug}`} aria-current={c === current ? "true" : undefined}>
          <span className="clip-name">{c.name}</span>
          <span className="clip-speed">{fill(t.speed, { mph: mph(c.speed_ms) })}</span>
          <span className="clip-verdict">{rich(t.verdict, { verdict: <VerdictWord level={c.level} /> })}</span>
        </a>
      ))}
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
        {f && (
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
