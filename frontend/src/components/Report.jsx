import { Checks, InfoItems, RearReport } from "./Info.jsx";
import PoseViewer from "./PoseViewer.jsx";
import { citeShort, fmt, LEVEL, ord, sentencesWithSources, speedTile, strideTile, wordingSource } from "../report.js";

const TIERS = {
  A: "A peer-reviewed study gives numbers this can be anchored to.",
  B: "An accepted clinical sign, or a change with consistent laboratory evidence, but no validated cut-off and no trial showing a benefit.",
  C: "A coaching heuristic or expert opinion; shown as information.",
};
const OLD_HEAD = /^(Overstriding is (likely|possible) in this clip[^.]*\.|No overstriding was detected in this clip\.|This clip could not be judged( for overstriding)?\.)\s*/;

const tierTitle = (f, t) => `Evidence tier ${t}: ${((f.rule && f.rule.tiers) || TIERS)[t] || ""}`;

function RangeBar({ s, v, info }) {
  const W = 560, H = 64, pad = 14, R = s.reference;
  let lo = Math.min(R["10"], s.q25), hi = Math.max(R["90"], s.q75);
  const m = (hi - lo) * 0.12 || 1;
  lo -= m; hi += m;
  const x = (t) => pad + ((t - lo) / (hi - lo)) * (W - 2 * pad);
  const col = info ? "var(--muted)" : s.percentile >= v.likely_percentile ? "var(--likely)" : s.percentile >= v.possible_percentile ? "var(--possible)" : "var(--clear)";
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img"
      aria-label={`${s.label}: your median ${fmt(s.median, s.unit)} ${s.unit}; reference runners' middle half ${fmt(R["25"], s.unit)} to ${fmt(R["75"], s.unit)}`}>
      <rect x={x(R["10"])} y={24} width={x(R["90"]) - x(R["10"])} height={14} fill="var(--band)" rx={2} />
      <rect x={x(R["25"])} y={24} width={x(R["75"]) - x(R["25"])} height={14} fill="var(--band2)" rx={2} />
      <line x1={x(R["50"])} x2={x(R["50"])} y1={22} y2={40} stroke="var(--muted)" strokeWidth={1.5} />
      {["10", "50", "90"].map((p) => <text key={p} x={x(R[p])} y={54} textAnchor="middle">{fmt(R[p], s.unit)}</text>)}
      <text x={x(R["10"])} y={16}>reference runners, 10th to 90th percentile</text>
      <line x1={x(s.q25)} x2={x(s.q75)} y1={31} y2={31} stroke={col} strokeWidth={3} strokeLinecap="round" />
      <circle cx={x(s.median)} cy={31} r={7} fill={col} stroke="var(--surface)" strokeWidth={2} />
    </svg>
  );
}

function StepChart({ f }) {
  const steps = f.steps.filter((s) => s.reach_ic != null);
  const sign = f.verdict.signs.find((s) => s.id === "reach_ic");
  if (steps.length < 2 || !sign) return null;
  const W = 760, H = 170, pl = 40, pr = 10, pt = 12, pb = 26, ref = sign.reference;
  const ys = steps.map((s) => s.reach_ic).concat([ref["10"], ref["90"]]);
  let lo = Math.min(...ys), hi = Math.max(...ys);
  const m = (hi - lo) * 0.1;
  lo -= m; hi += m;
  const t0 = steps[0].t_contact, t1 = steps[steps.length - 1].t_contact;
  const x = (t) => pl + ((t - t0) / (t1 - t0)) * (W - pl - pr), y = (v) => pt + ((hi - v) / (hi - lo)) * (H - pt - pb);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Foot-ahead-of-hip distance for each landing over the clip">
      <rect x={pl} y={y(ref["90"])} width={W - pl - pr} height={y(ref["10"]) - y(ref["90"])} fill="var(--band)" />
      <rect x={pl} y={y(ref["75"])} width={W - pl - pr} height={y(ref["25"]) - y(ref["75"])} fill="var(--band2)" />
      {[lo + m, (lo + hi) / 2, hi - m].map((v) => <text key={v} x={pl - 6} y={y(v) + 4} textAnchor="end">{v.toFixed(2)}</text>)}
      <text x={pl} y={H - 6}>0 s</text>
      <text x={W - pr} y={H - 6} textAnchor="end">{(t1 - t0).toFixed(1)} s</text>
      {steps.map((s) => {
        const cx = x(s.t_contact), cy = y(s.reach_ic);
        const title = `Landing ${s.index + 1}${s.side !== "unknown" ? ` (${s.side})` : ""}: ${s.reach_ic.toFixed(2)} leg lengths`;
        return s.side === "right"
          ? <rect key={s.index} x={cx - 4.5} y={cy - 4.5} width={9} height={9} fill="var(--right)" stroke="var(--surface)" strokeWidth={1.5}><title>{title}</title></rect>
          : <circle key={s.index} cx={cx} cy={cy} r={5} fill={s.side === "left" ? "var(--left)" : "var(--muted)"} stroke="var(--surface)" strokeWidth={1.5}><title>{title}</title></circle>;
      })}
    </svg>
  );
}

export function SignRow({ f, v, s, e, info }) {
  const legs = Object.entries(s.by_leg || {}).map(([k, o]) => `${k} ${fmt(o.median, s.unit)}`).join(", ");
  const note = (f.rule.signs || {})[s.id] || { evidence_note: "" };
  return (
    <div className="sign">
      <div>
        <div className="name">{s.label}<span className="tier" title={tierTitle(f, s.evidence_tier)}>tier {s.evidence_tier}</span>
          {info && <span className="info">information only</span>}</div>
        <div className="val">{fmt(s.median, s.unit)} <small>{s.unit}</small></div>
        <div className="pct">{ord(s.percentile)} at your speed</div>
        {e && e.reading && <div className="pct">{e.reading}</div>}
        {legs && <div className="pct">{legs}</div>}
      </div>
      <div><RangeBar s={s} v={v} info={info} /></div>
      <details>
        <summary>How this is measured and the evidence</summary>
        <p>{s.definition}</p>
        <p>{note.evidence_note}</p>
        <p>Dot: the median of your {s.n} landings. Bar through it: the middle half of your landings. Shaded band: reference runners at the same speed.</p>
      </details>
    </div>
  );
}

export function Verdict({ f }) {
  const lv = LEVEL[f.verdict.level];
  const sents = sentencesWithSources(f.feedback);
  const conf = f.advice && f.advice.confidence && f.advice.confidence.level;
  const traced = sents.some((s) => s.facts.length);
  return (
    <div className={`verdict tone-${lv.tone}`}>
      <div className="kicker">{lv.kicker}</div>
      <h2>{lv.head}</h2>
      <p className="summary">{sents.map((s) => s.text.replace(OLD_HEAD, "")).join(" ")}</p>
      <div className="meta">
        {conf && <span>Confidence: <b>{conf}</b></span>}
        <span>Wording: {wordingSource(f.feedback)}</span>
        <span>{f.video}</span>
      </div>
      {traced && (
        <details className="sources">
          <summary>What each sentence is based on</summary>
          <ol>{sents.map((s, i) => (
            <li key={i}>{s.text} <br />{s.facts.map((x) => <span key={x} className="chip">{x}</span>)}</li>
          ))}</ol>
        </details>
      )}
    </div>
  );
}

export function Cues({ f }) {
  const recs = f.advice ? Object.fromEntries(f.advice.recommendation.map((r) => [r.id, r])) : {};
  return (
    <ol className="cues">{f.feedback.cues.map((c) => (
      <li key={c.id}><div>{c.text}
        {recs[c.id] && recs[c.id].target_text && <span className="target">{recs[c.id].target_text}</span>}
        <span className="tier" title={tierTitle(f, c.evidence_tier)}>tier {c.evidence_tier}</span>
        {c.citations.length > 0 && <div className="cite">{citeShort(f, c.citations)}</div>}
      </div></li>))}</ol>
  );
}

function Replay({ f, pose }) {
  return (
    <section className="section">
      <h3>3D replay</h3>
      <PoseViewer pose={pose} beltSpeed={f.speed ? f.speed.ll_per_s : 0} />
      <p className="legend">The body landmarks tracked in every frame, on a belt moving at the {f.speed && f.speed.speed_ms ? "entered" : "measured"} speed.
        One side-on camera cannot measure depth, so the left and right limbs are drawn a fixed distance apart; every measurement in this report is taken from the side view.</p>
    </section>
  );
}

export default function Report({ f, job, pose }) {
  const v = f.verdict, a = f.advice || null;
  if (f.rear && f.rear.ok) return <RearReport f={f} job={job} />;
  if (v.level === "inconclusive") {
    const reasons = [...f.quality.reasons, ...((f.rear && f.rear.reasons) || [])];
    const steps = a ? a.recommendation.map((r) => r.text) : f.feedback.cues.map((c) => c.text);
    return (
      <div>
        <Verdict f={f} />
        <section className="section"><h3>Why this clip could not be judged</h3>
          <ul className="reasons">{reasons.map((r) => <li key={r}>{r}</li>)}</ul></section>
        <section className="section"><h3>What to do next</h3>
          <ol className="cues">{steps.map((s) => <li key={s}><div>{s}</div></li>)}</ol></section>
        {pose && <Replay f={f} pose={pose} />}
      </div>
    );
  }
  const ev = (id) => (a ? a.evidence.find((e) => e.id === id) : null);
  const sm = f.summary, cad = ev("cadence"), cr = sm.cadence_reference;
  const speed = speedTile(f), stride = strideTile(f);
  const notes = [...v.notes, ...f.quality.warnings].filter((n) => !(a && a.what_would_change.length && n.startsWith("Your speed is uncertain in this clip")));
  const tiers = (f.rule && f.rule.tiers) || TIERS;
  return (
    <div>
      <Verdict f={f} />
      <Replay f={f} pose={pose} />
      {f.key_frames && f.key_frames.length > 0 && (
        <section className="section"><h3>Landings frame by frame</h3>
          <div className="film">{f.key_frames.map((k) => (
            <figure key={k.file}>
              <img src={`/jobs/${job}/${k.file}`} alt={`Frame at landing ${k.step + 1}, foot ${k.reach_ic.toFixed(2)} leg lengths ahead of the hip`} loading="lazy" />
              <figcaption><span>{k.t.toFixed(2)} s{k.side !== "unknown" ? `, ${k.side}` : ""}</span><span>{k.reach_ic.toFixed(2)}</span></figcaption>
            </figure>))}</div>
          <p className="legend">White: a vertical line through the hip. Orange: the distance to the ankle at landing. Teal: the landing leg.</p>
        </section>
      )}
      <section className="section"><h3>What was measured</h3>
        {a && <p className="prose">{a.observation}</p>}
        {v.signs.map((s) => <SignRow key={s.id} f={f} v={v} s={s} e={ev(s.id)} info={false} />)}
        {(v.supporting || []).map((s) => <SignRow key={s.id} f={f} v={v} s={s} e={ev(s.id)} info />)}
      </section>
      <section className="section"><h3>Every landing</h3>
        <StepChart f={f} />
        <p className="legend">Foot ahead of hip, in leg lengths, at each landing. {sm.sides_resolved ? "Circles: left foot. Squares: right foot. " : ""}Shaded: reference runners at the same speed.</p>
      </section>
      <section className="section"><h3>Clip facts</h3>
        <div className="tiles">
          <div className="tile"><div className="k">Step rate</div><div className="n">{sm.cadence_spm.toFixed(0)}</div>
            <div className="s">{cad ? (cad.placeable ? `per minute; reference ${cad.reference["10"]} to ${cad.reference["90"]} at this speed` : "per minute; needs your speed to compare") : `per minute; typical ${cr["10"].toFixed(0)} to ${cr["90"].toFixed(0)}`}</div></div>
          {stride && <div className="tile"><div className="k">Stride length (context)</div><div className="n">{stride.value} {stride.unit}</div><div className="s">{stride.sub}</div></div>}
          <div className="tile"><div className="k">Landings measured</div><div className="n">{sm.steps}</div><div className="s">rhythm steady to {sm.rhythm_scatter_ms.toFixed(0)} ms</div></div>
          <div className="tile"><div className="k">Speed</div><div className="n">{speed.value}</div><div className="s">{speed.sub}</div></div>
          <div className="tile"><div className="k">Video</div><div className="n">{f.frame.fps.toFixed(0)}</div><div className="s">frames per second, {f.frame.width}×{f.frame.height}</div></div>
        </div>
        {cad && <p className="legend">{cad.text} {cad.note || ""}</p>}
      </section>
      {f.extras && f.extras.length > 0 && (
        <section className="section"><h3>More about your run</h3>
          <p className="legend lead">For information only, not used in the verdict.</p>
          <InfoItems items={f.extras} />
        </section>
      )}
      {a && <section className="section"><h3>What it might mean</h3><p className="prose">{a.interpretation}</p></section>}
      {f.feedback.cues.length > 0 && (
        <section className="section"><h3>What to try</h3>
          <Cues f={f} />
        </section>
      )}
      {f.checks && <section className="section"><h3>Also checked</h3><Checks checks={f.checks} cues={f.feedback.cues} /></section>}
      {a ? (
        <section className="section"><h3>How sure is this</h3>
          <p className="prose"><b>Confidence: {a.confidence.level}.</b> {a.confidence.text}</p>
          <ul className="factors">
            {a.confidence.factors.filter((x) => x.lowers).map((x) => <li key={x.text}>{x.text}</li>)}
            {a.confidence.factors.filter((x) => !x.lowers).map((x) => <li key={x.text} className="ok">{x.text}</li>)}
          </ul>
          {a.what_would_change.length > 0 && <p className="prose"><b>What more details would change.</b> {a.what_would_change.join(" ")}</p>}
          {notes.length > 0 && <ul className="notes">{notes.map((x) => <li key={x}>{x}</li>)}</ul>}
          <ul className="notes">{a.confidence.limits.map((x) => <li key={x}>{x}</li>)}</ul>
        </section>
      ) : notes.length > 0 && (
        <section className="section"><h3>Caveats for this clip</h3><ul className="notes">{notes.map((x) => <li key={x}>{x}</li>)}</ul></section>
      )}
      <section className="section method"><details><summary>Method and sources</summary>
        <p>{f.rule.thresholds_note}</p>
        <ul>{Object.values(f.rule.citations).map((c) => <li key={c}>{c}</li>)}</ul>
        <p>Evidence tiers: {Object.entries(tiers).map(([k, d]) => `${k}: ${d}`).join(" ")}</p>
      </details></section>
    </div>
  );
}
