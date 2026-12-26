import { checkAdvice, checkTone, footprints, infoTile, printAlpha } from "../report.js";

/** Measurements shown for information: a number, what is typical, and what it is. No verdict. */
export function InfoItems({ items }) {
  return (
    <>
      <div className="tiles">{items.map((e) => {
        const t = infoTile(e);
        return (
          <div className="tile" key={e.id}>
            <div className="k">{t.label}</div>
            <div className="n">{t.value} <small>{t.unit}</small></div>
            <div className="s">{t.sub}</div>
          </div>
        );
      })}</div>
      <ul className="notes about">{items.map((e) => <li key={e.id}><b>{e.label}.</b> {e.text}</li>)}</ul>
    </>
  );
}

/** A plain answer per check: what it found, why it matters and what to try. */
export function Checks({ checks, cues = [] }) {
  return (
    <div className="checks">{checks.map((c) => {
      const advice = checkAdvice(c, cues);
      return (
        <div className={`check tone-${checkTone(c)}`} key={c.id}>
          <h4>{c.label}: <b>{c.answer}</b></h4>
          <p>{c.text}{c.why && ` ${c.why}`}</p>
          {advice && <p><b>Try this.</b> {advice}</p>}
        </div>
      );
    })}</div>
  );
}

// A left shoe pointing up, in heel widths, with the middle of the heel at x = 0. The right shoe is its mirror image.
const SHOE = "M-.5-.5C-.5.15.5.15.5-.5C.5-1.4.74-1.9.74-2.6C.74-3.4.45-3.75.12-3.75C-.35-3.75-.68-3.3-.68-2.6C-.68-1.9-.5-1.4-.5-.5Z";

/** The belt from above: every landing of this clip as a faint footprint, next to a typical runner's. active: index of the landing to light up. */
export function Footprints({ rear, active = null, legend = true }) {
  const U = 27, H = 262, base = H - 40;
  const check = rear.checks.find((c) => c.id === "narrow_steps");
  const shoe = (side, x, cx) => ({
    d: SHOE, fill: `var(--${side})`,
    transform: `translate(${cx + x * U} ${base - (side === "right" ? 3.95 * U : 0)}) scale(${side === "left" ? U : -U} ${U})`,
  });
  const lane = (name, steps, heels, cx, lit) => {
    const at = footprints(heels);
    return (
      <g>
        {["left", "right"].map((side) => (
          <rect key={side} className="strip" x={cx + (at[side] - 0.5) * U} y={8} width={U} height={base - 2} fill={`var(--${side})`} />
        ))}
        <line x1={cx} x2={cx} y1={8} y2={base + 6} stroke="var(--muted)" strokeDasharray="4 4" />
        {["left", "right"].map((side) => {
          const prints = steps.filter((s) => s.side === side);
          return prints.map((s, i) => <path key={side + i} className="print" fillOpacity={printAlpha(prints.length)} {...shoe(side, s.x, cx)} />);
        })}
        {lit && <path className="lit" {...shoe(lit.side, lit.x, cx)} />}
        <text x={cx} y={H - 10} textAnchor="middle">{name}</text>
      </g>
    );
  };
  return (
    <>
      <svg className="footprints" viewBox={`0 0 480 ${H}`} width="100%" role="img"
        aria-label={`The belt from above with every landing in this clip, next to the same view for a typical runner. The left and right heels are ${check.heels} heel widths apart in this clip and ${check.typical_heels} for the typical runner.`}>
        {lane("this clip", rear.steps, check.heels, 130, active == null ? null : rear.steps[active])}
        {lane("typical runner", rear.typical_steps, check.typical_heels, 350, null)}
      </svg>
      {legend && <p className="legend">The belt from above. Each faint footprint is one landing, so the colour is strongest where the foot lands most often. Green is left and purple is right. The two strips mark the usual heel positions. For a typical healthy runner they sit side by side.</p>}
    </>
  );
}

/** The first check as the headline, the others as cards under it. */
export function RearResult({ checks, kicker, note, video }) {
  const [first, ...rest] = checks;
  return (
    <>
      <div className={`verdict tone-${checkTone(first)}`}>
        <div className="kicker">{kicker}</div>
        <h2>{first.label}: {first.answer}</h2>
        <p className="summary">{first.text}{first.why && ` ${first.why}`}</p>
        {first.try && <p className="summary"><b>Try this.</b> {first.try}</p>}
        {video && <div className="meta"><span>{video}</span></div>}
      </div>
      <Checks checks={rest} />
      <p className="legend">{note}</p>
    </>
  );
}

export function RearReport({ f, job }) {
  const rear = f.rear;
  return (
    <div>
      <RearResult checks={rear.checks} kicker="Filmed from behind" note="Overstriding can only be checked from the side." video={f.video} />
      <section className="section"><h3>Where the feet land</h3><Footprints rear={rear} /></section>
      {rear.frames && rear.frames.length > 0 && (
        <section className="section"><h3>Landings frame by frame</h3>
          <div className="film">{rear.frames.map((k) => (
            <figure key={k.file}>
              <img src={`/jobs/${job}/${k.file}`} alt={`The ${k.side} foot on the belt at ${k.t.toFixed(2)} seconds, from behind`} loading="lazy" />
              <figcaption><span>{k.t.toFixed(2)} s, {k.side}</span></figcaption>
            </figure>))}</div>
          <p className="legend">Orange marks the heel on the belt. The white line is where the other foot lands. The closer they are, the narrower the steps.</p>
        </section>
      )}
      <section className="section"><h3>What was measured</h3><InfoItems items={rear.items} /></section>
    </div>
  );
}
