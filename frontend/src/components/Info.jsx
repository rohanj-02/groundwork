import { infoTile, placements } from "../report.js";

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

/** Every landing seen from above: left and right of a line through the middle of the hips, first step at the bottom. */
export function FootPlacement({ rear, current = null, legend = true }) {
  const W = 480, H = 230, top = 14, bottom = 34, pts = placements(rear);
  const lim = Math.max(0.12, ...pts.map((p) => Math.abs(p.x))) * 1.15, last = pts[pts.length - 1].t || 1;
  const x = (v) => W / 2 + (v / lim) * (W / 2 - 40), y = (t) => H - bottom - (t / last) * (H - top - bottom);
  return (
    <>
      <svg className="placement-chart" viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Where each foot landed, left and right of the middle of the hips">
        <line x1={W / 2} x2={W / 2} y1={top - 6} y2={H - bottom + 6} stroke="var(--muted)" strokeDasharray="4 4" />
        {pts.map((p, i) => {
          const on = i === current ? { stroke: "var(--ink)", strokeWidth: 2.5 } : {};
          const title = `${p.side} foot, ${p.t.toFixed(2)} s: ${Math.abs(p.x).toFixed(2)} leg lengths to the ${p.x < 0 ? "left" : "right"}`;
          return p.side === "left"
            ? <circle key={p.t} cx={x(p.x)} cy={y(p.t)} r="5" fill="var(--left)" {...on}><title>{title}</title></circle>
            : <rect key={p.t} x={x(p.x) - 4.5} y={y(p.t) - 4.5} width="9" height="9" fill="var(--right)" {...on}><title>{title}</title></rect>;
        })}
        {[-0.1, 0.1].map((v) => <text key={v} x={x(v)} y={H - 10} textAnchor="middle">{Math.abs(v).toFixed(1)}</text>)}
        <text x={W / 2} y={H - 10} textAnchor="middle">middle of the hips</text>
      </svg>
      {legend && <p className="legend">Each mark is one landing, in leg lengths from the middle of the hips. Circles are the left foot and squares are the right. If the camera isn&apos;t straight behind you, both feet shift the same way. A mirrored video swaps left and right.</p>}
    </>
  );
}

export function RearReport({ f, job }) {
  const rear = f.rear;
  return (
    <div>
      <div className="verdict tone-unknown">
        <div className="kicker">Filmed from behind</div>
        <h2>Step rate and step width</h2>
        <p className="summary">Overstriding can only be checked from the side, so this report shows your measurements with no verdict.</p>
        <div className="meta"><span>{f.video}</span></div>
      </div>
      <section className="section"><h3>What was measured</h3><InfoItems items={rear.items} /></section>
      {rear.frames && rear.frames.length > 0 && (
        <section className="section"><h3>Landings frame by frame</h3>
          <div className="film">{rear.frames.map((k) => (
            <figure key={k.file}>
              <img src={`/jobs/${job}/${k.file}`} alt={`The ${k.side} foot on the belt at ${k.t.toFixed(2)} seconds, from behind`} loading="lazy" />
              <figcaption><span>{k.t.toFixed(2)} s, {k.side}</span></figcaption>
            </figure>))}</div>
          <p className="legend">White is a vertical line through the middle of the hips. Orange marks the heel on the belt.</p>
        </section>
      )}
      <section className="section"><h3>Where each foot lands</h3><FootPlacement rear={rear} /></section>
    </div>
  );
}
