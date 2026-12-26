// Formatting shared by the report components. Numbers are shown the way the CLI report shows them.

export const LEVEL = {
  likely: { kicker: "Likely", head: "Overstriding is likely", tone: "likely" },
  possible: { kicker: "Possible", head: "Overstriding is possible", tone: "possible" },
  not_detected: { kicker: "Not detected", head: "No overstriding detected", tone: "clear" },
  inconclusive: { kicker: "Could not judge", head: "This clip could not be judged", tone: "unknown" },
};

export function fmt(v, unit) {
  if (v == null) return "–";
  const s = unit === "leg lengths" ? v.toFixed(2) : v.toFixed(0);
  return Number(s) === 0 ? s.replace("-", "") : s;
}

export function ord(p) {
  p = Math.round(p);
  if (p >= 95) return "above the 95th percentile";
  if (p <= 5) return "below the 5th percentile";
  const s = p % 100 >= 11 && p % 100 <= 13 ? "th" : { 1: "st", 2: "nd", 3: "rd" }[p % 10] || "th";
  return `${p}${s} percentile`;
}

export function wordingSource(fb) {
  const src = fb.source || "template";
  if (src === "template") return "fixed template";
  const [provider, ...rest] = src.split(":");
  const model = rest.join(":");
  return provider === "ollama"
    ? `local model ${model}, checked against the measurements`
    : `hosted model ${model} (${provider}), checked against the measurements`;
}

const FACTS = {
  verdict: "verdict", reach: "foot ahead of hip", shin: "shin angle", knee: "knee bend", step_rate: "step rate",
  speed: "speed", stride: "stride length", confidence: "confidence", observation: "what was measured",
  interpretation: "what it might mean",
};
const NUMBERED = { refused: "refusal reason", note: "note", change: "what would change" };

export function factLabel(id) {
  if (FACTS[id]) return FACTS[id];
  const [kind, n] = id.split(".");
  return NUMBERED[kind] && n ? `${NUMBERED[kind]} ${n}` : id;
}

export function sentencesWithSources(fb) {
  if (fb.trace && fb.trace.length) return fb.trace.map((s) => ({ text: s.text, facts: s.facts.map(factLabel) }));
  return [{ text: fb.summary, facts: [] }];
}

export function strideTile(f) {
  const st = f.summary && f.summary.stride;
  if (!st) return null;
  const [lo, hi] = st.range_m.map((x) => x.toFixed(2));
  const sub = lo === hi
    ? `${st.stride_ll.toFixed(2)} leg lengths; two steps`
    : `${lo} to ${hi} m${st.height_assumed ? ", height assumed 172 cm" : ""}`;
  return { value: st.stride_m.toFixed(2), unit: "m", sub };
}

export function speedTile(f) {
  const sp = f.speed, si = f.advice && f.advice.speed;
  if (sp.speed_ms) return { value: (sp.speed_ms * 3.6).toFixed(1), sub: `km/h, ${sp.source}` };
  if (si && si.range_kmh) return { value: `${si.range_kmh[0]}–${si.range_kmh[1]}`, sub: `km/h, ${sp.source}` };
  return { value: sp.ll_per_s.toFixed(1), sub: `leg lengths per second, ${sp.source}` };
}

export function citeShort(f, keys) {
  return keys.map((k) => {
    const m = (f.rule.citations[k] || "").match(/^([A-Z][A-Za-z'-]+)[^.]*?\.\s.*?(\d{4})/);
    return m ? `${m[1]} ${m[2]}` : k;
  }).join(", ");
}

/** One information-only measurement, ready for a tile. */
export function infoTile(e) {
  const own = fmt(e.value, e.unit);
  const typical = e.typical ? `healthy treadmill runners ${fmt(e.typical[0], e.unit)} to ${fmt(e.typical[1], e.unit)}` : "";
  if (e.cm == null) return { label: e.label, value: own, unit: e.unit, sub: typical };
  return { label: e.label, value: fmt(e.cm, "cm"), unit: "cm", sub: [`${own} ${e.unit}`, typical].filter(Boolean).join("; ") };
}

/** Middles of the left and right heel, in heel widths from the line between them, and the share of a heel that overlaps. */
export function footprints(heels) {
  return { left: -heels / 2, right: heels / 2, overlap: Math.max(0, 1 - Math.abs(heels)) };
}

/** Opacity of one footprint out of n: about 0.1 for a normal clip, so the places a foot lands most often build up. */
export function printAlpha(n) {
  return Math.min(0.25, Math.max(0.04, 1 - 0.15 ** (1 / n)));
}

export function checkTone(c) {
  return { yes: "possible", low: "possible", borderline: "unknown" }[c.result] || "clear";
}

/** What to try for a check, or null when a suggestion on the page already says it. */
export function checkAdvice(c, cues = []) {
  return c.id === "step_rate" && cues.some((q) => q.id === "cadence_up") ? null : c.try;
}
