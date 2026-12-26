import { LEVEL } from "../../frontend/src/report.js";

export const kmh = (ms) => (ms * 3.6).toFixed(1);
export const mph = (ms) => (ms / 0.44704).toFixed(1);

/** The app's own word for a verdict, in the app's colour for it. */
export function VerdictWord({ level }) {
  return <b className={`verdict-word tone-${LEVEL[level].tone}`}>{LEVEL[level].kicker.toLowerCase()}</b>;
}
