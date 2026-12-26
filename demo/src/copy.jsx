// The page's own wording lives in copy.json. In it, {name} is a value from the selected clip, **text** is bold, and
// [text](name) links to one of the addresses below. Clip names, verdict words and report sentences are not in
// copy.json: they are the author's names and the app's output, and come from clips.json, findings.json and the app.
import { Fragment } from "react";
import copy from "./copy.json";

export default copy;

export const LINKS = {
  repo: "https://github.com/rohanj-02/groundwork",
  site: "https://rohan-jain.com",
  coachVideo: "https://www.youtube.com/watch?v=xWbk3wIn-OU",
  clinicData: "https://doi.org/10.25452/figshare.plus.24255795",
  fukuchiData: "https://doi.org/10.6084/m9.figshare.4543435",
};

/** Plain text with its values filled in, for labels and alt text. */
export const fill = (text, values = {}) => text.replace(/\{(\w+)\}/g, (all, k) => (k in values ? values[k] : all));

/** The same with bold and links, for text on the page. A value may be an element. */
export function rich(text, values = {}) {
  return text.split(/(\*\*.+?\*\*|\[[^\]]+\]\(\w+\)|\{\w+\})/).map((part, i) => {
    let m;
    if ((m = /^\*\*(.+)\*\*$/.exec(part))) return <b key={i}>{rich(m[1], values)}</b>;
    if ((m = /^\[(.+)\]\((\w+)\)$/.exec(part))) return <a key={i} href={LINKS[m[2]]}>{rich(m[1], values)}</a>;
    if ((m = /^\{(\w+)\}$/.exec(part)) && m[1] in values) return <Fragment key={i}>{values[m[1]]}</Fragment>;
    return part;
  });
}
