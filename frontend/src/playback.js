// Time <-> frame for the replay, and where the landings fall on its timeline.

export const SPEEDS = [0.25, 0.5, 1];
export const HOLD_S = 0.12;          // how long a landing stays marked after contact

export function frameAt(t, fps, n) {
  if (!(n > 0)) return 0;
  const f = Math.floor(t * fps);
  return ((f % n) + n) % n;
}

// The time to seek to for frame f: its middle. f / fps sits exactly on the boundary with frame f - 1, and the
// rounding of f / fps * fps then decides which frame frameAt shows.
export function timeOfFrame(f, fps) {
  return (f + 0.5) / fps;
}

export function contactMarks(contacts, fps, n) {
  return (contacts || []).map((c) => {
    const frame = Math.max(0, Math.min(n - 1, Math.round(c.t * fps)));
    return { frame, pos: n > 1 ? frame / (n - 1) : 0, side: c.side, t: c.t, index: c.index, reach: c.reach_ic };
  });
}

export function activeContact(frame, marks, fps) {
  let hit = null;
  for (const m of marks) if (frame >= m.frame && frame - m.frame <= HOLD_S * fps) hit = m;
  return hit;
}
