// MediaPipe landmarks -> a stick figure for the 3D replay. Units are leg lengths, origin at the runner's median hip
// position over the clip (so the bounce of each stride stays visible), x towards the direction of travel, y up.
// One side-on camera does not measure depth, and MediaPipe's own depth guess is scaled to the crop it was given
// (not stored), so it is not used: limbs the model labels left and right are drawn LATERAL apart, the head and
// torso midline at 0. This is a display convention; every measurement in the report uses the side-view x and y.

export const LATERAL = 0.3;        // drawn distance between left and right limbs, leg lengths

export const BONES = [
  ["l_shoulder", "r_shoulder"], ["l_hip", "r_hip"], ["l_shoulder", "l_hip"], ["r_shoulder", "r_hip"],
  ["l_shoulder", "l_elbow"], ["l_elbow", "l_wrist"], ["r_shoulder", "r_elbow"], ["r_elbow", "r_wrist"],
  ["l_hip", "l_knee"], ["l_knee", "l_ankle"], ["l_ankle", "l_heel"], ["l_heel", "l_toe"], ["l_ankle", "l_toe"],
  ["r_hip", "r_knee"], ["r_knee", "r_ankle"], ["r_ankle", "r_heel"], ["r_heel", "r_toe"], ["r_ankle", "r_toe"],
];

export function sideOf(name) {
  return name.startsWith("l_") ? "left" : name.startsWith("r_") ? "right" : "mid";
}

const median = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

export function sceneMeta(pose) {
  const li = pose.names.indexOf("l_hip"), ri = pose.names.indexOf("r_hip");
  const xs = [], ys = [];
  for (const f of pose.frames) {
    if (f[li] && f[ri]) {
      xs.push((f[li][0] + f[ri][0]) / 2);
      ys.push((f[li][1] + f[ri][1]) / 2);
    }
  }
  if (!xs.length) return null;
  const leg = pose.leg_px > 0 ? pose.leg_px : pose.height / 4;
  return { hip: [median(xs), median(ys)], dir: pose.facing === "left" ? -1 : 1, leg };
}

export function toScene(frame, pose, meta) {
  const out = new Map();
  pose.names.forEach((name, i) => {
    const p = frame[i];
    const z = { left: LATERAL / 2, right: -LATERAL / 2, mid: 0 }[sideOf(name)];
    out.set(name, p ? [meta.dir * (p[0] - meta.hip[0]) / meta.leg, -(p[1] - meta.hip[1]) / meta.leg, z] : null);
  });
  return out;
}
