import { describe, expect, it } from "vitest";
import { BONES, LATERAL, sceneMeta, toScene, sideOf } from "./skeleton.js";

const NAMES = ["nose", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
  "l_knee", "r_knee", "l_ankle", "r_ankle", "l_heel", "r_heel", "l_toe", "r_toe"];

function pose(frames, extra = {}) {
  return { fps: 30, width: 800, height: 600, names: NAMES, frames, facing: "right", leg_px: 200, contacts: [], ...extra };
}
function frame(hipX, hipY, ankleDx = 0) {
  const at = { l_hip: [hipX - 5, hipY], r_hip: [hipX + 5, hipY], l_ankle: [hipX + ankleDx, hipY + 200] };
  return NAMES.map((n) => (at[n] ? [...at[n], 0.1, 0.9] : null));
}

describe("skeleton", () => {
  it("joins only known landmarks", () => {
    for (const [a, b] of BONES) {
      expect(NAMES).toContain(a);
      expect(NAMES).toContain(b);
    }
    expect(sideOf("l_knee")).toBe("left");
    expect(sideOf("r_toe")).toBe("right");
    expect(sideOf("nose")).toBe("mid");
  });

  it("centres on the clip's median hip and measures in leg lengths, up positive", () => {
    const p = pose([frame(400, 300), frame(402, 296), frame(404, 300)]);
    const meta = sceneMeta(p);
    expect(meta.hip).toEqual([402, 300]);
    const s = toScene(p.frames[0], p, meta);
    const ankle = s.get("l_ankle");
    expect(ankle[0]).toBeCloseTo(-2 / 200);
    expect(ankle[1]).toBeCloseTo(-1);              // 200 px below the hip is one leg length down
    expect(s.get("nose")).toBeNull();               // untracked
  });

  it("always shows the runner travelling towards +x", () => {
    const right = pose([frame(400, 300, 50)]);
    const left = pose([frame(400, 300, -50)], { facing: "left" });
    const a = toScene(right.frames[0], right, sceneMeta(right)).get("l_ankle")[0];
    const b = toScene(left.frames[0], left, sceneMeta(left)).get("l_ankle")[0];
    expect(a).toBeGreaterThan(0);
    expect(b).toBeCloseTo(a);
  });

  it("does not invent depth: limbs labelled left and right sit a fixed distance apart, the head in the middle", () => {
    const p = pose([frame(400, 300)]);
    const s = toScene(p.frames[0], p, sceneMeta(p));
    expect(s.get("l_hip")[2]).toBe(LATERAL / 2);   // MediaPipe's own z (0.1 here) is ignored
    expect(s.get("r_hip")[2]).toBe(-LATERAL / 2);
    const withNose = pose([NAMES.map((n) => (n === "nose" ? [400, 100, 0.3, 1] : n.endsWith("hip") ? [400, 300, 0, 1] : null))]);
    expect(toScene(withNose.frames[0], withNose, sceneMeta(withNose)).get("nose")[2]).toBe(0);
  });

  it("copes with a clip where no hip was ever tracked", () => {
    const p = pose([NAMES.map(() => null)]);
    expect(sceneMeta(p)).toBeNull();
  });
});
