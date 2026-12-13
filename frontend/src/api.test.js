import { describe, expect, it, vi } from "vitest";
import { fetchPose, jobFromHash, paramsFrom, pollJob } from "./api.js";

const res = (status, body) => ({ ok: status < 400, status, json: async () => body });

describe("api", () => {
  it("converts the form to the server's units", () => {
    const q = paramsFrom({ speed: "10.8", unit: "km/h", height: "69", hunit: "in", fps: "240" });
    expect(Number(q.get("speed"))).toBeCloseTo(3.0, 3);
    expect(Number(q.get("height"))).toBeCloseTo(175.3, 1);
    expect(q.get("fps")).toBe("240");
    expect(Number(paramsFrom({ speed: "6", unit: "mph" }).get("speed"))).toBeCloseTo(2.682, 3);
    expect(paramsFrom({ speed: "", height: "0", fps: "abc" }).toString()).toBe("");
  });

  it("reads a job id from the address", () => {
    expect(jobFromHash("#job=1811cf17d4aa")).toBe("1811cf17d4aa");
    expect(jobFromHash("#job=../x")).toBeNull();
    expect(jobFromHash("")).toBeNull();
  });

  it("polls until the job is done, reporting each stage", async () => {
    const fetchImpl = vi.fn()
      .mockResolvedValueOnce(res(200, { status: "running", stage: "Tracking" }))
      .mockResolvedValueOnce(res(200, { status: "done", findings: { video: "a.mov" } }));
    const stages = [];
    const out = await pollJob("abc", { fetchImpl, onStage: (s) => stages.push(s), delayMs: 0 });
    expect(out.findings.video).toBe("a.mov");
    expect(stages).toEqual(["Tracking"]);
    expect(fetchImpl).toHaveBeenCalledWith("/api/jobs/abc");
  });

  it("says plainly when a job is gone or failed", async () => {
    await expect(pollJob("abc", { fetchImpl: async () => res(404, {}), delayMs: 0 })).rejects.toThrow(/no longer available/);
    await expect(pollJob("abc", { fetchImpl: async () => res(200, { status: "error", error: "This file could not be read as a video." }), delayMs: 0 }))
      .rejects.toThrow("This file could not be read as a video.");
  });

  it("returns no pose when none was saved", async () => {
    expect(await fetchPose("abc", async () => res(404, { error: "no body tracking was saved for this analysis" }))).toBeNull();
    const p = await fetchPose("abc", async () => res(200, { frames: [] }));
    expect(p.frames).toEqual([]);
  });
});
