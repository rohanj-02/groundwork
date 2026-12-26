import { describe, expect, it } from "vitest";
import { factLabel, fmt, ord, sentencesWithSources, speedTile, strideTile, wordingSource } from "./report.js";

describe("report formatting", () => {
  it("formats values the way the CLI report does", () => {
    expect(fmt(0.357, "leg lengths")).toBe("0.36");
    expect(fmt(-0.4, "degrees")).toBe("0");
    expect(fmt(null, "degrees")).toBe("–");
    expect(ord(95.2)).toBe("above the 95th percentile");
    expect(ord(3)).toBe("below the 5th percentile");
    expect(ord(22)).toBe("22nd percentile");
    expect(ord(13)).toBe("13th percentile");
  });

  it("names who wrote the wording", () => {
    expect(wordingSource({ source: "template" })).toBe("fixed template");
    expect(wordingSource({ source: "ollama:llama3.1:8b" })).toBe("local model llama3.1:8b, checked against the measurements");
    expect(wordingSource({ source: "openai:some-model" })).toBe("hosted model some-model (openai), checked against the measurements");
  });

  it("pairs each sentence with the facts it rests on", () => {
    const s = sentencesWithSources({ summary: "A. B.", trace: [{ text: "A.", facts: ["reach", "verdict"] }, { text: "B.", facts: ["refused.1"] }] });
    expect(s).toEqual([{ text: "A.", facts: ["foot ahead of hip", "verdict"] }, { text: "B.", facts: ["refusal reason 1"] }]);
    expect(sentencesWithSources({ summary: "Old findings." })).toEqual([{ text: "Old findings.", facts: [] }]);
    expect(factLabel("note.2")).toBe("note 2");
    expect(factLabel("mystery")).toBe("mystery");
  });

  it("shows stride length only when it was measured", () => {
    expect(strideTile({ summary: {} })).toBeNull();
    expect(strideTile({ summary: null })).toBeNull();
    const entered = strideTile({ summary: { stride: { stride_m: 2.2, stride_ll: 2.61, range_m: [2.2, 2.2], height_assumed: true, source: "entered" } } });
    expect(entered).toEqual({ value: "2.20", unit: "m", sub: "2.61 leg lengths; two steps" });
    const est = strideTile({ summary: { stride: { stride_m: 2.2, stride_ll: 2.61, range_m: [2.0, 2.4], height_assumed: true, source: "estimated from video" } } });
    expect(est.sub).toBe("2.00 to 2.40 m, height assumed 172 cm");
  });

  it("states speed in km/h when known, otherwise in leg lengths per second", () => {
    expect(speedTile({ speed: { speed_ms: 3.0, ll_per_s: 3.5, source: "entered" }, advice: {} })).toEqual({ value: "10.8", sub: "km/h, entered" });
    expect(speedTile({ speed: { speed_ms: null, ll_per_s: 3.5, source: "estimated from video" }, advice: { speed: { range_kmh: [9.7, 11.9] } } }))
      .toEqual({ value: "9.7–11.9", sub: "km/h, estimated from video" });
    expect(speedTile({ speed: { speed_ms: null, ll_per_s: 3.5, source: "estimated from video" }, advice: null }))
      .toEqual({ value: "3.5", sub: "leg lengths per second, estimated from video" });
  });
});
