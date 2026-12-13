import { describe, expect, it } from "vitest";
import { activeContact, contactMarks, frameAt, SPEEDS } from "./playback.js";

describe("playback", () => {
  it("maps time to a frame and loops", () => {
    expect(frameAt(0, 30, 300)).toBe(0);
    expect(frameAt(1.0, 30, 300)).toBe(30);
    expect(frameAt(10.0, 30, 300)).toBe(0);        // 300 frames last 10 s: loop
    expect(frameAt(10.5, 30, 300)).toBe(15);
    expect(frameAt(-0.1, 30, 300)).toBe(297);
    expect(frameAt(1, 30, 0)).toBe(0);
  });

  it("offers slow motion", () => {
    expect(SPEEDS).toEqual([0.25, 0.5, 1]);
  });

  it("places each landing on the timeline", () => {
    const marks = contactMarks([{ t: 0.5, side: "left", index: 0, reach_ic: 0.3 }, { t: 9.99, side: "right", index: 1, reach_ic: 0.31 }], 30, 300);
    expect(marks.map((m) => m.frame)).toEqual([15, 299]);
    expect(marks[0].pos).toBeCloseTo(15 / 299);
    expect(marks[1]).toMatchObject({ side: "right", reach: 0.31 });
  });

  it("holds a landing on screen for a short while after contact only", () => {
    const marks = contactMarks([{ t: 1.0, side: "left", index: 0, reach_ic: 0.3 }], 30, 300);
    expect(activeContact(30, marks, 30)?.side).toBe("left");
    expect(activeContact(33, marks, 30)?.side).toBe("left");     // 100 ms later
    expect(activeContact(40, marks, 30)).toBeNull();
    expect(activeContact(29, marks, 30)).toBeNull();             // not before contact
  });
});
