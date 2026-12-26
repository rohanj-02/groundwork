# Method details, results and limits

The [README](../README.md) has the short version.

## Method details

- **Tracking** runs MediaPipe in two passes: it finds the runner in a few frames per second, then tracks every
  frame inside the runner's region. Both passes run several pose models in parallel threads (`pose.default_workers()`:
  half the cores, at most four). On an Apple M5 Pro this tracks the 480p sample clips at 72 to 102 frames per second,
  against 33 to 43 single-threaded, with the same measurements ([throughput.md](validation/throughput.md)).
- **Landing detection** works from whichever ankle is furthest ahead of the hip, so pose-model left/right swaps do not
  break it. Contact is placed 30 ms after peak forward reach, a delay measured against force plates.
- **Two signs** decide overstriding: foot ahead of hip at landing and shin angle just after landing. A single sign that
  stands out gives "possible"; both give "likely". Knee bend and step rate are not part of the verdict.
- **Low step rate** means below 160 steps per minute. The app suggests 5 to 10% more at the same speed, kept between 160 and 170. Below 147, it goes up in stages. Published studies link lower step rates to more injuries, but none sets 160 as the limit. Step rates are lower for taller runners and at slower speeds. In the reference dataset, 21% of healthy and 31% of injured runners were below 160. That difference disappears once height, speed and sex are taken into account.
- **Narrow steps** turns the rule that left and right footprints should not overlap (Souza 2016) into a distance: half a heel width for "yes" and a whole heel width for "no". 14% of the healthy reference runners get a "yes". Injured runners in the same dataset did not have narrower steps, so the report does not call it an injury risk. `scripts/compare_steps_rule.py` prints these numbers.
- **Speed** comes from the treadmill setting if entered, otherwise from the lowest toe's speed in the video (plus or
  minus 10%). A speed estimated from video never yields "likely".
- **Stride length** is belt speed times stride time (two steps), the treadmill definition, in metres and leg lengths.
  Against force plates on 95 Fukuchi 2017 trials it is within ±0.5% for 80% of trials when the speed is entered. When
  the speed comes from the video it is within −3% to +8% if the height is entered, and about −8% to +10% with the
  height assumed, which is the default ([stride.md](validation/stride.md)). It is context, not
  part of the verdict.
- **Reference runners:** the Running Injury Clinic dataset (327 healthy runners at self-selected speeds), continued along
  the speed trend of Fukuchi 2017 above its range. Distances are in leg lengths so runners of any height compare.
- **Feedback** is a deterministic template by default. With `--llm`, a language model only rewords it.
  - Each sentence of the model's reply must name the facts it states, from a closed table of computed results.
  - Its numbers must belong to those facts, in the same unit.
  - Naming a measured topic it does not cite rejects the reply, and so does diagnostic language, a dropped hedge or
    an unknown cue ID.
  - After two rejected attempts the template is used.

  [docs/llm_checker.md](llm_checker.md) says exactly what this does and does not guarantee. Evidence tiers and citations for every claim are in
  [src/gaitcoach/rules/overstride.yaml](../src/gaitcoach/rules/overstride.yaml) and [docs/advice_audit.md](advice_audit.md).

## Results

As recorded in [validation/](validation/).

- **Contact timing:** peak reach + 30 ms matches force-plate contact; an independent dataset (Krumm 2026) gives a best
  fit of 29.7 to 30.0 ms at 30 to 250 fps ([krumm.md](validation/krumm.md)).
- **Speed from video:** the lowest-toe estimator reads belt speed at a ratio of 1.00 (0.98 to 1.02) in two motion-capture
  datasets. Not yet confirmed on real video.
- **Reference ranges:** 327 healthy RIC runners after quality control. Injured RIC runners land +0.021 leg lengths
  further ahead at the same speed (CI 0.011 to 0.030), cross-sectional only ([ric.md](validation/ric.md)).
- **Sample clip s003:** "possible". Foot ahead of hip is above all 327 reference runners; shin angle is around the 22nd
  percentile.
- **A coach's demo pair:** in a [YouTube video](https://www.youtube.com/watch?v=xWbk3wIn-OU), running coach Fredrik Zillén runs at
  5:00/km two ways and gives a measured overstride for each. Two takes of each gave the same verdict: "not detected" at 150
  steps per minute (0.21 leg lengths; the coach measured 90.5 mm) and "likely" at 190 (0.38; 121 mm). The order agrees but
  the size of the gap does not, so the two may measure different things. One runner, and the styles are exaggerated.
- **LLM wording:** with the traced checker, local llama3.1:8b wording was shown in 12 of 20 runs and qwen3:8b in 6 of 20,
  over five clips; the rest fell back to the template ([llm_checker.md](llm_checker.md)). The earlier,
  looser validator accepted 9 of 10 and 8 of 10 replies in a partial run. These runs were measured before five rounds
  of review made the checker stricter, so the share shown may now be lower; they have not been re-run.
- **Tests:** synthetic runners with known answers, invariants (for example, more reach never lowers the verdict), golden
  numbers for the four real clips, mocked-LLM and web tests. See [tests/README.md](../tests/README.md).

## Limitations

- One rule, side view, treadmill, fixed level camera. Overground running is not supported yet.
- The offset between MediaPipe keypoints and motion-capture joint centres has not been measured; it is the main open
  validation gap. The 21 degree knee bend on s003 may be such an offset.
- Validation on video rests on four public clips of one runner; there are no hand-labelled sessions.
- Camera tilt is not corrected. On one self-recorded clip the true vertical leaned 1 to 3 degrees, and correcting for it by
  hand changed "possible" to "not detected".
- Without an entered speed and height, the speed was estimated about 17% too low on two self-recorded clips.
- At 30 fps a landing is located to about 10 ms on average; 60 fps or more is better.
- Stride length is checked against force plates in motion capture, not on real video: no clip here has a known
  stride. Groundwork processes recorded clips; there is no live-camera mode.
- Reference runners differ from any one user (RIC is mostly recreational, Fukuchi competitive); percentiles say how
  unusual a measure is, not whether it is harmful.
