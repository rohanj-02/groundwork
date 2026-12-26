# The feedback checker: what it guarantees

By default, Groundwork's feedback is a fixed template written by the engine. When a language model is used (local
Ollama or a hosted API, see [usage.md](usage.md)), it only rewords that feedback. Its reply is shown only if the checker in
`src/gaitcoach/feedback.py` (`trace`, which also runs `validate`) finds nothing wrong. A reply the checker cannot
process (an unexpected shape) counts as rejected; it never stops the analysis. After two rejected replies, the
template is shown instead, and the report says which wording source was used.

## How a reply is checked

The model is given a closed **fact table** (`feedback.fact_table`). Each fact is one computed result, with the
engine's own sentence for it and the numbers that belong to it, sorted by unit:

| Fact id | What it holds |
|---|---|
| `verdict` | the verdict level and headline, and its thresholds (75th, 90th percentile) |
| `reach`, `shin` | the two signs: median, spread, by-leg medians, reference percentiles, percentile, approximate cm |
| `knee` | knee bend at landing (information only) |
| `step_rate` | step rate, reference range, percentile, the step-rate target of the cue that has one |
| `speed` | speed in m/s, km/h and leg lengths per second, its range, the height used |
| `stride` | stride and step length in m and leg lengths, and its range |
| `confidence` | the confidence level, its sentence and the factors behind it |
| `observation`, `interpretation`, `refused.N`, `note.N`, `change.N` | the engine's own sentences |

Only facts the clip has are offered. For example, a refused clip has no `reach` or `stride`.

The model must reply with `{"sentences": [{"text", "facts": [ids]}], "cue_ids": [...]}`. The reply is rejected if
any of these fails.

**Before any rule runs**, each sentence is normalised, so a spelling variant cannot step round a pattern:
- a short, explicit list of typographic characters is read as its plain form: curly quotes become straight ones,
  every dash and minus sign becomes "-", the ellipsis becomes "...", a no-break or other fixed-width space becomes
  a space, and the degree, foot and inch look-alikes "º", "ᵒ", "˚", "′" and "″" become "°", "'" and '"';
- a hyphen between letters reads as a space ("step-rate" is "step rate", "high-confidence" is "high confidence");
- every form of the verb, however spelt, reads with its stem: "over-striding", "over striding", "over_striding",
  "over/striding", "overstrides", "overstridden", and the past tense "overstrode" / "over-strode".

The text, as written apart from that list, must be **printable ASCII plus the degree sign**. Any other character
rejects the reply: format and bidi controls, zero-width characters, a lone surrogate, a look-alike or fullwidth
letter, a superscript or fullwidth digit, a ligature, "½". This is an allowlist, not a list of known tricks. Each
such character could make the text the rules read differ from what the runner sees. It is checked before any
compatibility folding (NFKC), so folding can never turn a character into a letter the rules then read ("25º" is
not "25o"). The engine's own text is ASCII.

**Per sentence (`trace`):**
1. It cites at least one fact, and every id it cites exists for this clip.
2. **Numbers:** every number in it, whether written as digits or words, equals a value of a cited fact, at the
   precision written and in the same unit. Every unit the checker recognises counts: percentile, percent, steps per
   minute, degrees, leg lengths, leg lengths per second, m/s, km/h, mph, m, cm, mm, inches, feet, kg, years, frames
   (per second), landings or steps, seconds, milliseconds, pixels, signs, and ratios. A ratio is a percentage used
   as a multiple ("90% further ahead", "77 percent lower", "by 50%"). The only fact that states one is the step-rate
   cue's target ("5 to 10 percent above it"), so a percentile or its mirror cannot pass as a ratio. A prime or
   apostrophe right after a number is feet ("1'"), a double prime or two apostrophes inches ("30''"), and "25º"
   is 25 degrees. So "0.36 seconds" does not match a
   leg-length value, and "27 milliseconds" does not match a landing count. A unit is read on either side of its
   number, and when it is joined to it by a hyphen ("a 25-degree angle", "a 2.46-metre stride"): "a percentile of 5", "a step rate of 168", "a shin angle of 5" and "a percentage of 40" are checked as
   percentile, steps per minute, degrees and percent. A number with no unit must still be a value the cited fact
   states. A value derived from one (a percentile's mirror, a length converted to cm) counts only in its own unit. So a number taken from a fact the sentence does not cite is rejected, even if it appears elsewhere
   in the findings. The verdict's "one of the two signs" makes 1 and 2 numbers of signs only, so they cannot be
   reused as "1 in 2 runners". A decimal
   written without its leading zero (".36") is read like "0.36". A number written with a sign ("-11", "+11", "minus
   11") must match in sign too, since a shin angle's sign is its direction. A bare number is compared as a magnitude.
   "5-10" is still a range, and "plus or minus 10%" a spread. A digit the checker cannot read as a number, such
   as one glued to a word or a full stop ("hips.62"), rejects the reply. A percentile must be a computed
   percentile (or one of the reference labels: 10th, 25th, 50th, 75th, 90th). Its mirror, 100 minus it, is accepted
   only as a share of runners ("lower than 77% of runners" for the 23rd percentile), never as "the 77th percentile".
   A share of runners is itself checked, as a percentile said the other way: "higher (further, more …) than (at
   least) N% of reference runners" puts the value at or above the Nth percentile, "lower (closer, less …) than N%"
   at or below the (100 - N)th, "in the top N%" at or above the (100 - N)th, "in the bottom N%" at or below the
   Nth. It is compared with the interval the computed percentile lies in (best estimate and the ends of the speed
   range; "above the 95th" reaches 100, "below the 5th" reaches 0), for the foot, the shin, the knee and the step
   rate. So "lower than 95% of runners" is rejected for a shin above the 95th percentile.
3. **Topics:**
   - A sentence that names a measured topic must cite that topic's fact. The topics are the verdict or overstriding,
     foot ahead of hip, shin angle, knee bend, step rate, stride length and confidence.
   - On a clip with no measurement of the topic (a refused clip), it may only restate a cited engine sentence that
     names that topic.
4. It states something about a fact it cites. That means it names the fact's topic, or, for the engine's own
   sentences, shares a content word with it.

**On the whole text (`validate`):**

5. Cue ids are strings, are known, fit the verdict and fit this clip. At least one is chosen when any are available. The advice
   text itself is never written by the model; it comes from `rules/overstride.yaml` with its evidence tier and
   citations.
6. No diagnostic, injury, outcome or health terms; no claim that a change would reduce load or impact; no
   statement that step rate is too low, too high or a target; no advice beyond the chosen cues; no unverifiable
   quantities ("twice", "half", "a third", "a couple of", "a dozen", "two times", "1.5x"); no numeric character that
   is not a digit ("½", "²"). Only the engine's own "middle half (of landings)" is exempt, and only that phrase.
7. The verdict keeps its strength, **in every sentence**, whatever words it uses, not only where it says
   "overstriding":
   - a stated verdict ("Verdict: likely.", "the verdict for this clip is possible", "the verdict is: possible", "the
     verdict here: possible", "the verdict, in short: possible", "Verdict (for this clip): possible", "Result:
     possible") must be the computed one. "Verdict: overstriding is likely" is not
     a stated level: it is judged by its level words like any other sentence;
   - the level words "likely", "unlikely", "probably" and "possible" are read in every sentence. On a "possible" clip,
     "likely" is allowed only where it is set aside ("possible rather than likely", "possible, not likely"); "X, if
     not likely" states likely. On a "likely" clip, "unlikely" and "not likely" contradict it, and it is not stated
     one level down: "likely" set aside ("possible rather than likely", "less than likely") and "possible" or
     "possibly" not set aside ("likely, not just possible" passes) are rejected;
   - a "likely" or "possible" clip is not stated, in any sentence, as not detected or as not judged: no governing
     negation (below: "it was not detected", "neither sign was detected", "no clear signs were detected", "your foot
     and shin showed no signs of it", "not detected") and no could-not-be-judged statement ("this clip could not be
     judged", "the result is inconclusive", "no verdict could be reached"). A could-not-be-judged statement is one
     whose subject is the clip, the result, the verdict or overstriding ("it" or "this" only in a sentence that cites
     the verdict): "your exact speed could not be determined" is about the speed and passes;
   - on a "not detected" or refused clip, no level word, and no hedge whose subject could be the verdict ("it may",
     "there might", "perhaps"), may stand outside a governing statement. A sentence that cites the verdict, names it,
     or refers back to it with a claim ("your foot landing suggests it", "signs of it", "it is there", "consistent
     with it") may claim nothing outside a governing statement: not "found", "detected", "present", "shows",
     "suggests", "indicates", "points to", "signs of", "may", "could" and the like. It may not go on to qualify it
     ("…, though there is some", "…, which your running shows"). A contrast word right before a governing statement
     only introduces it ("…, but not enough on its own to point to overstriding"). A verb of finding whose
     complement is a direction phrase reports that phrase, which check 8 compares with the clip ("both signs were
     found to be within the usual range");
   - the engine's own hypotheticals ('the signs would read "possible" at the slow end and "not detected" at the fast
     end', 'would read from "possible" to "likely"', 'before the result can be stated as "likely"', 'the reading could
     be "possible" or "not detected"') are set aside from these rules only when their quoted levels are the ones the
     engine computed for this clip: the level at each end of the speed range, across the middle half of the
     landings, and whether "likely" is reachable. An invented one ('the signs would read "likely" at the fast end' on
     a clip where both ends read "not detected") is read like any other words;
   - "likely" stays hedged, and "possible" is not stated as likely or certain, also where the sentence refers back to
     the verdict instead of naming it ("your foot landing clearly shows it" is rejected on a "possible" clip). The
     hedge must be in the claim's own segment of the sentence (its clause, between commas and brackets) and not
     negated: in "You are overstriding: both signs stand out" and "You are overstriding, as anyone could see" nothing
     hedges the claim, and "not uncertain" or "could hardly" is no hedge. A short aside that is only a hedge (",
     perhaps,") hedges the sentence. The hedges are read in every inflection ("seemed", "appeared", "pointed to");
     "signs", "point" and "one of the" alone are not hedges, "signs of" and "points to" are. A "possible" clip's
     hedge is one of possible, may, might, could, perhaps, uncertain, unclear, mixed, "some signs of", "not certain";
   - "not detected" is not turned into overstriding. The governing statements are an allowlist. Every mention of
     overstriding must sit inside a negation that governs it: directly before the word ("no overstriding", "no clear
     sign of overstriding", "did not detect overstriding", "not a sign of overstriding") or as the predicate right
     after it ("overstriding was not detected/found/seen/present"). The same forms may refer back to the verdict or
     count the signs: "it was not detected", "no signs of it were found", "signs of it were not found", "neither sign
     was detected", "neither sign suggests overstriding", "it did not show up", "signs of it were absent". A negation
     quantifier (none, no, neither, not one, not any) governs its subject whatever it is called: "none of your
     landings showed signs of overstriding", "none of the signs of overstriding", "no sign showed that you
     overstrode". The only
     other allowed mention says what the check covers ("this check covers overstriding only"). A negation elsewhere
     in the sentence does not count: "No doubt, this clip shows overstriding", "While no single sign stood out, the
     pattern suggests overstriding" and "Overstriding is not hard to see" are rejected. So is a sentence that, beside
     the negated mention, still hedges or claims it ("may", "could", "suggests", "found", "present" …) or reverses it
     ("it is not true that …");
   - a refused clip is not judged. Every mention of overstriding must sit inside the could-not-be-judged statement
     itself ("this clip could not be judged for overstriding", "no judgement about overstriding was made",
     "overstriding could not be assessed"), with the same rule for the rest of the sentence.

   So a plain "This clip shows overstriding" is rejected on those clips, not only the phrasings the checker lists.
   Where the checker cannot tell what a negation applies to, it rejects: a rejection only costs the model's wording.
   On "possible" and "likely" clips, a negation before the word still rejects the sentence unless it is a soft one
   ("not necessarily"). Even then, "possible" may not be stated as likely. "No doubt" and "beyond doubt" count as
   stating certainty.
8. Each sign's direction matches the engine. Every direction phrase is a claim: raised ("stands out", "too far
   ahead", "more than most", "outside / above / beyond the usual range", "higher than usual", "far from typical",
   "anything but typical" …), usual ("usual", "typical", "within" …) or low ("lower than most", "closer under your
   hips", "below most", "less extended" …). The engine writes each status with words from one table
   (`DIRECTION_WORDS`), and the checker reads those same words as that status's claim, so the engine's own wording
   for one status cannot be read as another. A sign that does not stand out is not called raised; one that does is
   not called usual; one that stands out or is borderline is not called low; a low one is not called "not lower
   than most". A usual sign called low, or a low one called usual, is accepted. The check is never skipped:
   - a negation that governs a direction phrase flips it: "not typical" claims raised, "did not stand out" and "failed
     to stand out" claim usual, and "neither your foot nor your shin stood out" says so of both. A negation quantifier
     governing the subject right before the phrase flips it too: "none of your foot and shin measurements stand out",
     "not one of your landings was within the usual range", "none of it stands out"; with no sign named, it speaks of
     both. Emphatic forms affirm the phrase
     instead: "not only higher than most", "nothing short of unusual", "no less unusual" and "couldn't be more
     unusual" all claim raised;
   - a clause that names both signs is checked against each of them, so "your foot and shin both stood out" is
     rejected when only one does;
   - a clause whose subject is a count of signs is checked as a count: the number it says stand out must be the
     number that do (a borderline sign may count either way). The count is read from any quantifier before "sign" or
     "signs", with an article, a possessive, "two" and one other word between: "both of your signs", "the two
     signs", "each sign", "2 signs", "all of the signs", "neither of your signs", "no clear signs", "not one sign",
     "only one of the two signs", and "both signs of (possible) overstriding" where it is the subject of the phrase
     right after it. A verb of finding attached to the count says how many stand out: "both signs were
     found", "neither sign was detected", "your running shows both signs", unless a direction phrase follows it
     ("both signs were found to be within the usual range" claims usual). A count of one, citing one sign, checks
     that sign: "only one of the two signs stands out" citing the shin is rejected where the foot is the one. A count
     with its own negation ("both signs did not stand out") is unclear and rejected;
   - a short apposition takes the previous clause's claim: in "only one of the two signs stands out: your shin" and
     "only one sign stands out, and it is your shin", the shin is said to stand out;
   - "the signs", with no quantifier, are both signs;
   - a clause that names no sign, and no count of signs, is checked against the signs its sentence cites. A phrase
     whose own subject, right before it, is another measurement ("your step rate was lower than most", "your knee
     bend at landing was within the usual range") is not about a sign; "your landing distance, like your step rate,
     was within the usual range" still is;
   - a negation in the clause that governs neither a direction phrase nor the verdict leaves the direction unclear
     ("It is not true that your foot landed within the usual range"), and the sentence is rejected.
9. The confidence level is stated as computed, is not overstated, and a low confidence is acknowledged. In a sentence
   that names confidence, every level word counts, wherever it stands: "high confidence", "Confidence: high",
   'Confidence: "high"', "confidence in this result, for a single clip, is high", "in terms of confidence, this
   result rates high". Every form counts: "highest", "lowest", "on the higher side", "strong" (high), "weak" (low),
   "medium" (moderate). A level word set aside by a negation ("moderate, not high", "rather than high") is not
   stated; set aside, the computed level is denied, and that is rejected too. "Moderate, if not high" states
   high. On a refused clip, which has no
   confidence level, stating one is rejected.
10. The text is at most 700 characters, in at most 12 sentences, each citing at most 12 facts, with at most 8 cue
    ids. These limits are checked first, before any other rule, so checking time stays small whatever a model sends;
    every check after them is linear in the length of the text. The model is also asked for at most 1,024 tokens
    (`max_tokens`, or `num_predict` for Ollama), and at most 4,000 characters of a rejected reply are sent back to it
    with the reasons.

## What this guarantees

If a model's wording is shown:
- every number in it is a computed value of a fact its sentence cites, in the same unit;
- every sentence cites at least one computed fact;
- no sentence names a measured topic without citing that measurement;
- the cues are known, apply to the clip, and are not reworded;
- the verdict strength, each sign's direction and the confidence level are stated as the engine computed them,
  wherever the wording uses the phrases the checker recognises.

Each sentence's cited facts are kept in `findings.json` (`feedback.trace`), and the web report shows them under
"What each sentence is based on".

## What it does not guarantee

The checker is a set of rules on numbers, fact ids and recognised words. It does not understand language, so:
- **Unrecognised paraphrase.** A sentence can cite the right fact and still misdescribe it in words the patterns do
  not recognise. For example, a direction or comparison phrased in an unusual way may pass ("greater than most",
  "nearer your hips", "among the highest"), and so may a claim of overstriding that uses none of the verdict's words
  ("Your landings had that pattern, and both signs agree"). The wording rules are lists of recognised phrases, so
  each review has found neighbours of the phrasings fixed before it. Closing this for good needs the free-text check
  inverted, as the character check was: the model choosing and ordering the engine's own sentences by id, or a
  word allowlist built from the fact table. That is a design change, not yet made.
- **Engine sentences.** A sentence that restates an engine sentence (`observation`, a refusal reason, a note) is
  checked for shared content words and numbers, not for meaning. The engine's own sentences are themselves checked:
  `tests/test_engine_sentences.py` restates all of them (see Tests), and the ones rejected on purpose are listed.
- **Over-rejection.** The checker also rejects some faithful wording. Every rejection falls back to the engine's
  template, never to unchecked text.
- **Correctness of the facts.** A fact can be traced and still be wrong if the measurement is. The measurement limits
  are in [results.md](results.md) and `docs/validation/`.

So: **every number and every named measurement in shown model wording traces to a computed fact, and the wording
cannot invent a number, a measurement or a cue. It is not a proof that every sentence means exactly what the fact
says.** "Hallucination-free" is stronger than this. A fair description is "every claim checked against computed
metrics; unverifiable wording is rejected and replaced by a template".

## Tests

- `tests/test_trace.py` has 689 tests:
  - the engine's own template sentences trace in every scenario, and in 600 combinations: the four sample clips at
    13 speeds and 6 heights, and 288 synthetic runners across reach, frame rate, speed, height and facing (so the
    checker does not reject the truth);
  - hand-written faithful replies pass, including "no overstriding was detected", "this check covers overstriding
    only", "could not be judged", a correct value written without its leading zero, and counts said as counts;
  - fourteen planted faults are each rejected: an invented number, a number borrowed from another fact, a wrong unit,
    an uncited topic, no facts, an unknown fact, filler, a wrong direction, an overstated verdict, an invented cue,
    a cue that does not fit the clip, two decimals written without their leading zero, and a digit glued to a full
    stop;
  - added after the first review: plain assertions of overstriding on not-detected and refused clips; a usual reach
    called "too far ahead"; a percentile's mirror given as a percentile; numbers in another unit (seconds,
    milliseconds, frames); "two times", "2 times", "1.5x" and "½"; the verdict's sign counts reused as "1 in 2
    runners"; cue ids that are not strings; and a checker error, which falls back to the template;
  - added after the second review:
    - spelling variants ("over-striding", other separators, a look-alike letter);
    - negations that do not govern the word ("No doubt, …", "While no single sign stood out, …", "not hard to see");
    - "half" and its kind;
    - direction phrases behind a negation or in a both-signs clause;
    - units written before the number, with a scan that finds no percentile mirror accepted that way;
  - added after the third review:
    - the reviewer's 57 faithful paraphrases must pass. Five were rejected on purpose and marked as strict xfails,
      each with the documented rule that rejects it; four still are ("Neither sign suggests overstriding" now
      passes, as a governed negation);
    - the character allowlist (separators, bidi controls, a lone surrogate);
    - size limits and linear time, with timing tests;
    - verdict wording in every sentence (stated verdicts, level words, pronoun sentences);
    - stated confidence levels in any form;
    - counts of signs;
    - emphatic negations and "neither ... nor";
    - hyphen-joined units, percentages used as ratios, and signed numbers;
  - added after the fourth review:
    - a "likely" or "possible" clip stated as not detected or not judged, in any sentence ("It was not detected",
      "The verdict here: not detected", "Result: not detected", "This clip could not be judged", "No clear signs
      were detected", "Neither sign was detected"), and the same words passing on the clip they describe;
    - claims that refer back to the verdict ("Signs of it were found", "Your foot landing suggests it", "consistent
      with it") on not-detected and refused clips, and without a hedge on a possible clip;
    - the direction table: each of the engine's phrases for each status is read as that status, and as nothing
      else; the engine's "low" wording for a sign that stands out; "outside / above / beyond the usual range";
    - counts of signs in any quantifier form, "the signs", and verbs of finding attached to a count;
    - a confidence level after a comma, in quotes or brackets, or anywhere in a sentence naming confidence;
    - "25º", "30″", "1′", superscript and fullwidth digits; "Verdict: overstriding is likely" passing;
    - the engine's 'the reading could be "X" or "Y"' and shin sentences that share reference labels with the foot,
      restated as written;
  - added after the fifth review:
    - "overstrode" and other inflections on every level;
    - negation quantifiers governing any subject ("None of your foot and shin measurements stand out", "None of your
      landings showed signs of overstriding", "failed to stand out"), with the faithful forms passing;
    - shares of runners checked against the percentile in both directions, for the foot, shin, knee and step rate;
    - invented quoted hypotheticals, and the engine's true ones passing;
    - a "likely" clip stated one level down; a stated verdict past a comma or bracket; "if not likely";
    - hedges tied to the claim's segment (and the inflected hedges passing);
    - the cited sign beside a count, an apposition or another measurement;
    - confidence levels in any form ("highest", "strong", "on the higher side");
    - "could not be determined" about the speed or knee passing; "found to be within the usual range" passing;
    - a seeded fuzz of 600 random replies built from the words the rules key on: the checker never raises;
  - malformed replies are rejected;
  - a refused clip cannot gain a measurement.
- `tests/test_engine_sentences.py` (slow, 25-40 s) restates every sentence of every fact's text, 8,200 of them:
  160 synthetic runners (reach, frame rate, speed, height), the four sample clips at 18 speed and height settings,
  and every test scenario. Each cites the facts `auto_trace` finds plus its own fact, with the clip's confidence
  sentence. The 1,823 rejected on purpose (43 sentence shapes: fragments that name no topic, unhedged knee sentences
  on a "possible" clip, "(not a sign of overstriding)" on a "possible" clip, a refusal reason that names
  overstriding, and a few more) are listed in `tests/golden/engine_sentences_rejected.tsv` with their reasons. Any
  other rejection, or any change to the list, fails the test, so "no engine sentence is newly rejected" is checked
  on every run. The list is rewritten only by a separate command, `uv run python tests/test_engine_sentences.py
  --update`, which prints the diff and exits with status 1 when it changed; a test run never rewrites it, and fails
  if `GAITCOACH_UPDATE_ENGINE_SWEEP` is set.
- `tests/test_feedback_llm.py` and `tests/test_llm.py` (mocked) check that the model's reply goes through `trace`
  for every backend, with a retry and then the template.

## Measured with local models

Command: `uv run python scripts/eval_llm_trace.py --models llama3.1:8b qwen3:8b --runs 4`, run on 13 Dec 2026
with Ollama on this Mac. It runs five clips covering every verdict level, four runs each, and up to two replies per
run before the template is used.

This run predates the fixes from five rounds of review:
- first round: leading-dot decimals, plain assertions on not-detected and refused clips, percentile mirrors, strict
  units, non-string cue ids;
- second round: spelling normalisation, governed negation, "half", the sign-direction check, units before numbers.
- third round: the character allowlist, size limits, verdict and confidence wording in every sentence, counts of
  signs, emphatic negations, hyphen-joined units, ratios, signed numbers.
- fourth round: not-detected and not-judged wording on judged clips, claims that refer back to the verdict, the
  shared direction table with a "low" claim, counts in any form, confidence levels anywhere in the sentence, the
  allowlist before compatibility folding.
- fifth round: inflections of the verb, negation quantifiers on any subject, shares of runners, verified
  hypotheticals, hedges tied to the claim, the cited sign beside counts and other measurements, level words in any
  form.

Those make the checker stricter, so the share of replies shown may now be lower. It has not been re-run.

| model | clip (verdict) | runs | shown on 1st try | shown after retry | template used |
|---|---|---|---|---|---|
| llama3.1:8b | likely (synthetic) (likely) | 4 | 2 | 1 | 1 |
| llama3.1:8b | possible (synthetic) (possible) | 4 | 2 | 2 | 0 |
| llama3.1:8b | not detected (synthetic) (not_detected) | 4 | 1 | 1 | 2 |
| llama3.1:8b | s003, speed entered (possible) | 4 | 2 | 0 | 2 |
| llama3.1:8b | refused (front view) (inconclusive) | 4 | 0 | 1 | 3 |
| qwen3:8b | likely (synthetic) (likely) | 4 | 2 | 2 | 0 |
| qwen3:8b | possible (synthetic) (possible) | 4 | 0 | 0 | 4 |
| qwen3:8b | not detected (synthetic) (not_detected) | 4 | 0 | 1 | 3 |
| qwen3:8b | s003, speed entered (possible) | 4 | 0 | 1 | 3 |
| qwen3:8b | refused (front view) (inconclusive) | 4 | 0 | 0 | 4 |

In total:
- **llama3.1:8b:** 12 of 20 runs showed model wording (7 on the first reply, 5 after a retry); 8 fell back to the
  template.
- **qwen3:8b:** 6 of 20 runs showed model wording; 14 fell back.

**Rejection reasons, llama3.1:8b (counted once per rejected reply):**
- 11 x mentions the verdict
- 6 x summary contradicts the verdict
- 4 x mentions knee bend, which this clip has no fact for
- 4 x mentions shin angle, which this clip has no fact for
- 3 x mentions confidence
- 3 x mentions stride length, which this clip has no fact for
- 3 x mentions step rate, which this clip has no fact for
- 2 x cites unknown fact
- 2 x mentions foot ahead of hip, which this clip has no fact for
- 2 x summary judges overstriding on a clip that could not be judged
- 2 x does not state any fact it cites
- 1 x number not in the facts it cites
- 1 x no cue chosen
- 1 x ReadTimeout
- 1 x summary too long
- 1 x summary drops the hedge; the verdict is only possible
- 1 x states certainty

**Rejection reasons, qwen3:8b (counted once per rejected reply):**
- 26 x mentions the verdict
- 21 x cue_ids is not a list
- 7 x summary contradicts the verdict
- 2 x summary drops the hedge; the verdict is only possible
- 1 x ReadTimeout
- 1 x cites unknown fact

**Reading it**
- **Strictness.** This checker is much stricter than the earlier `validate`-only check. That check accepted 9 of 10
  llama3.1:8b and 8 of 10 qwen3:8b replies in a partial run recorded in PROGRESS.md, using different clips.
- **Most common rejection.** A sentence that names the verdict ("possible", "likely", "signs", "overstriding")
  without citing the `verdict` fact.
- **Refused clips.** On the refused front-view clip, llama3.1:8b often talked about shin, knee, stride or step rate,
  which that clip has no measurement of. These rejections are the checker working as meant.
- **qwen3:8b.** Its most frequent other problem was malformed JSON (`cue_ids` not a list).
- **Cost of rejection.** Every rejection costs only wording: the runner then sees the engine's template.
- **Size of the run.** This is a small run (20 per model) on two local 8B models. Hosted models have not been run
  (no key was used).
