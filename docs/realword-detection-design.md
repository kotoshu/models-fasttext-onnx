# Real-word (confusion-set) detection — design record

Status: Phase 0 complete (evidence below). Engine plans (gem 146, rs 07)
remain blocked until the Phase-1 context model clears the gate.

## Why this exists

Detection everywhere is vocabulary membership (gem
`semantic_analyzer.rb` `next if valid_word?`; rs check path the same):
an in-vocab word is never questioned, so real-word errors — "I want to
**each** rice", 再/在 — are invisible, and every model we ship only
ranks corrections for words already flagged as non-words. As the owner
put it: a checker whose detection is a dictionary is a dictionary with
good autocomplete attached. The models must participate in the
detection decision, not only the suggestion ranking.

## Mechanism

For each in-vocab token with a non-empty confusion set:

```
flag(word, ctx)  ⇔  max_{c ∈ confusions(word)} [ S(c, ctx) − S(word, ctx) ] > τ_lang
```

- `confusions(word)` — precomputed in-vocab mis-selection candidates
  (per-language table artifact).
- `S(c, ctx)` — a context scorer. The product contract is the FP
  budget: `τ_lang` frozen from calibration, never tuned in an engine.
- Errors carry the argmax candidate as the suggestion; a distinct
  error kind so clients render them differently from misspellings.
- Opt-in at the API surface until calibration earns default-on.

## Phase 0 evidence (en, GitHub Typo Corpus real-word split)

Eval base: `eval/realword/en.json` — 12,648 unique pairs / 54,073
edits where BOTH sides are in the 100k full-tier vocab (the class a
dictionary gate cannot see), with sentence contexts;
`en.clean.jsonl` 105,700 corrected sentences for the FP side.
Confusion table v1 (`eval/confusion/en.json`, DL≤1): 314,641 pairs,
mean degree 9.2, 10 MB.

Two hard ceilings found:

**1. Table coverage.** DL≤1 covers only **15.6%** of real-word
instances (3,209/20,517 with context). The dominant classes are
distance-2: you→your, occured→occurred. No scorer can exceed this
through the v1 table.

**2. Scorer separation.** Operating points anchored on clean-text
margins (flag-rate over scoreable error instances; true-top = flagged
with the TRUE correction as argmax, over covered instances):

| Scorer | FP 0.5% | FP 1% | FP 2% | FP 5% |
|---|---|---|---|---|
| cosine margin (the shipped CosineReranker math, ±5 tokens) | 4.3% | 8.1% | 13.4% | 25.1% |
| frequency prior (vocab rank gap; context-free baseline) | 11.5% | 16.1% | 28.9% | 44.8% |

The static-embedding context scorer is WORSE than raw frequency —
cosine-to-neighbors does not encode the syntactic/collocational fit
the decision needs. Clean-text margins and error margins overlap
almost completely.

**3. The skipgram rung is unavailable upstream.** The ladder's next
step was fastText's own conditional scorer S(w|ctx) = out(w)·Σ in(c)
from the training binaries. Verified at true offsets
(`scripts/extract_output_matrix.py`; input 4,000,000×300, qout=0,
output 2,000,000×300): the shipped cc.*.300 output matrices are
**all zeros** — the distributed .bin files carry no trained output
matrix. The conditional scorer must be TRAINED, not extracted.

Reproduce: `scripts/extract_realword_pairs.py --lang en`,
`scripts/build_confusion_tables.py --lang en`, and
`scripts/eval_realword_detection.py --lang en --scorer {cosine,freq}`
(frozen evidence: `eval/realword/en.probe.{cosine,freq}.json`); the
zeroed-output finding via `scripts/extract_output_matrix.py`.

## Phase 1: the context model (the only remaining rung)

Train a compact word n-gram LM per language — S(w | w₋₂, w₋₁, w₊₁, w₊₂)
with stupid-backoff, over a web-scale corpus (Wikipedia per language):

- **Why n-gram, not a transformer**: collocational fit ("want to
  each/eat rice", "harder then/than") is exactly what bigram/trigram
  tables capture; the artifact is int8-quantizable, ~10–40 MB per
  language, loadable in rs/wasm/gem without a runtime dependency, and
  its margins are inspectable (debuggability a transformer denies us).
  A tiny transformer stays a possible Phase 5 if n-gram misses the
  gate — measured, not assumed.
- **Artifact**: `fasttext.{lang}.ctx.onnx` — tensors {ngram_ids int64,
  q_scores int8, row_scale f32} keyed by hashed n-grams, same
  int8-per-row convention as buckets; metadata `model_type=ctx_lm`,
  `orders: [2, 3]`, `bo: 0.4`. Consumed by the rs `confuse` module and
  the gem through the existing provider seam.
- **Training data decision is the owner's** (Wikipedia licensing is
  fine; crawl dumps are heavy). en first, gate before scaling.

**Gate to unblock plans 146/07** (numbers are a proposal for the owner
to bless): eligible-token FP ≤ 1% AND covered-instance true-top
recall ≥ 60% on this same eval split, with the table-v2 coverage.

## Phase 1 evidence (en, bigram ctx-LM — GATE FAILED, ladder escalated)

Table v2 (the Phase-0 "coverage" half of the gate): with the
identity-variant deletion-index fix (v1 silently missed EVERY
insert/delete pair between len>=2 words — you/your and
occured/occurred are distance 1, not 2; the Phase-0 "distance-2
dominates" reading was partly that bug) plus bounded DL<=2
(one side in the top-30k band) plus a lowercase-alpha gate (cased
vocab entries can never be observed), coverage rises
**15.6% -> 62.2%** at 1,031,283 pairs / mean degree 54. The table is
a keeper regardless of scorer outcome.

The scorer half: a bigram LM over one Wikipedia shard
(wikimedia/wikipedia 20231101.en, 94.3M in-vocab tokens, 10.5M
bigram types, stupid backoff a=0.4, additive unigram smoothing,
min-support 100 on context words, adjacent-neighbor context only).
Three scorer bugs were found and fixed on the way, each recorded
because they change how to read any future rerun: conditioning on the
target instead of the context word; inverted margin polarity; and
zero-count candidates scoring a vacuous 0.0 "perfect fit".

Verdict (frozen in eval/realword/en.probe.ctxlm.json):

| Point | flag (errors) | true-top (covered) | FP (clean) |
|---|---|---|---|
| tau=0 (argmax) | 86.8% | **65.5%** | 70.5% |
| FP-anchored 1% | 8.3% | 5.1% | 1.0% |

The ranking capability is there — the true correction wins argmax
65.5% of covered instances, ABOVE the gate's 60% bar — but the
margin distributions on clean and error text overlap almost
completely: at the operating point where the FP budget (1%) is met,
recall collapses to 5.1%. A candidate-frequency proximity filter
(1x-1000x sweeps) and the min-support gate do not separate them.
This is structural for n-gram scoring: max-over-~50-candidates
margins are positive for ~70% of CORRECT words (some plausible
neighbor always edges out the true word under sparse MLE), the same
magnitude the error class produces.

**Separation exhausted (post-verdict experiments, same frozen
split):** two further margin families were tested before accepting
the FAIL — conjunctive aggregation (the candidate must beat the
observed word on BOTH adjacent bigrams, not their sum) and absolute
discount smoothing (d=0.75) — four variants total:

| Variant | tau=0 true-top | tau=0 FP | @FP 1% true-top |
|---|---|---|---|
| sum / MLE | 66% | 69% | 5.8% |
| conj / MLE | 55% | 55% | 4.8% |
| sum / disc | 66% | 69% | 5.6% |
| conj / disc | 55% | 57% | 4.4% |

At tau=0 the error and clean margin distributions are the same
distribution (FP ≈ true-top in every variant) — no monotone
threshold on these margins can separate them. The failure is
distributional, not a calibration artifact.

**Ladder conclusion (trigram shares the failure mode — same
sparse-MLE noise class): the next viable rung is a neural context
scorer (small masked-LM over word-in-context), a genuinely different
model class and training arc — plan 17, an owner decision. The gate
stands unweakened; gem plan 146 and rs plan 07 remain blocked.**

Reproduce: `scripts/build_confusion_tables.py --lang en --band 30000`,
`scripts/train_ctx_lm.py --lang en --corpus <shard> --source ...`,
`scripts/eval_realword_detection.py --lang en --scorer ctxlm`.

## Confusion table v2

- Add bounded distance-2 (the dominant real-word class): d=2 only
  where at least one side is in the top-N frequency band (N ≈ 20–30k),
  via 2-deletion indexing; expected table size to be measured before
  adoption (v1 is 10 MB at d≤1).
- Add phonetic-class pairs (sound-alike: their/there) per language.
- CJK phase: homophone tables (pinyin readings for zh, kana for ja)
  over the tier vocab — a table SOURCE, no engine change; the sparse
  seed pairs already extracted (zh 22, ja 23, ko 20) grow with a
  CJK typo corpus in a later phase.

## FP budget and rollout

Phase 0 (done): evidence above. → Phase 1: train + gate the en ctx-LM,
build table v2. → Phase 2: gem plan 146 (analyzer branch, opt-in API).
→ Phase 3: rs plan 07 (native scoring, wasm/server). → Phase 4: CJK
homophone tables. → Phase 5: registry resource type + cut, default-on
decision, remaining languages.

The FP budget is a product contract: wrong flags are the worst UX a
checker delivers, so real-word detection ships opt-in and earns
default-on only through the gate above.


## Phase 1 evidence (en, neural context scorer v1 — GATE FAILED, cause diagnosed as trainable, not distributional)

Plan 17 authorized (owner, 2026-09-20). A 27.3M-parameter word-level
cloze transformer (d=256, 2 layers, tied embeddings, gap-position
encoding over the same 100k vocabulary, +/-8 window) trained 150k steps
on the en wiki shard (final loss 0.014; Modal A10G, 78 min; artifact
fasttext.en.ctx-neural.onnx, 52 MB fp16, IR 10).

Verdict (frozen in eval/realword/en.probe.neural.json):

| Point | flag (errors) | true-top (covered) | FP (clean) |
|---|---|---|---|
| FP-anchored 1% | 3.7% | 0.1% | 1.0% |
| FP-anchored 5% | 12.2% | 0.8% | 5.0% |

GATE FAILED — but the failure mode differs fundamentally from the
n-gram verdict. The margins live on a 40-80 NAT scale dominated by
padding artifacts: training used FULL 16-token windows only, so the PAD
embedding is untrained random noise, and every short eval context
(sentence edges — the majority of typo-corpus sentences) is
out-of-distribution. Probes confirm both halves: real errors score
+53.8 (eat over each in "want to each rice") while CLEAN short-window
text also scores +33.8 — the signal is present and strong; the padding
noise swamps it at the operating points. Unlike the n-gram's identical
clean/error distributions, this is a CONCRETE, fixable defect:

  v2 = pad-aware training (emit padded windows at sentence edges so the
  PAD embedding is trained, or add an attention mask input), same gate.

The ladder stands unweakened; plans 146/07 remain blocked pending v2.
Reproduce: scripts/modal_train_ctx_neural.py (see --steps),
scripts/eval_realword_detection.py --lang en --scorer neural.


## Phase 1 evidence (en, neural v2 pad-aware — GATE FAILED; the tiny-cloze rung is exhausted at this scale)

v2 (TODO.perfection/1) trained the padding exactly as diagnosed: every
in-vocab center, eval-identical padded windows, same architecture/data/
steps (150k, loss 0.0143, 99 min). Verdict frozen in
eval/realword/en.probe.neural.json (v1 preserved as
en.probe.neural-v1.json):

| Point | flag (errors) | true-top (covered) | FP (clean) |
|---|---|---|---|
| FP-anchored 1% | 6.5% | 1.6% | 1.0% |
| FP-anchored 10% | 28.5% | 9.6% | 10.0% |

GATE FAILED — improved over v1 (true-top 0.1% -> 1.6% at FP 1%) but
nowhere near the 60% bar, and the margin scale remains 25-48 nats with
clean/error overlap. Two consecutive tiny-cloze failures with frozen
protocol establish: at 27M params / one wiki shard / 150k steps this
model class does not separate. The canonical probe even flipped
checkpoints (eat +53.8 in v1, eat -6.5 in v2) - high variance across
runs at this scale.

Ladder status: cosine, frequency, bigram (4 variants), tiny-cloze v1
and v2 have all failed the same frozen gate. The next rung is a
PROPERLY SCALED cloze model (10-100x parameters or training scale) -
a materially larger owner spend, or the conservative dual-gate demo
remains the product ceiling. The gate stands unweakened; plans 146/07
remain blocked.


## Phase 1 evidence (en, neural v3 — GATE FAILED; CORRECTED 2026-09-21: v3 was a seed-repeat of v2, not the sentence construction)

CORRECTION (found while preparing the scaled run, TODO.compare/2): the
v3 "sentence-constructed" patch silently no-opped (a string replace
whose target wording had drifted; the patch printed success without
asserting). v3 therefore re-ran v2's construction with a different
random seed. The 1.6%/1.4% agreement now reads as SEED STABILITY of
the paragraph construction — a stronger result for that construction,
but the sentence-construction axis itself is tested only in the scaled
run (TODO.compare/2 carries sentence splitting + 45.6M params + 3
shards together). Patches to this file now assert their targets.
Original (incorrect) framing preserved below for the record.

v3 (TODO.perfection, third issuance) was INTENDED to split training
into sentences so sentence-edge PAD-heavy centers dominate exactly as
in eval (~90% vs v2's ~2% paragraph-boundary rate). 150k steps, loss
0.0141, 98 min.
Verdict frozen in eval/realword/en.probe.neural-v3.json (v1/v2
preserved alongside):

| Point | flag (errors) | true-top (covered) | FP (clean) |
|---|---|---|---|
| FP-anchored 1% | 5.8% | 1.4% | 1.0% |
| FP-anchored 10% | 28.7% | 9.9% | 10.0% |

GATE FAILED — statistically indistinguishable from v2 (1.6% at FP 1%).
The padding hypothesis is DISPROVEN as the dominant factor: training
the padding at the eval's own rate moved nothing. Three consecutive
same-scale runs (v1 untrained-PAD, v2 paragraph-rate PAD, v3
sentence-rate PAD) land in the same place, with clean/error margins
overlapping on a 25-50 nat scale in every variant. The series
establishes: at 27M parameters over one Wikipedia shard, this model
class cannot separate - the failure is capacity/data-scale, not
construction. THE LADDER TERMINATES at an owner decision: a properly
scaled cloze model (10-100x parameters or multi-shard training) at
materially higher spend, or the conservative dual-gate demo as the
product ceiling. The gate stands unweakened; plans 146/07 remain
blocked.

## Frozen calibration — 2026-12-29 (owner decisions on #439 / #441)

The real-word rung in numbers (en, full frozen set: 21,696 instances, 46,927
clean tokens; distilroberta-base PLL):

- zero-shot PLL: 19.0% true-top @ FP 1% (`eval/realword/en.probe.pll.json`)
- PLL + channel-prior blend (lam_log 0.25, lam_dl1 8): **32.5% true-top @
  FP 1%** (`eval/realword/en.probe.pllblend.json`); top-1 (true correction is
  the argmax candidate) **63.4%**; calibration points FP 0.5/1/2/3/4/5/10% ->
  24.7 / 32.5 / 41.7 / 46.5 / 50.4 / 53.3 / 61.1%.
- gate-metric audit: `docs/realword-gate-metric-audit.md` (the FP anchor is
  max-over-slate; 60% true-top would cost FP ~9% on the blend).

Decisions taken:

1. **The frozen gate (60% true-top @ FP <= 1%) stays the standing quality bar.**
   It is not restated; the best rung is published at 32.5%.
2. **Candidate-ranking quality bar: top-1 >= 60%** — cleared by the blend at
   63.4%.
3. **Shipping operating point: FP <= 1%** — blend threshold **tau = 13.36**
   (clean-margin quantile at FP 1%). We do not ship at FP 4% (4% of eligible
   tokens ~ 0.5 false flags per sentence).
4. **Frozen weights/threshold: lam_log 0.25, lam_dl1 8, tau 13.36** —
   thresholds come from this evidence, never tuned in an engine; re-calibrate
   per language when the per-language rerankers land.

Continued work: the supervised reranker v2 (#440) toward the 60% gate; the
blend's FP-anchored operating point is the shipping option in the meantime.


## Confusion table v3 — structural coverage expansion (issue #457)

v2 covered 13,225 of 21,696 instances (60.96%): the 8,471 uncovered
instances had no candidate, so no scorer could be measured on them. v3
extends the builder (`scripts/build_confusion_tables.py --v3`) with
deterministic structural (non-corpus) sources over the same table format:

| source | rule | pairs kept |
|---|---|---|
| dl1 | DL <= 1, all pairs (v2) + `kbd` annotation on adjacent-key slips | 77,379 |
| dl2 | DL <= 2, all pairs (v2 band-30000 subset preserved; +63,782 rare-rare DL=2) | 1,017,686 |
| dl3 | DL == 3, one side in the top-30000 band, mutual top-400 by rank | 1,579,950 |
| morph | Porter stem / containment / affix-root family (uncapped; groups are small) | 240,276 |
| phonetic | Metaphone-style key equality, DL <= 4 and len diff <= 2 | 116,655 |
| ortho | shared 2-char prefix/suffix or first+last char within a length window, mutual top-300 by rank | 1,781,514 |
| abbrev | first-char aligned subsequence abbreviation (len <= 6), mutual top-200 by rank | 365,273 |

Keyboard adjacency adds no pairs beyond dl1 (every adjacent-key
substitution/transposition is DL <= 1); it is recorded as a provenance
annotation (`kbd`) for future channel features.

**Pruning.** The additive neighbourhoods are capped per word: keep the
lowest-rank K neighbours of each word and keep a pair only when BOTH
endpoints keep each other (mutual top-K; K in the table above). The cap
is the slate bound. On the frozen eval instances, before pruning the
slate is mean 2,284 / median 2,100 / max 7,186 candidates; after
pruning mean 620 / median 528 / max 2,795 (v2: 202 / 62 / 1,247).

**Coverage (frozen en set, 21,696 instances).** 16,313 / 21,696 =
75.19% (v2: 60.96%). Newly covered 3,088 instances, exclusive
attribution by source precedence: dl3 2,215, ortho 394, morph 346,
abbrev 87, phonetic 40, dl2 6 (1,583 newly covered instances carry more
than one new-source tag).

**Precision check.** A deterministic uniform sample of 20 new pairs per
source (seed 42) was labelled by the implementer for plausible
confusability: dl3 30%, morph 45%, phonetic 35%, ortho 10%, abbrev 10%
(overall 26/100). The structural sources buy coverage at low pair
precision; tightening them to precision-first variants drops coverage
back below the 75% gate (the coverage-vs-cap sweep is in the PR).
The table is a candidate pool for a context scorer (PLL/LLM), which
ranks the slate; it is not a precision-ranked suggestion list.

**Artifact.** The v3 table is 4,658,510 pairs; the plain JSON exceeds
GitHub's 100 MiB plain-blob limit (.gitattributes), so it is committed
gzipped as `eval/confusion/en.v3.json.gz` (27.9 MB; 200+ MB plain) and the
harness / blend analysis read `.gz` transparently
(`--confusion eval/confusion/en.v3.json.gz`). v2 (`eval/confusion/en.json`)
is untouched; every v2 pair and its `dl1`/`dl2` provenance code is
preserved in v3.

Report: `eval/reports/en-confusion-v3.json` (coverage, slate
distribution, per-source attribution, pre/post-prune stats, provenance
and pair-set hash), build stats `eval/reports/en-confusion-v3.build.json`,
precision sample audit `eval/reports/en-confusion-v3.precision.json`.
Reproduce: `scripts/build_confusion_tables.py --lang en --v3 --out
eval/confusion/en.v3.json.gz --stats-out eval/reports/en-confusion-v3.build.json`,
then `scripts/confusion_coverage_report.py --lang en ...`.

## Confusion-table v3 precision filtering and two-stage retrieval — measured null (issue #480)

The v3 table's coverage gain (60.96% -> 75.19%) brought 3,088 newly
covered instances whose corrections are mostly structural neighbours the
context scorer does not prefer. The first v3 probe
(`eval/realword/en.probe.pllblend.v3.json`, 21.95% true-top @ FP 1%) was
scored with the pre-#470 PLL tokenizer — its job script snapshot is
byte-identical to the old 191-line `realword_pll.py` (`en.probe.pllblend.json`,
the v2 probe of the same era, is 32.51% @ FP 1%), while the v2 40.8% probe
used the fixed tokenizer (#470) (`en.probe.pllblend.fixed.json`). Re-scored with the fixed
tokenizer, the unchanged v3 table scores 32.38% true-top @ FP 1% at
75.19% coverage (`eval/realword/en.probe.pllblend.v3-fixed.json`;
candidate dump over the full v3 slate, HF Jobs h200 job
`6b3482ba62d8b2d468ce6792`). That is the fair v3 baseline; the remaining
8.4-point gap to the v2 bar (40.79% at 60.96% coverage, frozen v2
probe) is the slate dilution.

**Variants measured.** 493 v3-derived configurations
(`eval/reports/en-confusion-v3-precision.variants.json`), replayed
offline from the candidate dump by `scripts/realword_variant_replay.py`
(report `eval/reports/en-confusion-v3-precision.json`). The masked-LM
PLL margin of a candidate at a slot is independent of the rest of the
slate, so the replay reproduces the harness metrics exactly: replaying
the old v2 dump reproduces the frozen v2 probe's operating points and
grid, and replaying the v3 dump reproduces the v3 fixed-tokenizer probe.

| family | rule | best coverage >= 70% | best overall |
|---|---|---|---|
| source subset | candidates carrying a dl1/dl2 code plus selected additive sources (`--confusion-sources`) | v2+dl3 71.19% / 34.79% | v2 60.98% / 40.51% |
| structural gate | per-source string-similarity / length gates (lcp/lcs, char-bigram Dice, len ratio, DL) | gate-dl3-dice45 71.34% / 34.02%; gates-comboB 71.77% / 33.96% | gates-comboC 68.07% / 36.13% |
| source prior | per-code additive margin priors (precision-audit log-odds, uniform, dl3/dl2/kbd) | see combination below | 33.19% (dl2 +2 at 75.19%) |
| two-stage retrieval | base dl1/dl2 always admitted; other candidates admitted only on a margin gate (`--stage2`) | abs > 1: 70.12% / 34.65% (base blend) | abs > 16: 60.99% / 40.36% |
| listwise | log-softmax / z-score / slate log-size penalty | at 75.19%: 12.04% / 14.39% / 31.04% | slate-log-1 31.04% |
| blend retune | (log, dl1) channel-prior grid | v3-all 33.78% (0.75/10) | v2 43.62% (0.65/6) |
| source subset + blend | v2+dl3, blend 0.65/6 | 71.19% / 36.60% | 36.60% |
| source subset + prior + blend | v2+dl3, dl3 prior -5, blend 0.65/5.5 | 71.19% / 37.65% | 37.65% |
| two-stage + blend | stage-2 abs gate + blend grid | abs > 1, 0.65/10: 70.16% / 36.29% | 67.21% / 37.53% |

Like-for-like reference (same blend 0.25/8, fixed en gate):

| table / tokenizer | coverage | slate mean | true-top @ FP 1% |
|---|---|---|---|
| v2, old tokenizer (`en.probe.pllblend.json`) | 60.96% | 202.0 | 32.51% |
| v3, old tokenizer (`en.probe.pllblend.v3.json`) | 75.19% | 620.4 | 21.95% |
| v2, fixed tokenizer (`en.probe.pllblend.fixed.json`, the bar) | 60.96% | 202.0 | 40.79% |
| v3, fixed tokenizer (`en.probe.pllblend.v3-fixed.json`) | 75.19% | 620.4 | 32.38% |

**Result: measured null.** The best v3-derived configuration at coverage
>= 70% is v2+dl3 with a dl3 margin prior of -5 and the channel blend at
0.65/5.5: 37.65% true-top @ FP 1%, coverage 71.19%, slate mean 410
(direct probe `eval/realword/en.probe.pllblend.v3p-v2dl3-pdl3-5-l065-d55.json`;
replay matches exactly at FP 1%). The best two-stage result at coverage
>= 70% is 36.29% (abs margin > 1, blend 0.65/10, 70.16% coverage; replay
grid); the direct probe of the abs margin > 1, blend 0.75/8 configuration
measured 36.30% at 69.68% coverage, slate mean 253
(`eval/realword/en.probe.pllblend.v3p-2stage-abs1-l075-d8.json`; replay
36.06% / 70.16%) — the gate threshold sits on the 70% coverage edge and
flips with bf16 run-to-run margin noise (~0.05). The two-stage rule
behaves as designed — the slate shrinks from 620 to 211-280 and
precision rises monotonically as the gate tightens — but coverage falls
with it: the gate only re-enters the v2 coverage regime (~61%) before it
reaches v2 precision (40.36% at 60.99% coverage). All coverage >= 70%
configurations stay 3-4 points below the v2 bar (40.79%).

**Oracle ceiling.** `scripts/confusion_v3_oracle.py` bounds any
candidate-selection rule over the v3 table at the 70% coverage target
(`eval/reports/en-confusion-v3-precision.oracle.json`). Of the 3,082
scoreable newly covered instances only 93 have a true-correction margin
above the v2 clean FP threshold under the standard 0.25/8 blend (217
under the best-blend 0.65/6, 355 under 0.5/4). Selecting the top ~1,986
newly covered instances by their true margin — label-oracle access,
impossible in practice — reaches at most 36.22% true-top @ FP 1% with
the matched clean threshold; the loose ceiling that keeps the clean
threshold at the base-only value is 36.00% under the standard blend and
at most 40.20% across the 16 blends tested, still below 40.79%. No
v3-derived candidate-generation or margin-gated configuration can clear
the v2 bar at coverage >= 70% with this scorer. The null is specific to
the fixed PLL + channel-prior scorer; the 3,088 newly covered instances
are a candidate-coverage gain, not a scorer-discrimination gain.

Frozen evidence: `eval/realword/en.probe.pllblend.v3.json` remains the
old-tokenizer v3 probe; `eval/realword/en.probe.pllblend.v3-fixed.json`
is the same table with the fixed tokenizer; direct harness probes of the
best coverage >= 70% (v2+dl3, dl3 prior -5, blend 0.65/5.5), v2+dl3
blend 0.65/6, and two-stage abs > 1 blend 0.75/8 are
`en.probe.pllblend.v3p-v2dl3-pdl3-5-l065-d55.json`,
`en.probe.pllblend.v3p-v2dl3-l065-d6.json` and
`en.probe.pllblend.v3p-2stage-abs1-l075-d8.json` under
`eval/realword/`. Harness options added:
`--confusion-sources` (candidate provenance filter), `--source-prior`
(per-code additive margin prior) and `--stage2` (two-stage retrieval).
Reproduce: run the fixed-tokenizer dump (`eval_realword_detection.py
--confusion eval/confusion/en.v3.json.gz --dump-rows`), then `python
scripts/realword_variant_replay.py --dump dump.npz --confusion
eval/confusion/en.v3.json.gz --eval eval/realword/en.json --vocab
models/en/fasttext.en.vocab.json --variants
eval/reports/en-confusion-v3-precision.variants.json --report ...`, and
`python scripts/confusion_v3_oracle.py ...`.
