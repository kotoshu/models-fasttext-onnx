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


## Q1 contextual reranker — fixed-tokenizer PLL features and a GitHub-domain cross-encoder (issue #511) — GATE FAILED (measured null)

Recorded 2027-01-02. The frozen gate is unchanged: eligible-token FP <= 1%
AND covered true-top >= 60% on `eval/realword/en.json` + `en.clean.jsonl`
(confusion table v2: 13,225 / 21,696 instances covered = 60.96%, 46,927 clean
eligible tokens). The standing bar is the fixed-tokenizer PLL + channel-prior
blend (0.25/8): 40.79% true-top @ FP 1% (`en.probe.pllblend.fixed.json`).
Every number below is recorded in `eval/reports/realword-reranker-en.json`.
The gate is NOT cleared: the best rung reaches 47.06% @ FP 1% (12.9 pt short).

### Training data (strict GitHub domain, no frozen-eval sentence)

`scripts/realword_github_domain_corpus.py` builds the corpus from the same
public source as the frozen eval (GitHub Typo Corpus v1.0.0, sha256
`98219d27…`) while excluding every frozen-eval sentence: exact
`en.clean.jsonl` matches (141,702 edits), `en.json` context sentences on the
source or target side (823 edits), whitespace/case-normalised duplicates of
either (1,735 lines), 4..90-token sentences, dedupe → **109,203 sentences**
(sha256 `7318c62b…`, stats in the report). The lines are shuffled (seed
20270102) before the synthetic sampler slices them: the error sampler reads
lines `[0, 60000)` and the clean sampler reads `[60000, …)`, and an
alphabetically sorted corpus made those slices disjoint text populations
(error lines started with tabs/quotes/symbols, clean lines with letters — a
slice confound found during this run that let any supervised model learn the
artifact). The shuffled corpus makes both slices i.i.d. draws: train balance
error/clean mean tokens 15.67/16.26, sentence-initial capital 0.267/0.287,
position-0 tokens 0.069/0.069.

`realword_teacher_distill.py --sample-only` then built **29,900 synthetic
instances** (14,400 error + 12,500 clean train; 1,500 + 1,500 teacher-free
dev; dataset hash `469c8b23e13ea173`; error dl1 fraction 0.769, slate mean
276). Fixed-tokenizer distilroberta-base PLL margins (`realword_pll_dump.py`)
were dumped: a 64-candidate seeded slate for the 29,900 train/dev instances
(1.31M margins) and a full-slate dump of the 3,000 dev instances (839k
margins). `realword_frozen_obs_pll.py` computes the observed-word absolute
PLL for the frozen rows (68,428 rows, 75,679 masked rows) for offline replay
only.

### Rung 1 — contextual feature reranker over the fixed-tokenizer PLL margin

`scripts/realword_feat_reranker.py` scores each confusion candidate with the
PLL margin (candidate minus observed, nats) combined with 19 features:
observed-word absolute PLL, fastText rank ratio and ranks, dl1/dl2 provenance,
capped Levenshtein, length ratio, LCP/LCS, sentence position and length,
slate size, capitalisation, punctuation and an ASCII-alpha flag. Two
objectives share the feature map:

- **pointwise** — binary logistic regression on (candidate == true correction);
  clean-instance candidates are all negatives; optional hard-negative mining
  (`--hard-negatives K`).
- **listwise** — linear scorer trained with a softmax cross-entropy over
  [observed (score 0), candidates] and #478 soft two-point truth targets
  (conf 0.99).

The ASCII-alpha rule masks non-letter/non-ASCII candidates to -inf; 765
non-ASCII words sit in the v2 table (CJK/Greek/symbol neighbours added by the
Unicode `isalpha` gate) and were 29 / 470 of the 0.25/8 blend's clean FPs at
FP 1% (3 of 13,196 covered corrections are non-ASCII).

| model (fit on the GitHub-domain train dump; ASCII filter where noted) | dev full-slate FP 1% | frozen replay FP 1% | frozen top-1 |
|---|---|---|---|
| PLL margin only | 29.0% | 26.6% | 50.7% |
| PLL + 0.25 rank ratio + 8 dl1 (the 40.79% bar) | 45.9% | 40.5% | 68.6% |
| PLL + 0.65 rank ratio + 5 dl1 | 51.0% | 43.6% | 71.6% |
| PLL + 0.65 rank ratio + 5 dl1 + ASCII | 51.0% | 44.1% | 71.9% |
| pointwise, best (pll, rank ratio, dl1, dl2) | 46.2% | 40.6% | 63.2% |
| listwise (pll, rank ratio, dl1, dl2) | 48.3% | 43.3% | 71.4% |
| **listwise selected (pll, rank ratio, dl1, dl2, edit_dist; ASCII)** | **48.3%** | **43.5%** | **71.8%** |
| listwise (+ position group) | 33.2% | 30.7% | 71.4% |
| listwise (+ observed absolute PLL) | 49.2% | 38.1% | 71.3% |
| listwise (all 20 features) | 47.2% | 37.4% | 71.5% |

Frozen replay is over the v2 fixed-tokenizer dump reconstructed from the v3
h200 dump (v3 slate restricted to the v2 table); it reproduces
`en.probe.pll.fixed.json` (26.59 vs 26.69%) and `en.probe.pllblend.fixed.json`
(40.53 vs 40.79%) within bf16 run noise. The selected listwise model's replay
is **43.5% true-top @ FP 1%**, and its direct `--scorer feat` harness probe
(`en.probe.feat-listwise.json`, HF Jobs h200, tau 2.4639, flag rate 32.0%,
coverage 60.96%, 21,501 scoreable instances, 46,927 clean tokens) measures
**43.49% true-top @ FP 1%** (FP 0.5/2/5/10%: 35.3 / 53.0 / 65.3 / 75.4%) —
identical to the replay to the printed precision.

**Ablations** (`realword_feat_reranker.py ablate`, listwise, full-slate dev;
cumulative feature groups then leave-one-group-out): dev FP 1% by cumulative
group — PLL 33.1, +frequency 31.3, +provenance 39.3, +edit distance 32.5,
+position 13.7, +observed PLL 47.4, +slate 47.2, +ASCII 47.2; leave-one-group-out
from all 20 — drop PLL 34.9, drop frequency 52.4, drop provenance 47.4, drop
edit distance 47.7, drop position 41.4, drop observed PLL 13.8. Findings:

1. No feature group lifts the frozen gate above the tuned 2-feature blend:
   the selected listwise model lands at 43.5% frozen replay vs 44.1% for the
   tuned blend (0.65/5 + ASCII). The feature reranker is a measured null
   relative to that blend.
2. The synthetic generator's observed-word distribution is slightly easier
   than the frozen real typos (median observed absolute PLL: synthetic clean
   -3.7 / error -12.0 vs frozen clean -2.9 / error -10.9), so the observed-PLL
   and position features gain on dev (49-51%) but cost 5-7 points on the
   frozen gate (37-38%). The transferable set is PLL margin + rank ratio +
   provenance (+ edit distance).
3. Pointwise logistic regression is dominated by the easy majority of the
   slate (all-20 features: 24% dev / 14% frozen); hard-negative mining
   (`K=4/8`) improves top-1 but not the FP-1% operating point.

### Rung 2 — distilroberta-base cross-encoder on the GitHub-domain instances

`train_realword_distill_reranker.py --labels truth` on the 26,900
GitHub-domain train instances (listwise soft two-point truth targets, conf
0.99; CLS head + learned channel-prior term; HF Jobs h200, 27,854 steps,
2,512 s). Checkpoint and blend selected on the GitHub-domain dev split
(1,500 + 1,500, full slate):

| epoch | dev top-1 | dev FP 1% raw | dev FP 1% + blend 0.125/4 | dev FP 1% + blend 0.25/8 |
|---|---|---|---|---|
| 0 | 77.8% | 48.8% | 53.0% | 47.2% |
| 1 | 79.6% | 44.1% | 52.7% | 48.8% |
| 2 | 81.1% | 47.7% | 57.2% | 49.0% |
| 3 | 82.4% | 45.8% | 54.4% | 50.1% |
| **4 (best)** | **82.7%** | **50.4%** | **55.8%** | **53.7%** |
| 5 | 82.2% | 49.7% | 55.2% | 53.8% |

Frozen probe of `model-best` (epoch 4), `eval_realword_detection.py --scorer
xenc` (`en.probe.xenc-gh.json`, raw margins, no external blend): coverage
60.96%, scoreable 21,498, FP-anchored true-top **45.15% @ FP 1%** (FP
0.5/2/5/10%: 34.2 / 55.3 / 67.5 / 77.0%; natural tau=0: flag 77.6%, recall
87.2%, FP 26.4%). Adding the dev-selected channel-prior blend 0.125/4 on top
of the model margin (replay over the harness dump; the replay reproduces the
raw probe exactly) gives **47.06% @ FP 1%** (FP 0.5/2/5/10%: 38.8 / 55.1 /
67.5 / 75.5%); blend 0.25/8 gives 44.96%. This is +6.3 pt over the 40.79%
standing bar and +7.5 pt over the #478 prose teacher-distilled cross-encoder
(39.54% @ FP 1%, dev 74.2% on its synthetic prose dev), but 12.9 pt below the
60% gate. The dev→frozen gap shrank from #478's 34.7 pt (74.2 → 39.5) to
8.7 pt on the blended config (55.8 → 47.1) once the training distribution
matched the frozen GitHub domain and the generator slice confound was removed.

### DeBERTa / ModernBERT-class attempts (throughput measurements)

- `microsoft/deberta-v3-base`: the slot-parity job run used a parity script
  with an invalid whole-sentence comparison (corrected afterwards; observed
  parity was trivially 397/397), so its valid candidate-parity number was not
  re-measured; the corrected script measures ModernBERT-base. At the
  2,048-row batch the disentangled attention OOMs on H200 (139.8 GiB); with
  `--grad-checkpoint` (new flag) it trains at 2.0 steps/s (3.2k rows/s vs
  24k rows/s for distilroberta-base), projecting ~3.9 h for the 6-epoch run —
  stopped.
- `answerdotai/ModernBERT-base`: slot parity 1,613/1,653 = 97.6%; trains at
  3.7-3.9 steps/s (6.0k rows/s) and OOMs on H200 at a long-sentence
  2,048-row batch; 6 epochs projected ~2.0 h and not completed in this pass.

### Combined-data fallback — ModernBERT / DeBERTa cross-encoder (lead fallback, DEEPSEEK_KEY unavailable)

DEEPSEEK_KEY is not present on mac-studio (it lived on the retired macbook
session; `hf jobs run -s DEEPSEEK_KEY` needs it exported locally), so the
GitHub-domain instances could not be teacher-labelled. The agreed fallback:
train on the GitHub-domain truth-labelled train split (26,900) plus the
existing 27,000 prose teacher-labelled instances (#478) — 53,899 usable train
instances; dev = the 3,000 GitHub-domain teacher-free dev instances; full-slate
dev eval. Recipe: 3 epochs, `--max-slate 32` sampled candidates per instance
per epoch, `--max-len 128`, batch 8 instances / 2,048 rows, lr 5e-5,
prior-lr 5e-4, soft two-point targets (clip 0.99), HF Jobs h200.

| model (combined data) | steps / time | dev raw FP 1% | dev + blend 0.125/4 | frozen probe raw | frozen + 0.125/4 |
|---|---|---|---|---|---|
| **answerdotai/ModernBERT-base** | 27,953 / 1,482 s | 63.70% (ep 2; ep 1 63.16%) | 69.32% (ep 2) | **51.87%** | **53.37%** |
| microsoft/deberta-v3-base (strict tokenize) | 27,978 / 2,226 s | 63.03% (ep 1; ep 2 60.08%) | 64.03% (ep 1); ep 2 65.04% | not probed | — |
| distilroberta-base (encoder ablation) | 27,978 / 542 s | 53.15% (ep 2; ep 1 47.66%) | 53.55% (ep 2) | not probed | — |

ModernBERT-base frozen probe (`en.probe.xenc-mbert-combined.json`, raw margins,
no external blend; coverage 60.96%, scoreable 21,507, 46,927 clean tokens):
**51.87% true-top @ FP 1%** (tau 5.1612, flag rate 37.7%; FP 0.5/2/5/10%:
41.5 / 62.6 / 75.2 / 83.5%; natural tau=0: flag 73.1%, recall 87.3%, FP
15.1%; frozen top-1 77.9% raw). Adding the dev-selected channel-prior blend
0.125/4 (replay over the harness dump; the raw replay reproduces the probe
exactly) gives **53.37% @ FP 1%** (tau 7.822, flag 37.0%; FP 0.5/2/5/10%:
44.2 / 62.7 / 75.5 / 83.1%; frozen top-1 80.5%); 0.25/8 gives 49.57%. The
frozen blend grid peaks at 55.32% with 0.05/2 (frozen-selected, not
dev-selected).

Findings: (1) the lead fallback is the best local rung so far — +12.6 pt over
the 40.79% bar (dev-selected frozen 53.37%) and 6.6 pt below the 60% gate;
(2) the distilroberta-base combined ablation (dev 53.15% raw vs 50.37%
GitHub-only) shows the mixed data adds ~3 pt on dev; the jump to 63-64% dev
is driven by the ModernBERT/DeBERTa encoder; (3) ModernBERT-base's
dev-to-frozen gap is wider than distilroberta's (raw 63.70 -> 51.87, -11.8
pt; blend 69.32 -> 53.37, -16.0 pt), so the dev split remains optimistic;
(4) DeBERTa-v3's SentencePiece tokenizer makes the cached slot assembly
diverge from whole-sentence tokenization (parity 1,495/1,653 = 90.4%); a
`--strict-tokenize` mode (whole-sentence tokenization per candidate,
`SequenceBuilder.strict`) was added and used for the DeBERTa run (parity
100%); ModernBERT-base fast assembly is 97.6%. DeBERTa-v3-base was not
frozen-probed (dev below ModernBERT; strict-tokenized probe ~1 h).

### Verdict and next rung

Gate NOT cleared. Best frozen FP 1% true-top: **53.37%** (dev-selected
0.125/4 blend, replay over the ModernBERT-base combined harness dump; direct
raw probe 51.87%; frozen blend grid best 55.32%) vs the 60% gate; the FP 1%
budget is met at that operating point and coverage is 60.96%. The rung
ladder now reads: PLL+blend bar 40.79%, contextual feature reranker 43.49%
(direct probe), GitHub-domain distilroberta cross-encoder 45.15% raw / 47.06%
blended, combined-data ModernBERT-base cross-encoder 51.87% raw / 53.37%
blended. Next rung: (1) teacher-label the GitHub-domain instances with the
#455 prompt and distill a student — blocked on the owner's DEEPSEEK_KEY (the
teacher probe is the only rung near the gate: 56.8% @ FP 0.80%, ~60%
interpolated at FP 1%, #455); (2) probe the DeBERTa-v3-base combined model
(dev 63.03% raw, strict-tokenized) on the frozen gate; (3) tune the blend on
dev (0.05/2 and 0.1/2 look stronger on the frozen grid than the dev-tested
0.125/4) and consider hard-negative slates; (4) treat the clean-side residual
typos (top clean FP margins: "it amy take", "Note tha", "you hae") as a
known share of the FP budget in any future gate restatement.

### Round 2 — dev-selected blend, cross-encoder ensemble, DeBERTa-v3 frozen probe, hard-negative slates (issue #511)

Recorded 2027-01-02. The frozen gate is unchanged: eligible-token FP <= 1%
AND covered true-top >= 60% on `eval/realword/en.json` + `en.clean.jsonl`
(confusion table v2: 13,225 / 21,696 instances covered = 60.96%, 46,927 clean
eligible tokens). **Gate NOT cleared** — best dev-selected frozen true-top@FP1:
**57.24%** (2.8 pt short). Every number is recorded in
`eval/reports/realword-reranker-en.json` (`round2_reranker`).

### Dev dump (`scripts/realword_dev_dump.py`)

Round 1 could only select the channel-prior blend over three points
(0/0, 0.125/4, 0.25/8) inside the training loop. The new script scores the
3,000 GitHub-domain dev instances with the frozen-eval harness
semantics (`XencScorer`: full confusion-v2 slate, max_len 512, max_pieces 8,
-inf for unscoreable candidates) and writes the same npz dump as the
frozen probe, so blends, ensembles, per-class offsets and threshold
calibration are selected on dev only. All four models score 2,999 of
3,000 dev instances (1,499 covered error + 1,500 clean).

| model | dev raw true-top@FP1 | dev 0.05/2 | dev 0.125/4 | dev top-1 (0.05/2) |
|---|---|---|---|---|
| ModernBERT-base combined | 64.11% | 74.65% | 69.45% | 90.33% |
| distilroberta-base combined | 53.10% | 56.04% | 53.44% | 84.86% |
| DeBERTa-v3-base combined (strict) | 62.91% | 66.38% | 63.64% | 88.66% |
| ModernBERT-base hard-slate (round 2) | 49.37% | 65.18% | 67.11% | 89.53% |

### Rung 1 — dev-selected blend and calibration

The dev grid (log weight 0-0.25, dl1 weight 0-8) selects **0.05/2** for
ModernBERT-base combined: dev 74.65% vs 69.45% for the round-1 dev
selection 0.125/4. On the
frozen harness dump the same dev-selected point measures
**55.32% true-top @ FP 1%** (tau 6.1765, flag rate
38.86%, frozen top-1 81.63%; FP 0.5/2/5/10% =
46.3 / 65.1 / 77.6 / 84.9%) — +1.95 pt over the round-1 dev-selected
53.37%. The frozen grid maximum is unchanged (55.32%, now reached by
dev selection, not frozen selection).

| blend | dev true-top@FP1 | frozen true-top@FP1 |
|---|---|---|
| 0/0 | 64.11% | 51.87% |
| 0.025/2 | 74.45% | 55.51% |
| 0.05/2 | 74.65% | 55.32% |
| 0.075/2 | 74.25% | 54.96% |
| 0.1/2 | 73.45% | 54.70% |
| 0.125/2 | 72.45% | 54.54% |
| 0.125/4 | 69.45% | 53.37% |
| 0.25/8 | 64.18% | 49.57% |

Threshold calibration without frozen peeking: the dev clean-max 99th
percentile (tau 6.2131) applied to the frozen clean set flags 0.96% of
eligible tokens and reaches 54.92% true-top (vs 55.32% at the frozen
anchored tau 6.1765); the dev-calibrated threshold transfers within
0.4 pt. The FP/true-top trade-off on frozen shows 60% true-top costs
1.38% token FP at 0.05/2 (tau 5.67), 1.38x the budget.

Per-class thresholds: a dev-selected dl1/non-dl1 offset is 0 (dev 74.65%
unchanged); frozen-tuned offsets reach at most 55.55% (delta -0.5) — null.

### Rung 4 — context features

All tested as additive terms on the dev-selected 0.05/2 blend:
- slate-size calibration (-alpha*log(n_candidates)): dev prefers alpha=0
  (74.65% vs 74.18% at 0.1); frozen gains at alpha>0 are frozen-tuned — null.
- observed-word absolute PLL (distilroberta fixed tokenizer): dev prefers
  beta=0 (74.65%), frozen-tuned beta=-0.1 reaches 57.35%; the synthetic and
  frozen observed-PLL distributions differ (clean median -3.69 vs -2.94),
  so this is a diagnostic only, not kept.
- candidate features (dl2, edit distance, length ratio, quadratic rank):
  all lower dev; the 2-feature channel blend is dev-optimal.
- ASCII-alpha filter: no change at 0.05/2 (74.65% / 55.32%).

### Rung 3 — DeBERTa-v3-base frozen probe and cross-encoder ensemble

DeBERTa-v3-base combined (model-best epoch 1, strict tokenize) frozen probe:
**55.48% true-top @ FP 1% raw** (tau
5.4062, flag 40.68%; FP 0.5/2/5/10% =
43.94% / 65.17% / 75.77% / 82.66%).
With dev-selected blend 0.05/2: 56.53% frozen true-top @ FP 1% (tau 6.6626, frozen top-1 79.95%).
distilroberta-base combined frozen probe: raw 45.96% true-top @ FP 1% (FP 0.5/2/5/10% = 36.16% / 55.71% / 68.32% / 76.86%);
with dev-selected blend 0.05/2: 47.25% true-top @ FP 1%.

Ensemble: per-model margins are standardized with dev-dump mean/std
(ModernBERT sd 3.865, distilroberta 4.759, DeBERTa 4.670), weighted sum plus
channel blend; weights and blend are selected on dev (`scripts/realword_ensemble_replay.py`).

| ensemble (dev-selected grid) | dev true-top@FP1 | frozen true-top@FP1 | frozen top-1 |
|---|---|---|---|
| ModernBERT only, 0.05/2 | 74.65% | 55.32% | 81.63% |
| ModernBERT 0.80 + DeBERTa 0.20, 0.125/2 | 75.78% | 57.47% | 82.01% |
| ModernBERT 0.85 + distilroberta 0.15, 0.05/2 | 74.52% | 56.46% | 81.80% |
| ModernBERT 0.70 + distilroberta 0.30, 0.05/3 | 74.85% | 55.44% | 81.58% |
| 3-model 0.80/0.10/0.10, 0.075/2 | 75.98% | 57.24% | 82.03% |

Dev selection over the ensemble grid picks 3-model 0.80/0.10/0.10 at
0.075/2 (tied with 0.1/2; dev 75.98%, dev top-1 90.26%; bootstrap delta vs
single +2.15 pt, 95% CI -1.9..+9.4, P(>0)=0.85). Frozen: 57.24% true-top @ FP 1%.
(tau 5.936, flag rate 39.9%, frozen top-1 82.03%; FP 0.5/2/5/10% = 47.9 /
66.5 / 78.3 / 85.5%). At that score 60% true-top costs 1.23% token FP
(tau 5.597). The dev plateau of 3-model configs within 0.13 pt on dev
(75.85-75.98%) measures 57.1-59.1% on frozen; the best plateau point
(0.5/0.2/0.3, 0.025/2; dev 75.85%, two instances below the argmax) reaches
59.11% frozen with 60% true-top at 1.08% token FP. It is recorded as
sensitivity and not selected, because dev cannot distinguish it from the
argmax.
The 2-model ModernBERT+distilroberta ensemble is a dev-selection null: its
dev-favoured point (0.70/0.30, 0.05/3) reaches only +0.12 pt frozen over
ModernBERT alone; the ModernBERT+DeBERTa pair dev-argmax is 75.78% at
0.80/0.20 0.125/2 (frozen 57.49%).

### Rung 2 — prior-based hard-negative slate training

`train_realword_distill_reranker.py --hard-frac 0.5 --hard-pool 24` fills
16 of the 32 sampled slate slots from the top-24 channel-prior candidates
(frequent words + dl1 table neighbours; 90.4% of frozen clean FP winners
rank top-8 by prior). Same recipe as the combined ModernBERT-base run
(3 epochs, 28,000 steps, 1,602 s). Learned priors collapse (log 0.165,
dl1 -0.058 vs 0.248 / 0.554 baseline) and dev falls: raw 49.50%, best
extended-grid 0.1/3 68.78% (ep 2; ep 1 0.125/4 69.79%) vs 74.65% for the
baseline 0.05/2. Not frozen-probed. The approach as implemented is a
measured null; model-mined hard negatives remain untested.

### Verdict and next rung

Gate NOT cleared. Best dev-selected frozen FP 1% true-top: **57.24%**
(3-model ensemble (ModernBERT 0.80 / distilroberta 0.10 / DeBERTa 0.10) + dev-selected blend 0.075/2; frozen top-1 82.03%), 2.8 pt short of the 60% gate;
coverage 60.96% and the FP 1% budget is met. The rung ladder: PLL+blend bar
40.79%, feature reranker 43.49%, GitHub-domain distilroberta 45.15% raw /
47.06% blended, combined ModernBERT-base 51.87% raw / 55.32% (dev-selected
0.05/2), DeBERTa-v3-base combined raw 55.48% / 56.53% (dev-selected 0.05/2), dev-selected 3-model ensemble 57.24%.
Next rung: (1) teacher-label the 29,900 GitHub-domain instances with the
#455 prompt and distill (blocked on the owner's DEEPSEEK_KEY; the teacher
probe was 56.8% @ FP 0.80%, the only rung near the gate); (2) a modest
ensemble/feature or calibration gain: the dev-tied plateau point already
reaches 59.11% at FP 1% and 60% true-top costs 1.08-1.23% token FP, so a
~1 pt gain or a gate restatement to FP ~1.1-1.25% closes it; (3) generate a
larger synthetic GitHub-domain set from the 109,203-sentence corpus and
train longer/larger slate; (4) model-mined hard negatives (score the train
slates with the current cross-encoder rather than the static prior).
Gate restatement remains the owner's call: frozen top-1 is 82.03% for the
selected ensemble (81.63% for ModernBERT 0.05/2), and 60% true-top costs
1.23% token FP for the selected ensemble.

### Round 3 — real-typo dev split, real-context ModernBERT, PLL-mined hard negatives (issue #511)

Recorded 2027-01-02. The frozen gate is unchanged: eligible-token FP <= 1% AND
covered true-top >= 60% on `eval/realword/en.json` + `en.clean.jsonl`
(confusion table v2: 13,225 / 21,696 instances covered = 60.96%, 46,927 clean
eligible tokens). **Verdict: borderline — the gate is met by 0.03–0.35 pt only
under a class-reweighted dev selection and not under the unweighted one; it is
not cleared robustly.** Full record: `eval/reports/round3-realword-selection.json`
(summary pointer in `eval/reports/realword-reranker-en.json` → `round3_reranker`).

#### Real-typo split (`scripts/realword_real_typo_split.py`)

The frozen eval was extracted from GitHub Typo Corpus v1.0.0 with up to three
contexts per pair. The split script recovers the other real contexts of the
same corpus and excludes every frozen-eval sentence (exact and
whitespace/case-normalised, on source and target): of 54,073 real-word edits
across 1,950 pairs, 28,411 contexts remain.

| split | real error contexts | clean eligible tokens | total | sha256 |
|---|---:|---:|---:|---|
| dev (`real_dev`) | 4,681 (cap 3 contexts per pair, seed 43) | 12,000 | 16,681 | `f8a35e8d…` |
| train (`real_train`) | 23,730 | 20,000 | 43,730 | `a5c262ba…` |

Both splits are sentence-disjoint from the frozen eval (exact and normalised)
and from each other; the clean tokens are sampled from the strict GitHub-domain
corpus already free of frozen-eval sentences. The 23,730 train error contexts
re-tagged as an error-only dump (`real_train_errors_dev`) are used as extra dev
rows only for the round-2 encoders (which never trained on them); `mbert-real`,
which trained on them, is selected on `real_dev` only. With it the combined dev
pool is 40,383 rows (28,383 errors + 12,000 clean).

#### Models

| model | training | real_dev raw FP1 | best dev blend | frozen raw probe |
|---|---|---|---|---|
| `mbert-real` | ModernBERT-base, labels truth, train split 43,730, in-loop dev = a 3,000-instance subset of real_dev (1,500 error + 1,500 clean; its real_dev numbers are mildly optimistic, the frozen probe is the clean comparison), 3 epochs, 29,461 steps, best epoch 1 (in-loop dev raw 58.12%) | 54.25% (top-1 88.49%) | 64.40% @0.125/4 (top-1 89.80%) | 45.79% @FP1 (`en.probe.xenc-mbert-real.json`) |
| `rbase-mined` | distilroberta-base, 53,899 combined instances, 8 of 32 slate slots from PLL-mined hard negatives, 3 epochs, 27,896 steps, best epoch 1 | 57.28% (model-last; 55.80% model-best) | 61.36% @0.05/2 (top-1 84.83%; model-best 59.07%) | 45.79% @FP1 (`en.probe.xenc-rbase-mined-last.json`, model-last) |
| round-2 `mbert-combined` | reference | 61.92% | 67.23% @0.05/2 (top-1 89.61%) | 51.87% raw / 55.32% blended (round 2) |
| round-2 `deberta-combined` | reference | 61.34% | 66.06% @0.05/2 (top-1 88.47%) | 55.48% raw / 56.53% blended (round 2) |
| round-2 `rbase-combined` | reference | 58.05% | 60.09% @0.05/2 (top-1 84.74%) | 45.96% raw / 47.25% blended (round 2) |

`mbert-real` frozen probe (HF Jobs h200, `eval_realword_detection.py --scorer
xenc`, 68,434 rows): 45.79% true-top @FP1 (tau 5.2724, flag rate 34.9%; FP
0.5/2/5/10% = 34.61 / 58.66 / 72.64 / 81.21%; natural tau=0: recall 87.81%,
FP 17.87%). `rbase-mined` model-last probe: 45.79% @FP1 (tau 6.1362, flag
35.0%; FP 0.5/2/5/10% = 37.2 / 55.3 / 68.2 / 76.5%).

PLL-mined hard negatives (`scripts/realword_mine_hard.py`; `--mined-negatives`
/ `--mined-slots` in `scripts/train_realword_distill_reranker.py`) replace the
prior-based selection of round 2: the top wrong candidates of each training
slate by masked-LM PLL margin are forced into every sampled slate. For
distilroberta-base on the combined data the change is within noise of
`rbase-combined` (dev best 61.36% vs 60.09%; frozen raw 45.79% vs 45.96%).
Neither round-3 model beats its round-2 counterpart on the real_dev split.

#### Ensemble selection on the real-typo dev split (`scripts/realword_ensemble_select.py`)

Per-model margins are standardised by the real_dev dump standard deviation of
ModernBERT-combined (mbert 3.0327, rbase 3.6351, deberta 3.4899, mreal 3.149,
rmin 3.7499 → ratios 1.0 / 0.8343 / 0.8690 / 0.9631 / 0.8088) and combined
with the channel prior `lam_log * log((obs+1)/(cand+1)) + lam_dl1 * [dl1]`.
The grid covers ensemble weights (step 0.05; 0.1 for the 4-model run) and
lam_log 0–0.1, lam_dl1 0.5–3 (6,930 configs for the 3-model runs, 8,580 for
the 4-model run, 1,980 for the combined-dev run). Configurations are ranked on
dev only by two criteria: unweighted dev true-top@FP1, and class-weighted dev
true-top@FP1 where dl1 and non-dl1 covered errors are reweighted so the dl1
share matches the corpus-wide covered-edit share (0.7488; the cap-3 real_dev
split has 0.8359 because repeated contexts of frequent dl1 pairs dominate).
Frozen gate values are reported for the top 15 of each criterion.

| selection (dev set, criterion) | weights mbert/rbase/deberta(/mreal) | blend log/dl1 | dev true-top@FP1 | frozen true-top@FP1 | frozen strict FP<=1%: true-top / FP | frozen top-1 | FP at 60% true-top |
|---|---|---|---:|---:|---:|---:|---:|
| real_dev, unweighted argmax | 0.50/0.40/0.10 | 0.025/2 | 73.19% | 57.65% | 57.65% / 0.9994% | 81.58% | 1.19% |
| real_dev, class-weighted argmax | 0.55/0.15/0.30 | 0/1 | 72.82% (weighted 71.10%) | 60.03% | 60.03% / 0.9994% | 81.89% | 0.997% |
| real_dev, class-weighted #2 | 0.55/0.10/0.35 | 0/1 | 72.77% (71.05%) | 60.12% | 60.11% / 0.9994% | 82.03% | 0.982% |
| combined dev, unweighted argmax | 0.50/0.20/0.30 | 0.025/3 | 79.43% | 57.62% | 57.61% / 0.9994% | 82.16% | 1.21% |
| combined dev, class-weighted argmax | 0.50/0.10/0.40 | 0/1 | 77.56% (74.26%) | 60.35% | 60.35% / 0.9994% | 82.11% | 0.993% |
| 4-model real_dev, unweighted argmax | 0.20/0.30/0.20/0.30 | 0/1 | 74.86% | 59.91% | 59.88% / 0.9994% | 81.37% | 1.01% |
| 4-model real_dev, class-weighted argmax | 0.10/0.00/0.30/0.60 | 0/1 | 74.83% (72.95%) | 58.55% | 58.55% / 0.9994% | 81.10% | 1.09% |
| 3-model, rbase-mined replaces rbase, unweighted argmax | 0.45/0.25/0.30 | 0/1.5 | 73.59% | 59.90% | 59.90% / 0.9994% | 82.24% | 1.02% |
| 3-model, rbase-mined replaces rbase, class-weighted argmax | 0.50/0.25/0.25 | 0/1 | 73.27% (71.45%) | 59.75% | 59.71% / 0.9994% | 81.82% | 1.03% |
| round-2 recorded selection (reference) | 0.80/0.10/0.10 | 0.075/2 | 70.39% | 57.26% | 57.23% / 0.9994% | 82.03% | 1.22% |

Replay runs over the aligned intersection of the model dumps (68,418 rows:
13,186 covered errors, 46,927 clean tokens); 39 covered rows (0.29%) are
dropped where a model marks the row unscoreable, and replayed reference values
match the single-model probes within 0.05 pt. Top-15 frozen ranges (strict
FP<=1%): real_dev unweighted 57.33–59.86%, real_dev weighted 59.37–60.58%,
combined-dev unweighted 57.25–58.71%, combined-dev weighted 59.81–60.59%,
4-model unweighted 58.55–60.70%, 4-model weighted 58.02–60.03%, rbase-mined
unweighted 58.72–59.96%, rbase-mined weighted 58.97–60.59%.

Bootstrap over the frozen instances (2,000 resamples, errors and clean tokens
resampled independently, threshold = 99th percentile of the resample clean
margins):

| configuration | frozen true-top@FP1 | bootstrap mean | 95% CI |
|---|---:|---:|---|
| real_dev class-weighted argmax | 60.03% | 59.97% | [58.50, 61.48] |
| combined-dev class-weighted argmax | 60.35% | 60.22% | [58.78, 61.70] |
| real_dev unweighted argmax | 57.65% | 57.60% | [55.96, 59.18] |
| round-2 recorded selection (reference) | 57.26% | 57.30% | [55.85, 58.80] |

#### Verdict and next rung

The gate is **NOT cleared robustly**. The class-weighted dev selection picks
the same 3-model family as round 2 with a stronger dl1 prior (ModernBERT-base
0.55 / distilroberta-base 0.15 / DeBERTa-v3-base 0.30, channel blend dl1 1.0,
no log-rank prior): it measures **60.03% covered true-top at 0.9994% token FP**
on the frozen gate (top-1 81.89%; 60% true-top costs 0.997% FP) on the
real_dev split, and **60.35%** (top-1 82.11%; 0.993% FP) when selected on the
combined dev pool. That is 0.03–0.35 pt above the 60% bar, with bootstrap 95%
CIs of [58.50, 61.48] and [58.78, 61.70] that straddle it, and it depends on
the class-reweighting of dev. Under the unweighted dev criterion the 3-model
family selects to 57.65% (real_dev) and 57.62% (combined dev); adding
`mbert-real` as a fourth model selects to 59.88–59.91% (unweighted) and
58.55% (weighted); replacing distilroberta with `rbase-mined` selects to
59.71–59.90%. Every other top-15 configuration with frozen >= 60% is outside
the dev argmax and within the same ±1 pt band (the field of top dev
configurations spans 57–60.6% frozen in all runs).

Recorded as a borderline result, not a gate clearance: no shipping change;
gem plan 146 / rs plan 07 stay blocked on the 60% bar. Round-3 additions:
the real-typo split is kept as the larger, sentence-disjoint dev/train
resource; `mbert-real` and `rbase-mined` are measured nulls relative to their
round-2 counterparts; model-mined hard negatives and the real-context
training are now tested rather than untested. Next rungs: (1) teacher
labelling + distillation (blocked on the owner's `DEEPSEEK_KEY`; the #455
teacher probe remains the only rung measured near the bar); (2) the remaining
~0–0.5 pt is inside dev-selection noise — the class-weighted ensemble already
reaches 60% true-top at 0.99–1.00% FP, so a gate restatement (for example
60% true-top at FP <= 1.25%, as noted in round 2) or a larger teacher rung is
the owner's decision.
