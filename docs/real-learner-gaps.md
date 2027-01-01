# Real-learner gap lanes — alphabet ceilings and the first uk candidate (kotoshu/kotoshu#482)

The public real-learner scores (Kor-Lang8 0.352 cjk v11 / 0.021 grammar-ko,
UA-GEC 0.0130 grammar-uk, NaCGEC 0.0097 cjk v11) sit far below the
corruption-gold shelf numbers. This report measures how much of each gap is
**alphabet expressibility** (can the closed label set of the shipped tagger
even express the gold edits under its serving tokenization?) and how much is
**model quality**, then records the first measured candidate for the lane
whose corpus license is clear (Ukrainian, UA-GEC, CC BY 4.0) — a 36x
UA-GEC lift that regresses the existing uk corruption gate and is
therefore not adopted.

Machine-readable results: `eval/reports/real-learner-gaps.json`.

## 1. Reproduction of the published numbers

All three published scores reproduce exactly from the frozen test sets and
the frozen decodes with the documented scorer and settings (ROUNDS=4,
MIN_CONFIDENCE=0.5):

| benchmark | frozen decode | scorer | P | R | F0.5 | published |
|---|---|---|---|---|---|---|
| NaCGEC | `nacgec/nacgec_cjk_v11_decoded.txt` | `factory/gold_score.py` | 0.0210 | 0.0031 | 0.0097 | 0.0097 |
| Kor-Lang8 (cjk v11) | `data/kor_lang8_v11_decoded.txt` | `factory/gold_score.py` | 0.6819 | 0.1202 | 0.3524 | 0.352 |
| Kor-Lang8 (grammar-ko) | `data/kor_lang8_ko_decoded.txt` | `factory/gold_score.py` | 0.3712 | 0.0045 | 0.0214 | 0.021 |
| UA-GEC (grammar-uk) | `ua-gec/ua_gec_grammar_uk_decoded.txt` | official NUS m2scorer | 0.0741 | 0.0030 | 0.0130 | 0.0130 |

End-to-end re-decode jobs (same artifact, same lib/scripts snapshots as the
recorded evals, outputs not overwritten) were launched on HF Jobs:
`repro-ua-gec-uk` (6b348ba362d8b2d468ce7857, completed: decoded file
sha256 `6ae77cdc…` is byte-identical to the frozen decode, score 0.0130),
`repro-nacgec-cjk-v11` (6b348bc8d7c8c7969f521526),
`repro-kor-lang8` (6b348bcdd7c8c7969f52152b),
`repro-kor-lang8-ko` (6b348bd6d7c8c7969f521530).

Recorded eval commands (from the job specs; the decode jobs split the input
into 4 parts and run the same per-line decode in parallel, the output is
concatenated back in order; frozen-input and frozen-decode sha256s are in
`eval/reports/real-learner-gaps.json` under `reproduction`):

```
# zh: segment 1:1, then decode 4 rounds, then gold_score
ruby -I/app/lib -rkotoshu /app/scripts/zh_segment_eval.rb /seg/zh_dict.txt \
     /code/nacgec/nacgec.test.input /tmp/src.seg
ROUNDS=4 ruby -I/app/lib -rkotoshu /app/scripts/grammar_gector_decode.rb /model IN OUT
python3 /app/factory/gold_score.py /code/nacgec/nacgec_gold.tsv OUT

# ko: decode the source lines directly (whitespace eojeol), 4 rounds
ROUNDS=4 ruby -I/app/lib -rkotoshu /app/scripts/grammar_gector_decode.rb /model \
     /code/data/kor_lang8_sources.txt OUT
python3 /code/factory/gold_score.py /code/data/kor_lang8.txt OUT

# uk: 4 rounds, official m2scorer
ROUNDS=4 ruby -I/app/lib -rkotoshu /app/scripts/grammar_gector_decode.rb /model \
     /code/ua-gec/ua_gec_test_sources.txt OUT
python3 /code/data/m2scorer/scripts/m2scorer.py --max_unchanged_words 2 OUT \
     /code/ua-gec/ua_gec_test.m2
```

## 2. Method

For every test sentence the analyzer (`scripts/real_learner_gaps.py`):

1. rebuilds the **serving tokens** the tagger edits — ZhSegmenter segments
   for zh (a faithful port of `lib/kotoshu/grammar/zh_segmenter.rb`
   validated line-for-line against the Ruby script on all 5,869 NaCGEC
   test lines), whitespace eojeol for ko/uk;
2. takes `gold_score`'s own gold edits (difflib opcodes between the source
   and target atom sequences: characters after space-stripping for
   CJK/Hangul/kana lines, whitespace tokens otherwise) and maps each edit
   onto the serving tokens. Chunks that share a token merge into one token
   region; a gap insertion is anchored on the preceding token (APPEND
   semantics); a sentence-initial insertion is anchored on token 0 (the
   decoder's `$APPEND` at index 0 inserts *after* token 0, so a prepend can
   only be a `$REPLACE` of token 0). For UA-GEC the M2 edits are used
   directly (token spans + corrections).
3. checks each region against the artifact's **closed label alphabet**
   (`labels.json`) under the decoder's exact semantics: at most one label
   per token per round, right-to-left application, <= 4 rounds. A slot can
   be kept, rewritten by `$REPLACE_x` then `$APPEND_y…` over rounds,
   merged by `$MERGE_x`, or deleted by `$DELETE` / absorbed by a
   `$MERGE_<kept neighbour>`. Values are compared in the scorer's atom
   space (spaces stripped for zh/ko; whitespace tokens for uk).
4. builds two oracle outputs — **open** (every region made perfectly,
   operation alphabet with unrestricted label values) and **closed** (only
   regions expressible by the artifact's labels made perfectly, the rest
   left untouched) — and scores them with the same scorer and frozen gold.

`$KEEP`, `$REPLACE_x`, `$DELETE`, `$APPEND_x`, `$MERGE_x` are the whole
alphabet of these artifacts; the `$TRANSFORM_*` (English morphology/case)
labels are absent from all three (the uk candidate rows emit two case
transforms).

## 3. Scorer findings (read these before quoting the numbers)

**`gold_score` cannot credit insertions.** It matches a system edit to a
gold edit by span overlap; a zero-length (insertion) span never overlaps
anything. So an insertion gold edit can never be matched, and a system
insertion is always counted as a false positive. The perfect-system
ceiling under this scorer is therefore `1 - insertion_share`:

| benchmark | gold edits | insertions | perfect-system ceiling |
|---|---|---|---|
| NaCGEC | 7,484 | 2,587 (34.6 %) | P = R = **0.6543** |
| Kor-Lang8 | 60,264 | 12,735 (21.1 %) | P = R = **0.7867** |

The open-alphabet oracle (every gold edit made perfectly) hits exactly
those ceilings (0.6543 recall on NaCGEC; 0.7867 P/R on Kor-Lang8, the
0.002 shortfall being the 21 lines whose source/target normalization
branches differ). The official NaCGEC metric is the shared task's own
character-level scorer (the 48.74 best-prior row); `gold_score` numbers are not
comparable to it.

**The zh serving tokenizer drops Latin capitals and a–m.** In
`lib/kotoshu/grammar/zh_segmenter.rb` the scan regex interpolates the
`HAN` *Regexp* inside a character class: `/[^\s#{HAN}]+/` becomes
`[^\s(?-mix:[一-鿕])]+`, whose negated class excludes `(`, `)`, `?`..`m`,
`x`, `:` and Han. Every other non-space run character (A–Z, a–m) is
silently dropped from the token stream. 158 of 5,869 NaCGEC test lines are
affected ("IT", "C919" -> "919", "pad" -> "p", "IP" dropped). The identity
decode through the serving path (no label fires) scores F0.5 0.0012 on
NaCGEC — 12 % of the published 0.0097 — purely from these drops.
`scripts/real_learner/zhseg.py` reproduces the Ruby behavior exactly;
the fix is to interpolate the range string, not the Regexp (flagged for
the owner — it changes the frozen serving input and hence the published
numbers, so it was not applied in this lane).

**Three factory label/decoder mismatches** were found while building the
candidate rows (all three fixed in the kotoshu/kotoshu PR):
1. sentence-initial insertion was encoded as `$APPEND_x` at index 0, which
   the decoder applies *after* token 0 (wrong word order);
2. the extractor pairs `$MERGE_x` with `$DELETE` on the next token, but the
   decoder applies findings right-to-left — the DELETE lands first and the
   MERGE then swallows the token after the pair;
3. `$TRANSFORM_CASE_CAPITALIZE` is applied with `String#capitalize`, which
   also lowercases the rest — all-caps targets ("ДВРЗ") are mismatched.

On the 14,496 unique UA-GEC train rows the published extractor + decoder
pair restored only 90.5 % of rows exactly (1,370 fail: 715 `$MERGE` +
`$DELETE` pairs, 669 sentence-initial insertions encoded `$APPEND` at
index 0, 2 all-caps case targets; 16 rows carry two causes); the fixed
pair restores 100 % (0 fail; an exact-restore gate is now in
`scripts/build_uagec_gector.py`).

## 4. Alphabet ceilings

### 4.1 NaCGEC (zh-Hans, gold_score, 5,869 sentences, 7,484 gold edits)

| | labels | expressible token regions | oracle P | oracle R | oracle F0.5 |
|---|---|---|---|---|---|
| measured cjk v11 | — | — | 0.0210 | 0.0031 | **0.0097** |
| perfect system (scorer ceiling) | — | — | 0.6543 | 0.6543 | 0.6543 |
| open alphabet (architecture + tokenization) | all ops | 7,433 / 7,433 | 0.6360 | 0.6543 | 0.6396 |
| cjk-v11-r3 (published) | 5,000 | 4,162 / 7,433 = **56.0 %** | 0.9426 | 0.5551 | **0.8271** |
| cjk-v15 | 8,000 | 5,676 / 7,433 = 76.4 % | 0.7635 | 0.6053 | 0.7256 |

Gold-edit shapes under ZhSegmenter tokens: delete 3,627; insert_medial
2,364; insert_initial 201; insert_in_token 22; replace_token 1,159;
replace_multi_token 110; no_token 1.

cjk-v11-r3 expressibility by region kind: delete 3,323/3,323; replace
707/1,387 (real-word targets 624/1,111; non-word 83/276); insert_medial_or_end
33/2,382; insert_initial 1/201; multi_token_rewrite 98/140. The 87 APPEND
labels cannot cover the inserted text; deletions and about half of the
single-token replacements are expressible.

cjk-v15 (trained with the NaCGEC archive) lifts expressibility to 76.4 %
(inserts become trainable) — the alphabet gap is a training-data choice,
not an architectural limit.

### 4.2 Kor-Lang8 (ko, gold_score, 13,080 sentences, 60,264 gold edits)

| | labels | expressible token regions | oracle P | oracle R | oracle F0.5 |
|---|---|---|---|---|---|
| measured cjk v11 | — | — | 0.6819 | 0.1202 | **0.3524** |
| measured grammar-ko | — | — | 0.3712 | 0.0045 | 0.0214 |
| perfect system (scorer ceiling) | — | — | 0.7867 | 0.7867 | 0.7867 |
| open alphabet | all ops | 55,168 / 55,168 | 0.7867 | 0.7867 | 0.7867 |
| cjk-v11-r3 (published) | 5,000 | 17,799 / 55,168 = **32.3 %** | 0.8415 | 0.2538 | **0.5751** |
| deberta-ko (published grammar-ko) | 5,000 | 2,787 / 55,168 = **5.05 %** | 0.7700 | 0.0364 | **0.1532** |

Gold-edit shapes (whitespace eojeol serving tokens): replace_token 24,071;
replace_multi_token 12,397; delete 11,061; insert_medial 8,186;
insert_in_token 3,602; insert_initial 947.

Expressibility of replace regions: cjk-v11-r3 6,078/24,162 (real-word
4,720/14,560; non-word 1,358/9,602); deberta-ko 2,082/24,162 (real-word
1,854/14,560; non-word 228/9,602). grammar-ko's alphabet is `$KEEP` + 4,999
single-token `$REPLACE` labels only — no `$DELETE`, `$APPEND`, `$MERGE` —
so every deletion (6,132), insertion (10,415 medial + 820 initial) and
multi-token rewrite (13,639) is inexpressible, and its 4,999 REPLACE values
are corruption-pack words (`있다.`, `한다.`, `했다.` …) rather than
real-learner targets. cjk-v11-r3 has `$DELETE` (all 6,132 deletions) and a
few hundred APPEND/MERGE labels, but only 32 % of the gold edits are
expressible.

### 4.3 UA-GEC (uk, official m2scorer, 2,862 M2 lines, 5,745 gold edits)

Gold-edit shapes (M2 token spans, both annotators): replace_1to1 3,360;
insert_medial 1,360; delete 513; split_or_multi_insert 157; merge 141;
replace_m_to_n 118; insert_initial 68; reorder 28.

| | labels | expressible edits | oracle P | oracle R | oracle F0.5 |
|---|---|---|---|---|---|
| measured grammar-uk | — | — | 0.0741 | 0.0030 | **0.0130** |
| open alphabet | all ops | 5,745 / 5,745 | 0.9997 | 0.9997 | 0.9997 |
| deberta-uk (published) | 5,000 | 298 / 5,745 = **5.2 %** | 1.0000 | 0.0722 | **0.2801** |
| candidate vocab (mix, top 5000) | 5,000 | 4,034 / 5,745 = 70.2 % | 1.0000 | 0.7580 | **0.9400** |
| candidate vocab (mix, top 8000) | 8,000 | 4,116 / 5,745 = 71.6 % | 1.0000 | 0.7699 | 0.9436 |
| candidate vocab (UA-GEC only, top 5000) | 5,000 | 4,040 / 5,745 = 70.3 % | 0.9994 | 0.7624 | 0.9409 |

Oracle rows are the best of the two annotators (m2scorer's per-sentence
annotator selection; open oracle = 0.9997). Published grammar-uk expresses
only 139 + 159 `$REPLACE` 1:1 edits (target word among its 4,999
corruption-pack replacements); all 2,462 other edits are inexpressible.
That the candidate vocabulary (top-5,000 labels of the 54,823-row
corruption pack + 14,496-row UA-GEC train mix) reaches 70.2 % expressible
and a closed-alphabet ceiling of 0.94 is the measured case for training
with real-learner rows: the remaining 30 % are rare one-off targets,
multi-token rewrites and 56/68 `insert_initial` edits (the decoder cannot
prepend with `$APPEND`).

## 5. License status

| corpus | role | license / terms | source | training status |
|---|---|---|---|---|
| NaCGEC test set | benchmark | not declared in the shared-task repository (`masr2000/NaCGEC`); sources registry: spdx null | NLPCC 2023 Shared Task 1 | evaluation only |
| NaCGEC training archive | candidate data | mixed: HSK / CTC2021 / MuCGEC / YACLC terms not stated in the archive; **CGED CC BY-NC-ND 4.0** (non-commercial, no derivatives); **Lang8 research-only** | tcci.ccf.org.cn `nacgec_training.zip` | **FLAGGED** for owner — cjk-v14/v15 already trained on it (0.0169 / 0.0125 on NaCGEC, neither adopted); no new training here |
| Kor-Lang8 | benchmark | **research or educational use only** (NAIST Lang-8 Learner Corpora, no redistribution; commercial use needs a lang-8.com licence); registry `research_only: true` | private `kotoshu/kor-lang8` (built with the official Standard_Korean_GEC recipe) | **FLAGGED** for owner — same decision the owner made for en-real (research-only publication); no new training here |
| UA-GEC | benchmark + candidate data | **CC BY 4.0** (attribution: UA-GEC: Grammatical Error Correction and Fluency Corpus for the Ukrainian Language, Grammarly) | `grammarly/ua-gec` gec-only train/test | **CLEARED** — train split used; 48 test-overlapping source sentences excluded, and the 1,706 `S # <doc_id>` document-heading blocks carry no edits (no rows) |

## 6. First measured candidate — `deberta-uk-real-mix`

Recipe (`factory/registry/deberta-uk-real-mix.yaml`, kotoshu/kotoshu PR
#487): microsoft/deberta-v3-base, same schedule as `deberta-uk` (rounds 1,
keep 0.3, enc 1e-5 / head 1e-4, bf16, 4 + 2 epochs), on 69,319 rows = the
54,823-row corruption pack + 14,496 UA-GEC train rows (27,410 edits:
REPLACE 16,580, APPEND 4,584, DELETE 4,819, MERGE 752, TRANSFORM 675;
1.89 edits/sentence, `$DELETE` share 0.176, label-density gate PASS),
built by `scripts/build_uagec_gector.py` (rebuilt from the cached M2 to
the same sha256) with the fixed extractor and an exact-restore gate (0 of
14,496 fail; the published extractor + decoder restored 90.5 %). Label
vocabulary: top 5,000 (4,922 REPLACE, 1 DELETE, 39 APPEND, 35 MERGE, 2
TRANSFORM). Training job `train-deberta-uk-real-mix`
6b348f1ad7c8c7969f52194e (completed 44.8 min, a10g-large; stage train
loss 0.478 / 0.857); packaging job `package-deberta-uk-real-mix`
6b349b86d7c8c7969f52308c (parity PASS); artifact
`kotoshu/gec-artifacts/deberta-uk-real-mix/`.

Measured on the frozen test sets (ROUNDS=4; the published column is the
recorded decode unless noted):

| evaluation | published artifact | candidate |
|---|---|---|
| UA-GEC, official m2scorer, MC 0.5 | P 0.0741 / R 0.0030 / F0.5 **0.0130** | P 0.4811 / R 0.4485 / F0.5 **0.4742** |
| UA-GEC, MC 0.5, published decoder snapshot | 0.0130 | still running (6b349e68d7c8c7969f52381f) |
| UA-GEC, MC 0.0 | P 0.0278 / R 0.0030 / F0.5 0.0105 | P 0.4091 / R 0.4797 / F0.5 0.4215 |
| uk held-out corruption gate (gold_score), MC 0.5 | P 0.9835 / R 0.2621 / F0.5 0.6343 | P 1.0000 / R 0.0117 / F0.5 0.0559 |
| uk held-out corruption gate (gold_score), MC 0.0 (the threshold in `deberta-uk/serving.json`) | P 0.9551 / R 0.3895 / F0.5 **0.7401** | P 0.9571 / R 0.3104 / F0.5 0.6756 |

The MC 0.0 row for the published artifact was also decoded through this
lane's fixed-lib snapshot (job 6b34a91662d8b2d468ceb885) and reproduces the
gate point in `deberta-uk/calibration.json` exactly (0.7401, decoded
sha256 `f81ea188…`), which validates the evaluation path.

Verdict: **not adopted**. The candidate lifts UA-GEC F0.5 36x at the
recorded decode (40x at MC 0.0) but regresses the existing uk held-out
corruption gate at both the default threshold and the threshold the
published artifact ships (0.0); its best measured gate point is MC 0.0 at
0.6756 against 0.7401 for `deberta-uk`. `deberta-uk` stays the serving uk
model.

Diagnosis (measured; numbers in `eval/reports/real-learner-gaps.json`):

- Vocabulary coverage explains only a small part: in the `gold_score`
  frame 1,111 of the 1,366 gate edits are 1:1 token replacements, and the
  candidate vocabulary carries the exact `$REPLACE` label for 505 of them
  against 527 for the published vocabulary (the other 255 edits are
  multi-token rewrites). The top-5,000 truncation differs (1,165 of the
  published 4,999 REPLACE labels fall out of the mix's top 5,000; the
  candidate adds 77 operation labels and 1,088 REPLACE labels), and the
  training script maps any out-of-vocab label to `$KEEP` in both runs
  (52.5 % of the base-pack edits vs 50.3 %).
- The dominant loss is calibration and recall on corruption-pack inputs:
  at MC 0.0 the candidate fixes 424 gate lines against 532 for published
  (84 % of its 505 covered 1:1 targets vs ~100 % for published); at MC
  0.5 it fixes 16 against 358. The candidate's classifier is diffuse: on
  a 150-row random sample of corruption-pack rows whose gold `$REPLACE`
  label is in the candidate vocabulary it fixes 2.7 % at MC 0.5 and
  58.0 % at MC 0.0 (P 0.978), against 96.7 % at both thresholds for
  published (P 0.993 at MC 0.5, P 0.986 at MC 0.0). Example: on `сказяв`
  -> `сказав` the published model puts 0.975 on `$REPLACE_сказав`; the
  candidate's top label is `$REPLACE_каже` (0.28) with `$REPLACE_сказав`
  at 0.043, below the 0.5 floor.
- The alphabet is not the blocker in this lane: with the mix vocabulary
  UA-GEC's expressible gold edits rise from 5.2 % to 70.2 % and the
  closed-alphabet ceiling from 0.2801 to 0.9400.

Next steps (not done in this lane): keep the corruption-pack label set in
the mix vocabulary (union or top-8,000, so the 1,165 dropped REPLACE
labels are not trained as `$KEEP`), rebalance base vs real rows, and
re-calibrate the artifact on `uk_heldout_eval_sources.txt` before any
adoption; a separate real-learner artifact (or an accept head) is the
alternative if one classifier cannot serve both distributions at one
threshold. For zh/ko the alphabet ceilings stand (0.8271 NaCGEC cjk-v11;
0.5751 Kor-Lang8 cjk-v11), and Lang-8-derived or NC-ND data needs the
owner's decision before any training.
