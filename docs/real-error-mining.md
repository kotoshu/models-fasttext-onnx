# Real-error corpus mining from public edit histories (R1, #458)

Status: mining + build complete (2026-12-30); the scaled candidate
`deberta-en-real-scaled` trained and measured on 2027-01-02 (official
CoNLL-14 M² gate 0.5828; best calibrated 0.5892 at MIN_CONFIDENCE 0.7) —
not adopted. Every number below is reproduced in
`eval/reports/real-error-mining.en.json`; every artifact is archived in
the private `kotoshu/kotoshu-code` dataset under `realmining/`
(`record.json` carries the sha256 of each file).

## Why

The English grammar mix is synthetic corruptions plus the gated learner
corpora. Public revision histories carry **real** (before, after) edits
at scale — typo fixes, copyedits, punctuation and agreement repairs that
synthetic generators do not produce. This pipeline mines clean
sentence-level single-edit pairs from two public sources, filters them
against CoNLL-14 and the frozen real-word eval, converts them to GECToR
rows with the canonical `gector_prep.py`, and mixes them into the
`deberta-en-real-mined` candidate lane.

## Sources, licences, sampling

| Source | Licence | Sampling |
|---|---|---|
| GitHub Typo Corpus v1.0.0 (Hagiwara & Mita, LREC 2020) | Repository licence MIT; individual texts follow their source repositories' terms (`fetch_corpus.py` wording). sha256 `98219d27…` (same pinned file as the real-word eval) | Census of all 203,270 commits / 353,055 edits in v1.0.0 |
| English Wikipedia revision diffs via the MediaWiki API | CC BY-SA 4.0 (attribution and share-alike apply to derived text) | Census of all main-namespace non-bot edits in the fixed UTC window 2026-12-26T00:00:00Z → 2026-12-28T00:00:00Z (163,580 revisions in 328 API pages) |

Both derived-text corpora stay in the private `kotoshu/kotoshu-code`
dataset (`realmining/`), not in a public repo; the mined pairs carry
per-pair provenance (repo+commit+path for GitHub; title+revid+oldid+URL+
editor+comment for Wikipedia).

### GitHub Typo Corpus rules (`mine-github`)

Kept an edit when `src.lang = tgt.lang = "eng"`, the corpus's own
`is_typo` flag is true, both sides tokenize to the same count in 4..90
whitespace tokens, exactly **one** token differs, the changed tokens
carry alphabetic cores (or share the same core — case/punctuation fixes),
contain no digits, the line has no code characters, and >= 85% of its
tokens are prose-like. Deduplicated by `(before, after)`.

- 353,055 edits → 339,430 English → **34,557 unique pairs**
  (11,048 duplicates removed).
- Largest rejection classes: `not_typo_flag` 84,374; `non_eng` 13,625;
  `code_chars` 119,439; `token_count_diff` 33,206; `too_short` 33,654;
  `not_single_token` 17,983; `nonword_token` 3,776; `low_prose_ratio`
  833; `numeric_token` 515; `too_long` 45.

### Wikipedia rules (`mine-wikipedia`)

Candidates are edits whose summary matches the copyedit vocabulary
(typo, spelling, misspell\*, grammar, copyedit/copy-edit/ce,
punctuation, wording, word choice); bot users and MOS-style-only
summaries without a strong term are dropped (7,975 candidates). The
wikitext of `revid` and its direct parent `old_revid` is fetched in
batches of 50 revision ids (296 content requests) and line-diffed. Each
changed in-place line pair is validated independently:

- the changed characters must not fall inside links (`[[…]]`), templates
  (`{{…}}`), refs, comments, external links or URLs;
- the line must be prose (no tables, lists, headings, templates, code);
- after stripping wiki markup the two lines must differ by one localized
  token edit (<= 2 tokens, no digits) inside a single sentence;
- prose ratio >= 85%, no code characters/URLs, sentence 4..90 tokens,
  sentence-initial capital, curly→straight quote normalisation edits
  rejected as style-only.

The MediaWiki API rate-limits anonymous cloud-IP traffic (HTTP 429); the
client is serial, throttled (default 0.5 s between requests) with
Retry-After-aware backoff.

- 163,580 revisions → 7,975 candidates (7,957 compared; 18 suppressed
  revisions) → **2,849 unique pairs** from 2,238 edits (1,639 pairs from
  multi-line edits, 30 duplicates). 581 s wall (enumerate + fetch + parse).
- Largest rejection reasons: `non_prose_line` 11,624; `markup_change`
  5,019; `multi_edit` 3,009; `large_raw_change` 1,439; `block_replace`
  1,287; `line_delete` 1,108; `line_insert` 946; `quote_style_change`
  97; `mos_style_only` 67; `content_missing` 18.
- The manifest `realmining/manifest_wikipedia.json` records every
  candidate edit (title, pageid, revid, old_revid, timestamp, comment,
  user); `--candidates-file` replays the identical candidate set
  (verified byte-identical pair output) and revision ids are permanent,
  so the sample remains reproducible after the recentchanges window
  ages out.

## Contamination checks (`build`)

- **CoNLL-14 official sources** (`data/conll14_sources.txt`, 1,312
  lines): exact normalised match or token-set Jaccard >= 0.8 against
  either side → **0 overlaps** (maximum Jaccard observed 0.444 GitHub /
  0.400 Wikipedia).
- **Frozen real-word eval** (`eval/realword/en.json`: 12,648 pairs +
  18,451 context sentences; `en.clean.jsonl`: 105,710 FP-probe
  sentences). Two tiers are built and archived:

| Overlap (unique pairs, before dedup) | GitHub (34,557) | Wikipedia (2,849) |
|---|---|---|
| en.json context sentence | 5,468 | 0 |
| en.json (typo, correction) pair | 12,741 | 380 |
| en.clean.jsonl FP-probe sentence | 30,977 | 0 |

  `en.clean.jsonl` was extracted as the corrected side of *every*
  word-pair-passing edit in the GitHub Typo Corpus
  (`extract_realword_pairs.py`), so it structurally covers ~90% of the
  GitHub prose typo pairs. The **strict** build excludes the whole
  frozen real-word eval (en.json + en.clean.jsonl); the **enjson-only**
  build excludes only `en.json` (pairs + contexts). The strict build is
  the candidate (`deberta-en-real-mined`); both artifacts are archived.

- **Contradictory reverts**: edit histories also contain the opposite
  edit (a→b on one revision, b→a later). After filtering, pairs whose
  reverse also exists are dropped in both directions (36 records strict,
  80 enjson-only).

## Corpus stats

### Strict set (`realmining/mined_gector.jsonl`, candidate corpus)

37,406 input pairs → **6,004 GECToR rows** (GitHub 3,553 + Wikipedia
2,451); sha256 `3aa52a50…`.

| Edit class (edit pattern) | Rows | Share |
|---|---|---|
| punctuation_change | 1,988 | 33.1% |
| case_change | 1,877 | 31.3% |
| word_typo_nonword | 554 | 9.2% |
| merge | 379 | 6.3% |
| word_choice_realword (both sides in 100k vocab) | 351 | 5.8% |
| deletion | 264 | 4.4% |
| multi_token_replace | 254 | 4.2% |
| insertion | 178 | 3.0% |
| other_substitution | 159 | 2.6% |

GECToR labels: REPLACE 3,818 · TRANSFORM 1,365
(`$TRANSFORM_CASE_CAPITALIZE` 1,089, `$TRANSFORM_CASE_LOWER` 275,
`$TRANSFORM_VERB_ING` 1) · DELETE 767 · MERGE 379 · APPEND 178.

**Label-density gate** (`factory/run.py::_label_density_gate`):
**PASS** — 6,004 rows, 1.08 edits/sentence (<= 5.0), DELETE share 0.118
(<= 0.30).

The strict GitHub remainder is dominated by case/punctuation edits and
long/code tokens because the prose word-typo pairs were absorbed by the
real-word FP probe; Wikipedia contributes the diverse real copyedit
classes (merge, delete, insert, word choice, multi-token).

### enjson-only set (`realmining/mined_enjson_only_gector.jsonl`)

37,406 input pairs → **24,145 GECToR rows** (GitHub 21,694 + Wikipedia
2,451); sha256 `4650f852…`; gate **PASS** (1.02 edits/sentence, DELETE
share 0.031). Classes: word_typo_nonword 18,673 · punctuation_change
2,001 · case_change 1,885 · merge 379 · deletion 264 ·
multi_token_replace 254 · insertion 178 · other_substitution 159 ·
word_choice_realword 351 · other 1.

## Candidate lane: `deberta-en-real-mined`

`kotoshu/kotoshu` PR #465 adds `factory/registry/deberta-en-real-mined.yaml`
(recipe fields identical to `deberta-en-real-mix`; only lang and
checkpoint paths differ). The mixture is deterministic concatenation:

- base: `deberta-en-real-wi` — 2,789,001 rows (real-mix 2,754,934 +
  W&I+LOCNESS learner 34,067), sha256 `8cd924f8…`
- mined (strict): 6,004 rows, sha256 `3aa52a50…`
- `deberta-en-real-mined_gector.jsonl`: **2,795,005 rows**, sha256
  `fa768477451acb6ec931a3bbcb51aec51456661739089f230cee11e613a0d345`;
  label-density gate **PASS** (1.14 edits/sentence, DELETE share 0.219)

Training job: `6b3405e1d7c8c7969f50f3ad` (`train-deberta-en-real-mined`,
h200, 24 h cap, `train_gector_hf.py --data
/d2/deberta-en-real-mined_gector.jsonl --base-model
microsoft/deberta-v3-base --rounds 1 --keep 0.3 --enc-lr 1e-5
--head-lr 1e-4 --grad-clip 1.0 --bf16 --ckpt-vol
/ckvol/gec/deberta-en-real-mined`). The staged training data is archived
in the bucket as
`hf://buckets/rhtse/jobs-artifacts/deberta-en-real-mineddata-51393bdb`;
checkpoints/export go to `/ckvol/gec/deberta-en-real-mined`. Packaging
and the official CoNLL-14 M² gate are left to the coordinator's
package/eval stages.

## Reproduce

Mining job (HF Jobs, cpu-performance, 12 min):

```
hf jobs run -d --timeout 24h --flavor cpu-performance -s HF_TOKEN \
  -e GEC_DATA_ROOT=/ -e KOTOSHU_RECORD=1 \
  -v scripts:/app:ro -v <inputs>:/in:ro -v <kotoshu scripts+factory>:/kotoshu:ro \
  --name realmining-en python:3.12 bash -c \
  "pip install -q huggingface_hub && python /app/mine_real_errors_job.py"
```

Inputs: `github-typo-corpus.v1.0.0.jsonl.gz` (sha256 pinned in the
script), `conll14_sources.txt`, `en.realword.json`, `en.clean.jsonl`,
`fasttext.en.vocab.json`, and the kotoshu repo's `scripts/gector_prep.py`
+ `factory/run.py` (origin/main).

Local replay and build (deterministic; verified against the job outputs
byte-for-byte):

```
python3 scripts/mine_real_errors.py selftest
python3 scripts/mine_real_errors.py build \
  --pairs pairs_github.jsonl pairs_wikipedia.jsonl \
  --conll14 conll14_sources.txt --realword en.realword.json \
  --realword-clean en.clean.jsonl --vocab fasttext.en.vocab.json \
  --kotoshu-scripts <kotoshu>/scripts --kotoshu-factory <kotoshu>/factory \
  --out-gector mined_gector.jsonl --out-pairs mined_pairs.jsonl --stats stats.json
python3 scripts/mine_real_errors.py assemble \
  --base-gector deberta-en-real-wi_gector.jsonl \
  --mined-gector mined_gector.jsonl --out deberta-en-real-mined_gector.jsonl \
  --kotoshu-factory <kotoshu>/factory
```

## Scaled strict corpus (#514, 2027-01-01)

The R1 strict set was 6,004 rows (one 36 h Wikipedia window + the GitHub
Typo Corpus). The scaled run mines **53,662 strict GECToR rows** from 40
Wikipedia revision-diff windows plus the GitHub Typo Corpus, archived in
the private `kotoshu/kotoshu-code` repository under `realmining/scaled/`
(PR #1, rev `4414cab`) and registered in `kotoshu/sources` as
`realmining-en-scaled` (collection pin `b3de778e0c94…`, 85 files).

### Windows and enumeration

- 30 daily windows of `list=recentchanges` from `2026-12-03T00:00Z` to
  `2027-01-01T12:00Z` (the API's 30-day retention covers exactly this
  span; the R1 window 2026-12-26/28 is one of them, re-mined under the
  same seed).
- 10 daily windows of `list=allrevisions` (`--enumerator allrevisions`,
  new in this change) from `2026-10-24` to `2026-11-06`, outside the
  recent-changes retention. `allrevisions` returns the same
  main-namespace revisions and is filtered by the same candidate rules
  (`rvprop=ids|timestamp|user|comment|flags`; page creations have no
  parent and drop as `no_parent`; bot users and non-copyedit summaries
  are filtered identically). 12.5 min per window on `cpu-performance`.
- 3,134,950 revisions seen → 141,282 candidates → 58,376 Wikipedia pairs
  (30 recentchanges windows 45,975; 10 allrevisions windows 12,401).
- GitHub Typo Corpus v1.0.0 reproduced: 353,055 edits → 34,557 unique
  pairs (same count as R1).

### Build

92,933 pairs in → **53,662 kept** (GitHub 3,553 + Wikipedia 50,109) →
**53,662 GECToR rows**; `mined_gector.jsonl` sha256
`eb3d9115405f56cc0ebabac99b9c2d668805bc7b2ba22ae91fa5e0ef560e2e5e`,
`mined_pairs.jsonl` sha256
`d1babfaf76e299ab3607022584a3e9e9ff7a5c22020fbd6e3a21e9b74e3d269b`.

| contamination filter | removed |
|---|---:|
| CoNLL-14 exact | 0 |
| CoNLL-14 near (Jaccard ≥ 0.8) | 0 |
| real-word eval contexts (`en.json`) | 5,468 (GitHub) |
| real-word eval pairs (`en.json`) | 20,496 |
| real-word FP-probe sentences (`en.clean.jsonl`) | 30,977 (GitHub) |
| duplicates `(before, after)` | 68 |
| contradictory reverts | 462 |

Label-density gate **PASS**: 53,662 rows, 1.126 edits/sentence, DELETE
share 0.192. GECToR labels: REPLACE 38,296 · DELETE 11,580 · MERGE 4,457
· APPEND 3,712 · TRANSFORM 2,387 (`$TRANSFORM_CASE_CAPITALIZE` 1,208,
`$TRANSFORM_CASE_LOWER` 1,166, `$TRANSFORM_VERB_ING` 13).

### Class mix against the learner-error taxonomy

| edit class | rows | share | source |
|---|---:|---:|---|
| word_typo_nonword | 16,099 | 30.0% | Wikipedia 16,031 + GitHub 68 |
| word_choice_realword | 6,372 | 11.9% | Wikipedia |
| punctuation_change | 6,303 | 11.7% | Wikipedia 4,562 + GitHub 1,741 |
| multi_token_replace | 5,418 | 10.1% | Wikipedia |
| deletion | 4,810 | 9.0% | Wikipedia |
| merge | 4,457 | 8.3% | Wikipedia |
| case_change | 3,933 | 7.3% | Wikipedia 2,189 + GitHub 1,744 |
| insertion | 3,798 | 7.1% | Wikipedia |
| other_substitution | 2,472 | 4.6% | Wikipedia |

CoNLL-14 gold error types (annotator 0, 2,391 edits) for comparison:
Wci 14.2% · ArtOrDet 13.8% · Mec 9.5% · Nn 9.0% · Prep 8.8% · Vt 5.6% ·
Vform 5.5% · SVA 4.4% · Pref 4.0% · Rloc- 3.9% · Trans 3.9% · Wform 3.2%
· Ssub 2.8% · Vm 2.0% · Pform 2.0% · others 4.0% · WOinc 0.9% · Npos
0.8% · Sfrag 0.5%.

The mined history is a surface-edit distribution: spelling/word choice
(`word_typo_nonword` + `word_choice_realword` + `other_substitution` =
46.5%, against Wci 14.2% of gold edits), mechanics (`punctuation_change`
+ `case_change` = 19.0%, against Mec 9.5%), and local deletion/insertion/
merge/multi-token edits (34.5%, against Rloc-/Um/Trans/Pref/Wform). It
carries **no** article/determiner, subject-verb agreement, preposition
or tense edits in quantity — those are the synthetic rule families of
`kotoshu/kotoshu` `factory/recipes/recipe-en.yaml` (`docs/synthetic-rule-pack.md`), so
the two corpora are complementary rather than substitutes.

### Reproduce

```
python3 scripts/mine_real_errors.py mine-wikipedia --enumerator allrevisions \
  --window-start <START> --window-end <END> --max-candidates 20000 \
  --out-pairs <w>.pairs.jsonl --stats <w>.stats.json --manifest <w>.manifest.json
python3 scripts/mine_real_errors.py build \
  --pairs pairs_github.jsonl <w>.pairs.jsonl ... \
  --source-stats stats_github.json stats_wikipedia_all.json \
  --conll14 conll14_sources.txt --realword en.realword.json \
  --realword-clean en.clean.jsonl --vocab fasttext.en.vocab.json \
  --kotoshu-scripts <kotoshu>/scripts --kotoshu-factory <kotoshu>/factory \
  --out-gector mined_gector.jsonl --out-pairs mined_pairs.jsonl --stats stats.json
```

Every window's candidate revision ids are archived
(`realmining/scaled/manifests/<window>.manifest.json.gz`) so the
candidate set replays permanently. The GitHub Typo Corpus input is the
same pinned file (`98219d27…`).

### Candidate status

The scaled candidate `deberta-en-real-scaled` (recipe identical to
`deberta-en-real-mined`: `microsoft/deberta-v3-base`, 1 round, keep 0.3,
bf16, h200; 2,842,663 rows) trained on 2027-01-02 (HF Jobs h200, 42,734 s;
`r1s2/final`) and was measured on the official CoNLL-14 M² gate
(MIN_CONFIDENCE 0.0, 4 decode rounds) and the calibration sweep
(MIN_CONFIDENCE 0.0–0.9):

| row | P | R | F0.5 |
|---|---:|---:|---:|
| gate, MIN_CONFIDENCE 0.0 | 0.6201 | 0.4700 | **0.5828** |
| calibrated, MIN_CONFIDENCE 0.7 (sweep best) | 0.6659 | 0.4035 | 0.5892 |
| incumbent `grammar-en` v0.6.0 (gate / calibrated 0.8) | 0.6630 / 0.9686 | 0.4570 / 0.4748 | 0.6082 / 0.6172 |

**Not adopted (measured null).** The scaled candidate is 2.54 pt below the
incumbent gate row, 2.80 pt below the incumbent calibrated row, 0.07 pt
below the `deberta-en-real-mix` gate baseline (0.5835) and 0.41 pt below the
R1 candidate `deberta-en-real-mined` (0.5869). Scaling the strict mined
corpus from 6,004 to 53,662 rows (0.21% → 1.89% of the training mixture) did
not move the official gate. The artifact and its gates remain as a working
record in `kotoshu/gec-artifacts/deberta-en-real-scaled` (`parity.json`
PASS; `calibration.json`; `serving.json` min_confidence 0.7); the published
`grammar-en` stays v0.6.0. The per-rule mixtures question of #514 was
measured on the synthetic rule families (`kotoshu/kotoshu`
`docs/synthetic-rule-pack.md`, 15 arms: rule packs match extra real data on
a 300k screening base and are a null on the full recipe, 0.5842 vs 0.5854).

## Limitations / next steps

- The mined corpus is 0.21% of the 2.795M-row mixture (1.89% in the scaled
  candidate); this lane tests whether real-edit breadth moves the official
  M² gate at that dose — neither dose moved it above the incumbent. The
  24,145-row enjson-only set is the higher-dose alternative if the
  real-word FP-probe overlap is judged acceptable for grammar training.
- Wikipedia yield is per-window: the 48 h window gave 2,849 pairs; more
  windows (or the page-history sampler) scale linearly. Each window is
  archived as a manifest of candidate revision ids.
- Single-direction reverts that were never reversed can still enter;
  contradictory a→b / b→a pairs are removed automatically.
- The scaled corpus (53,662 rows) is trained and measured (null, see
  Candidate status); Windows older than the recent-changes retention need
  `--enumerator allrevisions` (~12.5 min per day at the throttle).
- 18 candidates had suppressed revision contents and were skipped.
