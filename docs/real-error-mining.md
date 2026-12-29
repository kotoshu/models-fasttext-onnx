# Real-error corpus mining from public edit histories (R1, #458)

Status: mining + build complete (2026-12-30); the candidate training job
is running on HF Jobs; official CoNLL-14 M² packaging/eval is the
coordinator's next step. Every number below is reproduced in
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
  GitHub prose typo pairs. **Rule (default):** exclude the whole frozen
  real-word eval — a mined pair is dropped if either sentence matches an
  `en.json` context sentence, its `(typo, correction)` core pair is in
  `en.json`, or either sentence is in `en.clean.jsonl`. The **strict**
  build follows that rule and is the candidate (`deberta-en-real-mined`);
  the **enjson-only** build (excludes `en.json` pairs + contexts only)
  is recorded as an informational tier, not used for the candidate.
  Keeping the real-word FP probe uncontaminated outweighs the GitHub
  pair yield; the Wikipedia-mined pairs carry the strict corpus.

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

## Limitations / next steps

- The mined corpus is 6,004 of 2,795,005 rows = **0.21% of the mixture**;
  this lane tests whether real-edit breadth moves the official M² gate
  at that dose. A null (gate number flat within run-to-run noise) is the
  pre-registered expectation at 0.2%; if the M² result is flat, report
  it plainly as a null instead of attributing noise. The 24,145-row
  enjson-only set is the higher-dose informational alternative if the
  FP-probe overlap is later judged acceptable for grammar training.
- Wikipedia yield is per-window: the 48 h window gave 2,849 pairs; more
  windows (or the page-history sampler) scale linearly. Each window is
  archived as a manifest of candidate revision ids.
- Single-direction reverts that were never reversed can still enter;
  contradictory a→b / b→a pairs are removed automatically.
- 18 candidates had suppressed revision contents and were skipped.
