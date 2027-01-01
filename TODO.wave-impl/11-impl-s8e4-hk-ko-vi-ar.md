# Plan S8-E4: extend the wave-2 program to zh-Hant-HK, ko, vi, ar

## Status

benches-freezing (2026-09-27). vi and zh-Hant-HK are frozen WINS on
the current gem (vi nonword top-1 67.30 vs field 65.15; HK 77.00 vs
75.35, top-3 96.75 / top-5 98.40, realword only-nonzero at 2.5/3.5);
zh-Hans-CN (76.10 vs 75.45) and zh-Hant-TW (81.70 vs 81.45) re-froze
as wins on their exact variant-pure lists; ja re-froze at 73.90 vs
72.30 now provably kelly-indexed on both lanes. ko/ar benches and the
en/de/es/it/ru/nl/pt re-freezes (stale under gem#233 fold-scoping) run
in parallel on Modal; reportless preemption casualties re-spawn at
drain.

## Interscript integration (2026-09-28)

P0 LANDED (gem #238, merged): vowelless-script normalization — Arabic
haraqat (U+064B-065F/U+0670) and Hebrew niqqud strip at the Generator
ingress and in the fold via Suggestions::VOWELLESS_MARKS; suggest()
previously returned [] for correctly-vocalized input. Gates: 2,630
conformance vectors 0 failures (the corpus caught a literal-whitespace
regex bug mid-development), vocalized typos now produce identical
slates to unvocalized twins. Roadmap adopted from interscript's ranked
proposal, our gates: P1 homograph disambiguation via sentence
diacritization (95MB int4 tier / REST endpoint; gate = labeled
homograph-context set, measured suggestion-ranker gain); P2
vowel-error detection (typed-vs-predicted; gate = precision on seeded
errors); P3 phonemic/G2P keys — including the romanization-key channel
prototyped live against interscript's maps (29,382 ar words indexed in
10.5s via alalc-ara-Arab-Latn-1997 + fold normalization; mrhb ->
مرحبا; 200/200 retrieval). Bench splits carry no vocalized typos, so
the in-flight wave is unaffected by #238.

Two engine fixes landed en route (both gem PRs, CI green):
- gem#235 — vi left FOLD_SCORING_LANGUAGES (set is now de sv): the
  dấu fold merged tone-distinct candidates into frequency-decided
  ties (lăng/làng → lang) and gave toneless words false 0-distances
  (kwán → kwan); a 2,000-pair lane-diff probe classified 183 field-only
  top-1 losses (adjacent-sub 72, far-sub 58, transposition 48) with the
  tone classes near-absent. Vi 59.15 → 67.30 on the one-line change.
- gem#236 — variant-pure frequency resolution: the bundle used to
  carry the script-folded code (zh-Hant-HK → zh-Hant), so the suggest
  strategy indexed the zh-Hant kelly list and HK anchors never entered
  the slate (62/62 probed field-only losses had the target absent
  entirely; slates were per-segment tail fragments with duplicates).
  The bundle now carries the requested code, resolve prefers the exact
  kelly list, and the provider cascade is exact → script-fold → base
  (a missing HK list falls to zh-Hant, never script-mixed zh). HK
  59.40 → 77.00; zh-Hans-CN and zh-Hant-TW re-froze on their own lists
  instead of folded fallbacks. ja/it/ru/de cache symlinks into the
  purged /tmp/fleet-freq were repaired from kelly main (de matched the
  recorded checksum byte-for-byte; ja/it/ru differ — the fleet-retrain
  variants are lost, mismatch disclosed in cache metadata).

Field-lane context for the vi verdict (arXiv 2021-2025 sweep):
Leading Vietnamese VSC results are sentence-level contextual/neural (VSEC
BPE-Transformer 86.8/81.5; BERT+Transformer 86.24 BLEU; LLM post-OCR
AAAI 2025) — no lexicon-level technique selects tone without context,
so raw mechanical ranking is the correct suggest-tier play and tone
ambiguity stays S2/S3 context-tier territory.

prep-complete (2026-09-24). All four languages have frozen splits
(2,000 nonword + 200 realword, per-class tags) and frequency lists
(kelly#8 merged: ko 26,795 / vi 10,387 / zh-Hant-HK 65,121 entries);
the jyutping table (29,936 chars from Unihan kCantonese, 100% top-10k
wordlist char coverage) is committed confusion evidence. Field dicts:
ar/ko/vi staged in the dictionaries repo; HK's kotoshu lane resolves
through the script-base fold to zh-Hant, and its field lane reads 0.0
like the other CJK (no zh hunspell exists upstream) — disclosed.
Benches queued serially behind fr/nl/pl/pt.

Generator fixes landed en route (frozen splits keep their files): the
ime-confusion class had been dead since S1 (char/syllable map
inversion); far-sub and adjacent-sub fallbacks injected Latin letters
into non-Latin scripts; diacritic-omit misfired on NFD hangul jamo;
real-word pairs are now generated constructively from the confusion
tables (the rejection sampler collapsed to single digits) with vi on
tone-stripped skeleton groups.

## What already exists (verified 2026-09-24)

- **S1 layout grids**: `Vietnamese-QWERTY`, `Arabic-101`,
  `Dubeolsik` (ko), `Jyutping` + `Cangjie` + `Sucheng` (HK IMEs),
  `Pinyin` — all present in the generator's grid set.
- **Field dictionaries** (kotoshu/dictionaries, staged codes):
  `ar` 465,928 entries; `ko` 101,598; `vi` 6,631.
  **No zh-Hant-HK.**
- **Frequency lists** (frequency-list-kelly): `ar` ✓ (kelly#7 blend,
  Kelly head + wordfreq tail). **No ko, vi, zh-Hant-HK.**
- **Models**: all four already ship (ar/ko/vi fleet retrains;
  zh-Hant-HK round #37) — nothing to build.
- **Harness**: `benchmark_suggesters.py --split2` is language-generic
  (hunspell / symspell / kotoshu lanes); `KOTOSHU_BENCH_TIMEOUT`
  env-overridable for the slow kotoshu lane; wordfreq covers ko/vi/ar.
- **IME-confusion machinery**: the generator's `ime-confusion` class is
  table-driven (char → syllable → homophones); a jyutping table drops
  in unchanged.

## Per-language gaps

| lang | split wordlist | frequency list | field dict | typo/IME classes |
|------|----------------|----------------|------------|------------------|
| zh-Hant-HK | new list | **NEW** (zh-Hant head + s2hk vocabulary anchors, wordfreq tail) | **NEW** (zh-Hant dic s2hk-converted; derivation disclosed) | Jyutping homophones (Unihan `kCantonese` — same class machinery); Cangjie/Sucheng layout classes |
| ko | new list | **NEW** (wordfreq ko) | ✓ staged (101,598) | Dubeolsik layout + jamo-composition class (NEW); eojeol unit |
| vi | new list | **NEW** (wordfreq vi) | ✓ staged (6,631) | Vietnamese-QWERTY layout + tone-mark class (NEW: dấu placement/movement) |
| ar | ✓ | ✓ | ✓ staged (465,928) | Arabic-101 layout + hamza/taa-marbuta class (NEW: أ إ آ ا، ة/ه، ى/ي) |

## Deliverables

1. **Confusion/IME tables** (same pattern as `build_confusion_tables.py`):
   jyutping homophones from Unihan `kCantonese` (license-permissive;
   coverage measured and reported before the split freeze); vi
   tone-mark placement rules; ar hamza/taa-marbuta sets; ko dubeolsik
   jamo pairs.
2. **kelly PR**: `ko.json`, `vi.json`, `zh-Hant-HK.json` + manifest
   regen (house blend shape: quality head verbatim, wordfreq tail
   appended — never interleaved; the ja junk-interleave incident is the
   standing counter-example).
3. **dictionaries PR**: `zh-Hant-HK` entry (derived, disclosed); the
   staged-codes rule says edit the dictionaries repo, not the gem list.
4. **Generator extension**: the four languages + new classes; frozen
   splits ≥2,000 nonword + ≥200 realword each, per-class tags.
5. **Serial bench runs** → frozen reports (`suggest-benchmark-{lang}-wave2.json`)
   → verdict table extension.
6. **TODO.wave-impl/2 + master-graph** status updates.

## Gates (G-S8 shape, per language)

- ≥2,000 nonword + ≥200 realword frozen pairs, class distribution
  recorded, splits reproducible corpus-free from the same generator.
- kotoshu ≥ every field lane on nonword and realword; for HK the
  hunspell lane is the disclosed s2hk-derived dictionary (or skipped,
  with the gap stated) — the SymSpell lane and kotoshu remain the core
  comparison.
- Every claim traces to a committed frozen report before the website
  announcement consumes it.

## Honesty notes (recorded, not hidden)

- **ko**: word-level (eojeol) bench underrepresents agglutinative
  spelling reality; the morpheme/subword gate stays the models-side arc
  (round #37's audit verdict stands).
- **vi**: the staged field dictionary is small (6,631) — the hunspell
  lane is weak by construction; the primary comparison is kotoshu vs
  the SymSpell lane.
- **zh-Hant-HK**: the Jyutping IME class is the dominant phone-typing
  path; Cangjie/Sucheng have layouts but no confusion tables — those
  languages' IME users are covered by layout-substitution classes only.
- **ar**: RTL text — the generator's classes operate on string indices
  and are direction-agnostic (verify once in the first generated batch).

## Risks

- ko frequency lists from wordfreq subtitles registers skew
  colloquial; the same caveat as ja (documented, not blocking).
- Unihan kCantonese coverage gaps for rarer chars — measure before the
  freeze; uncovered chars fall back to layout/far-sub classes.
- Bench cost: the kotoshu lane runs 2–6 h/language on this machine
  (ru: ~6 h); four new languages ≈ a day of serial wall time.
