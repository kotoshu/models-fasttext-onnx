# Plan S2: constrained seq2seq corrector — the cloze successor

## Status

researched and scoped (2026-09-22). The C2 ladder died because pseudo-likelihood on clean text never teaches correction. The field's answer: small encoder-decoders trained directly on (typo, correction) pairs — Low-Latency Spell Correction for Japanese Music Search (arXiv 2026, BART 3+3 layers, low latency); the leading GEC shape (Qorib et al.: T5/GECToR-class minimal-edit systems; BEA-2019 combined F0.5 73.08); and the precision pattern N-best T5 + ASR-correction-with-LLMs (arXiv:2509.15095): CONSTRAIN the decoder's output space to the candidate slate. A constrained corrector cannot hallucinate — the over-correction failure that plagues LLM GEC (Fang et al. arXiv:2303.14342; Lin 2024; edit-level majority voting arXiv 2026) is structurally impossible.

## Problem

The real-word class (where we trail Hunspell on es/fr) needs a neural ranker that sees the whole word AND the correction relation, trained on actual error pairs, that never invents out-of-slate answers.

## What

1. Data: plan S1 synthetic pairs + frozen human splits (en 5000, es/fr/pt/ru, de) + LLM-distilled hard negatives (plan S5).
2. Model: compact encoder-decoder (BART-class, 3+3 layers, ~40-60M params), input = (typo, slate) serialized, output = the slate index / corrected word. Constrained decode = slate-classification head rather than free generation (stronger than beam-constrained, trivially ONNX).
3. Train on Modal A10G; export ONNX IR-10 int8 (plan S6); integrate as a SymSpellStrategy-slate reranker in the composite.
4. Gate: the frozen C1 harness, per language. FP budget: zero out-of-slate output by construction; measure slate-rerank top-1 lift.
5. Compare against S3 (they are complementary: S2 = word-relation modeling, S3 = context modeling).

## Consumers

The real-word class; es/fr top-1; the kotoshu-rs engine parity roadmap.

## S2b: Levenshtein-Transformer edit decoder — design record (kotoshu/kotoshu#436, 2026-12-28)

### Decision asked

Whether the decoder shape for a supervised corrector is the shipped GECToR
tagger (one-shot per-token labels, re-encoded every decode round) or a
parallel edit decoder (Levenshtein-Transformer style: deletion head +
slot-based insertion head, 1-3 refinement rounds).

### Evidence

- Levenshtein Transformer (Gu, Wang, Zhao, NeurIPS 2019) with knowledge
  distillation: 1-3 refinement iterations, ~40-60% latency reduction over
  autoregressive decoding.
- FELIX (Mallinson et al., ACL 2020): tagger + pointer-based insertion.
- EDITOR (Reid & Zhong, 2021): edit-weighted dynamic programming.
- 2025 parallel-decoding survey (arXiv:2508.08712): 1.8-32x speedups for
  edit/parallel paradigms vs autoregressive.
- Our tagger decodes with ROUNDS=4 full encoder passes over the re-edited
  sentence; a LevT-style head replaces the repeated full encodes with one
  encode and cheap refine passes.

### Shape (scoped)

- Encoder: the shipped tagger's encoder family and tokenizer
  (roberta-base / deberta-v3-base / mdeberta-v3-base per language). Word
  states = mean of the word's subword states (fast tokenizer word_ids).
- Heads, one pass per round over word states h_1..h_T:
  - deletion: 1 logit per source word (sigmoid, threshold 0.5)
  - insertion gate: 1 logit per slot s in 0..T (slot 0 = before word 1,
    slot i = after word i-1), anchored on h_{i-1}; a learnable start
    vector for slot 0
  - insertion token: softmax over the insertion vocabulary (top-K words
    seen as oracle insertions, K default 2000, 0 reserved for OOV)
  - confusion slate: when a slot's word is a real-word candidate the
    insertion distribution is masked to the slate — out-of-slate output
    is impossible by construction
- Refinement: hypothesis <- apply(predict(hypothesis)); re-encode;
  R in {1, 2, 3}. Training is imitation: per round, the oracle comes from
  a Levenshtein alignment of the current hypothesis to the clean target
  (substitution = delete + insert; one insertion per slot per round;
  the remaining edits are the next round's oracle). Classic dual-policy
  (self-rollout) learning is left out of the prototype.
- Data: the gector jsonl the tagger trains on (`labels_to_tgt` reconstructs
  the target words from GECToR labels: KEEP/DELETE/REPLACE/APPEND/MERGE and
  the CASE transforms; VERB transforms are kept verbatim by the prototype);
  the teacher corpus of #425 and the shipped tagger's edit distribution can
  be mixed in for distillation.

### Prototype

`scripts/train_levt_hf.py`: trains the model above on an en gector slice,
reports held-out token-level P/R/F0.5 (gold_score edit metric) and
per-round decode latency. Smoke numbers are recorded on #436.

### Adoption gate

Adopt only on a frozen-gate win against the tagger on the same slice and
encoder: F0.5 >= tagger and latency per round <= the tagger's 4-round
decode. The prototype is not adopted until that gate clears.


### Results (2026-12-28)

Same slice, same encoder — en gector slice 30,000 train / 800 held-out rows,
distilroberta-base.

| | LevT prototype | GECToR tagger |
|---|---|---|
| P | 0.8941 | 0.698 |
| R | 0.4083 | 0.5084 |
| F0.5 | 0.7222 | 0.6496 |
| train epochs | 1 | 6 (4 s1 + 2 s2) |
| train wall | 301 s | 718 s |
| latency batched (800) | 2.13 ms/sent | 3.79 ms/sent |
| latency batch-1 | 8.77 ms/sent | 4.77 ms/sent |

- Prototype smoke: 30,000 train rows, 1 epoch, batch 32, lr 5e-5, 2 decode
  rounds, insertion vocab 2,000.
- Tagger: standard recipe (4ep s1 + 2ep s2, batch 16, enc 1e-5 / head 1e-4,
  5,000 labels), argmax decode up to 4 rounds (`scripts/eval_tagger_compare.py`).
- Gate: F0.5 cleared (0.722 >= 0.650); latency at batch-1 NOT cleared
  (8.77 vs 4.77 ms/sent — the prototype runs a fixed 2 rounds with no early
  stop and its word pooling is a Python loop); batched it is cleared
  (2.13 vs 3.79 ms/sent).
- Verdict: not adopted; next: early stop + cheaper pooling, then a
  compute-matched retrain.
