"""Map gold_score's gold edits (difflib opcodes between the source and
target atom sequences) onto the serving tokens the tagger edits.

Atom spaces (factory/gold_score.py `_norm`):
  char mode  atoms are characters of the space-stripped line (zh + ko lines
             that pass the 30% CJK/Hangul/kana test)
  word mode  atoms are whitespace tokens (the remaining lines)

Each gold edit chunk is mapped to the serving token(s) it touches.  A
chunk whose source span holds no serving token (characters the zh
segmenter dropped) is `no_token`.  Chunks sharing a token are merged
into one token region and the region's target text is rebuilt from the
opcodes (matched context + replaced/inserted atoms).  Gap insertions are
anchored on the token before them (APPEND semantics); an insertion
before the first token is anchored on token 0 (the decoder's $APPEND at
index 0 inserts AFTER token 0, so a prepend can only be a $REPLACE of
token 0 that re-emits it).
"""
import difflib


def gold_chunks(src_atoms, tgt_atoms):
    sm = difflib.SequenceMatcher(None, src_atoms, tgt_atoms, autojunk=False)
    out = []
    for tag, a, b, c, d in sm.get_opcodes():
        if tag != "equal":
            out.append({"tag": tag, "a": a, "b": b, "c": c, "d": d})
    return out


def token_spans_in_atoms(tokens, src_atoms, mode):
    """Atom span of each serving token in the source atom sequence."""
    if mode == "word":
        return [(i, i + 1) for i in range(len(tokens))]
    src = "".join(src_atoms)
    spans = []
    cur = 0
    for t in tokens:
        p = src.find(t, cur)
        if p < 0:
            spans.append(None)
            continue
        spans.append((p, p + len(t)))
        cur = p + len(t)
    return spans


def build_regions(tokens, src_atoms, tgt_atoms, chunks, mode, spans):
    n = len(tokens)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    def tokens_overlapping(a, b):
        return [i for i, sp in enumerate(spans)
                if sp is not None and sp[0] < b and sp[1] > a]

    def token_strictly_containing(a):
        for i, sp in enumerate(spans):
            if sp is not None and sp[0] < a < sp[1]:
                return i
        return None

    def gap_anchor(a):
        """Token preceding atom position a (None when a is before token 0)."""
        anchor = None
        for i, sp in enumerate(spans):
            if sp is not None and sp[1] <= a:
                anchor = i
        return anchor

    # ---- pass 1: map every chunk to token indices it locks together
    chunk_tokens = []
    chunk_anchor = []      # for insertions: anchor token index (or None)
    for ch in chunks:
        if ch["a"] < ch["b"]:
            toks = tokens_overlapping(ch["a"], ch["b"])
            chunk_tokens.append(toks)
            chunk_anchor.append(None)
            for t in toks[1:]:
                union(toks[0], t)
        else:
            toks = []
            if mode == "char":
                ti = token_strictly_containing(ch["a"])
                if ti is not None:
                    toks = [ti]
            if toks:
                chunk_tokens.append(toks)
                chunk_anchor.append(toks[0])
            else:
                if ch["a"] == 0:
                    anchor = 0 if n else None
                else:
                    anchor = gap_anchor(ch["a"])
                    if anchor is None and n:
                        anchor = 0
                chunk_tokens.append([])
                chunk_anchor.append(anchor)

    # ---- pass 2: group tokens into regions
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    group_of_token = {i: root for root, idxs in groups.items() for i in idxs}

    regions = {}

    def region_for(token_idx):
        root = group_of_token[token_idx]
        if root not in regions:
            members = sorted(groups[root])
            atom_spans = [spans[m] for m in members if spans[m] is not None]
            s0 = min(sp[0] for sp in atom_spans) if atom_spans else None
            s1 = max(sp[1] for sp in atom_spans) if atom_spans else None
            regions[root] = {"idxs": members, "root": root,
                             "start_atom": s0, "end_atom": s1,
                             "chunks": [], "inserted_after": [],
                             "kind": "token"}
        return regions[root]

    chunk_region = []
    drop_regions = []
    for ci, ch in enumerate(chunks):
        toks = chunk_tokens[ci]
        anchor = chunk_anchor[ci]
        if ch["a"] < ch["b"]:
            if toks:
                reg = region_for(toks[0])
                reg["chunks"].append(ci)
                chunk_region.append(reg)
            elif ch["tag"] == "delete":
                # chars never reached the model; its output lacks them already
                chunk_region.append(None)
            else:
                drop_regions.append({"tag": ch["tag"], "a": ch["a"], "b": ch["b"],
                                     "c": ch["c"], "d": ch["d"], "kind": "no_token"})
                chunk_region.append(drop_regions[-1])
        else:
            if anchor is None:
                drop_regions.append({"tag": "insert", "a": ch["a"], "b": ch["a"],
                                     "c": ch["c"], "d": ch["d"], "kind": "no_token"})
                chunk_region.append(drop_regions[-1])
                continue
            reg = region_for(anchor)
            # placement: inside the region's atom span -> walk places it;
            # beyond the region (dropped-char gap after its last token) ->
            # appended after the region target.
            if reg["end_atom"] is not None and ch["a"] <= reg["end_atom"]:
                reg["chunks"].append(ci)
            else:
                reg["inserted_after"].extend(tgt_atoms[ch["c"]:ch["d"]])
                reg["inserted_chunks"] = reg.get("inserted_chunks", []) + [ci]
            chunk_region.append(reg)

    # ---- pass 3: build target text per region
    out = []
    for root, reg in regions.items():
        S0, S1 = reg["start_atom"], reg["end_atom"]
        cidx = sorted(reg["chunks"], key=lambda k: (chunks[k]["a"], chunks[k]["b"]))
        target = []
        pos = S0 if S0 is not None else 0
        for k in cidx:
            ch = chunks[k]
            ca, cb = ch["a"], ch["b"]
            if S1 is not None and ca > pos:
                target.extend(src_atoms[pos:min(ca, S1)])
            target.extend(tgt_atoms[ch["c"]:ch["d"]])
            if cb > pos:
                pos = min(cb, S1) if S1 is not None else cb
        if S1 is not None and pos < S1:
            target.extend(src_atoms[pos:S1])
        target = target + reg["inserted_after"]
        reg["target"] = target
        out.append(reg)
    out.sort(key=lambda r: r["idxs"][0])

    # ---- per-chunk shape under the serving tokenization
    for ci, ch in enumerate(chunks):
        reg = chunk_region[ci]
        toks = chunk_tokens[ci]
        if reg is None or reg.get("kind") == "no_token":
            ch["shape"] = "no_token"
        elif ch["a"] == ch["b"]:
            if toks:
                ch["shape"] = "insert_in_token"
            elif chunk_anchor[ci] == 0 and (ch["a"] == 0 or
                                            (spans[0] is not None and ch["a"] < spans[0][0])):
                ch["shape"] = "insert_initial"
            elif ch["a"] == 0:
                ch["shape"] = "insert_initial"
            else:
                ch["shape"] = "insert_medial"
        elif ch["tag"] == "delete":
            ch["shape"] = "delete"
        elif len(toks) == 1:
            ch["shape"] = "replace_token"
        elif len(toks) > 1:
            ch["shape"] = "replace_multi_token"
        else:
            ch["shape"] = "no_token"
        ch["region_root"] = reg.get("root") if isinstance(reg, dict) else None
    return out, drop_regions
