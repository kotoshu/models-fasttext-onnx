"""GECToR tagger alphabet model and reachability checks.

The tagger (kotoshu/lib/kotoshu/grammar/gector_decoder.rb) applies, per
token and per round, one label:

  $KEEP             leave the token
  $REPLACE_x        token := x
  $APPEND_x         insert x after the token (x may hold spaces: splits)
  $DELETE           remove the token
  $MERGE_x          token+next := x, next removed
  $TRANSFORM_*      English morphology (absent from the ko/uk/cjk labels)

The shipped artifact carries a CLOSED label set (labels.json).  This
module answers: can a given gold token edit be produced from a source
token within <= rounds of labels drawn from that closed set?

A "slot" is one token position.  Over rounds the tagger can rewrite a
slot's text in exactly these ways (mode decides the atom: 'char' for
gold_score's CJK/Korean character comparison, 'word' for whitespace /
m2scorer):
  - keep:                 s
  - appends only:         s + y1 + ... + yk            (k <= rounds)
  - replace then appends: x + y1 + ... + yk            (k <= rounds-1)
  - merge then appends:   m + y1 + ... + yk            (k <= rounds-1)
with x in REPLACE values, y in APPEND values, m in MERGE values.
"""

INF = None


def atoms_of(value, mode):
    """Label value -> atom tuple in the scorer's comparison unit."""
    if mode == "char":
        # gold_score strips every space from CJK/Hangul/kana lines before
        # comparing characters: spaces inside a label value vanish.
        return tuple(value.replace(" ", ""))
    return tuple(value.split())


def token_atoms(token, mode):
    if mode == "char":
        return tuple(token.replace(" ", ""))
    return (token,)


def emit_text(atoms, mode):
    if mode == "char":
        return "".join(atoms)
    return " ".join(atoms)


class Alphabet:
    def __init__(self, labels, mode):
        self.mode = mode
        self.labels = list(labels)
        self.rep = set()
        self.app = set()
        self.mrg = set()
        self.has_delete = False
        self.transforms = 0
        for lab in self.labels:
            if not isinstance(lab, str):
                continue
            if lab == "$KEEP":
                continue
            if lab == "$DELETE":
                self.has_delete = True
            elif lab.startswith("$REPLACE_"):
                self.rep.add(atoms_of(lab[len("$REPLACE_"):], mode))
            elif lab.startswith("$APPEND_"):
                self.app.add(atoms_of(lab[len("$APPEND_"):], mode))
            elif lab.startswith("$MERGE_"):
                self.mrg.add(atoms_of(lab[len("$MERGE_"):], mode))
            elif lab.startswith("$TRANSFORM_"):
                self.transforms += 1
        self.rep.discard(tuple())
        self.app.discard(tuple())
        self.max_rep = max((len(v) for v in self.rep), default=0)
        self.max_app = max((len(v) for v in self.app), default=0)

    def summary(self):
        return {
            "labels": len(self.labels),
            "replace": len(self.rep),
            "append": len(self.app),
            "merge": len(self.mrg),
            "delete": self.has_delete,
            "transform": self.transforms,
        }


def coverable(rem, pieces, budget):
    """Can atom tuple `rem` be split into <= budget pieces in `pieces`?"""
    if not rem:
        return True
    if budget <= 0:
        return False
    n = len(rem)
    for k in range(1, n + 1):
        if rem[:k] in pieces and coverable(rem[k:], pieces, budget - 1):
            return True
    return False


def slot_chain(s, t, A, rounds):
    """Can a slot starting with atom tuple `s` end as tuple `t` in <= rounds
    using labels from alphabet A?  Returns (reachable, route) with route in
    keep | append | replace | None."""
    if t == s:
        return True, "keep"
    if not t:
        return False, None
    # appends only: s + y...
    if len(t) > len(s) and t[:len(s)] == s and \
            coverable(t[len(s):], A.app, rounds):
        return True, "append"
    # replace first: x + y...  (x a REPLACE value, remainder <= rounds-1 appends)
    if A.rep:
        for k in range(1, min(len(t), A.max_rep) + 1):
            if t[:k] in A.rep and \
                    (k == len(t) or coverable(t[k:], A.app, rounds - 1)):
                return True, "replace"
    return False, None


def merge_chain(t, A, rounds):
    """Can two tokens merged by a $MERGE label end as tuple `t`?"""
    if not t or not A.mrg:
        return False, None
    for k in range(1, min(len(t), max(len(m) for m in A.mrg)) + 1):
        if t[:k] in A.mrg and \
                (k == len(t) or coverable(t[k:], A.app, rounds - 1)):
            return True, "merge"
    return False, None


def delete_run_reachable(lo, hi, token_atoms, kept, A, rounds):
    """Delete tokens [lo..hi] (inclusive).  Reachable through $DELETE (any
    count, one round) or by absorbing them into a KEPT neighbour with
    $MERGE_<neighbour text> (one token per round).  `kept[i]` marks tokens
    no other edit touches."""
    if A.has_delete:
        return True, "delete"
    k = hi - lo + 1
    left_ok = lo > 0 and kept[lo - 1] and token_atoms[lo - 1] in A.mrg
    right_ok = hi + 1 < len(token_atoms) and kept[hi + 1] and \
        token_atoms[hi + 1] in A.mrg
    if not (left_ok or right_ok):
        return False, None
    for k1 in range(0, k + 1):
        k2 = k - k1
        if (k1 == 0 or (left_ok and k1 <= rounds)) and \
                (k2 == 0 or (right_ok and k2 <= rounds)):
            return True, "merge-delete"
    return False, None
