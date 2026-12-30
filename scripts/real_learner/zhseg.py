"""Faithful Python port of lib/kotoshu/grammar/zh_segmenter.rb (jieba DAG
+ max-probability path), INCLUDING the regex quirk of the Ruby source:
`[^\s#{HAN}]+` interpolates the HAN Regexp inside a character class, so
the negated class excludes '(', ')', '?'..'m', 'x', ':' and Han — every
other non-space non-Han character (A-Z, a-m, ...) is dropped from the
token stream.  Validated against the Ruby script on all 5,869 NaCGEC
test lines (0 differing lines)."""
import math, re

HAN = re.compile(r'[\u4e00-\u9fd5]')


class ZhSegmenter:
    _EXCLUDED = set("()?:x") | {chr(c) for c in range(0x3F, 0x6E)}

    def __init__(self, dict_path):
        self.freq = {}
        total = 0
        with open(dict_path, encoding="utf-8") as f:
            for line in f:
                parts = line.split(" ")
                if len(parts) < 2:
                    continue
                word = parts[0]
                try:
                    fq = int(parts[1])
                except ValueError:
                    continue
                if fq <= 0:
                    continue
                self.freq[word] = fq
                total += fq
        for w in list(self.freq.keys()):
            for l in range(1, len(w)):
                pre = w[:l]
                if pre not in self.freq:
                    self.freq[pre] = 0
        self.log_total = math.log(total)

    def segment(self, text):
        tokens = []
        i = 0
        n = len(text)
        while i < n:
            c = text[i]
            if HAN.match(c):
                j = i
                while j < n and HAN.match(text[j]):
                    j += 1
                tokens.extend(self._cut_han(text[i:j]))
                i = j
            elif c.isspace():
                j = i
                while j < n and text[j].isspace():
                    j += 1
                i = j
            else:
                run = []
                j = i
                while (j < n and not text[j].isspace()
                       and not HAN.match(text[j])
                       and text[j] not in self._EXCLUDED):
                    run.append(text[j])
                    j += 1
                if run:
                    tokens.extend(run)
                    i = j
                else:
                    i += 1
        return tokens

    def _cut_han(self, run):
        dag = self._build_dag(run)
        route = self._calc_route(run, dag)
        out = []
        buf = ""
        x = 0
        n = len(run)
        while x < n:
            y = route[x][1] + 1
            word = run[x:y]
            if y - x == 1:
                buf += word
                x = y
            else:
                self._flush_buf(buf, out)
                buf = ""
                out.append(word)
                x = y
        self._flush_buf(buf, out)
        return out

    def _flush_buf(self, buf, out):
        if not buf:
            return
        if len(buf) == 1 or buf in self.freq:
            out.append(buf)
        else:
            out.extend(list(buf))

    def _build_dag(self, s):
        dag = {}
        n = len(s)
        for k in range(n):
            lst = []
            i = k
            frag = s[k]
            while i < n and frag in self.freq:
                if self.freq[frag] > 0:
                    lst.append(i)
                i += 1
                frag = s[k:i + 1]
            if not lst:
                lst.append(k)
            dag[k] = lst
        return dag

    def _calc_route(self, s, dag):
        n = len(s)
        route = [None] * (n + 1)
        route[n] = (0.0, 0)
        for x in range(n - 1, -1, -1):
            best = None
            for y in dag[x]:
                fq = self.freq.get(s[x:y + 1], 1)
                score = math.log(fq if fq > 0 else 1) - self.log_total + route[y + 1][0]
                if best is None or score > best[0]:
                    best = (score, y)
            route[x] = best
        return route
