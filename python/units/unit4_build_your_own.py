"""Unit 4 · Building Our Own Net — standalone Python.

The Python twin of the notebook unit4_build_your_own.nb, section by section:
a small transformer that expands ⨂/⨁ expressions, its data, its exact
oracle, its training and its checked decoding.
Needs PyTorch (the net and its training) and nothing else.

Run:  python3 unit4_build_your_own.py            (trains: about four minutes on a 4-core CPU)
      python3 unit4_build_your_own.py --load     (uses the saved net unit4_own_net.pt, if present)

Every line prints what Python computed and, after "notebook:", what the
Wolfram kernel returned. Data, starting weights and training differ from
Wolfram's, so the trained net's scores are of the same kind, not the same.

© Computational Classnotes · CC BY-NC-SA 4.0
"""
import itertools
import math
import os
import random
import sys
import time
from collections import Counter
from functools import lru_cache

import torch
from torch import nn

random.seed(2026)
torch.manual_seed(2026)
HERE = os.path.dirname(os.path.abspath(__file__))


def show(label, value, notebook=None):
    print(f"  {label}: {value}" + (f"   (notebook: {notebook})" if notebook is not None else ""))


# ==== §1 Toolkit
ATOMS = ["a", "b", "c", "d"]
OTIMES, OPLUS = "⨂", "⨁"
VOCAB = ["<s>", "</s>", "a", "b", "c", "d", OTIMES, OPLUS, "(", ")"]
INDEX = {t: i for i, t in enumerate(VOCAB)}          # 0-based here; Wolfram counts from 1


def t_arity(t):
    return 2 if t in (OTIMES, OPLUS) else 0


# data: uniform binary trees (Unit 2, Algorithm 1), decorated with ⨂/⨁ and atoms
@lru_cache(None)
def n_bin(e, n):
    if n == 0:
        return 1
    if e == 0:
        return 0
    return n_bin(e - 1, n) + n_bin(e + 1, n - 1)


def binary_tree(n):
    e, out = 1, []
    while n > 0:
        ks = list(range(e))
        k = random.choices(ks, weights=[n_bin(e - k + 1, n - 1) for k in ks])[0]
        out += [0] * k + [2]
        e, n = e - k + 1, n - 1
    return out + [0] * e


def random_prefix(n):
    return [random.choice([OTIMES, OPLUS]) if s == 2 else random.choice(ATOMS) for s in binary_tree(n)]


def parse_t(tokens):
    """Prefix tokens -> tree (an atom, or (op, left, right)); None unless exactly one tree."""
    pos = 0

    def rec():
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError
        t = tokens[pos]
        pos += 1
        if t_arity(t) == 2:
            return (t, rec(), rec())
        if t in ATOMS:
            return t
        raise ValueError

    try:
        r = rec()
    except ValueError:
        return None
    return r if pos == len(tokens) else None


def infix(t):
    """Infix with the fewest parentheses: ⨂ binds tighter than ⨁, so only a ⨁ under a ⨂ needs them."""
    if isinstance(t, str):
        return [t]
    op, l, r = t
    if op == OPLUS:
        return infix(l) + [OPLUS] + infix(r)
    return paren(l) + [OTIMES] + paren(r)


def paren(t):
    return ["("] + infix(t) + [")"] if not isinstance(t, str) and t[0] == OPLUS else infix(t)


# the oracle: an expression is a list of words; ⨁ joins lists, ⨂ multiplies every word by every word
def words(t):
    if isinstance(t, str):
        return [[t]]
    op, l, r = t
    if op == OPLUS:
        return words(l) + words(r)
    return [u + v for u in words(l) for v in words(r)]


def word_tokens(w):
    return [w[0]] if len(w) == 1 else [OTIMES, w[0]] + word_tokens(w[1:])


def sum_tokens(ws):
    return word_tokens(ws[0]) if len(ws) == 1 else [OPLUS] + word_tokens(ws[0]) + sum_tokens(ws[1:])


def expand(t):
    return sum_tokens(words(t))


def equivalent(tree, tokens):
    t = parse_t(tokens)
    return t is not None and sorted(words(t)) == sorted(words(tree))


def make_pair():
    while True:
        tree = parse_t(random_prefix(random.randint(1, 5)))
        src, tgt = infix(tree), expand(tree)
        if len(src) <= 25 and len(tgt) <= 40:
            return {"Tree": tree, "Source": src, "Target": tgt}


def encode(tokens):
    return [INDEX[t] for t in tokens]


# the net: the parts of Unit 3, here as PyTorch layers (post-norm, ε = 0.001, as in Wolfram)
SETTINGS = {"d": 32, "heads": 4, "dff": 128, "layers": 2, "smoothing": 0.1, "warmup": 400,
            "train": 12000, "test": 100, "rounds": 40, "batch": 64, "beam": 4, "alpha": 0.6}


def position_codes(n, d):
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    w = (1.0 / 10000.0 ** (2 * torch.arange(d // 2) / d)).repeat_interleave(2)
    ph = torch.tensor([0.0, math.pi / 2]).repeat(d // 2)
    return torch.sin(pos * w + ph)


class OwnNet(nn.Module):
    """Encoder–decoder transformer with one shared array W for both embeddings and the output projection."""

    def __init__(self, s):
        super().__init__()
        d, V = s["d"], len(VOCAB)
        self.d = d
        self.W = nn.Parameter(torch.empty(V, d).uniform_(-1, 1) / math.sqrt(d))
        self.out_bias = nn.Parameter(torch.zeros(V))
        mk = dict(d_model=d, nhead=s["heads"], dim_feedforward=s["dff"], dropout=0.0, layer_norm_eps=1e-3,
                  batch_first=True, norm_first=False)
        self.enc = nn.ModuleList(nn.TransformerEncoderLayer(**mk) for _ in range(s["layers"]))
        self.dec = nn.ModuleList(nn.TransformerDecoderLayer(**mk) for _ in range(s["layers"]))

    def embed(self, ids):
        return self.W[ids] * math.sqrt(self.d) + position_codes(ids.shape[1], self.d)

    def encode(self, src, src_pad):
        m = self.embed(src)
        for layer in self.enc:
            m = layer(m, src_key_padding_mask=src_pad)
        return m

    def decode(self, mem, src_pad, tgt_in, tgt_pad=None):
        """Log-probabilities of the next token at every position of tgt_in."""
        y = self.embed(tgt_in)
        n = tgt_in.shape[1]
        causal = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)     # True = may not attend
        for layer in self.dec:
            y = layer(y, mem, tgt_mask=causal, tgt_is_causal=True, tgt_key_padding_mask=tgt_pad, memory_key_padding_mask=src_pad)
        return torch.log_softmax(y @ self.W.T + self.out_bias, dim=-1)


PAD = len(VOCAB)        # a padding index outside the vocabulary, masked everywhere


def batch_of(seqs):
    n = max(map(len, seqs))
    ids = torch.tensor([s + [0] * (n - len(s)) for s in seqs])
    pad = torch.tensor([[False] * len(s) + [True] * (n - len(s)) for s in seqs])
    return ids, pad


def train_rate(step, s):
    step = max(step, 1)
    return s["d"] ** -0.5 * min(step ** -0.5, step * s["warmup"] ** -1.5)


def train(s, pairs):
    """Teacher forcing: the decoder reads the target without its last token and predicts it without its first.
    The loss is the cross-entropy against the label-smoothed target (ε = 0.1), averaged over tokens."""
    net = OwnNet(s)
    opt = torch.optim.Adam(net.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-8)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: train_rate(step + 1, s))
    V, eps = len(VOCAB), s["smoothing"]
    smooth = (1 - eps) * torch.eye(V) + eps / V
    data = [(encode(p["Source"]), encode(["<s>"] + p["Target"] + ["</s>"])) for p in pairs]
    losses, t0 = [], time.time()
    for _ in range(s["rounds"]):
        random.shuffle(data)
        total = count = 0.0
        for i in range(0, len(data), s["batch"]):
            chunk = data[i:i + s["batch"]]
            src, src_pad = batch_of([a for a, _ in chunk])
            tgt, tgt_pad = batch_of([b for _, b in chunk])
            logp = net.decode(net.encode(src, src_pad), src_pad, tgt[:, :-1], tgt_pad[:, :-1])
            keep = ~tgt_pad[:, 1:]
            loss_tok = -(smooth[tgt[:, 1:]] * logp).sum(-1)
            loss = loss_tok[keep].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * keep.sum().item()
            count += keep.sum().item()
        losses.append(total / count)
    return net, losses, time.time() - t0


# decoding: the prefix grammar, and beam search with a length penalty
def need(prefix):
    return 1 + sum(t_arity(t) - 1 for t in prefix[1:])


def allowed(prefix, grammar):
    if not grammar:
        return VOCAB[1:]
    return ["</s>"] if need(prefix) == 0 else ATOMS + [OTIMES, OPLUS]


@torch.no_grad()
def beam_search(net, src, width, grammar, alpha=0.6, max_len=42):
    s_ids, s_pad = batch_of([encode(src)])
    mem = net.encode(s_ids, s_pad)
    beams, done = [(["<s>"], 0.0)], []
    for _ in range(max_len):
        t_ids, _ = batch_of([encode(b) for b, _ in beams])
        lps = net.decode(mem.expand(len(beams), -1, -1), s_pad.expand(len(beams), -1), t_ids)[:, -1]
        cands = [(b + [t], sc + lps[i, INDEX[t]].item()) for i, (b, sc) in enumerate(beams) for t in allowed(b, grammar)]
        cands = sorted(cands, key=lambda c: -c[1])[:width]
        done += [c for c in cands if c[0][-1] == "</s>"]
        beams = [c for c in cands if c[0][-1] != "</s>"]
        if not beams or len(done) >= width:
            break
    ranked = sorted(done or beams, key=lambda c: -c[1] / ((5 + len(c[0])) / 6) ** alpha)
    return [(b[1:-1] if b[-1] == "</s>" else b[1:], sc) for b, sc in ranked]


# ==== §2 The task: expand
print("§2  The task: expand")
for p in (make_pair() for _ in range(5)):
    print(f"    {' '.join(p['Source']):<28} → {' '.join(p['Target'])}")
lengths = [(len(p["Source"]), len(p["Target"])) for p in (make_pair() for _ in range(3000))]
show("fraction of pairs with a longer target", round(sum(t > s for s, t in lengths) / len(lengths), 3), "0.288")

# ==== §3 The data
print("§3  The data")
show("infix of ⨂ ⨁ a b c and ⨁ a ⨂ b c", (" ".join(infix(parse_t([OTIMES, OPLUS, "a", "b", "c"]))),
     " ".join(infix(parse_t([OPLUS, "a", OTIMES, "b", "c"])))), "( a ⨁ b ) ⨂ c; a ⨁ b ⨂ c")
b4 = [t for t in itertools.product([0, 2], repeat=9) if parse_t(["a" if s == 0 else OPLUS for s in t]) is not None]
s4 = Counter(tuple(binary_tree(4)) for _ in range(14000))
show("binary trees with 4 operators; all reached; fewest and most samples", (len(b4), sorted(s4) == sorted(b4), min(s4.values()), max(s4.values())),
     "14, True, 944, 1046")

# ==== §4 The oracle
print("§4  The oracle")
t = parse_t([OTIMES, OPLUS, "a", "b", OPLUS, "c", "d"])
show("words and expansion of (a⨁b)⨂(c⨁d)", (["".join(w) for w in words(t)], " ".join(expand(t))), "{ac, ad, bc, bd}; 15 tokens")
t1 = parse_t([OTIMES, OPLUS, "a", "b", "c"])
show("order of ⨁ free, order of ⨂ fixed, 500 pairs",
     (equivalent(t1, [OPLUS, OTIMES, "b", "c", OTIMES, "a", "c"]), equivalent(t1, [OPLUS, OTIMES, "c", "a", OTIMES, "c", "b"]),
      all(equivalent(p["Tree"], p["Target"]) for p in (make_pair() for _ in range(500)))), "True, False, True")

# ==== §5 The net, assembled from Unit 3
print("§5  The net")
net0 = OwnNet(SETTINGS)
n_learned = sum(p.numel() for p in net0.parameters())
show("learned numbers (+ 100 smoothing + 128 position numbers in Wolfram's count)", (n_learned, n_learned + 100 + 128), "59950")

# ==== §6 Training
print("§6  Training")
test = [make_pair() for _ in range(SETTINGS["test"])]
test_sources = {tuple(p["Source"]) for p in test}
pairs = []
while len(pairs) < SETTINGS["train"]:
    p = make_pair()
    if tuple(p["Source"]) not in test_sources:
        pairs.append(p)
saved = os.path.join(HERE, "unit4_own_net.pt")
if "--load" in sys.argv and os.path.exists(saved):
    own_net = OwnNet(SETTINGS)
    own_net.load_state_dict(torch.load(saved))
    losses, seconds = [], 0.0
    print("    loaded", saved)
else:
    own_net, losses, seconds = train(SETTINGS, pairs)
    floor = -(0.91 * math.log(0.91) + 9 * 0.01 * math.log(0.01))
    show("pairs; test; seconds", (len(pairs), len(test), round(seconds)), "12000, 100, 208")
    show("floor; first and last loss; fell by half; above floor",
         (round(floor, 4), round(losses[0], 4), round(losses[-1], 4), losses[-1] < losses[0] / 2, losses[-1] > floor),
         "0.5003; 1.5087, 0.5078; True, True")
own_net.eval()

# ==== §7 Decoding and checking
print("§7  Decoding and checking")
show("need and allowed after ⨁ a, ⨁ a b",
     (need(["<s>", OPLUS, "a"]), allowed(["<s>", OPLUS, "a"], True), need(["<s>", OPLUS, "a", "b"]), allowed(["<s>", OPLUS, "a", "b"], True)),
     "1, {a, b, c, d, ⨂, ⨁}, 0, {</s>}")
greedy = [beam_search(own_net, p["Source"], 1, False) for p in test]
free = [beam_search(own_net, p["Source"], 4, False) for p in test]
gram = [beam_search(own_net, p["Source"], 4, True) for p in test]


def rate_of(rs, ok):
    return sum(ok(r, p) for r, p in zip(rs, test)) / len(test)


def valid_(r, p):
    return parse_t(r[0][0]) is not None


def same(r, p):
    return r[0][0] == p["Target"]


def top(r, p):
    return equivalent(p["Tree"], r[0][0])


def any_(r, p):
    return any(equivalent(p["Tree"], h) for h, _ in r)


print("    decoding (100 test sources)   valid   same as oracle   top verified   any in beam verified")
for name, rs in (("greedy", greedy), ("beam 4", free), ("beam 4 + grammar", gram)):
    print(f"    {name:<28} {rate_of(rs, valid_):>5.0%}   {rate_of(rs, same):>14.0%}   {rate_of(rs, top):>12.0%}   {rate_of(rs, any_):>20.0%}")
print("    (notebook: greedy 100/86/86/86 %, beam 4 100/84/84/94 %, beam 4 + grammar 100/87/87/97 %)")
show("grammar: every answer valid; any ≥ top (beam, beam + grammar)",
     (rate_of(gram, valid_) == 1.0, rate_of(gram, any_) >= rate_of(gram, top), rate_of(free, any_) >= rate_of(free, top)), "True, True, True")
for p, r in list(zip(test, gram))[:6]:
    print(f"    {' '.join(p['Source']):<28} → {' '.join(r[0][0]):<40} {equivalent(p['Tree'], r[0][0])}")

# ==== §8 Where the net goes wrong
print("§8  Where the net goes wrong")
groups = {"1–10": [], "11–20": [], "21–40": []}
for p, r in zip(test, gram):
    n = len(p["Target"])
    groups["1–10" if n <= 10 else "11–20" if n <= 20 else "21–40"].append(equivalent(p["Tree"], r[0][0]))
for k, v in groups.items():
    print(f"    target {k:>5} tokens: {len(v):>3} sources, top answer verified {sum(v) / max(len(v), 1):.1%}")
print("    (notebook: 66 at 89.4 %, 31 at 87.1 %, 3 at 33.3 %)")
for p, r in [(p, r) for p, r in zip(test, gram) if not equivalent(p["Tree"], r[0][0])][:6]:
    print(f"    {' '.join(p['Source'])}\n      correct: {' '.join(p['Target'])}\n      the net: {' '.join(r[0][0])}")

# ==== §9 Saving the net
print("§9  Saving the net")
if not ("--load" in sys.argv and os.path.exists(saved)):
    torch.save(own_net.state_dict(), saved)
    print("    saved", saved)
show("(a⨁b)⨂c", " ".join(beam_search(own_net, list("(a⨁b)⨂c"), 4, True)[0][0]), "⨁ ⨂ a c ⨂ b c")

# ==== §10 Exercises
print("§10 Exercises")
show("(1) words of a⨂(b⨁c)⨂d", ["".join(w) for w in words(parse_t([OTIMES, "a", OTIMES, OPLUS, "b", "c", "d"]))], "{abd, acd}")
t3 = parse_t([OTIMES, OPLUS, "a", "b", OTIMES, OPLUS, "c", "d", OPLUS, "a", "b"])
show("(2) words and prefix tokens of (a⨁b)⨂(c⨁d)⨂(a⨁b)", (len(words(t3)), len(expand(t3))), "8, 47")
show("(3) loss floor at ε = 0.2", round(-(0.82 * math.log(0.82) + 9 * 0.02 * math.log(0.02)), 4), "0.8669")
ans = beam_search(own_net, list("a⨂(b⨁c)"), 4, True)[0][0]
show("(4) a⨂(b⨁c)", (" ".join(ans), equivalent(parse_t([OTIMES, "a", OPLUS, "b", "c"]), ans)), "⨁ ⨂ a b ⨂ a c, True")
show("(5) allowed after ⨂ ⨁ a b", allowed(["<s>", OTIMES, OPLUS, "a", "b"], True), "{a, b, c, d, ⨂, ⨁}")
