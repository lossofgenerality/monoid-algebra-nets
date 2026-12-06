"""Unit 2 · Mathematics as Data — standalone Python.

The Python twin of the notebook unit2_symbolic_data.nb, section by section.
Needs SymPy (for x, differentiation, integration and simplification).

Run:  python3 unit2_symbolic_data.py
Every line prints what Python computed and, after "notebook:", what the
Wolfram kernel returned. The counts and formulas agree exactly. Random
samples, and what SymPy can integrate in one second, differ from Wolfram,
so those numbers are of the same kind but not the same.

© Computational Classnotes · CC BY-NC-SA 4.0
"""
import math
import random
import signal
from collections import Counter
from fractions import Fraction
from functools import lru_cache

import sympy as sp

x = sp.Symbol("x", real=True)   # real, so that log(exp(x)) is x, as the problems intend
random.seed(2019)


def show(label, value, notebook=None):
    print(f"  {label}: {value}" + (f"   (notebook: {notebook})" if notebook is not None else ""))


# ==== §1 Toolkit
ARITY = {"add": 2, "sub": 2, "mul": 2, "div": 2, "pow": 2, "exp": 1, "log": 1, "sin": 1, "cos": 1}
OPS = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b, "div": lambda a, b: a / b,
       "pow": lambda a, b: a ** b, "exp": sp.exp, "log": sp.log, "sin": sp.sin, "cos": sp.cos}


def int_tokens(n):
    return ["INT+" if n >= 0 else "INT-"] + list(str(abs(n)))


def prefix_of(e):
    """SymPy expression -> prefix tokens. Long sums and products become right-nested binary nodes."""
    if e == x:
        return ["x"]
    if e == sp.E:
        return ["E"]
    if isinstance(e, sp.Integer):
        return int_tokens(int(e))
    if isinstance(e, sp.Rational):
        return ["div"] + int_tokens(int(e.p)) + int_tokens(int(e.q))
    if isinstance(e, (sp.Add, sp.Mul)):
        head, args = ("add" if isinstance(e, sp.Add) else "mul"), list(e.args)
        out = []
        for a in args[:-1]:
            out += [head] + prefix_of(a)
        return out + prefix_of(args[-1])
    if isinstance(e, sp.Pow):
        return ["pow"] + prefix_of(e.base) + prefix_of(e.exp)
    for f, name in ((sp.exp, "exp"), (sp.log, "log"), (sp.sin, "sin"), (sp.cos, "cos")):
        if isinstance(e, f):
            return [name] + prefix_of(e.args[0])
    return ["<unk>"]


class Bad(Exception):
    pass


def from_prefix(tokens):
    """Prefix tokens -> expression, reading left to right; None unless the tokens are exactly one tree."""
    pos = 0

    def rec():
        nonlocal pos
        if pos >= len(tokens):
            raise Bad
        t = tokens[pos]
        pos += 1
        if t in ARITY:
            return OPS[t](*[rec() for _ in range(ARITY[t])])
        if t == "x":
            return x
        if t == "E":
            return sp.E
        if t in ("INT+", "INT-"):
            ds = ""
            while pos < len(tokens) and tokens[pos].isdigit():
                ds += tokens[pos]
                pos += 1
            if not ds:
                raise Bad
            return sp.Integer(int(ds) * (-1 if t == "INT-" else 1))
        raise Bad

    try:
        r = rec()
    except (Bad, ZeroDivisionError):
        return None
    return r if pos == len(tokens) else None


def valid(tokens):
    return from_prefix(tokens) is not None


def owed(tokens):
    """The counter of §3: subtrees still owed after each token (digits belong to their integer)."""
    keep, in_int = [], False
    for t in tokens:
        if not (in_int and t.isdigit()):
            keep.append(t)
        in_int = t in ("INT+", "INT-") or (in_int and t.isdigit())
    out = [1]
    for t in keep:
        out.append(out[-1] + ARITY.get(t, 0) - 1)
    return out


@lru_cache(None)
def n_trees(e, n):
    """D(e, n): ways to complete a tree with e empty slots and n internal nodes to place (§4)."""
    if n == 0:
        return 1
    if e == 0:
        return 0
    return n_trees(e - 1, n) + n_trees(e, n - 1) + n_trees(e + 1, n - 1)


@lru_cache(None)
def n_bin(e, n):
    if n == 0:
        return 1
    if e == 0:
        return 0
    return n_bin(e - 1, n) + n_bin(e + 1, n - 1)


@lru_cache(None)
def all_trees(n):
    """Every unary–binary tree with n internal nodes, in prefix: 0 leaf, 1 unary, 2 binary."""
    if n == 0:
        return ((0,),)
    out = [(1,) + t for t in all_trees(n - 1)]
    for i in range(n):
        out += [(2,) + l + r for l in all_trees(i) for r in all_trees(n - 1 - i)]
    return tuple(out)


@lru_cache(None)
def schroeder(n):
    if n < 2:
        return (1, 2)[n]
    return (3 * (2 * n - 1) * schroeder(n - 1) - (n - 2) * schroeder(n - 2)) // (n + 1)


def catalan(n):
    return math.comb(2 * n, n) // (n + 1)


def weight(t, w):
    L, p1, p2 = w
    return L ** t.count(0) * p1 ** t.count(1) * p2 ** t.count(2)


@lru_cache(None)
def e_expr(n, w, printed=False):
    """Expressions with n internal nodes: Equation 2 corrected (p1²), or as printed (p1)."""
    L, p1, p2 = w
    if n == 0:
        return Fraction(L)
    if n == 1:
        return Fraction(p1 * L + p2 * L * L)
    last = p1 if printed else p1 * p1
    return ((p1 + 2 * L * p2) * (2 * n - 1) * e_expr(n - 1, w, printed) - last * (n - 2) * e_expr(n - 2, w, printed)) / (n + 1)


def choices(e, n):
    """The weights of Algorithm 2's next choice (position k, arity a)."""
    out = {}
    for k in range(e):
        out[(k, 1)] = n_trees(e - k, n - 1)
        out[(k, 2)] = n_trees(e - k + 1, n - 1)
    return out


def random_tree(n):
    """Algorithm 2 of Appendix C: a uniform unary–binary tree with n internal nodes."""
    e, out = 1, []
    while n > 0:
        ch = choices(e, n)
        k, a = random.choices(list(ch), weights=list(ch.values()))[0]
        out += [0] * k + [a]
        e = e - k if a == 1 else e - k + 1
        n -= 1
    return tuple(out + [0] * e)


def random_binary_tree(n):
    """Algorithm 1: a uniform binary tree."""
    e, out = 1, []
    while n > 0:
        ks = list(range(e))
        k = random.choices(ks, weights=[n_bin(e - k + 1, n - 1) for k in ks])[0]
        out += [0] * k + [2]
        e = e - k + 1
        n -= 1
    return tuple(out + [0] * e)


def naive_tree(n):
    if n == 0:
        return (0,)
    if random.random() < 0.45:
        m = random.randint(0, n - 1)
        return (2,) + naive_tree(m) + naive_tree(n - 1 - m)
    return (1,) + naive_tree(n - 1)


def chi2_sf(stat, k):
    """P(χ² with k degrees of freedom > stat), by the series for the regularised gamma function."""
    a, z = k / 2, stat / 2
    if z == 0:
        return 1.0
    term = total = 1 / a
    i = 0
    while abs(term) > 1e-16 * abs(total):
        i += 1
        term *= z / (a + i)
        total += term
    return max(0.0, 1 - total * math.exp(-z + a * math.log(z) - math.lgamma(a)))


def uniform_p(samples, everything):
    c = Counter(samples)
    ex = len(samples) / len(everything)
    return chi2_sf(sum((c[t] - ex) ** 2 / ex for t in everything), len(everything) - 1)


def decorate(t):
    out = []
    for s in t:
        if s == 2:
            out.append(random.choice(["add", "sub", "mul", "div"]))
        elif s == 1:
            out.append(random.choice(["exp", "log", "sin", "cos"]))
        else:
            out += ["x"] if random.random() < 0.5 else int_tokens(random.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5]))
    return out


def random_expr(n):
    return from_prefix(decorate(random_tree(n)))


class TimeUp(Exception):
    pass


def within(seconds, f, *args):
    """f(*args), or None if it takes longer than the given seconds (Unix only)."""
    def alarm(*_):
        raise TimeUp
    old = signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return f(*args)
    except (TimeUp, Exception):
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def good(e):
    if e is None or e.has(sp.I, sp.zoo, sp.oo, -sp.oo, sp.nan, sp.Integral) or not e.has(x):
        return False
    t = prefix_of(e)
    return "<unk>" not in t and len(t) <= 40


def bwd():
    """Backward generation: draw F, differentiate it; the pair is (F′, F)."""
    for _ in range(300):
        f = random_expr(random.randint(1, 4))
        if good(f):
            df = within(1, lambda: sp.simplify(sp.diff(f, x)))
            if good(df):
                return df, f
    return None


def fwd():
    """Forward generation: draw f and ask SymPy for its integral within one second."""
    for _ in range(300):
        f = random_expr(random.randint(1, 4))
        if good(f):
            F = within(1, sp.integrate, f, x)
            if good(F):
                return f, F
    return None


def lookup(table, p):
    for prob, sol in table:
        r = within(2, sp.simplify, p / prob)
        if r is not None and not r.has(x) and r.is_finite:
            return r * sol
    return None


def ibp_round(table, pool):
    """Integration by parts: if ∫F′G is known, then ∫FG′ = FG − ∫F′G."""
    new = list(table)
    for F in pool:
        for G in pool:
            if F != G:
                known = lookup(new, sp.simplify(sp.diff(F, x) * G))
                if known is not None:
                    p, s = sp.simplify(F * sp.diff(G, x)), sp.simplify(F * G - known)
                    if lookup(new, p) is None:
                        new.append((p, s))
    return new


def verified(problem, tokens):
    """Accept a hypothesis only if its derivative equals the problem."""
    F = from_prefix(tokens)
    return F is not None and sp.simplify(sp.diff(F, x) - problem) == 0


def tree_text(tokens):
    """A prefix sequence drawn as an indented tree (the notebook draws it as a graph)."""
    pos, lines = 0, []

    def rec(depth):
        nonlocal pos
        t = tokens[pos]
        pos += 1
        lines.append("    " + "  " * depth + t)
        for _ in range(ARITY.get(t, 0)):
            rec(depth + 1)
    rec(0)
    return "\n".join(lines)


# ==== §2 The idea: mathematics as translation
print("§2  Mathematics as translation: add 2 mul 3 add 5 2 as a tree")
print(tree_text(["add", "2", "mul", "3", "add", "5", "2"]))

# ==== §3 Prefix notation
print("§3  Prefix notation")
show("counter", owed(["add", "2", "mul", "3", "add", "5", "2"]), "{1, 2, 1, 2, 1, 2, 1, 0}")
show("valid?", [valid(t) for t in (["add", "x", "INT+", "3"], ["add", "x"], ["add", "x", "x", "x"], ["INT+"])],
     "True, False, False, False")
show("integers", (int_tokens(-305), from_prefix(["INT-", "3", "0", "5"]), int_tokens(12)), "INT- 3 0 5; −305; INT+ 1 2")
examples = [3 * x ** 2 * sp.cos(2 * x), sp.exp(x) * sp.log(1 + x) - x / 7, sp.sqrt(sp.sin(x)) + 2 ** x]
for e in examples:
    print(f"    {str(e):<28} {' '.join(prefix_of(e))}")
randoms = [e for e in (random_expr(random.randint(1, 6)) for _ in range(300)) if e is not None and "<unk>" not in prefix_of(e)]
show("prefix and back: 3 examples; random expressions", (all(from_prefix(prefix_of(e)) == e for e in examples),
     f"{sum(from_prefix(prefix_of(e)) == e for e in randoms)} of {len(randoms)}"), "True; 276 of 276")

# ==== §4 Counting trees and expressions
print("§4  Counting")
show("trees with 2 internal nodes; D(1,2), D(1,1), D(2,1)", (all_trees(2), n_trees(1, 2), n_trees(1, 1), n_trees(2, 1)), "6 trees; 6, 2, 4")
print("    n  Catalan  binary D(1,n)  Schröder  D(1,n)  listed")
for n in range(8):
    print(f"    {n}  {catalan(n):>7}  {n_bin(1, n):>13}  {schroeder(n):>8}  {n_trees(1, n):>6}  {len(all_trees(n)):>6}")
show("D(1,n) = Cₙ, = Sₙ (n ≤ 12), = listed (n ≤ 7)", (all(n_bin(1, n) == catalan(n) for n in range(13)),
     all(n_trees(1, n) == schroeder(n) for n in range(13)), all(len(all_trees(n)) == n_trees(1, n) for n in range(8))), "True, True, True")
w = (4, 3, 2)
print("    n  counted  corrected Eq.2  printed Eq.2   (L = 4, p1 = 3, p2 = 2)")
for n in range(7):
    print(f"    {n}  {sum(weight(t, w) for t in all_trees(n)):>7}  {e_expr(n, w):>14}  {e_expr(n, w, True):>12}")
show("corrected = count; printed = at n=2, ≠ at n=3; printed right for p1 = 1",
     (all(e_expr(n, w) == sum(weight(t, w) for t in all_trees(n)) for n in range(7)), e_expr(2, w, True) == e_expr(2, w),
      e_expr(3, w, True) != e_expr(3, w), all(e_expr(n, (5, 1, 3), True) == e_expr(n, (5, 1, 3)) for n in range(11))), "True, True, True, True")
E15 = e_expr(15, (11, 15, 4))
show("E₁₅ for the paper's L = 11, p1 = 15, p2 = 4", f"{float(E15):.3g}", "5.43 × 10³³")

# ==== §5 Sampling trees uniformly
print("§5  Sampling")
show("first choice for n = 2", choices(1, 2), "{0, 1} → 2, {0, 2} → 4")
all3 = all_trees(3)
good_s = [random_tree(3) for _ in range(22000)]
naive = [naive_tree(3) for _ in range(22000)]
cn = Counter(naive)
show("Algorithm 2: all 22 trees; uniform (p > 0.001); naive not (p < 1e-6)",
     (set(good_s) == set(all3), uniform_p(good_s, all3) > 0.001, uniform_p(naive, all3) < 1e-6), "True, True, True")
show("naive: rarest, commonest count", (min(cn[t] for t in all3), max(cn[t] for t in all3)), "314, 3637")
b4 = [t for t in all_trees(4) if 1 not in t]
s4 = [random_binary_tree(4) for _ in range(14000)]
show("Algorithm 1 on the binary trees with 4 nodes: count, all reached, uniform", (len(b4), set(s4) == set(b4), uniform_p(s4, b4) > 0.001), "14, True, True")
for _ in range(3):
    print("    random expression:", random_expr(4))

# ==== §6 Making integration data
print("§6  Integration data (FWD asks SymPy to integrate, one second at most per try)")
show("d/dx (x sin x + cos x)", sp.simplify(sp.diff(x * sp.sin(x) + sp.cos(x), x)), "x cos x")
bwd_set = [p for p in (bwd() for _ in range(60)) if p]
fwd_set = [p for p in (fwd() for _ in range(30)) if p]


def mean_len(s, i):
    return round(sum(len(prefix_of(p[i])) for p in s) / len(s), 2)


print(f"    FWD  {len(fwd_set)} pairs, mean problem length {mean_len(fwd_set, 0)}, mean solution length {mean_len(fwd_set, 1)}")
print(f"    BWD  {len(bwd_set)} pairs, mean problem length {mean_len(bwd_set, 0)}, mean solution length {mean_len(bwd_set, 1)}")
print("    (notebook: FWD 30, 6.57, 12.3; BWD 60, 8.85, 6.78)")
show("all FWD, BWD correct; BWD problems longer",
     (all(verified(p, prefix_of(s)) for p, s in bwd_set), all(verified(p, prefix_of(s)) for p, s in fwd_set),
      mean_len(bwd_set, 0) > mean_len(bwd_set, 1)), "True, True, True")
pool = [x, x ** 2, x ** 3, sp.sin(x), sp.cos(x), sp.exp(x)]
k0 = [(sp.diff(f, x), f) for f in pool]
table = k0
for _ in range(3):
    table = ibp_round(table, pool)
ibp = table[len(k0):]
for p, s in ibp:
    print(f"    ∫ {p} dx = {s}")
show("IBP: new pairs, all correct, includes x³ sin x",
     (len(ibp), all(verified(p, prefix_of(s)) for p, s in ibp), any(not sp.simplify(p / (x ** 3 * sp.sin(x))).has(x) for p, _ in ibp)),
     "9, True, True")

# ==== §7 Checking answers instead of trusting them
print("§7  Checking answers")
hyps = [["add", "mul", "x", "sin", "x", "cos", "x"], ["add", "mul", "x", "sin", "x", "add", "cos", "x", "INT+", "3"],
        ["mul", "x", "sin", "x"], ["add", "mul", "x", "sin"]]
for h in hyps:
    print(f"    {' '.join(h):<40} {str(from_prefix(h)) if valid(h) else 'invalid prefix':<24} {verified(x * sp.cos(x), h)}")
show("verified", [verified(x * sp.cos(x), h) for h in hyps], "True, True, False, False")

# ==== §8 Exercises
print("§8  Exercises")
t1 = prefix_of((x + 1) ** 2)
show("(1) (x + 1)²", (" ".join(t1), owed(t1)), "pow add INT+ 1 x INT+ 2; 1, 2, 3, 2, 1, 0")
show("(2) D(1,3), D(2,2), D(0,3)", (n_trees(1, 3), n_trees(2, 2), n_trees(0, 3)), "22, 16, 0")
show("(3) E₃ corrected / printed / counted", (int(e_expr(3, (2, 2, 1))), int(e_expr(3, (2, 2, 1), True)), sum(weight(t, (2, 2, 1)) for t in all_trees(3))), "352 / 356 / 352")
show("(4) P(root binary), n = 3", Fraction(sum(v for (k, a), v in choices(1, 3).items() if a == 2), n_trees(1, 3)), "8/11")
show("(5) ∫ x eˣ dx and its derivative", (x * sp.exp(x) - sp.exp(x), sp.simplify(sp.diff(x * sp.exp(x) - sp.exp(x), x))), "x eˣ − eˣ; x eˣ")
