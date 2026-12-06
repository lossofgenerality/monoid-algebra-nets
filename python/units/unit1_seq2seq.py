"""Unit 1 · Reading a Sequence, Writing a Sequence — standalone Python.

The Python twin of the notebook unit1_seq2seq.nb, section by section.
Needs NumPy. PyTorch is optional: where the notebook checks our arrays
against Wolfram's own LongShortTermMemoryLayer, this script checks them
against torch.nn.LSTM, and skips those checks if PyTorch is missing.

Run:  python3 unit1_seq2seq.py
Every line prints what Python computed and, after "notebook:", what the
Wolfram kernel returned. Random inputs differ from Wolfram's, so only
deterministic values are expected to agree digit for digit.

© Computational Classnotes · CC BY-NC-SA 4.0
"""
import math
import numpy as np

try:
    import torch
except ImportError:          # the library checks are skipped without PyTorch
    torch = None

rng = np.random.default_rng(2014)


def plain(v):
    """NumPy values as plain Python values, so they print cleanly."""
    if isinstance(v, np.ndarray):
        return plain(v.tolist())
    if isinstance(v, (list, tuple)):
        return type(v)(plain(x) for x in v)
    if isinstance(v, np.generic):
        return v.item()
    return v


def show(label, value, notebook=None):
    print(f"  {label}: {plain(value)}" + (f"   (notebook: {notebook})" if notebook is not None else ""))


# ==== §1 Toolkit
# An LSTM's weights as a dict of twelve arrays, named as in Wolfram's layer:
# gate g in {Input, Forget, Output, Memory}, part p in {InputWeights, StateWeights, Biases}.
GATES = ["Input", "Forget", "Output", "Memory"]


def sigma(x):
    return 1.0 / (1.0 + np.exp(-x))


def lstm_step(w, state, x):
    """One LSTM step from its four gate equations (§3). state = (h, c)."""
    h, c = state
    pre = {g: w[g + "GateInputWeights"] @ x + w[g + "GateStateWeights"] @ h + w[g + "GateBiases"] for g in GATES}
    i, f, o = sigma(pre["Input"]), sigma(pre["Forget"]), sigma(pre["Output"])
    g = np.tanh(pre["Memory"])
    c1 = f * c + i * g
    return o * np.tanh(c1), c1


def lstm_run(w, xs, init):
    """The list of (h, c) after each step."""
    out, st = [], init
    for x in xs:
        st = lstm_step(w, st, x)
        out.append(st)
    return out


def zero_state(n):
    return np.zeros(n), np.zeros(n)


def deep_run(ws, xs):
    """A stack of LSTMs (§4): layer k reads the hidden states of layer k − 1."""
    seq, finals = list(xs), []
    for w in ws:
        run = lstm_run(w, seq, zero_state(len(w["InputGateBiases"])))
        seq = [h for h, _ in run]
        finals.append(run[-1])
    return {"Outputs": np.array(seq), "FinalStates": finals}


def softmax(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()


def decode_step(ws, w_out, b_out, states, x0):
    """One decoder step (§5): every layer advances once, then a softmax over the vocabulary."""
    x, new = x0, []
    for w, st in zip(ws, states):
        st = lstm_step(w, st, x)
        new.append(st)
        x = st[0]
    return {"Probabilities": softmax(w_out @ x + b_out), "States": new}


def random_lstm(n_in, n, scale=0.5):
    w = {}
    for g in GATES:
        w[g + "GateInputWeights"] = rng.uniform(-scale, scale, (n, n_in))
        w[g + "GateStateWeights"] = rng.uniform(-scale, scale, (n, n))
        w[g + "GateBiases"] = rng.uniform(-scale, scale, n)
    return w


def torch_lstm_from(w):
    """A torch.nn.LSTM holding the same twelve arrays. Torch stacks the gates in the order i, f, g, o
    (Wolfram: i, f, o, g) and has two bias vectors, which it adds; we put ours in one and zeros in the other."""
    n, n_in = w["InputGateInputWeights"].shape
    order = ["Input", "Forget", "Memory", "Output"]
    m = torch.nn.LSTM(n_in, n, dtype=torch.float64)
    with torch.no_grad():
        m.weight_ih_l0.copy_(torch.tensor(np.concatenate([w[g + "GateInputWeights"] for g in order])))
        m.weight_hh_l0.copy_(torch.tensor(np.concatenate([w[g + "GateStateWeights"] for g in order])))
        m.bias_ih_l0.copy_(torch.tensor(np.concatenate([w[g + "GateBiases"] for g in order])))
        m.bias_hh_l0.zero_()
    return m


def uniform_init(n_in, n, a=0.08):
    """The paper's start: every parameter, forget-gate biases included, uniform in [−0.08, 0.08] (§7)."""
    return {g + p: rng.uniform(-a, a, shape) for g in GATES
            for p, shape in (("GateInputWeights", (n, n_in)), ("GateStateWeights", (n, n)), ("GateBiases", (n,)))}


def clip_norm(g, s=5.0):
    n = np.linalg.norm(np.ravel(g))
    return g * s / n if n > s else g


def cosine(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def rate(epoch):
    return 0.7 if epoch < 5 else 0.7 * 0.5 ** (math.floor((epoch - 5) / 0.5) + 1)


def beam(log_p, start, eos, width, max_len):
    """Beam search (§8). log_p(prefix) returns {next token: log probability}."""
    beams, done = [([start], 0.0)], []
    for _ in range(max_len):
        cands = [(b + [t], s + lp) for b, s in beams for t, lp in log_p(b).items()]
        cands = sorted(cands, key=lambda c: -c[1])[:width]
        done += [c for c in cands if c[0][-1] == eos]
        beams = [c for c in cands if c[0][-1] != eos]
        if not beams:
            break
    return sorted(done or beams, key=lambda c: -c[1])


def lstm_params(n_in, n):
    return 4 * (n * n_in + n * n + n)


def lags(T, reversed_=False):
    """Distance between source word i and target word i (§6)."""
    return [(T + i) - ((T + 1 - i) if reversed_ else i) for i in range(1, T + 1)]


# ==== §2 The idea: read everything, then write
print("§2  The encoder–decoder (Fig. 1 is a drawing; nothing to compute)")

# ==== §3 The LSTM cell
print("§3  The LSTM cell")
w1 = {g + p: (np.zeros(1) if p == "GateBiases" else np.full((1, 1), 0.5))
      for g in GATES for p in ("GateInputWeights", "GateStateWeights", "GateBiases")}
h1, c1 = lstm_step(w1, zero_state(1), np.array([1.0]))
show("one step by hand (h′, c′)", (round(h1[0], 5), round(c1[0], 5)), "0.17427, 0.28765")

layer = random_lstm(4, 6)
xs = rng.uniform(-1, 1, (7, 4))
h0, c0 = rng.uniform(-1, 1, 6), rng.uniform(-1, 1, 6)
if torch is not None:
    tl = torch_lstm_from(layer)
    with torch.no_grad():
        out_zero, _ = tl(torch.tensor(xs))
        out_given, (_, c_fin) = tl(torch.tensor(xs), (torch.tensor(h0)[None], torch.tensor(c0)[None]))
    ours_zero = np.array([h for h, _ in lstm_run(layer, xs, zero_state(6))])
    run_given = lstm_run(layer, xs, (h0, c0))
    ok0 = np.max(np.abs(ours_zero - out_zero.numpy())) < 1e-10
    ok1 = (np.max(np.abs(np.array([h for h, _ in run_given]) - out_given.numpy())) < 1e-10
           and np.max(np.abs(run_given[-1][1] - c_fin.numpy()[0])) < 1e-10)
    show("arrays = library LSTM, zero start / given start", (ok0, ok1), "True, True")
else:
    print("  (PyTorch not installed: library comparison skipped)")


def pulse_cell(bf):
    z = np.zeros((1, 1))
    return {"InputGateInputWeights": np.full((1, 1), 5.0), "InputGateStateWeights": z, "InputGateBiases": np.array([-2.0]),
            "ForgetGateInputWeights": z, "ForgetGateStateWeights": z, "ForgetGateBiases": np.array([bf]),
            "OutputGateInputWeights": z, "OutputGateStateWeights": z, "OutputGateBiases": np.array([5.0]),
            "MemoryGateInputWeights": np.full((1, 1), 2.0), "MemoryGateStateWeights": z, "MemoryGateBiases": np.array([0.0])}


pulse = [np.array([1.0])] + [np.array([0.0])] * 24
for bf in (3.0, 0.0, -3.0):
    mem = [c[0] for _, c in lstm_run(pulse_cell(bf), pulse, zero_state(1))]
    show(f"forget bias {bf:+.0f}: memory after 25 steps / after the pulse", float("%.3g" % (mem[-1] / mem[0])))
mem = [c[0] for _, c in lstm_run(pulse_cell(3.0), pulse, zero_state(1))]
show("ratio of successive memories = σ(3)", abs(mem[2] / mem[1] - sigma(3.0)) < 1e-12, "True (0.9526)")

# ==== §4 A deep encoder and its thought vector
print("§4  A deep encoder")
stack = [random_lstm(3, 5), random_lstm(5, 5), random_lstm(5, 5)]
src = rng.uniform(-1, 1, (6, 3))
enc = deep_run(stack, src)
if torch is not None:
    with torch.no_grad():
        y = torch.tensor(src)
        for w in stack:
            y, _ = torch_lstm_from(w)(y)
    show("3-layer stack = library stack", np.max(np.abs(enc["Outputs"] - y.numpy())) < 1e-10, "True")
show("thought vector sizes (ours, paper)", (sum(len(h) + len(c) for h, c in enc["FinalStates"]), 2 * 4 * 1000), "30, 8000")

# ==== §5 The decoder
print("§5  The decoder")
show("softmax(2, 1, 0)", np.round(softmax(np.array([2.0, 1.0, 0.0])), 3), "0.665, 0.245, 0.090")
show("unchanged after adding 10", np.allclose(softmax(np.array([12.0, 11.0, 10.0])), softmax(np.array([2.0, 1.0, 0.0]))), "True")
enc_ws = [random_lstm(3, 4), random_lstm(4, 4)]
dec_ws = [random_lstm(3, 4), random_lstm(4, 4)]
thought = deep_run(enc_ws, rng.uniform(-1, 1, (5, 3)))["FinalStates"]
emb = rng.uniform(-1, 1, 3)
step = decode_step(dec_ws, rng.uniform(-0.5, 0.5, (10, 4)), rng.uniform(-0.1, 0.1, 10), thought, emb)
p = step["Probabilities"]
checks = [bool(p.min() > 0), abs(p.sum() - 1) < 1e-12]
if torch is not None:
    with torch.no_grad():
        o, _ = torch_lstm_from(dec_ws[0])(torch.tensor(emb)[None], (torch.tensor(thought[0][0])[None], torch.tensor(thought[0][1])[None]))
    checks.append(np.max(np.abs(step["States"][0][0] - o.numpy()[0])) < 1e-10)
show("decoder step: positive, sums to 1, layer 1 = library", tuple(checks), "True, True, True")

# ==== §6 Reversing the source
print("§6  Reversing the source")
show("T = 3 forward / reversed", (lags(3), lags(3, True)), "{3, 3, 3} / {1, 3, 5}")
show("T = 8 means; shortest", (np.mean(lags(8)), np.mean(lags(8, True)), min(lags(8)), min(lags(8, True))), "8, 8; 8, 1")

# ==== §7 The training recipe
print("§7  The training recipe")
paper = [uniform_init(10, 20), uniform_init(20, 20)]
show("after uniformInit every parameter within ±0.08", all(np.abs(a).max() <= 0.08 for w in paper for a in w.values()), "True")
if torch is not None:
    print("  (PyTorch's own LSTM initialiser draws biases uniformly, with no forget bias of 1; Wolfram's sets it to 1.)")
g = np.array([6.0, 8.0])
show("clip (6, 8); leave (0.3, 0.4)", (clip_norm(g), clip_norm(np.array([0.3, 0.4]))), "(3, 4); (0.3, 0.4)")
show("cosine after clipping / clamping", (round(cosine(g, clip_norm(g)), 4), round(cosine(g, np.clip(g, -5, 5)), 4)), "1, 0.9899")
show("rate at 4.99, 5, 5.5, 7.4", [rate(e) for e in (4.99, 5, 5.5, 7.4)], "0.7, 0.35, 0.175, 0.021875")

# ==== §8 Beam search
print("§8  Beam search")


def toy(prefix, after_a=(0.3, 0.3, 0.4)):
    table = {"<s>": {"A": 0.6, "B": 0.4},
             "A": dict(zip(("A", "B", "<e>"), after_a)),
             "B": {"A": 0.025, "B": 0.025, "<e>": 0.95}}
    return {t: math.log(q) for t, q in table[prefix[-1]].items()}


for width in (1, 2):
    best = beam(toy, "<s>", "<e>", width, 6)[0]
    show(f"width {width}", (best[0], round(math.exp(best[1]), 4)), "A<e> 0.24" if width == 1 else "B<e> 0.38")

# ==== §9 How big is the paper’s model?
print("§9  How big is the paper's model?")
if torch is not None:
    n_torch = sum(p.numel() for p in torch.nn.LSTM(4, 6).parameters()) - 4 * 6   # torch keeps a second bias vector
    show("formula = library count (4 inputs, 6 cells)", lstm_params(4, 6) == n_torch, "True")
show("paper total", 160000 * 1000 + 80000 * 1000 + 8 * lstm_params(1000, 1000) + 80000 * 1000 + 80000, "384112000")

# ==== §10 Exercises
print("§10 Exercises")
h, c = lstm_step(w1, zero_state(1), np.array([-1.0]))
show("(1) x = −1: h′, c′", (round(h[0], 4), round(c[0], 4)), "−0.0652, −0.1745")
show("(2) T = 10", (lags(10), lags(10, True), np.mean(lags(10)), np.mean(lags(10, True))), "10s; 1, 3, …, 19; 10, 10")
show("(3) rate at 6.2", rate(6.2), "0.0875")
show("(4) two layers, 256 → 512 → 512", lstm_params(256, 512) + lstm_params(512, 512), "3674112")
for width in (1, 2):
    best = beam(lambda p: toy(p, (0.15, 0.15, 0.7)), "<s>", "<e>", width, 6)[0]
    show(f"(5) width {width}", (best[0], round(math.exp(best[1]), 4)), "A<e> 0.42")
