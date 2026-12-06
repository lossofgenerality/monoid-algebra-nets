"""Unit 3 · Attention, Part by Part — standalone Python.

The Python twin of the notebook unit3_transformer.nb, section by section.
Needs NumPy. PyTorch is optional: where the notebook checks our arrays
against Wolfram's own layers (AttentionLayer, NormalizationLayer, …), this
script checks them against PyTorch's (scaled_dot_product_attention,
MultiheadAttention, LayerNorm, TransformerEncoderLayer, …), and skips
those checks if PyTorch is missing.

Run:  python3 unit3_transformer.py
Every line prints what Python computed and, after "notebook:", what the
Wolfram kernel returned. Random inputs differ from Wolfram's, so measured
values such as variances agree only to their first digits.

© Computational Classnotes · CC BY-NC-SA 4.0
"""
import math
import numpy as np

try:
    import torch
except ImportError:
    torch = None

rng = np.random.default_rng(2017)


def plain(v):
    if isinstance(v, np.ndarray):
        return plain(v.tolist())
    if isinstance(v, (list, tuple)):
        return type(v)(plain(x) for x in v)
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if isinstance(v, np.generic):
        return v.item()
    return v


def show(label, value, notebook=None):
    print(f"  {label}: {plain(value)}" + (f"   (notebook: {notebook})" if notebook is not None else ""))


# ==== §1 Toolkit
def close(a, b, tol=1e-5):
    return bool(np.max(np.abs(np.asarray(a) - np.asarray(b))) < tol)


def softmax_rows(m):
    e = np.exp(m - m.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def sdpa(q, k, v, mask=None):
    """Scaled dot-product attention: softmax(q kᵀ/√dₖ + mask) v (§3)."""
    s = q @ k.T / math.sqrt(k.shape[-1])
    if mask is not None:
        s = s + mask
    return softmax_rows(s) @ v


def causal_mask(n):
    return np.triu(np.full((n, n), -1e9), 1)


def pad_mask(nq, nk, valid):
    m = np.zeros((nq, nk))
    m[:, valid:] = -1e9
    return m


def linear(p, x):
    """x Wᵀ + b, with W and b as stored in a layer (out × in, out)."""
    return x @ p["W"].T + p["b"]


def random_linear(n_out, n_in):
    a = 1 / math.sqrt(n_in)
    return {"W": rng.uniform(-a, a, (n_out, n_in)), "b": rng.uniform(-a, a, n_out)}


def random_mha(d):
    return {k: random_linear(d, d) for k in ("q", "k", "v", "o")}


def mha(p, h, x, m, causal=False):
    """Multi-head attention from arrays: project, split into h heads, attend, join, project (§6)."""
    q, k, v = linear(p["q"], x), linear(p["k"], m), linear(p["v"], m)
    dk = q.shape[1] // h
    heads = [sdpa(q[:, i * dk:(i + 1) * dk], k[:, i * dk:(i + 1) * dk], v[:, i * dk:(i + 1) * dk],
                  causal_mask(len(x)) if causal else None) for i in range(h)]
    return linear(p["o"], np.concatenate(heads, axis=1))


def freq(d):
    return np.repeat(1.0 / 10000.0 ** (2 * np.arange(d // 2) / d), 2)


def phase(d):
    return np.where(np.arange(d) % 2 == 0, 0.0, math.pi / 2)    # cos x = sin(x + π/2)


def pe(n, d):
    """Sinusoidal position codes: row pos is sin(pos ω + φ) (§7)."""
    return np.sin(np.arange(n)[:, None] * freq(d) + phase(d))


def shift_matrix(k, d):
    """The rotation that takes PE(pos) to PE(pos + k), the same for every pos."""
    m = np.zeros((d, d))
    for i, w in enumerate(freq(d)[::2]):
        c, s = math.cos(k * w), math.sin(k * w)
        m[2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[c, s], [-s, c]]
    return m


def ffn(p, x):
    return linear(p["2"], np.maximum(0, linear(p["1"], x)))


def layer_norm(p, x, eps=1e-3):
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return p["g"] * (x - mu) / np.sqrt(var + eps) + p["b"]


def random_ln(d):
    return {"g": rng.uniform(0.5, 1.5, d), "b": rng.uniform(-0.2, 0.2, d)}


def random_encoder_layer(d, dff):
    return {"att": random_mha(d), "ln1": random_ln(d), "ffn": {"1": random_linear(dff, d), "2": random_linear(d, dff)}, "ln2": random_ln(d)}


def random_decoder_layer(d, dff):
    return {"self": random_mha(d), "ln1": random_ln(d), "cross": random_mha(d), "ln2": random_ln(d),
            "ffn": {"1": random_linear(dff, d), "2": random_linear(d, dff)}, "ln3": random_ln(d)}


def encoder_layer(p, h, x):
    """Post-norm, as in the paper: LayerNorm(x + Sublayer(x)) (§9)."""
    x1 = layer_norm(p["ln1"], x + mha(p["att"], h, x, x))
    return layer_norm(p["ln2"], x1 + ffn(p["ffn"], x1))


def decoder_layer(p, h, y, mem):
    y1 = layer_norm(p["ln1"], y + mha(p["self"], h, y, y, causal=True))
    y2 = layer_norm(p["ln2"], y1 + mha(p["cross"], h, y1, mem))
    return layer_norm(p["ln3"], y2 + ffn(p["ffn"], y2))


def smooth_target(k, K, eps=0.1):
    """Label smoothing: (1 − ε)·onehot(k) + ε/K (k counts from 1, as in the notebook)."""
    t = np.full(K, eps / K)
    t[k - 1] += 1 - eps
    return t


def cross_entropy(q, p):
    return float(-q @ np.log(p))


def warm_rate(step, d=512, warmup=4000):
    return d ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


def length_penalty(n, alpha=0.6):
    return ((5 + n) / 6) ** alpha


def mha_params(d):
    return 4 * (d * d + d)


def layer_params(d, dff):
    return {"attention": mha_params(d), "FFN": d * dff + dff + dff * d + d, "LayerNorm": 2 * d}


# --- copying our arrays into PyTorch modules, for the library checks
def T(a):
    return torch.tensor(a)


def torch_mha(p, h):
    d = p["q"]["W"].shape[0]
    m = torch.nn.MultiheadAttention(d, h, batch_first=True, dtype=torch.float64)
    with torch.no_grad():
        m.in_proj_weight.copy_(T(np.concatenate([p[k]["W"] for k in "qkv"])))
        m.in_proj_bias.copy_(T(np.concatenate([p[k]["b"] for k in "qkv"])))
        m.out_proj.weight.copy_(T(p["o"]["W"]))
        m.out_proj.bias.copy_(T(p["o"]["b"]))
    return m


def copy_linear(mod, p):
    mod.weight.copy_(T(p["W"]))
    mod.bias.copy_(T(p["b"]))


def copy_ln(mod, p):
    mod.weight.copy_(T(p["g"]))
    mod.bias.copy_(T(p["b"]))


def torch_layer(p, h, dff, decoder=False):
    d = p["ln1"]["g"].shape[0]
    cls = torch.nn.TransformerDecoderLayer if decoder else torch.nn.TransformerEncoderLayer
    m = cls(d, h, dff, dropout=0.0, layer_norm_eps=1e-3, batch_first=True, norm_first=False, dtype=torch.float64)
    with torch.no_grad():
        for name, att in (("self_attn", "self" if decoder else "att"), ("multihead_attn", "cross")):
            if hasattr(m, name) and att in p:
                src = torch_mha(p[att], h)
                getattr(m, name).load_state_dict(src.state_dict())
        copy_linear(m.linear1, p["ffn"]["1"])
        copy_linear(m.linear2, p["ffn"]["2"])
        for i in (1, 2, 3):
            if hasattr(m, f"norm{i}"):
                copy_ln(getattr(m, f"norm{i}"), p[f"ln{i}"])
    return m.eval()


# ==== §2 The idea: attention instead of recurrence
print("§2  The transformer (Fig. 1 is a drawing; nothing to compute)")

# ==== §3 Scaled dot-product attention
print("§3  Scaled dot-product attention")
e2 = np.eye(2)
show("one query, two keys", np.round(sdpa(np.array([[1.0, 0.0]]), e2, e2), 3), "(0.670, 0.330)")
q, k, v = rng.uniform(-1, 1, (4, 6)), rng.uniform(-1, 1, (7, 6)), rng.uniform(-1, 1, (7, 3))
checks = []
if torch is not None:
    checks.append(close(sdpa(q, k, v), torch.nn.functional.scaled_dot_product_attention(T(q), T(k), T(v)).numpy(), 1e-12))
checks.append(close(softmax_rows(q @ k.T / math.sqrt(6)).sum(axis=1), np.ones(4), 1e-12))
show("arrays = library attention; rows sum to 1", tuple(checks), "True, True")

# ==== §4 Why divide by √dₖ
print("§4  Why divide by √dₖ")
qs, ks = rng.standard_normal((20000, 64)), rng.standard_normal((20000, 64))
dots = (qs * ks).sum(axis=1)
show("Var(q·k), Var(q·k/8)", (round(dots.var(ddof=1), 2), round((dots / 8).var(ddof=1), 4)), "63.6, 0.994")


def largest(d, scale):
    return np.mean([softmax_rows(rng.standard_normal(d) @ rng.standard_normal((10, d)).T / scale).max() for _ in range(1500)])


for d in (1, 4, 16, 64, 256):
    print(f"    dₖ = {d:>3}: mean largest weight unscaled {largest(d, 1.0):.3f}, scaled {largest(d, math.sqrt(d)):.3f}")
show("at dₖ = 64: unscaled > 0.75, scaled < 0.6", (largest(64, 1.0) > 0.75, largest(64, 8.0) < 0.6), "True, True")

# ==== §5 Masks
print("§5  Masks")
n = 6
q6, k6, v6 = rng.uniform(-1, 1, (n, 4)), rng.uniform(-1, 1, (n, 4)), rng.uniform(-1, 1, (n, 3))
print("    causal weights (rows: queries):")
for row in softmax_rows(q6 @ k6.T / 2 + causal_mask(n)):
    print("     " + " ".join(f"{w:4.2f}" for w in row))
out6 = sdpa(q6, k6, v6, causal_mask(n))
k2, v2 = k6.copy(), v6.copy()
k2[4:], v2[4:] = rng.uniform(-1, 1, (2, 4)), rng.uniform(-1, 1, (2, 3))
checks = [close(sdpa(q6, k2, v2, causal_mask(n))[:4], out6[:4], 1e-12)]
if torch is not None:
    checks.append(close(out6, torch.nn.functional.scaled_dot_product_attention(T(q6), T(k6), T(v6), is_causal=True).numpy()))
checks.append(close(sdpa(q6, k6, v6, pad_mask(n, n, 4)), sdpa(q6, k2, v2, pad_mask(n, n, 4)), 1e-12))
show("causal outputs unchanged; = library causal; padding ignored", tuple(checks), "True, True, True")

# ==== §6 Multi-head attention
print("§6  Multi-head attention")
p16 = random_mha(16)
x, m = rng.uniform(-1, 1, (5, 16)), rng.uniform(-1, 1, (7, 16))
checks = []
if torch is not None:
    tm = torch_mha(p16, 4)
    with torch.no_grad():
        checks.append(close(mha(p16, 4, x, m), tm(T(x)[None], T(m)[None], T(m)[None])[0][0].numpy()))
        cm = torch.nn.Transformer.generate_square_subsequent_mask(5, dtype=torch.float64)
        checks.append(close(mha(p16, 4, x, x, True), tm(T(x)[None], T(x)[None], T(x)[None], attn_mask=cm)[0][0].numpy()))
        count = lambda mod: sum(t.numel() for t in mod.parameters())
        checks.append(count(tm) == mha_params(16) == count(torch.nn.MultiheadAttention(16, 1)))
checks.append(mha_params(512))
show("arrays = library, plain and causal; parameters 4(d² + d) for any h; base model", tuple(checks), "True, True, True, 1050624")

# ==== §7 Positional encoding
print("§7  Positional encoding")
show("PE(1), dmodel = 4", np.round(pe(2, 4)[1], 5), "(0.8415, 0.5403, 0.0100, 0.99995)")
p100 = pe(100, 64)
rot = all(close((shift_matrix(s, 64) @ p100[:100 - s].T).T, p100[s:], 1e-9) for s in (1, 5, 17))
dd = [p100[p] @ p100[p + 7] for p in range(90)]
xx = rng.uniform(-1, 1, (12, 64))
show("shifts are rotations; PE(pos)·PE(pos+7) constant; the first codes do not depend on the length",
     (rot, max(dd) - min(dd) < 1e-9, close((xx + pe(12, 64))[:3], xx[:3] + pe(3, 64), 1e-12)),
     "True, True, True")

# ==== §8 Feed-forward, residual and LayerNorm
print("§8  Feed-forward, residual and LayerNorm")
ones = {"g": np.ones(3), "b": np.zeros(3)}
show("LayerNorm (1, 2, 3), ε = 0.001", np.round(layer_norm(ones, np.array([[1.0, 2.0, 3.0]])), 4), "(−1.2238, 0, 1.2238); 0.001")
checks = []
if torch is not None:
    pf = {"1": random_linear(64, 16), "2": random_linear(16, 64)}
    tf = torch.nn.Sequential(torch.nn.Linear(16, 64, dtype=torch.float64), torch.nn.ReLU(), torch.nn.Linear(64, 16, dtype=torch.float64))
    pl = random_ln(8)
    tl = torch.nn.LayerNorm(8, eps=1e-3, dtype=torch.float64)
    with torch.no_grad():
        copy_linear(tf[0], pf["1"])
        copy_linear(tf[2], pf["2"])
        copy_ln(tl, pl)
        xf, xl = rng.uniform(-1, 1, (5, 16)), rng.uniform(-2, 2, (5, 8))
        checks += [close(ffn(pf, xf), tf(T(xf)).numpy()), close(layer_norm(pl, xl), tl(T(xl)).numpy(), 1e-10)]
    show("FFN = library; LayerNorm = library", tuple(checks), "True, True")

# ==== §9 One encoder layer and one decoder layer
print("§9  One encoder layer and one decoder layer")
pe_l, pd_l = random_encoder_layer(16, 32), random_decoder_layer(16, 32)
xs, ys = rng.uniform(-1, 1, (6, 16)), rng.uniform(-1, 1, (4, 16))
mem = encoder_layer(pe_l, 4, xs)
checks = []
if torch is not None:
    te, td = torch_layer(pe_l, 4, 32), torch_layer(pd_l, 4, 32, decoder=True)
    with torch.no_grad():
        checks.append(close(mem, te(T(xs)[None])[0].numpy(), 1e-10))
        cm = torch.nn.Transformer.generate_square_subsequent_mask(4, dtype=torch.float64)
        checks.append(close(decoder_layer(pd_l, 4, ys, mem), td(T(ys)[None], T(mem)[None], tgt_mask=cm)[0].numpy(), 1e-10))
ys2 = ys.copy()
ys2[3] = rng.uniform(-1, 1, 16)
checks.append(close(decoder_layer(pd_l, 4, ys, mem)[:3], decoder_layer(pd_l, 4, ys2, mem)[:3], 1e-12))
show("encoder layer, decoder layer = library; decoder causal", tuple(checks), "True, True, True")

# ==== §10 Shared embeddings, multiplied by √dmodel
print("§10 Shared embeddings")
if torch is not None:
    emb = torch.nn.Embedding(20, 8)
    out = torch.nn.Linear(8, 20)
    out.weight = emb.weight                     # one array for both
    unique = {id(t): t for t in list(emb.parameters()) + list(out.parameters())}
    show("one array; parameters", (out.weight is emb.weight, sum(t.numel() for t in unique.values())), "True; 180")
else:
    show("parameters: 20 × 8 shared + 20 output biases", 20 * 8 + 20, "180")

# ==== §11 Label smoothing
print("§11 Label smoothing")
q4 = smooth_target(3, 4)
show("smoothed target; loss at q; loss when 99.9 % sure",
     (np.round(q4, 3), round(cross_entropy(q4, q4), 5), round(cross_entropy(q4, np.array([1 / 3000, 1 / 3000, 0.999, 1 / 3000])), 5)),
     "(0.025, 0.025, 0.925, 0.025); 0.34878; 0.60140")
s_grid = np.linspace(0.3, 0.999, 7000)
losses = [cross_entropy(q4, np.array([(1 - s) / 3, (1 - s) / 3, s, (1 - s) / 3])) for s in s_grid]
show("the loss is lowest at", round(float(s_grid[int(np.argmin(losses))]), 3), "0.925")

# ==== §12 The warm-up learning-rate schedule
print("§12 Warm-up")
show("peak at step 4000; rises before, falls after", (round(warm_rate(4000), 7), warm_rate(3999) < warm_rate(4000) > warm_rate(4001)), "0.000699; True")

# ==== §13 Beam search with a length penalty
print("§13 Length penalty")
show("lp(2), lp(8), −2.0/lp(2), −2.6/lp(8)", [round(t, 4) for t in (length_penalty(2), length_penalty(8), -2.0 / length_penalty(2), -2.6 / length_penalty(8))],
     "1.097, 1.590, −1.823, −1.635")

# ==== §14 How big is the base model?
print("§14 How big is the base model?")
p = layer_params(512, 2048)
total = 6 * (p["attention"] + p["FFN"] + 2 * p["LayerNorm"]) + 6 * (2 * p["attention"] + p["FFN"] + 3 * p["LayerNorm"]) + 37000 * 512 + 37000
show("per-layer counts; total", (p, total), "1050624, 2099712, 1024; 63119496")
if torch is not None:
    qp = layer_params(16, 32)
    cnt = lambda mod: sum(t.numel() for t in mod.parameters())
    show("formulas = library counts (d = 16, dff = 32)",
         cnt(torch_layer(pe_l, 4, 32)) == qp["attention"] + qp["FFN"] + 2 * qp["LayerNorm"]
         and cnt(torch_layer(pd_l, 4, 32, True)) == 2 * qp["attention"] + qp["FFN"] + 3 * qp["LayerNorm"], "True")

# ==== §15 Exercises
print("§15 Exercises")
lo, hi = 4000.0, 100000.0                      # bisection for warm_rate(s) = peak/2 after the peak
for _ in range(200):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if warm_rate(mid) > warm_rate(4000) / 2 else (lo, mid)
show("(1) q = (2, 0)", np.round(sdpa(np.array([[2.0, 0.0]]), e2, e2), 3), "(0.804, 0.196)")
show("(2) √16", math.sqrt(16), "4")
show("(3) PE(2), dmodel = 4", np.round(pe(3, 4)[2], 4), "(0.909, −0.416, 0.020, 0.9998)")
show("(4) smoothed target, K = 10, right class", round(smooth_target(1, 10)[0], 4), "0.91")
show("(5) step where the rate is half the peak", round(lo, 3), "16000")
