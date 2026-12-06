# The units in Python

*6 December 2026 · Computational Classnotes*

Each of the four units of learning has a standalone Python twin of its notebook. A script runs top to bottom, one block per section, with the same section numbers as the notebook and the write-up. After each result it prints `(notebook: …)` with the value the Wolfram kernel returned, so the two can be compared line by line.

| Script | Notebook | Needs | Runs in |
|---|---|---|---|
| `unit1_seq2seq.py` | `unit1_seq2seq.nb` | NumPy (PyTorch optional) | 2 s |
| `unit2_symbolic_data.py` | `unit2_symbolic_data.nb` | SymPy | 10 s |
| `unit3_transformer.py` | `unit3_transformer.nb` | NumPy (PyTorch optional) | 2 s |
| `unit4_build_your_own.py` | `unit4_build_your_own.nb` | PyTorch | 4 min (training), 6 s with `--load` |

```
pip install -r python/units/requirements.txt
python3 python/units/unit1_seq2seq.py
python3 python/units/unit4_build_your_own.py --load    # uses the saved net unit4_own_net.pt
```

The code pages of the site set each script beside the notebook's Wolfram code, section by section: https://lossofgenerality.github.io/monoid-algebra-nets/docs/units/code.html

## What differs from the notebooks

- Where a notebook checks code written from arrays against Wolfram's own layers, the script checks the same arrays against PyTorch's layers (`nn.LSTM`, `scaled_dot_product_attention`, `nn.MultiheadAttention`, `nn.LayerNorm`, `nn.TransformerEncoderLayer`, `nn.TransformerDecoderLayer`). Without PyTorch, Units 1 and 3 skip those checks and run the rest.
- Random numbers differ, so sampled counts, measured variances and trained scores agree in kind, not digit for digit. Every deterministic value agrees exactly.
- Unit 2 asks SymPy to integrate, and declares x real, so that log(eˣ) is x.
- Unit 4 trains the notebook's model with PyTorch. `unit4_own_net.pt` is the net trained by the script, which `--load` reuses.

Results of the run of 6 December 2026 (Python 3.13, NumPy 2.5, SymPy 1.14, PyTorch 2.15, 4-core CPU): every check returns True, as in the notebooks. Unit 4's net verified 99 of 100 test answers with each decoding (the notebook's net: 86, 84 and 87 top answers, 94 and 97 in the beam).

---

© Computational Classnotes · CC BY-NC-SA 4.0
