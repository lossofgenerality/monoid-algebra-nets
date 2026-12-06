"""python3 tools/units/build_code.py  ->  docs/units/<unit>-code.html (one per unit) and docs/units/code.html

Each code page sets a unit's Wolfram Language (the Input cells of its notebook, from tools/units/unitN.py) beside
its standalone Python twin (python/units/<unit>.py), section by section, with the same section numbers as the write-up.
The Python files are split at their "# ==== §n Title" lines. Run after build_docs.py and before build_glossary.py.
© Computational Classnotes · CC BY-NC-SA 4.0"""
import sys, re, html, pathlib, importlib, warnings
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sitekit import UNITS, DOC_CSS, SPY_JS, REPO, page, unit_strip, unit_list, prev_next

ROOT = HERE.parents[1]
MODULE = {1: 'unit1', 2: 'unit2', 3: 'unit3', 4: 'unit4'}

CODE_CSS = """
.view{display:flex;gap:6px;align-items:center;margin:0 0 14px;font-size:13.5px} .view span{color:var(--ccn-soft);margin-right:4px}
.view button{font:inherit;cursor:pointer;border:1px solid var(--ccn-line);background:var(--ccn-panel);color:var(--ccn-ink);border-radius:999px;padding:2px 12px}
.view button.on{background:var(--ccn-orange-tint);border-color:var(--ccn-orange);color:var(--ccn-orange-ink)}
.lang{margin:12px 0 4px;display:flex;align-items:baseline;gap:10px;font:600 12px var(--ccn-f-body);letter-spacing:.06em;text-transform:uppercase;color:var(--ccn-soft)}
.lang.wl::before,.lang.py::before{content:"";width:9px;height:9px;border-radius:2px;display:inline-block}
.lang.wl::before{background:var(--ccn-orange)} .lang.py::before{background:var(--ccn-blue)}
.lang small{font-weight:400;text-transform:none;letter-spacing:0}
.cell{position:relative;margin:0 0 10px}
.cell .sub{font-size:13px;color:var(--ccn-soft);margin:6px 0 3px}
pre{margin:0;background:var(--ccn-code);border:1px solid var(--ccn-line);border-radius:8px;padding:10px 12px;overflow-x:auto;
 font:13px/1.5 var(--ccn-f-mono);font-variant-ligatures:none;font-feature-settings:"liga" 0,"calt" 0;tab-size:4;white-space:pre}
pre.wl{border-left:3px solid var(--ccn-orange)} pre.py{border-left:3px solid var(--ccn-blue)}
pre .c{color:var(--ccn-soft);font-style:italic} pre .s{color:light-dark(#177373,#5fc4c4)}
.copy{position:absolute;top:6px;right:6px;font:12px var(--ccn-f-body);cursor:pointer;border:1px solid var(--ccn-line);background:var(--ccn-panel);
 color:var(--ccn-soft);border-radius:6px;padding:1px 8px;opacity:.75} .copy:hover{opacity:1}
.sec-link{font-size:13.5px;margin:-4px 0 6px} .sec-link a{color:var(--ccn-orange-ink)}
body.only-wl .py-part,body.only-py .wl-part{display:none}
.note{background:var(--ccn-panel);border:1px solid var(--ccn-line);border-radius:10px;padding:10px 14px;margin:10px 0;font-size:14.5px}
"""
CODE_JS = """<script>
document.querySelectorAll('.view button').forEach(function(b){b.addEventListener('click',function(){
 document.body.classList.remove('only-wl','only-py'); if(b.dataset.v)document.body.classList.add(b.dataset.v);
 document.querySelectorAll('.view button').forEach(function(x){x.classList.toggle('on',x===b)})})});
document.querySelectorAll('.copy').forEach(function(b){b.addEventListener('click',function(){
 var t=b.parentNode.querySelector('pre').innerText; navigator.clipboard.writeText(t).then(function(){b.textContent='Copied';
 setTimeout(function(){b.textContent='Copy'},1200)})})});
</script>"""

WL_TOKENS = re.compile(r'\(\*.*?\*\)|"(?:\\.|[^"\\])*"', re.S)
PY_TOKENS = re.compile(r'"""[\s\S]*?"""|#[^\n]*|f?"(?:\\.|[^"\\\n])*"|f?\'(?:\\.|[^\'\\\n])*\'')


def highlight(code, pattern, comment_start):
    out, i = [], 0
    for m in pattern.finditer(code):
        out.append(html.escape(code[i:m.start()]))
        t = m.group(0)
        cls = 'c' if t.startswith(comment_start) or t.startswith('"""') else 's'
        out.append('<span class="%s">%s</span>' % (cls, html.escape(t)))
        i = m.end()
    out.append(html.escape(code[i:]))
    return ''.join(out)


def wl_sections(n):
    """[(number, title, [(subsection or '', code), ...])] from the notebook's source module."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = importlib.import_module(MODULE[n])
    secs, sub = [], ''
    for style, text in m.CELLS:
        if style == 'Section':
            num, title = text.split('. ', 1)
            secs.append((int(num), title, []))
            sub = ''
        elif style == 'Subsection':
            sub = text
        elif style == 'Input' and secs:
            secs[-1][2].append((sub, text))
            sub = ''
    return secs


def py_sections(path):
    """{number: code} from the "# ==== §n Title" lines; the imports before §1 join §1."""
    src = path.read_text(encoding='utf-8')
    src = re.sub(r'^""".*?"""\n', '', src, count=1, flags=re.S).lstrip('\n')
    parts = re.split(r'^# ==== §(\d+) [^\n]*\n', src, flags=re.M)
    head, out = parts[0].rstrip() + '\n\n', {}
    for i in range(1, len(parts), 2):
        out[int(parts[i])] = parts[i + 1].strip('\n')
    out[1] = head + out.get(1, '')
    return out, re.match(r'"""(.*?)"""', path.read_text(encoding='utf-8'), re.S).group(1)


def block(lang, code, sub=''):
    pat, cs = (WL_TOKENS, '(*') if lang == 'wl' else (PY_TOKENS, '#')
    return ('<div class="cell">%s<button class="copy" type="button">Copy</button><pre class="%s">%s</pre></div>'
            % ('<div class="sub">%s</div>' % html.escape(sub) if sub else '', lang, highlight(code, pat, cs)))


def anchors(stem):
    f = ROOT / 'docs/units' / (stem + '.html')
    return {int(k): v for v, k in re.findall(r'<h2 id="([^"]+)">(\d+)\.', f.read_text(encoding='utf-8'))} if f.exists() else {}


VIEW = ('<div class="view"><span>Show</span><button type="button" class="on" data-v="">Both</button>'
        '<button type="button" data-v="only-wl">Wolfram</button><button type="button" data-v="only-py">Python</button></div>')

for n, stem, nb, py, title, sub, _ in UNITS:
    wl = wl_sections(n)
    pys, doc = py_sections(ROOT / 'python/units' / py)
    anc = anchors(stem)
    paras = [' '.join(q.split()) for q in doc.strip().split('\n\n')[1:]]    # the docstring after its title line
    about = ' '.join(q for q in paras if not q.startswith(('Run:', '©')))
    intro = ('<p class="lede">Every Input cell of the notebook <code>%s</code>, and its standalone Python twin <code>python/units/%s</code>, '
             'section by section. The section numbers are the write-up’s. Use <b>Show</b> to read one language at a time, and <b>Copy</b> to take a cell.</p>'
             '<div class="note"><b>Python.</b> %s Run it with <code>python3 python/units/%s</code>.</div>' % (nb, py, html.escape(about), py))
    secs, shown = [], []
    for num, stitle, cells in wl:
        sid = 'sec-%d' % num
        link = ('<p class="sec-link"><a href="%s.html#%s">Read §%d in the write-up</a></p>' % (stem, anc[num], num)) if num in anc else ''
        wpart = ('<div class="wl-part"><div class="lang wl">Wolfram Language <small>notebook §%d</small></div>%s</div>'
                 % (num, ''.join(block('wl', c, s) for s, c in cells))) if cells else ''
        ppart = ('<div class="py-part"><div class="lang py">Python <small>%s, §%d</small></div>%s</div>'
                 % (py, num, block('py', pys[num]))) if num in pys else ''
        if wpart or ppart:
            shown.append((num, stitle))
            secs.append('<h2 id="%s">%d. %s</h2>%s%s%s' % (sid, num, html.escape(stitle), link, wpart, ppart))
    side = ('<aside class="side"><h4>On this page</h4><ul>%s</ul>%s</aside>'
            % (''.join('<li><a href="#sec-%d">%d. %s</a></li>' % (num, num, html.escape(t)) for num, t in shown), unit_list(stem, '-code')))
    art = ('<article>%s<h1>Unit %d · %s — the code</h1>%s%s%s%s</article>'
           % (unit_strip(n, 'code'), n, html.escape(title), intro, VIEW, ''.join(secs), prev_next(n, '-code')))
    out = ROOT / 'docs/units' / (stem + '-code.html')
    out.write_text(page('Unit %d · %s — code' % (n, title), DOC_CSS + CODE_CSS, '<div class="doc">%s%s</div>' % (side, art), '../../',
                        ' Python: <a href="%s/blob/main/python/units/%s">%s</a>.' % (REPO, py, py), on='Code', wrap='')
                   .replace('</body>', CODE_JS + SPY_JS + '\n</body>'), encoding='utf-8')
    print(out.name, len(wl), 'sections')

# ---------- the code index: how to study the code in Wolfram and in Python ----------
rows = ''.join(
    '<tr><td>%d</td><td><a href="%s-code.html">%s</a></td><td><a href="../../%s" download>%s</a></td>'
    '<td><a href="../../python/units/%s" download>%s</a></td></tr>' % (n, s, html.escape(t), nb, nb, py, py)
    for n, s, nb, py, t, _, _ in UNITS)
body = """<article><h1>The code of the units</h1>
<p class="lede">Each unit’s code comes twice: as Wolfram Language, in the unit’s notebook, and as a standalone Python script that recomputes the same
sections and prints its results beside the values the Wolfram kernel returned. The code pages set the two side by side, section by section.</p>
<table><tr><th>Unit</th><th>Code page</th><th>Wolfram notebook</th><th>Python script</th></tr>%s</table>
<h2 id="wolfram">Studying in Wolfram</h2>
<ol><li>Open the notebook in Wolfram (the saved outputs were made with Wolfram 15.0). It is saved with its outputs, so it can be read without evaluating anything.</li>
<li>To run it, choose <i>Evaluation ▸ Quit Kernel ▸ Local</i>, then evaluate §1 Toolkit first: it defines every function. Then evaluate the sections in order.</li>
<li>To try a piece on its own, copy cells from the code page into a fresh notebook, after the §1 Toolkit cell.</li>
<li>Unit 4 trains a net (208 seconds in the notebook’s run). <code>unit4_build_your_own_nets.nb</code> holds the trained net: evaluate §1, then that notebook, to skip training.</li></ol>
<h2 id="python">Studying in Python</h2>
<ol><li>Python 3 (the scripts were run with Python 3.13, NumPy 2.5, SymPy 1.14 and PyTorch 2.15). Install what the scripts use: <code>pip install -r python/units/requirements.txt</code>
(NumPy for Units 1 and 3, SymPy for Unit 2, PyTorch for Unit 4; PyTorch is optional in Units 1 and 3).</li>
<li>Run a unit: <code>python3 python/units/unit1_seq2seq.py</code>. Each script runs top to bottom, one block per section, and prints
<code>(notebook: …)</code> after each result with the value Wolfram returned.</li>
<li>Unit 4 trains in about four minutes on a 4-core CPU and saves <code>unit4_own_net.pt</code>; <code>--load</code> reuses it.</li></ol>
<h2 id="differences">What differs between the twins</h2>
<ul><li><b>Library checks.</b> Where the notebook checks code written from arrays against Wolfram’s own layers (<code>LongShortTermMemoryLayer</code>,
<code>AttentionLayer</code>, <code>NormalizationLayer</code>), the Python checks the same arrays against PyTorch’s layers. Every such check holds in both.
PyTorch orders the LSTM gates i, f, g, o where Wolfram has i, f, o, g; the script reorders them.</li>
<li><b>Random numbers.</b> The two languages draw different random numbers, so sampled counts (for example the naive generator’s 314 and 3637 in Unit 2),
measured variances and trained scores agree in kind, not digit for digit. Every deterministic value agrees exactly.</li>
<li><b>Integration.</b> Unit 2’s forward data asks SymPy, not Wolfram, to integrate. Its <i>x</i> is declared real, so that log(eˣ) is <i>x</i>.</li>
<li><b>Training.</b> Unit 4 trains the same model (d = 32, 4 heads, 2 + 2 layers, label smoothing 0.1, warm-up 400, Adam β₂ = 0.98, 40 rounds of 64)
with PyTorch’s transformer layers, which are post-norm with ε = 0.001 as in Wolfram. Its scores are not those of the notebook.</li></ul>
</article>""" % rows
(ROOT / 'docs/units/code.html').write_text(page('The code of the units — TensorNets', DOC_CSS.replace('grid-template-columns:240px minmax(0,1fr)', 'grid-template-columns:1fr'),
                                                '<div class="doc">%s</div>' % body, '../../', on='Code', wrap=''), encoding='utf-8')
print('code.html')
