"""The shared frame of every page of the site: top bar, unit list, page shell and the CSS for long documents.
Imported by build_docs.py (write-ups, design), build_code.py (code pages) and build_glossary.py (glossary, units index, net diagrams).
© Computational Classnotes · CC BY-NC-SA 4.0"""
import html

REPO = 'https://github.com/lossofgenerality/monoid-algebra-nets'
EDITOR = 'https://lossofgenerality.github.io/ccn-nets/editor/net-diagram-editor.html?example='
# (number, write-up stem, notebook, Python script, title, subtitle, diagram example or None)
UNITS = [
    (1, '01-seq2seq', 'unit1_seq2seq.nb', 'unit1_seq2seq.py', 'Reading a sequence, writing a sequence',
     'Deep LSTMs as encoder and decoder (Sutskever, Vinyals and Le, 2014)', 'seq2seq'),
    (2, '02-symbolic-data', 'unit2_symbolic_data.nb', 'unit2_symbolic_data.py', 'Mathematics as data',
     'Prefix notation, fair sampling of trees, checked answers (Lample and Charton, 2019)', None),
    (3, '03-transformer', 'unit3_transformer.nb', 'unit3_transformer.py', 'Attention, part by part',
     'The transformer from plain arrays and primitive layers (Vaswani et al., 2017)', 'transformer'),
    (4, '04-build-your-own', 'unit4_build_your_own.nb', 'unit4_build_your_own.py', 'Building our own net',
     'A transformer that expands ⨂/⨁ expressions, assembled from Units 1–3', 'ownet'),
]
BY_STEM = {u[1]: u for u in UNITS}

TOKENS_CSS = """
*{box-sizing:border-box} body{margin:0;background:var(--ccn-page);color:var(--ccn-ink);font:16px/1.55 var(--ccn-f-body)}
.top{display:flex;flex-wrap:wrap;gap:6px 18px;align-items:baseline;max-width:920px;margin:0 auto;padding:16px 20px;border-bottom:1px solid var(--ccn-line)}
.wm{font:700 20px/1.1 var(--ccn-f-display);letter-spacing:-.01em;white-space:nowrap;color:inherit;text-decoration:none} .wm b{color:var(--ccn-orange-ink)}
.top a.l{color:var(--ccn-soft);font-size:14px} .top a.l:first-of-type{margin-left:auto} .top a.l.on{color:var(--ccn-orange-ink)}
main{max-width:920px;margin:0 auto;padding:22px 20px 40px}
h1{font:700 clamp(24px,2.4vw,28px)/1.15 var(--ccn-f-display);margin:0 0 6px} .lede{color:var(--ccn-soft);font-size:15px;margin:0 0 16px;max-width:72ch}
footer{max-width:920px;margin:0 auto;padding:16px 20px 40px;color:var(--ccn-soft);font-size:13.5px;border-top:1px solid var(--ccn-line)} footer a{color:inherit}
"""

# long documents (write-ups, design, code pages): a contents column beside the text
DOC_CSS = """
.top,footer{max-width:1240px}
.doc{max-width:1240px;margin:0 auto;padding:22px 20px 40px;display:grid;grid-template-columns:240px minmax(0,1fr);gap:36px}
.side{position:sticky;top:0;align-self:start;max-height:100vh;overflow:auto;padding:4px 0 24px;font-size:13.5px;line-height:1.45}
.side h4{font:600 12px var(--ccn-f-body);letter-spacing:.06em;text-transform:uppercase;color:var(--ccn-soft);margin:14px 0 6px}
.side ol,.side ul{list-style:none;margin:0;padding:0}
.side li{margin:0} .side a{display:block;padding:3px 8px;border-left:2px solid transparent;color:var(--ccn-ink);text-decoration:none}
.side a:hover{border-left-color:var(--ccn-line)} .side a.on{border-left-color:var(--ccn-orange);color:var(--ccn-orange-ink);font-weight:600}
.side .units a small{display:block;color:var(--ccn-soft);font-size:12px}
article{min-width:0;max-width:820px}
.strip{display:flex;flex-wrap:wrap;gap:6px 8px;margin:0 0 16px;font-size:13.5px}
.strip .k{color:var(--ccn-soft);margin-right:4px;align-self:center}
.strip a{color:var(--ccn-orange-ink);text-decoration:none;border:1px solid var(--ccn-line);background:var(--ccn-panel);border-radius:999px;padding:2px 11px}
.strip a.on{background:var(--ccn-orange-tint);border-color:var(--ccn-orange)}
article h1{font:700 clamp(26px,3vw,34px)/1.15 var(--ccn-f-display);margin:0 0 6px}
article h2{font:700 22px/1.25 var(--ccn-f-display);margin:34px 0 10px;padding-top:6px;border-top:1px solid var(--ccn-line);scroll-margin-top:12px}
article h3{font:600 17px/1.3 var(--ccn-f-body);margin:22px 0 8px;scroll-margin-top:12px}
article p,article li{max-width:76ch} article a{color:var(--ccn-orange-ink)}
article code{font:14px var(--ccn-f-mono);font-variant-ligatures:none;background:var(--ccn-code);border:1px solid var(--ccn-line);border-radius:5px;padding:0 4px}
article table{border-collapse:collapse;margin:12px 0;font-size:14.5px;display:block;overflow-x:auto;max-width:100%}
article th,article td{border:1px solid var(--ccn-line);padding:5px 9px;text-align:left;vertical-align:top}
article th{background:var(--ccn-panel)}
article img{max-width:100%;height:auto;display:block;margin:12px auto;background:#fff;border:1px solid var(--ccn-line);border-radius:8px;padding:6px}
article figure{margin:14px 0} article figcaption{display:none}
article math[display=block]{display:block;overflow-x:auto;margin:10px 0;font-size:1.08em}
article hr{border:0;border-top:1px solid var(--ccn-line);margin:28px 0 12px}
article blockquote{margin:12px 0;padding:8px 14px;border-left:3px solid var(--ccn-orange);background:var(--ccn-orange-tint)}
.pn{display:flex;justify-content:space-between;gap:12px;margin-top:36px;padding-top:14px;border-top:1px solid var(--ccn-line);font-size:14px}
.pn a{color:var(--ccn-orange-ink);text-decoration:none} .pn small{display:block;color:var(--ccn-soft)}
.pn .nx{text-align:right;margin-left:auto}
@media (max-width:900px){.doc{grid-template-columns:1fr;gap:8px}.side{order:2;position:static;max-height:none;border-top:1px solid var(--ccn-line);padding-top:10px}}
@media print{.top,.side,.strip,.pn,footer{display:none}.doc{display:block}}
"""

SPY_JS = """<script>
(function(){var links=[].slice.call(document.querySelectorAll('.side a[href^="#"]'));
var map=links.map(function(a){return [a,document.getElementById(decodeURIComponent(a.getAttribute('href').slice(1)))]}).filter(function(p){return p[1]});
function f(){var y=window.scrollY+80,cur=null;map.forEach(function(p){if(p[1].getBoundingClientRect().top+window.scrollY<=y)cur=p[0]});
links.forEach(function(a){a.classList.toggle('on',a===cur)})}
window.addEventListener('scroll',f,{passive:true});f()})();
</script>"""


def top(root, on=''):
    """The top bar. root is the path back to the site root ('' , '../' or '../../'); on names the current section."""
    items = [('Units', 'docs/units/index.html'), ('Code', 'docs/units/code.html'), ('Search', 'search.html'),
             ('Glossary', 'docs/glossary.html'), ('Net diagrams', 'docs/net-diagrams.html'), ('Design', 'docs/design.html')]
    return ('<div class="top"><a class="wm" href="%sdocs/units/index.html">Tensor<b>Nets</b></a>' % root
            + ''.join('<a class="l%s" href="%s%s">%s</a>' % (' on' if n == on else '', root, h, n) for n, h in items) + '</div>')


def page(title, css, body, root, extra='', on='', head='', wrap='main'):
    """A whole page. wrap='main' puts body in <main>; wrap='' leaves the layout to the body (long documents)."""
    inner = '<%s>%s</%s>' % (wrap, body, wrap) if wrap else body
    return ('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">\n'
            '<title>%s · Computational Classnotes</title>\n<link rel="stylesheet" href="%sbrand/ccn-tokens.css">\n<style>%s%s</style>%s</head><body>\n%s\n%s\n'
            '<footer>Part of <a href="%s">lossofgenerality/monoid-algebra-nets</a>.%s<br>© Computational Classnotes · CC BY-NC-SA 4.0</footer>\n</body></html>\n'
            % (html.escape(title), root, TOKENS_CSS, css, head, top(root, on), inner, REPO, extra))


def unit_strip(n, current, root='../../'):
    """The row of links under a unit's title: write-up, code, PDF, notebook, Python, diagram."""
    u = UNITS[n - 1]
    links = [('Write-up', '%s.html' % u[1], 'writeup'), ('Code: Wolfram + Python', '%s-code.html' % u[1], 'code'),
             ('PDF', '%s.pdf' % u[1], ''), ('Notebook', root + u[2], ''), ('Python script', root + 'python/units/' + u[3], '')]
    if u[6]:
        links.append(('Net diagram', EDITOR + u[6], ''))
    return ('<nav class="strip"><span class="k">Unit %d of %d</span>' % (n, len(UNITS))
            + ''.join('<a%s href="%s"%s>%s</a>' % (' class="on"' if k == current else '', h,
                                                   ' download' if h.endswith(('.nb', '.py')) else '', t) for t, h, k in links) + '</nav>')


def unit_list(current_stem, suffix=''):
    """The four units, for the contents column; suffix '' links write-ups, '-code' links code pages."""
    return ('<h4>Units</h4><ol class="units">' + ''.join(
        '<li><a%s href="%s%s.html">Unit %d<small>%s</small></a></li>' % (' class="on"' if s == current_stem else '', s, suffix, n, html.escape(t))
        for n, s, _, _, t, _, _ in UNITS) + '</ol>')


def prev_next(n, suffix=''):
    out = '<nav class="pn">'
    if n > 1:
        p = UNITS[n - 2]
        out += '<a href="%s%s.html"><small>← Unit %d</small>%s</a>' % (p[1], suffix, p[0], html.escape(p[4]))
    if n < len(UNITS):
        q = UNITS[n]
        out += '<a class="nx" href="%s%s.html"><small>Unit %d →</small>%s</a>' % (q[1], suffix, q[0], html.escape(q[4]))
    return out + '</nav>'
