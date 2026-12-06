"""python3 tools/units/build_docs.py docs/units/01-seq2seq.md [...] [--no-pdf]
python3 tools/units/build_docs.py DESIGN-tensornets.md            -> docs/design.html (its PDF is left as it is)

Writes <name>.html (MathML, in the site's frame: top bar, contents column, unit links) next to each unit's markdown,
and <name>.pdf (A4, headless Chrome) from a print copy in the house print style. --no-pdf skips the PDFs.
© Computational Classnotes · CC BY-NC-SA 4.0"""
import sys, subprocess, re, pathlib, html
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sitekit import BY_STEM, DOC_CSS, SPY_JS, REPO, page, unit_strip, unit_list, prev_next

ROOT = pathlib.Path(__file__).resolve().parents[2]
PRINT_CSS = (ROOT / 'tools/units/pdf-style.css').read_text(encoding='utf-8') + '''
body{max-width:860px;margin:0 auto;padding:28px 22px 60px;background:#fff}
img{max-width:100%;height:auto}
'''   # the PDFs keep the look they had when they were printed from the old screen pages


def plain(h):
    return html.unescape(re.sub(r'<[^>]+>', '', h)).replace('\n', ' ').strip()


def contents(body):
    """The h2 headings of a pandoc body, as links for the contents column."""
    return '<h4>On this page</h4><ul>' + ''.join(
        '<li><a href="#%s">%s</a></li>' % (i, html.escape(plain(t)))
        for i, t in re.findall(r'<h2 id="([^"]+)">(.*?)</h2>', body, re.S)) + '</ul>'


def print_pdf(p, title, body):
    tmp = p.with_name('.print-' + p.stem + '.html')
    tmp.write_text('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><title>%s — Computational Classnotes</title>'
                   '<style>%s</style></head><body>%s</body></html>\n' % (title, PRINT_CSS, body), encoding='utf-8')
    try:
        subprocess.run(['google-chrome', '--headless=new', '--no-sandbox', '--disable-gpu', '--no-pdf-header-footer',
                        '--print-to-pdf=%s' % p.with_suffix('.pdf'), tmp.as_uri()], capture_output=True, check=True, timeout=180)
    finally:
        tmp.unlink()


args = [a for a in sys.argv[1:] if not a.startswith('--')]
for md in args:
    p = pathlib.Path(md).resolve()
    body = subprocess.run(['pandoc', str(p), '--mathml', '-t', 'html5'], capture_output=True, text=True, check=True).stdout
    title = re.search(r'^# (.+)$', p.read_text(encoding='utf-8'), re.M).group(1)
    source = REPO + '/blob/main/' + str(p.relative_to(ROOT))
    if p.stem in BY_STEM:                       # a unit write-up
        n = BY_STEM[p.stem][0]
        side = '<aside class="side">%s%s</aside>' % (contents(body), unit_list(p.stem))
        art = '<article>%s%s%s</article>' % (unit_strip(n, 'writeup'), body, prev_next(n))
        out = p.with_suffix('.html')
        root, on = '../../', 'Units'
        extra = ' Source: <a href="%s">Markdown</a>.' % source
    else:                                       # the design document
        side = '<aside class="side">%s</aside>' % contents(body)
        strip = ('<nav class="strip"><span class="k">Design</span><a href="../DESIGN-tensornets.pdf">PDF</a>'
                 '<a href="%s">Markdown</a><a href="units/index.html">Units</a></nav>' % source)
        art = '<article>%s%s</article>' % (strip, body)
        out = ROOT / 'docs/design.html'
        root, on = '../', 'Design'
        extra = ''
    out.write_text(page(title, DOC_CSS, '<div class="doc">%s%s</div>' % (side, art), root, extra, on=on, wrap='')
                   .replace('</body>', SPY_JS + '\n</body>'), encoding='utf-8')
    print(out.name, end=' ')
    if p.stem in BY_STEM and '--no-pdf' not in sys.argv:
        print_pdf(p, title, body)
        print(p.with_suffix('.pdf').name, end='')
    print()
