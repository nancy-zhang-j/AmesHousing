from pathlib import Path
import re, html
import mistune
from bs4 import BeautifulSoup
root=Path(__file__).resolve().parent
src=(root/'article.md').read_text(encoding='utf-8')# Protect math and currency separately: article source uses dollar math delimiters.
# The explicit dollar-number-dollar forms are math; currency amounts are plain text.
maths=[]
def placeholder(tex, display=False):
    token=f'MATHTOKEN{len(maths):04d}END'
    maths.append((token, '<div class="math-block">\\['+html.escape(tex)+'\\]</div>' if display else '<span class="math-inline">\\('+html.escape(tex)+'\\)</span>'))
    return ('\n\n'+token+'\n\n') if display else token
src=re.sub(r'\$\$(.*?)\$\$',lambda m:placeholder(m.group(1).strip(),True),src,flags=re.S)
# currency numbers with no immediately following closing dollar; preserve numeric math.
src=re.sub(r'\$(\d[\d,.]*)(?![\d,.])(?=\s|[–—),.;]|$)',lambda m:'&#36;'+m.group(1),src)
src=re.sub(r'(?<!\\)\$([^$\n]+?)\$',lambda m:placeholder(m.group(1)),src)
md=mistune.create_markdown(escape=False,plugins=['table'])
body=md(src)
for token,value in maths:
    body=body.replace('<p>'+token+'</p>',value).replace(token,value)
soup=BeautifulSoup(body,'html.parser'); nav=[]
for h in soup.find_all(['h1','h2']):
    label=h.get_text(); slug=re.sub(r'[^a-z0-9]+','-',label.lower()).strip('-'); h['id']=slug
    nav.append(f'<a class="{"sub" if h.name=="h2" else "section"}" href="#{slug}">{html.escape(label)}</a>')
abstract='Living area is strongly associated with housing prices, but the estimated relationship changes substantially after adjustment. Using 1,460 recorded sales in Ames, Iowa, we compare simple and multiple least squares regression, evaluate held-out predictions, test quality-group interactions and examine sensitivity to influential observations. Controlling for quality, age and garage capacity reduces the estimated area coefficient by 47.6% and held-out mean absolute error by 27.6%. The evidence for different area slopes across quality groups remains inconclusive. We conclude with a preliminary neighborhood extension and directions for regularization and further validation.'
page='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="description" content="A technical research article on housing prices, regression inference, and prediction in Ames, Iowa."><title>Beyond Square Footage | Ames Housing</title><link rel="stylesheet" href="style.css"><script>window.MathJax={tex:{inlineMath:[['\\\\(','\\\\)']],displayMath:[['\\\\[','\\\\]']]},options:{skipHtmlTags:['script','noscript','style','textarea','pre','code']}};</script><script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script></head><body><header><a href="./">AMES HOUSING / RESEARCH ARTICLE</a><span>Graduate Regression Analysis · Fall 2026</span></header><div class="layout"><aside><details open><summary>Contents</summary><nav aria-label="Table of contents"><strong>Contents</strong>'''+''.join(nav)+'''</nav></details></aside><main><div class="eyebrow">Statistical learning · Applied regression</div><h1 class="hero">Beyond Square Footage: Understanding Residential Housing Prices Through Regression Analysis</h1><div class="authors">Kelian Nembo · Fatou Diaw · Nancy Zhang</div><div class="affiliation">Rutgers University — Graduate Regression Analysis, Fall 2026</div><div class="hero-links"><a href="code/phase1.ipynb">Python notebook ↓</a><a href="#5-1-phase-ii-from-housing-characteristics-to-neighborhood">Phase II research ↓</a><a href="#references">References ↓</a></div><section class="abstract"><div class="eyebrow">Abstract</div><p>'''+abstract+'''</p></section><article>'''+str(soup)+'''</article><footer>Kelian Nembo · Fatou Diaw · Nancy Zhang<br>Rutgers University · Graduate Regression Analysis · Fall 2026<br>Final Course Project — Ames Housing Data Analysis</footer></main></div></body></html>'''
(root/'docs/index.html').write_text(page, encoding='utf-8')
print('Rendered',len(maths),'math expressions;',len(nav),'contents links')