"""Build a separate comparison page. Never load personal examples or the all-word classifier."""
from pathlib import Path
import sys,json,shutil,hashlib
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'specialist'))
from samples import WORDS,BANK
DIST=ROOT/'simulator/dist'
assets=DIST/'open'
folds=json.loads((ROOT/'transfer/folds.json').read_text())
settings=json.loads((ROOT/'specialist/settings.json').read_text())
data=dict(words=BANK,folds=folds,rules=dict(visual=dict(indices=[])),decision=settings)
files={}
def copy_asset(name,source):
    b=source.read_bytes()
    files[name]=hashlib.sha256(b).hexdigest()[:12]
    shutil.copyfile(source,assets/name)
for f,test in enumerate(folds):
    for n in [5,50]:
        info=json.loads((HERE/f'fold-{f}-{n}.json').read_text())
        assert test==info['test'] and not set(test)&set(info['train']+info['validation'])
        name=f'fold-{f}-{n}.bin'
        copy_asset(name,HERE/name)
    name=f'fold-{f}.bias'
    copy_asset(name,HERE/name)
# Reuse the bundled public Quick, Draw! strokes in a clean checkout.
examples=json.loads((assets/'heldout-drawings.json').read_text())
assert set(examples)==set(WORDS)
data['versions']=files
worker=(ROOT/'simulator/vision-worker.js').read_text()
assert "bytes('offsets.bin')" in worker
worker=worker.replace("bytes('offsets.bin')","bytes(new URL(self.location.href).searchParams.get('bias'))")
(assets/'heldout-worker.js').write_text(worker)
template=(ROOT/'simulator/page.html').read_text()
prefix=template.split('<div class="right">')[0]
prefix=prefix.replace("script-src 'unsafe-inline';","script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; worker-src 'self' blob:; connect-src 'self';")
prefix=prefix.replace('Sketch Lab · Live guesses','Sketch Lab · Unseen words')
style=(ROOT/'simulator/style.css').read_text()+'\n'+(HERE/'lab.css').read_text()
prefix=prefix.replace('/*STYLE*/',style)
board=template[template.index('<section class="board panel"'):template.index('</section>')+10]
board=board.replace('Start drawing here','Choose your word').replace('Try a sun, a tree, or a bicycle.','All three models get the same drawing.')
board=board.replace('id="introArt"','id="introArt" class="picking"').replace('aria-label="Choose a word to draw" hidden','aria-label="Choose a word to draw"')
markup=(HERE/'lab.html').read_text().replace('<!--BOARD-->',board)
app=(ROOT/'open5000/app.js').read_text()
hybrid=(ROOT/'open5000/hybrid.js').read_text()
def extract(text,a,b):
    return text[text.index(a):text.index(b,text.index(a))]
parts=['const DATA='+json.dumps(data,separators=(',',':'))+';', (HERE.parent/'visual/visual.js').read_text(),
       (ROOT/'open5000/model.js').read_text(),extract(hybrid,'function softmaxVector','async function extractBoth'),
       extract(hybrid,'const largeCanvas','// Optional asset.'),extract(app,'function readMask','async function tick'),
       extract(app,'function segment','function renderActions'),extract(app,'function point','canvas.onpointerdown'),
       (HERE/'lab.js').read_text()]
html=prefix+markup+'\n<script>'+'\n'.join(parts)+'</script></body></html>'
tmp=DIST/'unseen.tmp';tmp.write_text(html);tmp.replace(DIST/'unseen.html')
print('Comparison page',len(html),'characters')
