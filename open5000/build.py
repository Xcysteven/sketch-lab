"""Bundle Sketch Lab with local CLIP assets, retaining the original 250-word mode."""
from pathlib import Path
import hashlib,json,shutil
HERE=Path(__file__).resolve().parent
SIM=HERE.parent/'simulator'
DIST=SIM/'dist'
assets=DIST/'open'
words=(HERE/'words.txt').read_text().splitlines()
data=json.loads((DIST/'classic.html').read_text().split('const DATA=')[1].split(';\n')[0])
assert data['words']==words[:250] and len(set(words))==len(words)==5000
assert (assets/'labels.bin').stat().st_size==5000*512*4
assert (assets/'offsets.bin').stat().st_size==5000*4
assert (assets/'vision.onnx').stat().st_size==89117001
data['words']=words
# The picker can change without reordering a single row of the model.
everyday={}
for block in (HERE/'common.txt').read_text().strip().split('\n\n'):
    title,*items=block.splitlines()
    assert title.startswith('# ') and title[2:] not in everyday and len(items)>24
    everyday[title[2:]]=items
common=[w for group in everyday.values() for w in group]
assert len(everyday)>=3 and len(set(common))==len(common) and set(common)<=set(words)
data['everyday']=everyday
specialist=HERE.parent/'specialist'
rule=json.loads((specialist/'browser.json').read_text())
settings=json.loads((specialist/'settings.json').read_text())
assert [words[i] for i in rule['indices']]==(specialist/'words.txt').read_text().splitlines()
assert rule['classes']==len(set(rule['indices']))==331
assert len(set(common).intersection(words[i] for i in rule['indices']))>24
data['rules']={'visual':rule}
data['decision']=settings
temporal=HERE.parent/'temporal'
data['temporal']=json.loads((temporal/'weights.json').read_text())
data['temporal']['thresholds']=json.loads((temporal/'thresholds.json').read_text())
visual=temporal/'visual'
data['visualVersion']=hashlib.sha256((visual/'visual.bin').read_bytes()).hexdigest()[:12]
shutil.copyfile(visual/'visual.bin',assets/'visual.bin')
data['version']=hashlib.sha256((rule['weights']+','.join(words)+json.dumps(settings,sort_keys=True)).encode()+(assets/'offsets.bin').read_bytes()).hexdigest()[:12]
shutil.copyfile(SIM/'vision-worker.js',assets/'vision-worker.js')
html=(SIM/'page.html').read_text().replace("script-src 'unsafe-inline';","script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; worker-src 'self' blob:; connect-src 'self';")
html=html.replace('Give the AI the word length','Give the AI the length of each word')
html=html.replace('250-word model','5,000-word model').replace('Sketch Lab · Live guesses','Sketch Lab · 5,000 prompts')
picker='''<label id="promptPicker" hidden>Prompts
<span class="select"><select id="promptPool" aria-label="Prompt set">
<option value="everyday">Everyday</option><option value="all">All 5,000</option>
</select><svg class="icon" aria-hidden="true"><use href="#chevron"/></svg></span></label>'''
html=html.replace('<div class="boardactions">',picker+'<div class="boardactions">')
style=(SIM/'style.css').read_text()+"""
#introArt #choices strong.longWord{font-size:clamp(.85rem,1.55vw,1.03rem);line-height:1.05}
#choices strong{text-align:center;text-wrap:balance}
#choices button{min-width:0}
#autoHint{flex-wrap:wrap;gap:3px 8px;padding:6px 0}
.hintValue{margin-left:auto}
#blanks{font-size:.85rem;letter-spacing:.14em;word-spacing:.65em;white-space:pre}
#poolSize{white-space:nowrap}
#promptPicker{display:flex;align-items:center;gap:9px;font-weight:550;font-size:.87rem}
#promptPool{height:33px;color:var(--blue);border-color:#d8d5fb;background:#f5f4ff;font-weight:620;font-size:.86rem}
#promptPicker .icon{color:var(--blue)}
.onlyEveryday{display:flex;align-items:center;gap:7px;font-size:.9rem;cursor:pointer;margin:12px 0 0}
.onlyEveryday input{accent-color:var(--blue);width:16px;height:16px;margin:0}
#manualHint .select{min-width:0}
#length{max-width:100%}
#letters{font-size:.82rem}
#poolSize{font-size:.77rem}
#target{overflow-wrap:anywhere}
@media(max-width:490px){#introArt #choices strong.longWord{font-size:.78rem}#introArt #choices strong{font-size:.8rem}#prompt{max-width:38%}}
"""
# This control belongs only to the live 5,000-word app.
control="""<div class="hint" id="memoryRow"><button type="button" id="memorySwitch" role="switch" aria-checked="false" aria-label="GRU memory"><span></span>GRU memory</button><select id="memoryKind" aria-label="GRU mode"><option value="timing">Timing only</option><option value="clip">CLIP + timing</option></select></div>"""
html=html.replace('<div class="hint" id="manualHint">',control+'<div class="hint" id="manualHint">')
style=style.replace('#hintSwitch',':is(#hintSwitch,#memorySwitch)')+"""
footer{flex-wrap:wrap;gap:8px 16px}footer a{color:var(--blue)}footer #note{margin-right:auto}
.result{flex-wrap:wrap}
.result .miss{color:var(--mute);font-size:.78rem;font-weight:550}
.result button.wrong{color:#963b42;background:#fff0f0}
.result button.wrong:hover:enabled{background:#ffdfdf}
#memoryRow{min-height:44px;padding:6px 0;gap:5px}
#memoryKind{appearance:auto;width:auto;max-width:52%;height:30px;border:1px solid var(--line);border-radius:8px;font:inherit;font-size:.8rem;color:var(--ink);padding:0 4px;background:white;cursor:pointer}
#memoryKind:disabled{opacity:.55;cursor:default}
#memorySwitch[aria-checked=true]{color:var(--blue)}
"""
html=html.replace('/*STYLE*/',style)
for marker,name in [('LEARNING','learn'),('INFERENCE','model'),('LIBRARY','library'),('CONTROLS','app')]:
    js=(HERE/(name+'.js')).read_text()
    if marker=='INFERENCE':js=(visual/'visual.js').read_text()+'\n'+(temporal/'gru.js').read_text()+'\n'+js+'\n'+(HERE/'hybrid.js').read_text()
    html=html.replace('/*'+marker+'*/',js)
html=html.replace('/*DATA*/',json.dumps(data,separators=(',',':')))
tmp=DIST/'index.tmp'
html=html.replace('<button id="how">','<a href="unseen.html">Compare models</a><button id="how">')
tmp.write_text(html)
tmp.replace(DIST/'index.html')
print('Built',len(words),'prompts',len(common),'everyday prompts')
