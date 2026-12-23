// Only injected into a disposable QA page with an isolated database.
(async()=>{
 const p=document.createElement('pre');p.style='white-space:pre-wrap;padding:16px';document.body.prepend(p);
 function check(ok,msg){if(!ok)throw Error(msg);p.textContent+='PASS '+msg+'\n';}
 try{
  await ready;
  check(await modelReady,'real ONNX worker ready');
  if(!useMemory)$('memorySwitch').click();
  $('memoryKind').value='clip';$('memoryKind').onchange();
  newRound('draw');
  check(await loadVisual()&&useVisual(),'visual model loaded');
  check(useMemory&&policy.estimate===null,'clean memory');
  const stroke=(points,erase=false,width=16)=>({points,erase,width,color:'#4560ed'});
  const ring=Array.from({length:81},(_,i)=>[410+124*Math.cos(i*Math.PI/40),300+124*Math.sin(i*Math.PI/40)]);
  const rays=Array.from({length:8},(_,i)=>stroke([158,225].map(r=>[410+r*Math.cos(i*Math.PI/4),300+r*Math.sin(i*Math.PI/4)])));
  actions=[stroke(ring)];renderActions();await tick(500);
  check(visualModel.steps===1,'first visual observation');
  for(const ray of rays){actions.push(ray);
    // Match pointer-down and move exactly so undo can replay the same alpha coverage.
    segment(ray.points[0],ray.points[0],ray.color,ray.width,false);
    segment(...ray.points,ray.color,ray.width,false);}
  updateInk();await tick(1000);
  check(visualModel.steps===2,'second changed frame uses history');
  const current=await extractBoth(inputTile());
  check(current.embedding.length===512&&Math.abs(Math.hypot(...current.embedding)-1)<1e-5,'normalized CLIP embedding');
  const withHistory=lastScore[0].raw;
  await tick(1250);
  check(visualModel.steps===2,'static frames do not accumulate');
  const isolated=visualMemory(new Float32Array(await (await fetch('open/visual.bin')).arrayBuffer()));
  const add=isolated.update(current.embedding);
  for(let i=0;i<add.length;i++)current.logits[i]+=add[i];
  const cold=classify(current,personal.head)[DATA.words.indexOf(lastScore[0].word)];
  check(Math.abs(withHistory-cold)>1e-10,'history changed ranking scores');
  check(Number.isFinite(policy.estimate),'real sun shape scored as '+lastScore[0].word);
  const before=inputTile().signature;
  const history=JSON.stringify(policy.spoken);
  // Start an actual worker job immediately before an eraser touches the canvas.
  updateInk();const stale=tick(1500);
  check(tickBusy,'prediction in flight');
  $('eraser').click();
  // Synthetic pointer IDs cannot claim OS pointer capture.
  const capture=canvas.setPointerCapture;canvas.setPointerCapture=()=>{};
  function event(x,y,type){
    const b=canvas.getBoundingClientRect();
    return {clientX:b.left+x*b.width/900,clientY:b.top+y*b.height/600,button:0,pointerId:123,type,preventDefault(){}};
  }
  canvas.onpointerdown(event(540,300,'pointerdown'));
  canvas.onpointermove(event(660,300,'pointermove'));
  start=null;
  check(visualModel.steps===0&&!lastScore&&policy.estimate===null&&!policy.pending,'eraser clears ranking, memory and pending word');
  await stale;await tick(2000);
  check(!lastScore&&!tickBusy&&policy.estimate===null,'stale result discarded, guessing suspended during erase');
  canvas.onpointerup(event(660,300,'pointerup'));canvas.setPointerCapture=capture;
  const after=inputTile().signature;
  check(after!==before,'partial erase changed real canvas');
  await tick(2500);
  const edited=await extractBoth(inputTile());isolated.reset();
  const cleanDelta=isolated.update(edited.embedding);
  for(let i=0;i<cleanDelta.length;i++)edited.logits[i]+=cleanDelta[i];
  const cleanScores=classify(edited,personal.head);
  check(visualModel.steps===1&&lastScore.every(item=>Math.abs(cleanScores[DATA.words.indexOf(item.word)]-item.raw)<1e-7),'all 5,000 scores match fresh memory after partial erase');
  const fresh=newPolicy(DATA.temporal);fresh.observe(2500,after,lastScore,DATA.decision.visual);
  check(policy.estimate===fresh.estimate&&Number.isFinite(policy.estimate),'remaining ink matches a fresh GRU');
  check(JSON.stringify(policy.spoken)===history,'spent guesses preserved ('+policy.spoken.length+')');
  $('undoBtn').click();check(visualModel.steps===0&&policy.estimate===null,'undo resets both memories');check(inputTile().signature===before,'undo restores the same pixels');
  await tick(3000);$('redoBtn').click();
  check(visualModel.steps===0&&inputTile().signature===after&&policy.estimate===null,'redo restores edited ink and resets');
  await tick(3500);$('clear').click();await tick(4000);
  check(visualModel.steps===0&&!inputTile()&&!lastScore&&policy.estimate===null,'blank canvas stays silent');
  $('memorySwitch').click();check(!useMemory&&policy.estimate===null,'switch to baseline');
  $('memorySwitch').click();example=0;newRound('replay',false);$('length').value='1';$('length').onchange();
  const stop=performance.now()+18000;
  while(!ended&&performance.now()<stop)await new Promise(r=>setTimeout(r,100));
  check(ended&&visualModel.steps>1&&Number.isFinite(policy.estimate),'real-time replay completed');
  p.textContent+='Replay target '+replay.word+' guesses '+JSON.stringify(policy.spoken)+'\nALL PASSED';
 }catch(e){p.textContent+='ERROR '+e.stack;}
})();
