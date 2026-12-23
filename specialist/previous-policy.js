// Frozen reference for the previous simulator, used only by replay tests.
function guessStrength(ranked,threshold,count,usedTentative){
  const best=ranked[0];
  if(!best)return '';
  const runner=ranked[1]?.score||0;
  const leads=best.score>=1.25*runner;
  const strong=best.raw>=threshold;
  if(strong && (count<2 || (best.score>=.18 && leads)))return 'strong';
  // Training sketches support the first 250 labels. Require a larger
  // separation for labels supported by the image/text model alone.
  const margin=best.specialist?1.25:2;
  if(!usedTentative && best.raw>=.01 && best.score>=.075 && best.score>=margin*runner)return 'tentative';
  return '';
}
function newPolicy(){
  let pending='',since=0,last=-Infinity,lastInk='',spoken=[],usedTentative=false;
  let stillInk='',stillSince=0;
  return {
    spoken,reset(){pending='';stillInk='';},
    observe(ms,ink,ranked,threshold,penDown=false) {
      if(ink!==stillInk||penDown){stillInk=ink;stillSince=ms;}
      const best=ranked[0];
      const strength=guessStrength(ranked,threshold,spoken.length,usedTentative);
      if(!strength||!ink||spoken.length>=20||lastInk===ink||spoken.some(g=>g.word===best.word)){
        pending='';return null;
      }
      if(best.word!==pending){pending=best.word;since=ms;return null;}
      if(ms<1000||ms-since<500||ms-last<1500)return null;
      const tentative=strength==='tentative';
      if(tentative&&(penDown||ms-stillSince<1500))return null;
      const g={word:best.word,score:best.score,raw:best.raw,ms,tentative};
      if(tentative)usedTentative=true;
      spoken.push(g);last=ms;lastInk=ink;pending='';return g;
    },
    get pending(){return pending;}
  };
}

function rankWords(probabilities,vocabulary,length) {
  const ranked=[];
  let mass=0;
  for(let i=0;i<vocabulary.length;i++){
    const word=vocabulary[i];
    if(length && letterCount(word)!==length)continue;
    const raw=probabilities[i];
    if(!Number.isFinite(raw)||raw<0)return [];
    ranked.push({word,raw,score:raw,specialist:i<250});
    mass+=raw;
  }
  if(!mass)return [];
  // Condition on every matching answer, including those below the top three.
  if(length)for(const item of ranked)item.score=item.raw/mass;
  return ranked.sort((a,b)=>b.score-a.score);
}
