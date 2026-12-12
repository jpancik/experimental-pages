const $=selector=>document.querySelector(selector),status=$('#status'),worker=new Worker('./worker.js',{type:'module'});
fetch('./probe.json').then(r=>{if(!r.ok)throw Error('Model metadata unavailable');return r.json()}).then(c=>{
 $('#precision').textContent=c.precision;$('#model-size').textContent=`${(c.model_bytes/1024**2).toFixed(1)} MiB model`;
}).catch(e=>failure(e.message));
function busy(value){$('#go').disabled=value;$('#start').disabled=value;document.querySelectorAll('#samples button').forEach(b=>b.disabled=value)}
function failure(message){status.textContent=message;status.className='fail';busy(false)}
worker.onerror=e=>failure('Worker error: '+e.message);
worker.onmessage=({data})=>{
 if(data.type==='status')status.textContent=data.message;
 if(data.type==='case'){
  const r=data.result,tr=document.createElement('tr');
  for(const value of [r.query.length>100?r.query.slice(0,100)+'…':r.query,r.top10_exact?'PASS':'FAIL',r.logits_close?'PASS':'FAIL',r.warm_ms.toFixed(1)+' ms']){const td=document.createElement('td');td.textContent=value;tr.append(td)}
  $('#cases').append(tr);
 }
 if(data.type==='results'){
  $('#results').replaceChildren();
  data.results.forEach((r,i)=>{
   const article=document.createElement('article'),link=document.createElement('a');link.href=r.url;link.target='_blank';link.rel='noopener';link.textContent=`${i+1}. ${r.title}`;
   const url=document.createElement('small');url.textContent=r.url;
   const score=document.createElement('small');score.textContent=`${(r.probability*100).toFixed(3)}% model probability`;
   article.append(link,url,score);$('#results').append(article);
  });
  status.textContent='Ready. Searches run locally.';status.className='pass';
  $('#summary').textContent=`${data.inference_ms.toFixed(1)} ms inference · ${data.total_ms.toFixed(1)} ms with tokenization and ranking · ${data.token_count} query tokens${data.truncated?' · Truncated to 127 tokens':''}`;
  $('#search-report').textContent=JSON.stringify(data,null,2);busy(false);
 }
 if(data.type==='done'){
  const r=data.report;status.textContent=r.passed?'PASS — tokenizer and all 13 inference cases match.':'FAIL — see report.';status.className=r.passed?'pass':'fail';
  $('#validation').textContent=`${r.tokenizer_cases} tokenizer cases · Median warm inference: ${r.median_warm_ms.toFixed(1)} ms · Maximum logit error: ${r.max_abs_error.toExponential(2)}`;
  const text=JSON.stringify(r,null,2);$('#report').textContent=text;
  const link=$('#download');if(link.href)URL.revokeObjectURL(link.href);link.href=URL.createObjectURL(new Blob([text],{type:'application/json'}));link.download='wasm-report.json';link.hidden=false;busy(false);
 }
 if(data.type==='error')failure(data.message);
};
$('#search').onsubmit=e=>{e.preventDefault();busy(true);status.className='';worker.postMessage({type:'search',query:$('#q').value})};
$('#start').onclick=()=>{busy(true);$('#cases').replaceChildren();worker.postMessage({type:'check'})};
for(const text of ['German scientist who developed the theory of relativity','How do plants use sunlight to make food?','What natural satellite orbits the Earth?','A mountain that erupts lava and ash','Musical instrument with black and white keys and strings','iPad mini 4']){
 const button=document.createElement('button');button.textContent=text;button.onclick=()=>{$('#q').value=text;$('#search').requestSubmit()};$('#samples').append(button);
}
