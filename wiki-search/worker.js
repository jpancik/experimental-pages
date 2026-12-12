import * as ort from './vendor/ort.wasm.min.mjs';
import {makeTokenizer} from './vendor/tokenizer.mjs';
ort.env.wasm.numThreads=1;
ort.env.wasm.proxy=false;
ort.env.wasm.wasmPaths=new URL('./vendor/',import.meta.url).href;
const status=message=>postMessage({type:'status',message});
const top10=values=>Array.from(values,(_,i)=>i).sort((a,b)=>values[b]-values[a] || a-b).slice(0,10);
const median=values=>{const a=[...values].sort((a,b)=>a-b);return a[Math.floor(a.length/2)]};
async function fetchOK(url){const r=await fetch(url);if(!r.ok)throw Error(`${url}: HTTP ${r.status}`);return r}
async function sha256(buffer){return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',buffer)),b=>b.toString(16).padStart(2,'0')).join('')}
let initialization;
async function initialize(){
 const config=await (await fetchOK('./probe.json')).json(),tokenize=makeTokenizer(config.tokenizer);
 for(const c of config.tokenizer_tests){
  let actual,rejected=false;try{actual=tokenize(c.query)}catch{rejected=true}
  if(rejected!==Boolean(c.rejected) || (!rejected && ['tokens','input_ids','last_position'].some(k=>JSON.stringify(actual[k])!==JSON.stringify(c[k]))))throw Error('Tokenizer parity failed: '+JSON.stringify(c.query));
 }
 const tokenizer_cases=config.tokenizer_tests.length;
 status(`Tokenizer: ${tokenizer_cases} Python cases passed. Downloading model (${(config.model_bytes/1024**2).toFixed(1)} MiB)…`);
 let tick=performance.now();let bytes=await (await fetchOK('./model.onnx')).arrayBuffer();
 const model_fetch_ms=performance.now()-tick;
 if(bytes.byteLength!==config.model_bytes || await sha256(bytes)!==config.model_sha256)throw Error('Model hash/size mismatch');
 const articles=await (await fetchOK('./articles.json')).json();
 if(articles.length!==config.classes)throw Error('Catalog size mismatch');
 status('Creating single-threaded WASM session…');tick=performance.now();
 const session=await ort.InferenceSession.create(bytes,{executionProviders:['wasm'],graphOptimizationLevel:'all'});
 const session_create_ms=performance.now()-tick;bytes=null;
 return {config,tokenize,articles,session,tokenizer_cases,model_fetch_ms,session_create_ms};
}
function ready(){return initialization ??= initialize().catch(e=>{initialization=undefined;throw e})}
async function infer(session,c,context){
 const feeds={input_ids:new ort.Tensor('int64',BigInt64Array.from(c.input_ids,BigInt),[1,context]),last_position:new ort.Tensor('int64',BigInt64Array.from([c.last_position],BigInt),[1])};
 try{const tick=performance.now();const out=await session.run(feeds);return {out,ms:performance.now()-tick}}
 finally{Object.values(feeds).forEach(t=>t.dispose())}
}
self.onmessage=async({data})=>{
 try{
  const state=await ready(),{config,tokenize,articles,session}=state;
  if(data.type==='init'){postMessage({type:'ready',tokenizer_cases:state.tokenizer_cases});return}
  if(data.type==='search'){
   const tick=performance.now(),c=tokenize(data.query);status('Searching locally…');
   const {out,ms}=await infer(session,c,config.context);
   try{
    const values=out.logits.data,ids=top10(values),maximum=Math.max(...ids.map(i=>values[i]));
    let sum=0;for(const v of values)sum+=Math.exp(v-maximum);
    postMessage({type:'results',query:data.query,input_ids:c.input_ids,last_position:c.last_position,
     token_count:c.tokens.length,truncated:c.truncated,inference_ms:ms,total_ms:performance.now()-tick,
     tokenizer_cases:state.tokenizer_cases,results:ids.map(id=>({id,...articles[id],probability:Math.exp(values[id]-maximum)/sum}))});
   }finally{out.logits.dispose()}
   return;
  }
  if(data.type!=='check')throw Error('Unknown action');
  const refs=await (await fetchOK('./reference.f32')).arrayBuffer();
  if(await sha256(refs)!==config.reference_sha256)throw Error('Reference hash mismatch');
  const results=[];
  for(let i=0;i<config.cases.length;i++){
   const c=config.cases[i];status(`Checking query ${i+1}/${config.cases.length}…`);
   const prepared=tokenize(c.query);
   if(JSON.stringify(prepared.input_ids)!==JSON.stringify(c.input_ids) || prepared.last_position!==c.last_position)throw Error('Query token input mismatch');
   let run=await infer(session,prepared,config.context);const first_ms=run.ms;run.out.logits.dispose();
   run=await infer(session,prepared,config.context);
   try{
    const actual=run.out.logits.data,expected=new Float32Array(refs,i*config.classes*4,config.classes);
    if(actual.length!==config.classes)throw Error('Unexpected classifier output shape');
    let max_abs_error=0,logits_close=true;
    for(let j=0;j<actual.length;j++){
     const error=Math.abs(actual[j]-expected[j]);max_abs_error=Math.max(max_abs_error,error);
     if(!Number.isFinite(actual[j]) || error>config.atol+config.rtol*Math.abs(expected[j]))logits_close=false;
    }
    const ids=top10(actual),result={query:c.query,last_position:c.last_position,top10:ids,top10_exact:ids.every((v,j)=>v===c.top10[j]),logits_close,max_abs_error,first_ms,warm_ms:run.ms};
    results.push(result);postMessage({type:'case',result});
   }finally{run.out.logits.dispose()}
  }
  postMessage({type:'done',report:{passed:results.every(r=>r.logits_close&&r.top10_exact),tokenizer_cases:state.tokenizer_cases,runtime_version:config.runtime_version,execution_provider:'wasm',threads:1,model_sha256:config.model_sha256,model_bytes:config.model_bytes,model_fetch_ms:state.model_fetch_ms,session_create_ms:state.session_create_ms,median_warm_ms:median(results.map(r=>r.warm_ms)),max_abs_error:Math.max(...results.map(r=>r.max_abs_error)),browser:navigator.userAgent,cross_origin_isolated:self.crossOriginIsolated,memory_note:'Total browser/worker/WASM memory not measured.',cases:results}});
 }catch(error){postMessage({type:'error',message:String(error),stack:error.stack||String(error)})}
};
