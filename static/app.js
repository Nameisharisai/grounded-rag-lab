const $ = id => document.getElementById(id);
const escapeHtml = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let dataset = null;
async function api(path, body){
  const r = await fetch(path, body === undefined ? {} : {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const data=await r.json(); if(!r.ok) throw new Error(typeof data.detail==='string'?data.detail:JSON.stringify(data.detail)); return data;
}
async function loadDemo(){dataset=await api('/api/demo'); $('documents').value=JSON.stringify(dataset.documents,null,2);$('evalCases').value=JSON.stringify(dataset.cases,null,2);}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{document.querySelectorAll('nav button').forEach(x=>x.classList.toggle('active',x===b));document.querySelectorAll('.panel').forEach(p=>p.hidden=p.id!==b.dataset.panel);});
$('ask').onclick=async()=>{
  $('ask').disabled=true;$('searchError').textContent='';
  try{const data=await api('/api/search',{question:$('question').value,k:Number($('k').value),strategy:$('strategy').value,generator:$('generator').value,documents:dataset?.documents});
  $('answer').textContent=data.answer;$('citations').innerHTML=data.citations.map(id=>'<span class="chip">'+escapeHtml(id)+'</span>').join('');
  $('hitCount').textContent=data.hits.length+' source(s)';
  $('hits').innerHTML=data.hits.map((h,i)=>'<div class="hit"><div class="split"><strong>'+String(i+1)+'. '+escapeHtml(h.title)+'</strong><span class="score">'+h.score.toFixed(3)+'</span></div><p>'+escapeHtml(h.text)+'</p><small>'+escapeHtml(h.chunk)+'</small> '+h.matched_terms.map(t=>'<span class="chip">'+escapeHtml(t)+'</span>').join('')+'</div>').join('')||'No matching evidence.';}
  catch(e){$('searchError').textContent=e.message;} finally{$('ask').disabled=false;}
};
$('benchmark').onclick=async()=>{
  $('benchmark').disabled=true;$('evalError').textContent='';
  try{const {results}=await api('/api/evaluate',{documents:dataset?.documents,cases:dataset?.cases,k:Number($('k').value)});
  const percent=n=>n===null?'N/A':Math.round(n*100)+'%';
  $('metrics').innerHTML=results.map(r=>'<div class="metric"><h2>'+escapeHtml(r.strategy)+'</h2><small>Recall @ '+r.k+'</small><strong>'+percent(r.recall_at_k)+'</strong><small>MRR '+(r.mrr??'N/A')+' · Citation match '+percent(r.citation_match_rate)+' · Abstention accuracy '+percent(r.abstention_accuracy)+'</small></div>').join('');
  $('cases').innerHTML=results[0].rows.map((row,i)=>'<div class="case"><strong>'+escapeHtml(row.question)+'</strong><p>Expected: '+escapeHtml(row.expected.join(', ')||'abstain')+'</p><small>BM25: '+escapeHtml(row.retrieved.join(', ')||'none')+' | Overlap: '+escapeHtml(results[1].rows[i].retrieved.join(', ')||'none')+'</small></div>').join('');}
  catch(e){$('evalError').textContent=e.message;}finally{$('benchmark').disabled=false;}
};
$('save').onclick=()=>{try{const documents=JSON.parse($('documents').value),cases=JSON.parse($('evalCases').value);if(!Array.isArray(documents)||!Array.isArray(cases))throw Error('Both datasets must be arrays');dataset={documents,cases};$('corpusStatus').textContent='Dataset loaded. API validates each request.';}catch(e){$('corpusStatus').textContent=e.message;}};
$('reset').onclick=async()=>{await loadDemo();$('corpusStatus').textContent='Demo restored.';};
Promise.all([loadDemo(),api('/api/health')]).then(([_,h])=>{$('health').textContent=h.llm_configured?'API · LLM configured':'API · Offline ready';}).catch(e=>{$('health').textContent='API unavailable';$('searchError').textContent=e.message;});
