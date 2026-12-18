const $ = id => document.getElementById(id);
let meta = null, busy = false, recognition = null, listening = false;
let speechEnabled = false, activeAudioButton = null, activeUtterance = null;
const pages = ["overviewPage", "campaignsPage", "audiencePage", "comparisonPage", "chatPage"];

function showPage(page) {
  pages.forEach(id => $(id).hidden = id !== page);
  document.querySelectorAll(".nav").forEach(button => button.classList.toggle("active", button.dataset.page === page));
  const titles = {overviewPage:"Overview",campaignsPage:"Campaigns",audiencePage:"Audience & devices",comparisonPage:"Comparisons",chatPage:"AI Assistant"};
  $("pageTitle").textContent = titles[page];
  $("resetButton").hidden = page !== "chatPage";
}
function selectedValues(id) { return [...$(id).selectedOptions].map(x => x.value); }
function fillSelect(id, values) {
  const el = $(id); el.replaceChildren();
  values.forEach(value => { const option = document.createElement("option"); option.value = value; option.textContent = value; el.append(option); });
}
async function api(url, options={}) {
  const response = await fetch(url, options); const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed."); return data;
}
function queryWithFilters(base) {
  const params = new URLSearchParams();
  if ($("asOf").value) params.set("as_of", $("asOf").value);
  selectedValues("overviewCampaigns").forEach(id => params.append("campaign_id", id));
  return `${base}?${params.toString()}`;
}
function number(value, digits=2) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  return Number(value).toLocaleString("en-IN", {maximumFractionDigits:digits});
}
function metricText(metric) {
  if (!metric || metric.value === null || metric.value === undefined) return "Unavailable";
  return `${number(metric.value)}${metric.unit && metric.unit !== "count" ? ` ${metric.unit}` : ""}`;
}
function escapeHTML(value) { return String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
function statusPill(status) { const s=String(status||"unavailable"); return `<span class="status ${s.replace(/[^a-z_]/g, "")}">${escapeHTML(s.replaceAll("_"," "))}</span>`; }
function displayMetric(value, unit="count", compact=true) {
  if(value==null || value==="" || !Number.isFinite(Number(value))) return "—";
  const n=Number(value), money=unit==="USD" || unit==="USD/click";
  const fmt=new Intl.NumberFormat("en-US", {notation:compact && Math.abs(n)>=1000 ? "compact":"standard", maximumFractionDigits:compact?2:20, ...(money?{style:"currency",currency:"USD",minimumFractionDigits:unit==="USD/click"?2:0}:{})});
  return fmt.format(n)+(unit==="percent"?"%": !money && unit!=="count" ? " "+unit : "");
}
function kpi(label, metric) {
  const unit=metric?.unit || "count", value=metric?.value;
  const icons={"Campaigns":"▦","Advertisements":"◫","Impressions":"◎","Clicks":"↗","Delivery spend":"$","Qualifying outcomes":"◉","Click-through rate":"%","Cost per click":"$"};
  const full=displayMetric(value,unit,false), short=displayMetric(value,unit,true);
  return `<article class="kpi" tabindex="0" title="${escapeHTML(full)}"><div class="kpi-heading"><span class="metric-icon" aria-hidden="true">${icons[label]}</span><span class="kpi-label">${label}</span></div><div class="kpi-value">${escapeHTML(short)}</div><div class="kpi-exact">${escapeHTML(full===short?(unit==="USD/click"?"USD per click":unit==="USD"?"USD":value==null?"Not available":"Recorded value"):full+(unit==="USD"?" USD":""))}</div><div class="kpi-status">${statusPill(metric?.status)}</div></article>`;
}

function renderBars(target, rows, valueKey, formatter=number) {
  const root=$(target); root.replaceChildren();
  const ranked=rows.filter(r=>r[valueKey]!=null && Number.isFinite(Number(r[valueKey]))).sort((a,b)=>Number(b[valueKey])-Number(a[valueKey]));
  const max=Math.max(1,...ranked.map(r=>Number(r[valueKey])));
  ranked.slice(0,10).forEach(row=>{
    const line=document.createElement("div"); line.className="bar-row";
    const name=document.createElement("div"); name.className="bar-name"; name.textContent=row.campaign_id||row.label;
    const track=document.createElement("div"); track.className="bar-track";
    const fill=document.createElement("div"); fill.className="bar-fill"; fill.style.width=`${Math.max(0,Number(row[valueKey])/max*100)}%`; track.append(fill);
    const value=document.createElement("div"); value.className="bar-value"; value.textContent=formatter(row[valueKey]);
    line.title=`${name.textContent}: ${displayMetric(row[valueKey],valueKey==="spend"?"USD":"count",false)}`;
    line.append(name,track,value); root.append(line);
  });
  if(!ranked.length) root.textContent="No records available at this cutoff.";
}
function renderOverview(data) {
  const s = data.summary;
  $("kpiGrid").innerHTML = [kpi("Campaigns",s.campaigns),kpi("Advertisements",s.advertisements),kpi("Impressions",s.impressions),kpi("Clicks",s.clicks),kpi("Delivery spend",s.spend),kpi("Qualifying outcomes",s.qualifying_outcomes),kpi("Click-through rate",s.click_through_rate),kpi("Cost per click",s.cost_per_click)].join("");
  // Campaign bars use flattened values to keep DOM rendering simple.
  renderBars("campaignChart", data.campaigns.map(x=>({campaign_id:x.campaign_id,impressions:x.metrics.impressions?.value})), "impressions", v=>displayMetric(v));
  renderBars("spendChart", data.campaigns.map(x=>({campaign_id:x.campaign_id,spend:x.metrics.spend?.value})), "spend", v=>displayMetric(v,"USD"));
  const body = $("campaignTable"); body.replaceChildren();
  data.campaigns.forEach(row => {
    const m=row.metrics; const tr=document.createElement("tr");
    const cells=[row.campaign_id,number(m.impressions?.value,0),number(m.clicks?.value,0),displayMetric(m.spend?.value,"USD",false),displayMetric(m.click_through_rate?.value,"percent",false),number(m.qualifying_outcomes?.value,0),m.qualifying_outcomes?.status||"unavailable"];
    cells.forEach((value,index)=>{const td=document.createElement("td");td.textContent=value??"—";if(index===6)td.innerHTML=statusPill(value);tr.append(td);}); body.append(tr);
  });
  $("overviewLimitations").textContent=(data.limitations||[]).join(" ");
  $("footerCutoff").textContent=data.as_of; filterTable();
}
async function loadOverview() {
  $("kpiGrid").innerHTML='<div class="loading">Loading verified metrics…</div>';
  const data=await api(queryWithFilters("/api/dashboard/overview")); renderOverview(data);
}
async function loadBreakdown() {
  const dimension=$("dimensionSelect").value; const data=await api(queryWithFilters(`/api/dashboard/breakdown/${encodeURIComponent(dimension)}`));
  $("breakdownTitle").textContent=`${dimension.replaceAll("_"," ")} breakdown`;
  const body=$("breakdownTable");body.replaceChildren();
  data.rows.forEach(row=>{const tr=document.createElement("tr");[row.label,number(row.impressions,0),number(row.clicks,0),displayMetric(row.spend,"USD",false),row.click_through_rate===null?"—":`${number(row.click_through_rate)}%`,number(row.delivery_records,0)].forEach(v=>{const td=document.createElement("td");td.textContent=v;tr.append(td);});body.append(tr);});
  if(!data.rows.length){const tr=document.createElement("tr");const td=document.createElement("td");td.colSpan=6;td.textContent="No records available.";tr.append(td);body.append(tr);}
}
function renderComparison(data,targetId) {
  const root=$(targetId);root.replaceChildren();
  const note=document.createElement("p");note.className="result-note";note.textContent=`${data.status} · Reporting cutoff ${data.as_of} · ${data.interpretation||""}`;root.append(note);
  (data.entities||[]).forEach(entity=>{const card=document.createElement("article");card.className="result-card";const h=document.createElement("h3");h.textContent=entity.entity_id;card.append(h);
    Object.entries(entity.metrics||{}).forEach(([key,m])=>{const p=document.createElement("p");p.textContent=`${key.replaceAll("_"," ")}: ${metricText(m)} · ${m.status||"unknown"}`;card.append(p);});
    const refs=document.createElement("p");refs.className="notice";refs.textContent=`Evidence references: ${(entity.evidence_references||[]).length}`;card.append(refs);root.append(card);});
  (data.limitations||[]).forEach(item=>{const p=document.createElement("p");p.className="result-note";p.textContent=`Limitation: ${item}`;root.append(p);});
  if(data.ranked_entities){const p=document.createElement("p");p.className="result-note";p.textContent="Ranking: "+data.ranked_entities.map(x=>`#${x.rank} ${x.entity_id} (${number(x.value)} ${x.unit})`).join(" · ");root.append(p);}
}
async function loadAds() {
  const campaign=$("adCampaign").value;if(!campaign)return;
  const data=await api(`/api/dashboard/ads?campaign_id=${encodeURIComponent(campaign)}`);fillSelect("adSelection",data.advertisements);
}
async function runCampaignCompare(target="comparisonResults",selectId="compareCampaigns",objectiveId="compareObjective") {
  const ids=selectedValues(selectId);if(ids.length<2||ids.length>10){alert("Select between 2 and 10 campaigns.");return;}
  const data=await api("/api/dashboard/compare/campaigns",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({campaign_ids:ids,objective:$(objectiveId).value||null,as_of:$("asOf").value||null})});renderComparison(data,target);
}
async function runAdCompare() {
  const ids=selectedValues("adSelection");if(ids.length<2){alert("Select at least two advertisements.");return;}
  const data=await api("/api/dashboard/compare/ads",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({campaign_id:$("adCampaign").value,ad_ids:ids,objective:$("compareObjective").value||null,as_of:$("asOf").value||null})});renderComparison(data,"comparisonResults");
}

function markdownToSpeech(text){return String(text).replace(/```[\s\S]*?```/g," Code block omitted. ").replace(/!\[([^\]]*)\]\([^)]+\)/g,"$1").replace(/\[([^\]]+)\]\([^)]+\)/g,"$1").replace(/^#{1,6}\s*/gm,"").replace(/^\s*[-*+]\s+/gm,"").replace(/^\s*\d+\.\s+/gm,"").replace(/\*\*(.*?)\*\*/g,"$1").replace(/\*(.*?)\*/g,"$1").replace(/`([^`]+)`/g,"$1").replace(/\|/g,". ").replace(/_/g," ").replace(/\s+/g," ").trim();}
function stopSpeaking(){if("speechSynthesis" in window)window.speechSynthesis.cancel();activeUtterance=null;if(activeAudioButton){activeAudioButton.textContent="🔊 Listen";activeAudioButton=null;}}
function speak(text,button=null){if(!("speechSynthesis" in window)){ $("voiceStatus").textContent="Speech output unavailable";return; }stopSpeaking();const utterance=new SpeechSynthesisUtterance(markdownToSpeech(text));activeUtterance=utterance;activeAudioButton=button;utterance.lang="en-IN";utterance.rate=1;if(button)button.textContent="⏹ Stop";utterance.onend=utterance.onerror=()=>{if(activeUtterance===utterance){activeUtterance=null;if(activeAudioButton)activeAudioButton.textContent="🔊 Listen";activeAudioButton=null;$("voiceStatus").textContent="Voice ready";}};utterance.onstart=()=>$("voiceStatus").textContent="Speaking response…";speechSynthesis.speak(utterance);}
function addMessage(role,content,metadata=null){$("welcomePanel").hidden=true;const wrap=document.createElement("div");wrap.className=`message ${role}`;const box=document.createElement("div");box.className="message-content";const label=document.createElement("div");label.className="message-meta";label.textContent=role==="user"?"YOU":"MARKETMIND X";const text=document.createElement("div");text.className="message-text";
  if(role==="assistant"&&window.marked&&window.DOMPurify){text.innerHTML=DOMPurify.sanitize(marked.parse(String(content),{gfm:true,breaks:true}));}else{text.textContent=content;}box.append(label,text);
  if(metadata){const evidence=document.createElement("div");evidence.className="evidence";evidence.textContent=`Status: ${metadata.status||"unknown"} · Evidence references: ${(metadata.evidence_references||[]).length}`;box.append(evidence);}
  if(role==="assistant"){const actions=document.createElement("div");actions.className="message-actions";const button=document.createElement("button");button.className="message-audio-button";button.textContent="🔊 Listen";button.onclick=()=>{if(activeAudioButton===button&&speechSynthesis.speaking)stopSpeaking();else speak(content,button);};actions.append(button);box.append(actions);}wrap.append(box);$("chatArea").append(wrap);$("chatArea").scrollTop=$("chatArea").scrollHeight;return wrap;}
async function sendMessage(text=null){if(busy)return;const question=(text??$("messageInput").value).trim();if(!question)return;busy=true;$("sendButton").disabled=true;addMessage("user",question);$("messageInput").value="";const pending=addMessage("assistant","Analyzing your request…");try{const data=await api("/api/chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({message:question})});pending.remove();const answer=data.answer||data.message||"No answer was returned.";addMessage("assistant",answer,data);if(speechEnabled&&data.status==="ok")speak(answer);$("voiceStatus").textContent="Response received.";}catch(error){pending.remove();addMessage("assistant",`Request failed: ${error.message}`);}finally{busy=false;$("sendButton").disabled=false;$("messageInput").focus();}}
async function refreshAll(){try{await loadOverview();await loadBreakdown();}catch(error){$("kpiGrid").textContent=error.message;}}
async function initialize(){try{meta=await api("/api/dashboard/meta");$("asOf").value=meta.as_of;fillSelect("overviewCampaigns",meta.campaigns);fillSelect("analyticsCampaigns",meta.campaigns);fillSelect("compareCampaigns",meta.campaigns);fillSelect("adCampaign",meta.campaigns);syncCampaignPicker();await loadAds();await refreshAll();}catch(error){$("kpiGrid").textContent=`Dashboard initialization failed: ${error.message}`;}}

document.querySelectorAll(".nav").forEach(button=>button.addEventListener("click",async()=>{showPage(button.dataset.page);try{if(button.dataset.page==="audiencePage")await loadBreakdown();if(button.dataset.page==="overviewPage")await loadOverview();}catch(e){console.error(e);}}));
$("refreshButton").addEventListener("click",refreshAll);$("asOf").addEventListener("change",refreshAll);$("overviewCampaigns").addEventListener("change",refreshAll);$("dimensionSelect").addEventListener("change",loadBreakdown);
$("loadAnalytics").addEventListener("click",()=>runCampaignCompare("analyticsResults","analyticsCampaigns","analyticsObjective").catch(e=>$("analyticsResults").textContent=e.message));$("runCampaignComparison").addEventListener("click",()=>runCampaignCompare().catch(e=>$("comparisonResults").textContent=e.message));$("runAdComparison").addEventListener("click",()=>runAdCompare().catch(e=>$("comparisonResults").textContent=e.message));$("adCampaign").addEventListener("change",()=>loadAds().catch(e=>console.error(e)));
$("sendButton").addEventListener("click",()=>sendMessage());$("messageInput").addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();sendMessage();}});document.querySelectorAll(".suggestions button").forEach(b=>b.addEventListener("click",()=>sendMessage(b.dataset.question)));
$("resetButton").addEventListener("click",async()=>{try{await api("/api/reset",{method:"POST"});$("chatArea").replaceChildren();$("welcomePanel").hidden=false;stopSpeaking();}catch(e){addMessage("assistant",e.message);}});
$("speakButton").addEventListener("click",()=>{speechEnabled=!speechEnabled;$("speakButton").textContent=`Voice: ${speechEnabled?"ON":"OFF"}`;if(!speechEnabled)stopSpeaking();$("voiceStatus").textContent=speechEnabled?"Spoken answers enabled":"Spoken answers disabled";});
const SpeechRecognition=window.SpeechRecognition||window.webkitSpeechRecognition;
if(SpeechRecognition){recognition=new SpeechRecognition();recognition.lang="en-IN";recognition.continuous=false;recognition.interimResults=false;recognition.onstart=()=>{listening=true;$("micButton").textContent="Stop";$("voiceStatus").textContent="Listening…";};recognition.onresult=e=>{const transcript=e.results[e.resultIndex][0].transcript.trim();$("messageInput").value=transcript;$("messageInput").focus();$("voiceStatus").textContent="Transcript ready. Review and send.";};recognition.onerror=e=>$("voiceStatus").textContent=`Microphone error: ${e.error}`;recognition.onend=()=>{listening=false;$("micButton").textContent="🎙 Mic";};$("micButton").addEventListener("click",()=>{try{if(listening)recognition.stop();else{stopSpeaking();recognition.start();}}catch(e){$("voiceStatus").textContent=e.message;}});}else{$("micButton").disabled=true;$("voiceStatus").textContent="Speech recognition requires Chrome or Edge.";}
function syncCampaignPicker(){
 const select=$("overviewCampaigns"), root=$("campaignChoices"); root.replaceChildren();
 const query=$("campaignSearch").value.toLowerCase();
 for(const option of select.options){
   if(!option.textContent.toLowerCase().includes(query)) continue;
   const label=document.createElement("label"), check=document.createElement("input"); check.type="checkbox"; check.checked=option.selected;
   check.addEventListener("change",()=>{option.selected=check.checked; updateCampaignCount();});
   label.append(check,document.createTextNode(option.textContent));root.append(label);
 }
 updateCampaignCount();
}
function updateCampaignCount(){const n=selectedValues("overviewCampaigns").length; $("campaignSummary").textContent=n?`${n} campaigns selected`:"All campaigns (no filter)";}
function filterTable(){const q=$("tableSearch").value.toLowerCase();let count=0;for(const row of $("campaignTable").rows){row.hidden=!row.cells[0].textContent.toLowerCase().includes(q);if(!row.hidden)count++;}$("tableCount").textContent=`${count} campaigns shown`;}
$("campaignSearch").addEventListener("input",syncCampaignPicker);
$("selectAllCampaigns").onclick=()=>{for(const o of $("overviewCampaigns").options)o.selected=true;syncCampaignPicker();};
$("clearCampaigns").onclick=()=>{for(const o of $("overviewCampaigns").options)o.selected=false;syncCampaignPicker();};
$("applyCampaigns").onclick=()=>{$("campaignPicker").open=false;refreshAll();};
$("tableSearch").addEventListener("input",filterTable);
$("exportCampaigns").onclick=()=>{const table=$("campaignTable").closest("table");const rows=[...table.rows].filter(r=>!r.hidden);const csv=rows.map(r=>[...r.cells].map(c=>{let s=c.textContent;if(/^[=+@\-]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"';}).join(",")).join("\r\n");const url=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));const a=document.createElement("a");a.href=url;a.download="marketmind-campaigns.csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
initialize();

