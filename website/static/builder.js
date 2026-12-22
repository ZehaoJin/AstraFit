"use strict";
const el=id=>document.getElementById(id);
const val=id=>el(id).value.trim();
const escapeHtml=s=>s.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
const quote=s=>JSON.stringify(s);
const emptyRow=(role,err="none",min="",max="")=>({role,err,min,max});
const templates={
  example:["(a + b*x_1) * exp(-c*x_2**2) + d*x_3","synthetic_data.csv"],
  line:["a + b*x_1","data.csv"],
  quadratic:["a + b*x_1 + c*x_1**2","data.csv"],
  power:["a*x_1**b","data.csv"],
  blank:["","data.csv"]
};
let rows, parsed, output="", lastOne="", addRole, renameFrom=null;
const source=el("equation"), selector=el("template");
const selectedNames=()=>[val("target"),...parsed.names];
const errorLabels={none:"None",symmetric:"Symmetric",asymmetric:"Asymmetric",mixed:"Mixed"};
function init() {
  const example=selector.value==="example";
  const [expression,file]=templates[selector.value];
  rows=new Map();
  rows.set("y",emptyRow("response",example?"asymmetric":"none"));
  if(example){
    rows.set("x_2",emptyRow("predictor","symmetric"));
    rows.set("x_3",emptyRow("predictor","asymmetric","0","1"));
    rows.set("c",emptyRow("coefficient","none","0"));
  }
  el("target").value="y";
  source.value=expression;
  source.setSelectionRange(expression.length,expression.length);
  el("path").value=file;
  el("integration").value=example?"quadrature":"tangent";
  for(const id of ["estimator","population","cv"]) el(id).selectedIndex=0;
  el("samples").value="512";
  for(const id of ["fixedScatter","outlierProb","outlierRatio","censoring"])el(id).value="";
  for(const input of document.querySelectorAll(".checks input"))input.checked=input.id==="summary";
  el("insert").hidden=true; renameFrom=null; lastOne=""; update();
}
function options(labels,chosen){
  return Object.entries(labels).map(([v,text])=>'<option value="'+v+'"'+(chosen===v?" selected":"")+'>'+text+'</option>').join("");
}
function renderRows(force=false) {
  const group=n=>rows.get(n).role;
  const names=selectedNames();
  const order=["response","predictor","coefficient"];
  names.sort((a,b)=>order.indexOf(group(a))-order.indexOf(group(b)));
  const signature=JSON.stringify(names.map(n=>[n,group(n)]));
  if(lastOne===signature&&!force)return;
  lastOne=signature;
  el("variables").innerHTML=names.map(n=>{
    let r=rows.get(n),target=r.role==="response";
    const menu=(key,opts,label)=>'<select aria-label="'+n+' '+label+'" data-field="'+key+'">'+options(opts,r[key])+'</select>';
    const bound=key=>target?'<span class="dash">–</span>':'<input inputmode="decimal" autocomplete="off" aria-label="'+n+' '+key+'" data-field="'+key+'" placeholder="–">';
    return '<div class="grid row" data-name="'+n+'"><button class="rename" title="Rename '+n+'" aria-label="Rename '+n+'"><code>'+n+'</code><svg viewBox="0 0 24 24"><path d="m4 16 13-13 4 4-13 13-5 1Z M14 6l4 4"/></svg></button>'+
      (target?'<span class="target-label">Response</span>':menu("role",{predictor:"Predictor",coefficient:"Coefficient"},"role"))+
      (r.role==="coefficient"?'<span class="dash">–</span>':menu("err",errorLabels,"measurement error"))+
      bound("min")+bound("max")+'</div>';
  }).join("");
  for(const input of el("variables").querySelectorAll("input")){
    input.value=rows.get(input.parentNode.dataset.name)[input.dataset.field];
  }
}
function update() {
  el("notice").textContent="";
  el("target").style.width=Math.min(140,Math.max(55,23+val("target").length*9))+"px";
  el("sampleLabel").hidden=val("integration")!=="quadrature";
  let target=val("target");
  try{
    parsed=formatExpression(source.value,target);
    let previous=[...rows.values()].find(r=>r.role==="response");
    if(rows.get(target)?.role!=="response"){
      for(const [name,row] of rows)if(row.role==="response")rows.delete(name);
      rows.set(target,previous||emptyRow("response"));
    }
    for(const n of parsed.names)if(!rows.has(n)){
      rows.set(n,emptyRow(/^(?:[a-w]|[a-w]_\d+|[apbc]\d+|alpha|beta|gamma|slope|intercept|offset)$/i.test(n)?"coefficient":"predictor"));
    }
    el("formula").innerHTML=parsed.html;
    el("formula").classList.remove("warn");
    renderRows();
  }catch(e){
    parsed=null;
    lastOne="";
    el("variables").innerHTML="";
    el("formula").textContent=e.message;
    el("formula").classList.toggle("warn",!!source.value.trim());
  }
  el("texCopy").disabled=!parsed;
  el("rawCopy").disabled=!val("equation");
  generate();
}
function numberField(id,label) {
  const raw=val(id);
  if(!raw)return null;
  if(!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(raw)||!Number.isFinite(Number(raw)))
    throw Error("Enter a finite number for "+label+" or leave it blank.");
  return Number(raw);
}
function buildScript(){
  const response=val("target");
  const selected=selectedNames();
  const predictors=selected.filter(n=>rows.get(n).role==="predictor");
  const params=selected.filter(n=>rows.get(n).role==="coefficient");
  if(!predictors.length)throw Error("Assign at least one name the Predictor role.");
  if(!val("path"))throw Error("Enter a CSV path in Fit options.");
  const cols=[],constraints=[],bounds=[];
  const all=new Set();
  for(const name of [response,...predictors]){
    const r=rows.get(name), keys=[name];
    if(["mixed","symmetric"].includes(r.err))keys.push(name+"_std");
    if(["mixed","asymmetric"].includes(r.err))keys.push(name+"_std_minus", name+"_std_plus");
    for(const k of keys){
      if(all.has(k)||params.includes(k))throw Error("Choose a unique name for "+k+".");
      all.add(k);
    }
    cols.push("    "+keys.map(quote).join(", ")+",");
  }
  const scatter=numberField("fixedScatter","fixed intrinsic scatter");
  const probability=numberField("outlierProb","outlier probability");
  const ratio=numberField("outlierRatio","outlier width ratio");
  if(scatter!==null&&scatter<0)throw Error("Fixed intrinsic scatter must be nonnegative.");
  if(scatter===0&&rows.get(response).err==="none")throw Error("Zero intrinsic scatter requires positive response errors.");
  if(probability!==null||ratio!==null){
    if(!(probability>0&&probability<1&&ratio>1))throw Error("Enter an outlier probability between 0 and 1 and a width ratio above 1.");
    if(scatter===0)throw Error("Outlier modeling requires positive intrinsic scatter.");
  }
  const status=val("censoring");
  if(status){
    if(all.has(status)||params.includes(status))throw Error("Choose a separate column for censoring status.");
    cols.push("    "+quote(status)+",");
  }
  for(const name of [...predictors,...params]){
    const r=rows.get(name);
    const pair=[r.min.trim(),r.max.trim()];
    if(pair.every(x=>!x))continue;
    if(pair.some(x=>x&&(!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(x)||!Number.isFinite(Number(x)))))throw Error("Enter a numeric limit for "+name+" or leave it blank.");
    if(pair.every(Boolean)&&Number(pair[0])>=Number(pair[1]))throw Error("The minimum must be below the maximum for "+name+".");
    const arr=r.role==="predictor"?constraints:bounds;
    arr.push(quote(name)+": ("+pair.map(x=>x?String(Number(x)):"None").join(", ")+")");
  }
  const lines=["import pandas as pd","import astrafit as af","","columns = [",...cols,"]",
    "data = pd.read_csv("+quote(val("path"))+", usecols=columns)","",
    "equation = "+quote(val("equation")),"result = af.fit(","    equation, data,",
    "    target="+quote(response)+",","    parameters=["+params.map(quote).join(", ")+"],"];
  const extra=(k,v)=>lines.push("    "+k+"="+v+",");
  extra("strict_names","True");
  if(scatter!==null)extra("fixed_scatter",String(scatter));
  if(probability!==null)extra("robust","("+probability+", "+ratio+")");
  if(status)extra("censoring",quote(status));
  if(constraints.length)extra("constraints","{"+constraints.join(", ")+"}");
  if(bounds.length)extra("bounds","{"+bounds.join(", ")+"}");
  extra("estimator",quote(val("estimator")));
  extra("integration",quote(val("integration")));
  if(val("integration")==="quadrature")extra("samples",val("samples"));
  extra("population",quote(val("population")));
  if(val("cv"))extra("cv",val("cv"));
  lines.push(")","");
  if(el("summary").checked)lines.push("print(result.summary())");
  if(el("latex").checked)lines.push("print(result.latex(error=True))");
  if(el("stats").checked)lines.push("print(result.stats)");
  if(el("predict").checked)lines.push('print(result.predictions["true_mean"])');
  if(val("cv"))lines.push("print(result.cv.metrics)");
  return lines.join("\n").trimEnd()+"\n";
}
function highlight(code){
  const token=/"(?:[^"\\]|\\.)*"|\b(?:import|as|None|True)\b|\b(?:pd|af|print|fit|read_csv|latex|summary)\b|\b\d+(?:\.\d+)?\b/g;
  return code.trimEnd().split("\n").map(line=>{
    const text=escapeHtml(line).replace(token,t=>{
      const cls=t[0]==='"'?"string":/^\d/.test(t)?"number":/^(import|as|None|True)$/.test(t)?"keyword":"fn";
      return '<span class="'+cls+'">'+t+'</span>';
    });
    return '<span class="line">'+(text||" ")+'</span>';
  }).join("\n");
}
function generate(){
  try{
    if(!parsed)throw Error("Complete the equation to generate Python code.");
    output=buildScript();
    el("python").innerHTML=highlight(output);
    el("status").textContent="";
  }catch(e){
    output="";
    el("python").textContent="# Waiting for model settings";
    el("status").textContent=e.message;
  }
  el("copy").disabled=!output;
}
el("variables").addEventListener("input",e=>{
  const field=e.target.dataset.field;
  if(!field||!parsed)return;
  const r=rows.get(e.target.parentNode.dataset.name);
  r[field]=e.target.value;
  if(field==="role"){r.min="";r.max="";r.err="none"; renderRows(true);}
  generate();
});
function insertText(text,kind){
  const [l,r]=[source.selectionStart,source.selectionEnd];
  const before=source.value.slice(0,l),after=source.value.slice(r);
  let cursor;
  if(kind==="function"){
    const selection=source.value.slice(l,r);
    text=text+"("+selection+")";
    if(!selection)cursor=1;
  }
  if(kind==="variable"||kind==="function"){
    if(/[\w.)]\s*$/.test(before))text=" * "+text;
    if(/^\s*[\w.(]/.test(after)){text+=" * ";cursor=(cursor||0)+3;}
  }
  source.setRangeText(text,l,r,"end");
  const caret=l+text.length-(cursor||0);
  source.focus();source.setSelectionRange(caret,caret);update();
}
function newName(role){
  renameFrom=null;
  el("add").textContent="Insert";
  const predict=role==="predictor";
  const used=new Set([val("target"),...(source.value.match(/[A-Za-z][A-Za-z0-9_]*/g)||[])]);
  let i=0,name;
  do{ name=predict?"x_"+(i+1):i<23?String.fromCharCode(97+i):"a_"+(i-22);i++; }while(used.has(name));
  addRole=role;
  el("kind").textContent=predict?"Predictor":"Coefficient";
  el("identifier").value=name;el("hint").textContent="";
  el("insert").hidden=false;el("identifier").focus();el("identifier").select();
}
function add(){
  const n=val("identifier");
  if(!validName(n)){el("hint").textContent="Use a name like mass or slope_1. Start with a letter and avoid reserved words.";return;}
  if(renameFrom!==null){
    if(!parsed||!selectedNames().includes(renameFrom)){el("hint").textContent="The equation changed. Select the name again.";return;}
    if(n!==renameFrom&&selectedNames().includes(n)){el("hint").textContent="That name is already in the equation.";return;}
    const row=rows.get(renameFrom);
    rows.delete(renameFrom);rows.set(n,row);
    if(row.role==="response") el("target").value=n;
    else source.value=source.value.replace(/[A-Za-z][A-Za-z0-9_]*/g,token=>token===renameFrom?n:token);
    renameFrom=null;el("insert").hidden=true;update();return;
  }
  if(n===val("target")){el("hint").textContent="That name is already the response.";return;}
  const existing=parsed?.names.includes(n)||new Set(source.value.match(/[A-Za-z][A-Za-z0-9_]*/g)||[]).has(n);
  if(existing&&rows.has(n)&&rows.get(n).role!==addRole){el("hint").textContent="That name has a different role. Pick another name.";return;}
  if(!existing||!rows.has(n))rows.set(n,emptyRow(addRole));
  el("insert").hidden=true;insertText(n,"variable");
}
el("variables").onclick=e=>{
  const button=e.target.closest(".rename");
  if(!button||!parsed)return;
  renameFrom=button.parentNode.dataset.name;
  el("kind").textContent="Rename "+renameFrom+" · New";
  el("identifier").value=renameFrom;
  el("hint").textContent="";
  el("add").textContent="Rename";
  el("insert").hidden=false;
  el("identifier").focus();el("identifier").select();
};
for(const [label,op,kind] of [
  ["+ Predictor","predictor","name"],["+ Coefficient","coefficient","name"],
  ["+"," + "],["−"," - "],["×"," * "],["÷"," / "],["x²","**2"],["( )","","function"],
  ["exp","exp","function"],["log","log","function"],["√","sqrt","function"]]){
  const b=document.createElement("button");
  b.textContent=label;b.title="Insert "+(kind==="name"?op:label);
  b.onclick=()=>kind==="name"?newName(op):insertText(op,kind);
  el("tokens").appendChild(b);
}
el("add").onclick=add;
el("cancel").onclick=()=>{renameFrom=null;el("insert").hidden=true;source.focus();};
el("identifier").onkeydown=e=>{if(e.key==="Enter")add();if(e.key==="Escape")el("cancel").click();};
selector.onchange=init;el("reset").onclick=init;
for(const input of [source,el("target"),...document.querySelectorAll(".options input,.options select,.checks input")]) input.addEventListener("input",update);
async function copy(id,value){
  if(!value)return;
  const label=id==="copy"?el(id).querySelector("span"):el(id);
  const original=label.dataset.text||label.textContent;
  label.dataset.text=original;
  try{
    try{await navigator.clipboard.writeText(value);}
    catch{
      const t=document.createElement("textarea"); t.value=value;
      t.style="position:fixed;left:0;top:0;opacity:0";document.body.appendChild(t);t.select();
      const ok=document.execCommand("copy");t.remove();
      if(!ok)throw Error("Copy blocked");
    }
    label.textContent="Copied!";
    clearTimeout(label.undo);label.undo=setTimeout(()=>label.textContent=original,1500);
  }catch{
    const host=el(id==="copy"?"status":"notice"),t=document.createElement("textarea");
    host.textContent="Select and copy the text below.";t.value=value;t.readOnly=true;t.rows=3;
    host.appendChild(t);t.select();
  }
}
el("rawCopy").onclick=()=>copy("rawCopy",val("equation"));
el("texCopy").onclick=()=>copy("texCopy",parsed?.tex);
el("copy").onclick=()=>copy("copy",output);
init();
