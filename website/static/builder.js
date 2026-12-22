"use strict";
const el=id=>document.getElementById(id);
const val=id=>el(id).value.trim();
const escapeHtml=s=>s.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
const quote=s=>JSON.stringify(s);
const emptyRow=(role,err="none",min="",max="")=>({
  role,err,min,max,initial:"",fixed:"",priorMean:"",priorSD:""
});
const reservedCoefficient="intrinsic_scatter is reserved for the fitted scatter. Choose another coefficient name.";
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
  delete el("integration").dataset.previous;
  for(const [id,value] of Object.entries({
    estimator:"map",population:"full",cv:"",device:"cpu",deviceIndex:"",
    samples:"512",starts:"1",maxIter:"600",seed:"42",
    fixedScatter:"",outlierProb:"",outlierRatio:"",censoring:"",
    exclude:"",domain:"",combine:"all",
    mixtureWeights:"",mixtureMeans:"",mixtureCovs:"",
    scatterPrior:"lognormal",scatterMedian:"0.4",scatterLogSD:"1",
    uncertainty:"off",level:"0.95",resamples:"500",chains:"4",draws:"1000",warmup:"500",sampler:"blocked",intervalKind:""
  }))el(id).value=value;
  for(const input of document.querySelectorAll(".checks input"))
    input.checked=["summary","prefit","statistics"].includes(input.id);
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
  const map=val("estimator")==="map";
  const signature=JSON.stringify([map,names.map(n=>[n,group(n)])]);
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
  const params=names.filter(n=>group(n)==="coefficient");
  const fields=[["initial","Start","Auto"],["fixed","Fixed","Free"]];
  if(map)fields.push(["priorMean","Prior mean","0"],["priorSD","Prior SD","10"]);
  el("coefficientNote").hidden=!map;
  el("coefficients").innerHTML=params.map(n=>
    '<div class="coefficient-row"><code>'+n+'</code>'+fields.map(([key,label,hint])=>
      '<label>'+label+'<input data-name="'+n+'" data-field="'+key+'" aria-label="'+n+' '+label+
      '" inputmode="decimal" autocomplete="off" placeholder="'+hint+'"></label>'
    ).join("")+'</div>'
  ).join("")||'<p class="note">No coefficients in this equation.</p>';
  for(const input of el("coefficients").querySelectorAll("input")){
    input.value=rows.get(input.dataset.name)[input.dataset.field];
  }
}
function syncOptions(){
  const map=val("estimator")==="map",fixed=!!val("fixedScatter");
  const prior=map&&!fixed,half=val("scatterPrior")==="half_cauchy";
  el("mixtureFields").hidden=val("population")!=="mixture";
  el("deviceLabel").classList.toggle("full",val("device")!=="cuda");
  el("deviceIndexLabel").hidden=el("cudaHelp").hidden=val("device")!=="cuda";
  for(const id of ["priorLabel","medianLabel","priorChecks"])el(id).hidden=!prior;
  el("logSDLabel").hidden=!prior||half;
  el("scaleTitle").textContent=half?"Scale (prior median)":"Prior median";
  el("scatterHelp").textContent=fixed
    ?"Fixed scatter has no prior. Zero requires positive response errors on every row. Clear the field to estimate scatter."
    :!map?"Maximum likelihood estimates scatter without a prior. Choose MAP to set a prior."
    :half?"Set the scale in response units. Half-Cauchy puts more density near zero than the default prior. Exact detections that the model can interpolate may prevent fitting."
    :"Set the median in response units. The SD applies to the natural logarithm of scatter. Check sensitivity when measurement noise dominates.";
  el("posteriorChoice").disabled=!map;
  if(!map && val("uncertainty")==="posterior")el("uncertainty").value="off";
  const mode=val("uncertainty");
  el("levelLabel").hidden=el("predictionLabel").hidden=mode==="off";
  el("resamplesLabel").hidden=mode!=="bootstrap";
  for(const id of ["chainsLabel","drawsLabel","warmupLabel","samplerLabel"])el(id).hidden=mode!=="posterior";
  el("intervalHelp").textContent=mode==="posterior"
    ?(val("sampler")==="blocked"&&!fixed?"Each step updates free scatter separately at the cost of another posterior evaluation. ":"")+
      "Check R-hat and effective sample sizes, including the scatter tails. The script withholds intervals when convergence checks fail."
    :mode==="bootstrap"?"Resample complete rows and refit. Check how many refits failed or reached a boundary before using percentile intervals."
    :map?"Choose a resampling method to propagate parameter uncertainty. Both methods require a converged fit and can take time."
    :"Bootstrap is available for maximum likelihood. Joint posterior sampling requires MAP.";
}
function update() {
  el("notice").textContent="";
  el("target").style.width=Math.min(140,Math.max(55,23+val("target").length*9))+"px";
  syncOptions();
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
    el("coefficients").innerHTML="";
    el("formula").textContent=e.message;
    el("formula").classList.toggle("warn",!!source.value.trim());
  }
  el("texCopy").disabled=!parsed;
  el("rawCopy").disabled=!val("equation");
  generate();
}
function numericValue(raw,label) {
  if(!raw)return null;
  if(!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(raw)||!Number.isFinite(Number(raw)))
    throw Error("Enter a finite number for "+label+" or leave it blank.");
  return Number(raw);
}
function numberField(id,label){return numericValue(val(id),label);}
function positive(id,label){
  const n=numberField(id,label);
  if(!(n>0))throw Error(label+" must be positive.");
  return n;
}
function count(id,label,min){
  const n=numberField(id,label);
  if(!Number.isSafeInteger(n)||n<min)throw Error(label+" must be an integer of at least "+min+".");
  return n;
}
function coefficientOptions(params,extra){
  const values={fixed:[],initial:[],priors:[]};
  for(const n of params){
    const r=rows.get(n),field=k=>numericValue(r[k].trim(),n+" "+k);
    const initial=field("initial"),fixed=field("fixed");
    const usePrior=val("estimator")==="map"&&(r.priorMean.trim()||r.priorSD.trim());
    const entry=quote(n)+": ";
    if(fixed!==null){
      if(usePrior||initial!==null||r.min.trim()||r.max.trim())
        throw Error("Clear the start, bounds and prior for fixed coefficient "+n+".");
      values.fixed.push(entry+fixed);
      continue;
    }
    if(initial!==null){
      if((r.min.trim()&&initial<Number(r.min))||(r.max.trim()&&initial>Number(r.max)))
        throw Error("The starting value for "+n+" must be within its bounds.");
      values.initial.push(entry+initial);
    }
    if(usePrior){
      const mean=field("priorMean")??0,sd=field("priorSD")??10;
      if(sd<=0)throw Error("Prior SD for "+n+" must be positive.");
      values.priors.push(entry+"("+mean+", "+sd+")");
    }
  }
  for(const [key,entries] of Object.entries(values))
    if(entries.length)extra(key,"{"+entries.join(", ")+"}");
  return params.length-values.fixed.length;
}
function addIntervals(lines,seed,response,free){
  const method=val("uncertainty");
  if(method==="off")return;
  const level=numberField("level","interval level");
  if(!(level>0&&level<1))throw Error("Interval level must be between 0 and 1, e.g. 0.95.");
  const posterior=method==="posterior";
  lines.push("","if not result.converged:",'    raise RuntimeError(result.diagnostics["message"])');
  if(posterior){
    if(val("estimator")!=="map")throw Error("Joint posterior sampling requires MAP.");
    if(!free)throw Error("Posterior sampling requires at least one free parameter.");
    const chains=count("chains","Chains",2),draws=count("draws","Draws",8);
    const warmup=count("warmup","Warmup",0);
    const sampler=val("sampler");
    if(!["blocked","mixed","random_walk"].includes(sampler))throw Error("Choose a posterior sampler.");
    lines.push("draws = result.sample_posterior(",
      "    draws="+draws+", warmup="+warmup+", chains="+chains+", seed="+seed+",",
      "    sampler="+quote(sampler)+",",")");
  }else{
    const refits=count("resamples","Bootstrap refits",2);
    lines.push("draws = result.bootstrap(n_resamples="+refits+", seed="+seed+")");
  }
  lines.push("print(draws.diagnostics)");
  if(posterior)lines.push('if draws.diagnostics["converged"]:');
  const pad=posterior?"    ":"";
  lines.push(pad+"print(draws.intervals(level="+level+"))");
  const kind=val("intervalKind");
  if(kind){
    const omit=[response,val("censoring")].filter(Boolean).map(quote);
    lines.push(pad+"# Replicate at the supplied inputs, keeping measurement widths.",
      pad+"inputs = data.drop(columns=["+omit.join(", ")+"])",
      pad+"print(draws.predictive_interval(",
      pad+"    inputs, kind="+quote(kind)+", level="+level+", seed="+seed,pad+"))");
  }
  if(posterior)lines.push("else:",'    print("Review convergence warnings before using intervals.")');
}
function exclusionCode(predictors){
  if(!val("exclude"))return "";
  let data;
  try{data=JSON.parse(val("exclude"));}catch{throw Error("Enter excluded intervals as JSON.");}
  if(!data||Array.isArray(data)||typeof data!=="object")
    throw Error("Map predictor names to lists of excluded intervals.");
  // In this format every JSON key belongs to the top-level predictor map.
  const keys=val("exclude").match(/"(?:[^"\\]|\\.)*"\s*:/g)||[];
  if(keys.length!==Object.keys(data).length)
    throw Error("List all gaps for each predictor under a single key.");
  const entries=Object.entries(data).map(([name,pairs])=>{
    if(!predictors.includes(name)||!Array.isArray(pairs)||!pairs.length)
      throw Error("Supply a nonempty interval list for each selected predictor with gaps.");
    const holes=pairs.map(pair=>{
      if(!Array.isArray(pair)||pair.length!==2||pair.some(x=>x!==null&&!Number.isFinite(x))||
         (pair[0]??-Infinity)>=(pair[1]??Infinity)||pair.every(x=>x===null))
        throw Error("Use increasing numeric pairs, with null for an unbounded side.");
      return "("+pair.map(x=>x===null?"None":String(x)).join(", ")+")";
    });
    return quote(name)+": ["+holes.join(", ")+"]";
  });
  return entries.length?"{"+entries.join(", ")+"}":"";
}
// Only emit comparisons of validated arithmetic. No Python or JavaScript is evaluated.
const domainLines=()=>val("domain").split(/\r?\n/).map(s=>s.trim()).filter(Boolean);
const domainToken=/(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[A-Za-z][A-Za-z0-9_]*|\*\*|[^\s]/g;
function domainCode(predictors){
  const clauses=domainLines().map((line,i)=>{
    const parts=line.split(/(<=|>=|<|>)/);
    const fail=msg=>{throw Error("Domain line "+(i+1)+". "+msg);};
    if(parts.length!==3)fail("Enter one comparison using <, <=, > or >=.");
    let hasPredictor=false;
    function side(raw){
      const expr=raw.trim();
      try{formatExpression(expr,val("target"));}catch(err){fail(err.message);}
      return expr.replace(domainToken,token=>{
        if(numeric.test(token)||["+","-","*","/","(",")","**"].includes(token))return token;
        if(token==="^")return "**";
        if(!predictors.includes(token))fail("Use only predictor names and arithmetic. Check "+token+".");
        hasPredictor=true;
        return "x["+quote(token)+"]";
      });
    }
    const comparison=side(parts[0])+" "+parts[1]+" "+side(parts[2]);
    if(!hasPredictor)fail("Include a predictor in each comparison.");
    return comparison;
  });
  if(clauses.length<2)return clauses[0]||"";
  const op=val("combine")==="any"?" | ":" & ";
  return clauses.map(s=>"("+s+")").join(op);
}
function syncIntegration(){
  const active=!!val("domain")||!!val("exclude").replace(/^{\s*}$/,"");
  const field=el("integration");
  if(active){
    field.dataset.previous??=field.value;
    field.value="quadrature";
  }else if(field.dataset.previous){
    field.value=field.dataset.previous;
    delete field.dataset.previous;
  }
  field.disabled=active;
  el("forcedIntegration").hidden=!active;
  el("combineLabel").hidden=domainLines().length<2;
}
function buildScript(){
  const response=val("target");
  const selected=selectedNames();
  const predictors=selected.filter(n=>rows.get(n).role==="predictor");
  const gaps=exclusionCode(predictors), domain=domainCode(predictors);
  const params=selected.filter(n=>rows.get(n).role==="coefficient");
  if(params.includes("intrinsic_scatter"))throw Error(reservedCoefficient);
  if(!val("path"))throw Error("Enter a CSV path in Fit options.");
  // Keep calibrated column order stable when the same equation is rearranged.
  const noisy=predictors.filter(n=>rows.get(n).err!=="none").sort();
  const mixture=val("population")==="mixture";
  const population=mixture?mixtureCode(noisy):quote(val("population"));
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
  const example=selector.value==="example"&&val("path")==="synthetic_data.csv";
  const lines=[];
  if(example)lines.push("from pathlib import Path");
  if(el("residualPlot").checked)lines.push("import matplotlib.pyplot as plt");
  lines.push("import pandas as pd","import astrafit as af","","columns = [",...cols,"]");
  if(example)lines.push('path = Path("synthetic_data.csv")','if not path.exists():','    path = Path("examples") / path');
  lines.push("data = pd.read_csv("+(example?"path":quote(val("path")))+", usecols=columns)","",
    ...(domain?["def allowed(x):","    return "+domain,""]:[]),
    "equation = "+quote(val("equation")),"result = af.fit(","    equation, data,",
    "    target="+quote(response)+",","    parameters=["+params.map(quote).join(", ")+"],");
  const extra=(k,v)=>lines.push("    "+k+"="+v+",");
  extra("strict_names","True");
  const freeCoefficients=coefficientOptions(params,extra);
  const prior=scatter===null&&val("estimator")==="map";
  if(scatter!==null)extra("fixed_scatter",String(scatter));
  if(prior){
    extra("scatter_prior",quote(val("scatterPrior")));
    extra("scatter_median",positive("scatterMedian","Scatter median or scale"));
    if(val("scatterPrior")==="lognormal")
      extra("scatter_log_sd",positive("scatterLogSD","SD of log scatter"));
  }
  if(probability!==null)extra("robust","("+probability+", "+ratio+")");
  if(status)extra("censoring",quote(status));
  if(constraints.length)extra("constraints","{"+constraints.join(", ")+"}");
  if(gaps)extra("exclude",gaps);
  if(domain)extra("domain","allowed");
  if(bounds.length)extra("bounds","{"+bounds.join(", ")+"}");
  extra("estimator",quote(val("estimator")));
  extra("integration",quote(val("integration")));
  if(val("integration")==="quadrature"||val("samples")!=="512")extra("samples",val("samples"));
  extra("population",population);
  if(val("device")==="cuda"){
    const index=val("deviceIndex");
    if(index&&(!/^(?:0|[1-9]\d*)$/.test(index)||Number(index)>127))
      throw Error("Enter a GPU index from 0 to 127 without leading zeros, or leave it blank.");
    extra("device",quote(index?"cuda:"+index:"cuda"));
  }
  const starts=count("starts","Starting points",1),steps=count("maxIter","Iteration limit",1);
  const seed=count("seed","Random seed",0);
  if(starts!==1)extra("starts",starts);
  if(steps!==600)extra("max_iter",steps);
  if(seed!==42)extra("seed",seed);
  if(!el("prefit").checked)extra("prefit","False");
  if(!el("statistics").checked)extra("statistics","False");
  if(val("cv"))extra("cv",val("cv"));
  lines.push(")","");
  if(el("summary").checked)lines.push("print(result.summary())");
  if(el("latex").checked)lines.push("print(result.latex(error=True))");
  if(el("stats").checked)lines.push("print(result.stats)");
  if(el("predict").checked)lines.push('print(result.predictions["true_mean"])');
  if(el("diagnostics").checked)lines.push("print(result.diagnostics)");
  if(el("latent").checked)lines.push("print(result.latent_means, result.latent_sd)");
  if(val("cv"))lines.push("print(result.cv.metrics)");
  if(el("checkIntegration").checked)lines.push("print(result.check_integration())");
  if(prior&&el("sensitivity").checked){
    lines.push("","# Same prior median, different shapes. Inspect convergence and warnings.",
      "print(result.sensitivity({",
      '    "Lognormal": {"scatter_prior": "lognormal", "scatter_log_sd": 1.0},',
      '    "Wider lognormal": {"scatter_prior": "lognormal", "scatter_log_sd": 2.0},',
      '    "Half-Cauchy": {"scatter_prior": "half_cauchy", "scatter_log_sd": 1.0},',
      "}).to_string())");
  }
  addIntervals(lines,seed,response,freeCoefficients||scatter===null||(!mixture&&noisy.length));
  if(el("residualPlot").checked)lines.push("","result.plot_residuals()","plt.show()");
  return lines.join("\n").trimEnd()+"\n";
}
function highlight(code){
  const token=/"(?:[^"\\]|\\.)*"|\b(?:import|as|None|True|def|return)\b|\b(?:pd|af|print|fit|read_csv|latex|summary|allowed)\b|\b\d+(?:\.\d+)?\b/g;
  return code.trimEnd().split("\n").map(line=>{
    const text=escapeHtml(line).replace(token,t=>{
      const cls=t[0]==='"'?"string":/^\d/.test(t)?"number":/^(import|as|None|True|def|return)$/.test(t)?"keyword":"fn";
      return '<span class="'+cls+'">'+t+'</span>';
    });
    return '<span class="line">'+(text||" ")+'</span>';
  }).join("\n");
}
function generate(){
  syncIntegration();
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
  if(field==="role"){Object.assign(r,emptyRow(r.role));renderRows(true);}
  generate();
});
el("coefficients").addEventListener("input",e=>{
  const {name,field}=e.target.dataset;
  if(!parsed||!field)return;
  rows.get(name)[field]=e.target.value;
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
  const role=renameFrom===null?addRole:rows.get(renameFrom)?.role;
  if(role==="coefficient"&&n==="intrinsic_scatter"){
    el("hint").textContent=reservedCoefficient;
    return;
  }
  if(renameFrom!==null){
    if(!parsed||!selectedNames().includes(renameFrom)){el("hint").textContent="The equation changed. Select the name again.";return;}
    if(n!==renameFrom&&selectedNames().includes(n)){el("hint").textContent="That name is already in the equation.";return;}
    const row=rows.get(renameFrom);
    if(row.role==="predictor"&&n!==renameFrom){
      el("domain").value=el("domain").value.replace(domainToken,t=>t===renameFrom?n:t);
      // Keep incomplete JSON editable and flag a stale key in the validation message.
      el("exclude").value=el("exclude").value.replace(/"([A-Za-z][A-Za-z0-9_]*)"(?=\s*:)/g,
        (token,name)=>name===renameFrom?quote(n):token);
    }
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
for(const input of [source,el("target"),...document.querySelectorAll(".options input,.options select,.options textarea,.checks input")]) input.addEventListener("input",update);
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
