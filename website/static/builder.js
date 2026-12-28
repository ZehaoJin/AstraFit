"use strict";
const el=id=>document.getElementById(id);
const val=id=>el(id).value.trim();
const escapeHtml=s=>s.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
const quote=s=>JSON.stringify(s);
const emptyRow=(role,err="none",min="",max="")=>({
  role,err,min,max,initial:"",fixed:"",priorMean:"",priorSD:"",
  widthSource:"default",column:{},constant:{}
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
// Both guide views use this builder's script generator and copy action.
const guideErrors={exact:"none",symmetric:"symmetric",split:"asymmetric"};
const builderOnlyDefaults={
  deviceIndex:"",priorScale:"median",priorProbability:"0.95",modeStarts:"",refineCap:"",
  mixtureWeights:"",mixtureMeans:"",mixtureCovs:"",
  resamples:"500",chains:"4",draws:"1000",warmup:"500",sampler:"blocked"
};
let guide;
function loadGuide(hash){
  const state=GuideConfig.read(hash);
  document.body.classList.toggle("guide-preview",state!==undefined&&hash.startsWith("#preview"));
  // An ordinary anchor jump must preserve the user's edits.
  if(state===undefined)return false;
  guide=state;
  el("guidedTemplate").hidden=el("guidedTemplate").disabled=!guide;
  if(!guide){
    selector.value="blank";
    return true;
  }
  const curve=guide.curve==="curve";
  templates.guided=[curve?"a*exp(-b*x**2)+c":"a*x+b","data.csv"];
  selector.value="guided";
  el("guideModel").textContent=curve
    ?"This sample curve is symmetric around x = 0. Edit it to match your model."
    :"In this line, a is the slope and b is the intercept.";
  el("guideTask").textContent=[
    guide.censored==="yes"?"Set the column for detections and limits under Outliers & response limits.":"",
    guide.predict==="1"?"Fitted predictions give the mean response for each supplied row.":"",
    guide.task==="compare"?"For a comparison, run each equation on the same rows with the same validation folds.":""
  ].filter(Boolean).join(" ");
  return true;
}
function init() {
  const example=selector.value==="example";
  const guided=selector.value==="guided";
  el("guideIntro").hidden=!guided;
  el("guideWarning").hidden=guide!==null||selector.value!=="blank";
  el("builderIntro").hidden=guided||!el("guideWarning").hidden;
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
  const settings=guided?guide:GuideConfig.defaults;
  measurementPairs.reset(settings.rho);
  for(const id of GuideConfig.fields)el(id).value=settings[id];
  for(const id of GuideConfig.checks)el(id).checked=settings[id]==="1";
  if(example)el("integration").value="quadrature";
  delete el("integration").dataset.previous;
  el("censoring").value="";
  el("exclude").value=el("domain").value="";
  el("combine").value="all";
  el("useGaps").checked=el("useDomain").checked=false;
  for(const id of ["cvCount","cvColumn","sampleCount"])el(id).value="";
  for(const [id,value] of Object.entries(builderOnlyDefaults))el(id).value=value;
  el("prefit").checked=el("statistics").checked=true;
  el("comparePopulation").checked=false;
  if(guided){
    rows.set("y",emptyRow("response",guideErrors[guide.y]));
    rows.set("x",emptyRow("predictor",guideErrors[guide.x],guide.limit==="none"?"":"0",guide.limit==="fraction"?"1":""));
    rows.set("a",{...emptyRow("coefficient","none",guide.aMin,guide.aMax),
      fixed:guide.aFixed,initial:guide.aInitial,priorMean:guide.aPriorMean,priorSD:guide.aPriorSD});
    if(guide.censored==="yes")el("censoring").value="status";
    el("observation-options").open=!!guide.outlierProb||guide.censored==="yes";
    el("coefficient-options").open=!!(guide.aFixed||guide.aInitial||guide.aPriorMean||guide.aPriorSD);
    el("optimizer").open=["device","samples","starts","maxIter","seed"].some(k=>guide[k]!==GuideConfig.defaults[k]);
  }
  el("useLimits").checked=[...rows.values()].some(r=>r.min||r.max);
  el("insert").hidden=true; renameFrom=null; lastOne=""; update();
}
function options(labels,chosen){
  return Object.entries(labels).map(([v,text])=>'<option value="'+v+'"'+(chosen===v?" selected":"")+'>'+text+'</option>').join("");
}
function renderLimits(names){
  const group=(role,title)=>{
    const members=names.filter(n=>rows.get(n).role===role);
    if(!members.length)return "";
    const fields=members.map(n=>`<div class="limit-row" data-name="${n}">
      <code>${n}</code>
      <input inputmode="decimal" autocomplete="off" aria-label="${n} minimum" data-field="min" placeholder="–">
      <input inputmode="decimal" autocomplete="off" aria-label="${n} maximum" data-field="max" placeholder="–">
    </div>`).join("");
    return `<div class="limit-group"><div class="limit-row limit-labels">
      <span>${title}</span><span>Min</span><span>Max</span></div>${fields}</div>`;
  };
  const host=el("limitRows");
  host.innerHTML=group("predictor","Predictors")+group("coefficient","Coefficients");
  for(const input of host.querySelectorAll("input")){
    input.value=rows.get(input.parentNode.dataset.name)[input.dataset.field];
  }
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
  const measurements=names.filter(n=>group(n)!=="coefficient");
  const params=names.filter(n=>group(n)==="coefficient");
  const row=n=>{
    const r=rows.get(n),target=r.role==="response";
    const menu=(key,opts,label)=>'<select aria-label="'+n+' '+label+'" data-field="'+key+'">'+options(opts,r[key])+'</select>';
    return '<div class="grid row" data-name="'+n+'"><button class="rename" title="Rename '+n+'" aria-label="Rename '+n+'"><code>'+n+'</code><svg viewBox="0 0 24 24"><path d="m4 16 13-13 4 4-13 13-5 1Z M14 6l4 4"/></svg></button>'+
      (target?'<span class="target-label">Response</span>':menu("role",{predictor:"Predictor",coefficient:"Coefficient"},"role"))+
      (r.role==="coefficient"?"":menu("err",errorLabels,"measurement error"))+'</div>';
  };
  const table=(members,kind,label)=>members.length?`
    <div class="variable-group ${kind}" role="group" aria-label="${label}">
      <div class="grid labels"><span>Name</span><span>Role</span>${kind==="measurements"?"<span>Error bars</span>":""}</div>
      ${members.map(row).join("")}
    </div>`:"";
  el("variables").innerHTML=table(measurements,"measurements","Response and predictors")+
    table(params,"coefficients","Coefficients");
  renderLimits(names);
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
  const prior=map&&!fixed,lognormal=val("scatterPrior")==="lognormal";
  const quantile=val("priorScale")==="quantile";
  el("refineLabel").hidden=!["quadrature","tangent"].includes(val("integration"));
  el("mixtureFields").hidden=!["mixture","mixture_all"].includes(val("population"));
  el("cvCountLabel").hidden=val("cv")!=="custom";
  el("cvColumnLabel").hidden=val("cv")!=="column";
  el("sampleCountLabel").hidden=val("samples")!=="custom";
  el("seedLabel").classList.toggle("full",val("samples")==="custom");
  el("deviceLabel").classList.toggle("full",val("device")!=="cuda");
  el("deviceIndexLabel").hidden=el("cudaHelp").hidden=val("device")!=="cuda";
  for(const id of ["priorLabel","priorScaleLabel","medianLabel","priorChecks"])el(id).hidden=!prior;
  el("logSDLabel").hidden=!prior||!lognormal;
  el("probLabel").hidden=!prior||!quantile;
  el("scaleTitle").textContent=quantile?"Threshold (response units)":"Prior median";
  el("scatterHelp").textContent=fixed
    ?"Fixed scatter has no prior. Zero requires positive response errors on every row. Clear the field to estimate scatter."
    :!map?"Maximum likelihood estimates scatter without a prior. Choose MAP to set a prior."
    :(quantile?"Use external knowledge. For example, 0.95 puts 95% of prior mass below the threshold. ":"Set the median in response units. ")+
      (lognormal?"The SD applies to the natural logarithm of scatter.":"This family has positive density near zero. Interpolating exact detections may prevent fitting.");
  el("posteriorChoice").disabled=!map;
  if(!map && val("uncertainty")==="posterior")el("uncertainty").value="off";
  const mode=val("uncertainty");
  el("levelLabel").hidden=el("predictionLabel").hidden=mode==="off";
  el("resamplesLabel").hidden=mode!=="bootstrap";
  for(const id of ["chainsLabel","drawsLabel","warmupLabel","samplerLabel"])el(id).hidden=mode!=="posterior";
  el("modesLabel").hidden=mode!=="posterior"||val("sampler")!=="multimodal";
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
      for(const [name,row] of rows)if(row.role==="response"){
        measurementPairs.rename(name,target);
        rows.delete(name);
      }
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
    el("limitRows").innerHTML="";
    el("coefficients").innerHTML="";
    el("formula").textContent=e.message;
    el("formula").classList.toggle("warn",!!source.value.trim());
  }
  el("texCopy").disabled=!parsed;
  el("rawCopy").disabled=!val("equation");
  const powers=parsed?.powers||[];
  el("powerReview").hidden=!powers.length;
  el("powerValues").textContent=powers.map(p=>p.value).join(", ");
  el("freePowers").hidden=el("powerHelp").hidden=!powers.some(p=>!Number.isInteger(p.value));
  generate();
}
// Preserve literal multipliers, integer powers, whitespace and existing settings.
el("freePowers").onclick=()=>{
  if(!parsed)return;
  const replacements=[];
  let index=1;
  for(const {start,end,value} of parsed.powers){
    if(Number.isInteger(value))continue;
    let name;
    do{name="power_"+index++;}while(rows.has(name));
    replacements.push({start,end,value,name});
  }
  if(!replacements.length)return;
  let expression=source.value;
  for(const {start,end,name} of [...replacements].reverse())
    expression=expression.slice(0,start)+name+expression.slice(end);
  if(expression.length>800){
    el("notice").textContent="Shorten the equation before adding named exponents.";
    return;
  }
  for(const {name,value} of replacements)
    rows.set(name,{...emptyRow("coefficient"),initial:String(value)});
  source.value=expression;
  el("coefficient-options").open=true;
  update();
  el("notice").textContent="Review the new coefficient starts and keep the bases positive for fractional powers.";
  source.focus();
};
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
// Disabled limits stay editable on re-enabling, but never reach the fit or guide.
function activeLimits(r){
  return el("useLimits").checked?[r.min.trim(),r.max.trim()]:["",""];
}
function coefficientOptions(params,extra){
  const values={fixed:[],initial:[],priors:[]};
  for(const n of params){
    const r=rows.get(n),field=k=>numericValue(r[k].trim(),n+" "+k);
    const initial=field("initial"),fixed=field("fixed");
    const [min,max]=activeLimits(r);
    const usePrior=val("estimator")==="map"&&(r.priorMean.trim()||r.priorSD.trim());
    const entry=quote(n)+": ";
    if(fixed!==null){
      if(usePrior||initial!==null||min||max)
        throw Error("Clear the start, bounds and prior for fixed coefficient "+n+".");
      values.fixed.push(entry+fixed);
      continue;
    }
    if(initial!==null){
      if((min&&initial<Number(min))||(max&&initial>Number(max)))
        throw Error("The starting value for "+n+" must be within its bounds.");
      values.initial.push(entry+initial);
    }
    if(usePrior){
      const mean=field("priorMean")??0,sd=field("priorSD")??10;
      if(sd<=0)throw Error("Prior SD for "+n+" must be positive.");
      if(mean!==0||sd!==10)values.priors.push(entry+"("+mean+", "+sd+")");
    }
  }
  for(const [key,entries] of Object.entries(values))
    if(entries.length)extra(key,"{"+entries.join(", ")+"}");
  return params.length-values.fixed.length;
}
function candidateStarts(params){
  let starts;
  try{starts=JSON.parse(val("modeStarts"));}
  catch{throw Error("Provide candidate starts as a JSON list.");}
  if(!Array.isArray(starts)||!starts.length)throw Error("Provide one or more candidate starts, or leave the field blank.");
  for(const start of starts){
    if(!start||typeof start!=="object"||Array.isArray(start)||!Object.keys(start).length)
      throw Error("Each start needs a map of free coefficients to numbers.");
    for(const [key,value] of Object.entries(start)){
      if(!params.includes(key)||rows.get(key).fixed.trim()||!Number.isFinite(value))
        throw Error("Use a finite number for each free coefficient in a candidate start.");
      const [lo,hi]=activeLimits(rows.get(key));
      if((lo&&value<Number(lo))||(hi&&value>Number(hi)))throw Error("Candidate starts must respect coefficient bounds.");
    }
  }
  return JSON.stringify(starts);
}
function addIntervals(lines,seed,response,free,measurements,params){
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
    if(!["blocked","multimodal","mixed","random_walk"].includes(sampler))throw Error("Choose a posterior sampler.");
    lines.push("draws = result.sample_posterior(",
      "    draws="+draws+", warmup="+warmup+", chains="+chains+", seed="+seed+",",
      "    sampler="+quote(sampler)+",");
    if(sampler==="multimodal"&&val("modeStarts"))
      lines.push("    mode_starts="+candidateStarts(params)+",");
    lines.push(")");
  }else{
    const refits=count("resamples","Bootstrap refits",2);
    lines.push("draws = result.bootstrap(n_resamples="+refits+", seed="+seed+")");
  }
  lines.push("print(draws.diagnostics)");
  if(posterior)lines.push('if draws.diagnostics["converged"]:');
  const pad=posterior?"    ":"";
  lines.push(pad+"print(draws.intervals(level="+level+"))");
  if(posterior&&!val("fixedScatter"))
    lines.push(pad+'print("One-sided scatter upper limit", draws.scatter_upper_limit(level='+level+'))');
  const kind=val("intervalKind");
  if(kind){
    const omit=[response,val("censoring"),val("cv")==="column"&&val("cvColumn")].filter(Boolean).map(quote);
    lines.push(pad+"# Replicate at the supplied inputs, keeping measurement widths.",
      pad+"inputs = data.drop(columns=["+omit.join(", ")+"])",
      pad+"print(draws.predictive_interval(",
      pad+"    inputs, kind="+quote(kind)+", level="+level+", seed="+seed+(measurements.length?",":""),
      ...measurements.map(([key,value])=>pad+"    "+key+"="+value+","),
      pad+"))");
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
function syncRules(){
  const limits=el("useLimits").checked,gaps=el("useGaps").checked,domain=el("useDomain").checked;
  // A disabled fieldset leaves the checkbox in its first legend operable.
  el("limitFields").disabled=!limits;
  el("gapFields").disabled=!gaps;
  el("domainFields").disabled=!domain;
  el("combineLabel").hidden=domainLines().length<2;
  const hasGaps=gaps&&!!val("exclude").replace(/^{\s*}$/,"");
  const hasDomain=domain&&!!val("domain");
  const active=hasDomain||hasGaps;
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
}
// Keep validation visible beside the edited fields, including on small screens.
function withFeedback(id,read){
  try {return read();}
  catch(error){
    el(id).textContent=error.message;
    el(id).hidden=false;
    throw error;
  }
}
function compileRules(predictors,params){
  const gaps=el("useGaps").checked?exclusionCode(predictors):"";
  const domain=el("useDomain").checked?domainCode(predictors):"";
  const constraints=[],bounds=[];
  for(const name of [...predictors,...params]){
    const row=rows.get(name);
    const [lo,hi]=activeLimits(row).map(x=>numericValue(x,"the limit on "+name));
    if(lo===null&&hi===null)continue;
    if(lo!==null&&hi!==null&&lo>=hi)throw Error("The minimum must be below the maximum for "+name+".");
    const arr=row.role==="predictor"?constraints:bounds;
    arr.push(quote(name)+": ("+(lo??"None")+", "+(hi??"None")+")");
  }
  return {gaps,domain,constraints,bounds};
}
function buildScript(){
  const response=val("target");
  const selected=selectedNames();
  const predictors=selected.filter(n=>rows.get(n).role==="predictor");
  const params=selected.filter(n=>rows.get(n).role==="coefficient");
  const {gaps,domain,constraints,bounds}=withFeedback("ruleError",()=>compileRules(predictors,params));
  if(params.includes("intrinsic_scatter"))throw Error(reservedCoefficient);
  if(!val("path"))throw Error("Enter a CSV path in Fit options.");
  // Keep calibrated column order stable when the same equation is rearranged.
  const noisy=predictors.filter(n=>rows.get(n).err!=="none").sort();
  const joint=["joint","mixture_all"].includes(val("population"));
  if(joint&&!noisy.length)throw Error("A joint population needs at least one uncertain predictor.");
  const normalGrid=(!joint||predictors.length===1)&&noisy.length===1&&rows.get(noisy[0]).err==="symmetric"&&!constraints.length&&!gaps&&!domain;
  const singleGrid=["adaptive","normal_grid"].includes(val("integration"));
  if(singleGrid&&!normalGrid)
    throw Error("Normal grid or adaptive integration requires one population coordinate with symmetric measurement errors and no predictor cuts. Choose quadrature for this setup.");
  const mixture=["mixture","mixture_all"].includes(val("population"));
  const mixed=noisy.length>0&&predictors.length>noisy.length;
  el("priorReview").hidden=val("estimator")!=="map"||!params.length;
  el("mlReview").textContent=el("statistics").checked
    ?"Compare MAP and ML in the output if the estimates differ."
    :"Enable Compute model scores to check MAP against ML.";
  el("populationReview").hidden=!noisy.length||mixture;
  el("jointReview").hidden=!mixed||joint;
  el("tangentReview").hidden=!noisy.length||val("integration")!=="tangent";
  el("fitReview").hidden=["priorReview","populationReview","jointReview","tangentReview"].every(k=>el(k).hidden);
  el("comparePopulationLabel").hidden=!mixed;
  if(!mixed)el("comparePopulation").checked=false;
  const population=mixture?mixtureCode(joint?[...predictors].sort():noisy):null;
  const cols=[];
  const all=new Set(), names=[response,...predictors];
  const widths=withFeedback("widthError",()=>errorWidths.compile(names,params,all,cols));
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
    if(all.has(status)||params.includes(status)||isWidthName(status,names))throw Error("Choose a separate column for censoring status.");
    all.add(status);
    cols.push("    "+quote(status)+",");
  }
  const predefined=val("cv")==="column";
  const cv=withFeedback("cvError",()=>{
    if(!val("cv"))return "";
    if(!predefined)return count(val("cv")==="custom"?"cvCount":"cv","Fold count",2);
    const column=val("cvColumn");
    if(!column||/[\r\n\0]/.test(column))throw Error("Enter the CSV column containing the fold IDs.");
    if(all.has(column)||params.includes(column)||isWidthName(column,names))
      throw Error("Choose a separate column for cross-validation folds.");
    all.add(column);
    cols.push("    "+quote(column)+",");
    return "data["+quote(column)+"]";
  });
  const measurements=withFeedback("pairError",()=>measurementPairs.compile(names,params,all,cols));
  if(widths.errors)measurements.unshift(["errors",widths.errors]);
  const lines=[];
  if(el("residualPlot").checked)lines.push("import matplotlib.pyplot as plt");
  lines.push("import pandas as pd","import astrafit as af","","columns = [",...cols,"]");
  // Fold IDs are labels. Preserve distinctions like 01 and 1 in the CSV.
  const foldType=predefined?', dtype={'+quote(val("cvColumn"))+': str}':"";
  lines.push("data = pd.read_csv("+quote(val("path"))+", usecols=columns"+foldType+")",
    ...(widths.rename?[widths.rename]:[]),"",
    ...(domain?["def allowed(x):","    return "+domain,""]:[]),
    "equation = "+quote(val("equation")),"result = af.fit(","    equation, data,");
  const extra=(k,v)=>lines.push("    "+k+"="+v+",");
  // Compare validated numeric values so inputs like 0.40 and 1e0 simplify too.
  const defaults=GuideConfig.defaults;
  const option=(key,value,defaultValue)=>{
    if(String(value)!==defaultValue)extra(key,quote(value));
  };
  option("target",response,"y");
  extra("parameters","["+params.map(quote).join(", ")+"]");
  extra("strict_names","True");
  for(const [key,value] of measurements)extra(key,value);
  const freeCoefficients=coefficientOptions(params,extra);
  const prior=scatter===null&&val("estimator")==="map";
  if(scatter!==null)extra("fixed_scatter",String(scatter));
  if(prior&&val("priorScale")==="quantile"){
    const upper=positive("scatterMedian","Scatter threshold");
    const p=numberField("priorProbability","Prior probability");
    if(!(p>0&&p<1))throw Error("Prior probability must be strictly between zero and one.");
    const shape=val("scatterPrior")==="lognormal"?", log_sd="+positive("scatterLogSD","SD of log scatter"):"";
    lines.push("    **af.calibrate_scatter("+upper+", probability="+p+", family="+quote(val("scatterPrior"))+shape+"),");
  }else if(prior){
    option("scatter_prior",val("scatterPrior"),defaults.scatterPrior);
    option("scatter_median",positive("scatterMedian","Scatter median or scale"),defaults.scatterMedian);
    if(val("scatterPrior")==="lognormal")
      option("scatter_log_sd",positive("scatterLogSD","SD of log scatter"),defaults.scatterLogSD);
  }
  if(probability!==null)extra("robust","("+probability+", "+ratio+")");
  if(status)extra("censoring",quote(status));
  if(constraints.length)extra("constraints","{"+constraints.join(", ")+"}");
  if(gaps)extra("exclude",gaps);
  if(domain)extra("domain","allowed");
  if(bounds.length)extra("bounds","{"+bounds.join(", ")+"}");
  option("estimator",val("estimator"),defaults.estimator);
  // AstraFit selects quadrature automatically for exclusions and domain callbacks.
  option("integration",val("integration"),gaps||domain?"quadrature":defaults.integration);
  const samples=withFeedback("sampleError",()=>{
    const n=count(val("samples")==="custom"?"sampleCount":"samples","Sample count",2);
    if(singleGrid&&n<64)throw Error("Use at least 64 points for adaptive integration or the normal grid.");
    if(2**Math.round(Math.log2(n))!==n)throw Error("Sample count must be a power of two, such as 4096.");
    return n;
  });
  option("samples",samples,defaults.samples);
  if(mixture)extra("population",population);
  else option("population",val("population"),defaults.population);
  if(val("device")==="cuda"){
    const index=val("deviceIndex");
    if(index&&(!/^(?:0|[1-9]\d*)$/.test(index)||Number(index)>127))
      throw Error("Enter a GPU index from 0 to 127 without leading zeros, or leave it blank.");
    extra("device",quote(index?"cuda:"+index:"cuda"));
  }
  const starts=count("starts","Starting points",1),steps=count("maxIter","Iteration limit",1);
  const seed=count("seed","Random seed",0);
  option("starts",starts,defaults.starts);
  option("max_iter",steps,defaults.maxIter);
  option("seed",seed,defaults.seed);
  if(!el("prefit").checked)extra("prefit","False");
  if(!el("statistics").checked)extra("statistics","False");
  if(cv)extra("cv",cv);
  lines.push(")","");
  if(!singleGrid&&val("refineCap")){
    if(cv||!noisy.length)throw Error("Refine only a numerical fit with uncertain predictors and cross-validation off.");
    const cap=count("refineCap","Refinement limit",2*samples);
    if(!Number.isInteger(Math.log2(cap)))throw Error("Use a power of two for the refinement limit.");
    lines.push("# Refit on denser Sobol grids when predictor integration is numerical.",
      'if result.diagnostics["integration_method"] != "analytic":',
      "    result = result.refine_integration(max_samples="+cap+")",
      '    print("Refit checks", result.diagnostics["integration_refinement"])',
      'else:', '    print("Analytic fit. No grid to refine.")', "");
  }
  if(el("summary").checked)lines.push("print(result.summary())");
  else {
    lines.push('print(result.estimator.upper(), result.coefficients, "scatter", result.intrinsic_scatter)');
    if(val("estimator")==="map"&&el("statistics").checked)
      lines.push("if result.ml_coefficients is not None:",
        '    print("ML for AIC/BIC", result.ml_coefficients, "scatter", result.ml_intrinsic_scatter)');
    lines.push('for warning in result.diagnostics["warnings"]:', '    print("AstraFit:", warning)');
  }
  if(el("latex").checked)lines.push("print(result.latex(error=True))");
  if(el("stats").checked){
    if(el("statistics").checked)lines.push('print("AIC and BIC use ML. Log evidence uses MAP and a Laplace approximation when available.")');
    lines.push("print(result.stats)");
  }
  if(el("predict").checked)lines.push('print(result.predictions["true_mean"])');
  if(el("diagnostics").checked)lines.push("print(result.diagnostics)");
  if(el("latent").checked)lines.push("print(result.latent_means, result.latent_sd)");
  if(cv)lines.push("print(result.cv.metrics)");
  if(el("checkIntegration").checked){
    const rule=!noisy.length
      ?"Exact predictors need no numerical grid."
      :normalGrid
        ?"A nonlinear fit with this error model can use adaptive integration. The script also checks a normal grid when eligible."
        :"Expect quadrature for this setup. The script prints the rule selected from the data.";
    el("integrationHelp").textContent="The check holds estimates fixed. "+rule+
      (noisy.length?" Compare the worst row and the average. Refit to see whether estimates change.":"");
    el("integrationHelp").hidden=false;
    lines.push("", "# Evaluate the fitted parameters again. Refit separately to compare estimates.",
      'checks = result.check_integration(integration="auto")',
      'print("Integration at fixed parameters", checks.attrs["integration"])',
      'print(checks.to_string(index=False))',
      'if not checks["samples"].any():', '    print("Analytic calculation. No grid used.")');
    if(normalGrid)lines.push('if result.diagnostics["recommended_integration"] == "adaptive":',
      '    print("Normal grid at fixed parameters")',
      '    print(result.check_integration(integration="normal_grid", samples='+Math.max(2048,2*samples)+').to_string(index=False))');
  }
  if(mixed&&el("comparePopulation").checked){
    lines.push("","# Both refits use the same measurements and quadrature. Compare slopes and scatter.",
      "print(result.sensitivity({",
      '    "Noisy only": {"population": "full", "integration": "quadrature"},',
      '    "Including exact": {"population": "joint", "integration": "quadrature"},',
      "})[[\"converged\", \"coefficients\", \"intrinsic_scatter\", \"warnings\"]].to_string())");
  }
  if(prior&&el("sensitivity").checked){
    lines.push("","# Same prior median, different shapes. Inspect convergence and warnings.",
      "print(result.sensitivity({",
      '    "Lognormal": {"scatter_prior": "lognormal", "scatter_log_sd": 1.0},',
      '    "Wider lognormal": {"scatter_prior": "lognormal", "scatter_log_sd": 2.0},',
      '    "Exponential": {"scatter_prior": "exponential", "scatter_log_sd": 1.0},',
      '    "Half-normal": {"scatter_prior": "half_normal", "scatter_log_sd": 1.0},',
      '    "Half-Cauchy": {"scatter_prior": "half_cauchy", "scatter_log_sd": 1.0},',
      "}).to_string())");
  }
  addIntervals(lines,seed,response,freeCoefficients||scatter===null||(!mixture&&noisy.length),measurements,params);
  if(el("residualPlot").checked)lines.push("","result.plot_residuals()","plt.show()");
  // A soft line break between fields keeps the copied CSV header on one line.
  const fields=[...all].flatMap((name,i)=>{
    const field=document.createElement("span");
    const escaped=/[",\r\n]/.test(name)?'"'+name.replaceAll('"','""')+'"':name;
    const last=i===all.size-1;
    field.textContent=escaped+(last?"":",");
    return last?[field]:[field,document.createElement("wbr")];
  });
  el("csvHeader").replaceChildren(...fields);
  el("csv-template").hidden=false;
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
// Only offer the reverse trip if the guide can reproduce the entire setup.
// Never put a custom expression, file path or column name in the fragment.
function guideReturnLink(){
  if(el("comparePopulation").checked)return "";
  if(["column","custom"].includes(val("cv"))||val("samples")==="custom")return "";
  if(el("integration").disabled||["normal_grid","adaptive"].includes(val("integration"))||
     ["half_normal","exponential"].includes(val("scatterPrior"))||
     !["full","diagonal"].includes(val("population")))return ""; // Advanced choices stay in the Builder.
  if(selectedNames().some(n=>rows.get(n).err!=="none"&&rows.get(n).widthSource!=="default"))return "";
  const rho=measurementPairs.guideRho();
  if(rho===null)return "";
  if(val("path")!=="data.csv"||val("target")!=="y"||val("equation")!==templates.guided[0]||
     !["","status"].includes(val("censoring"))||!el("prefit").checked||!el("statistics").checked||
     Object.entries(builderOnlyDefaults).some(([k,v])=>val(k)!==v))return "";
  const x=rows.get("x"), a=rows.get("a");
  if(x?.role!=="predictor"||a?.role!=="coefficient")return "";
  for(const name of parsed.names){
    if(name==="x"||name==="a")continue;
    const row=rows.get(name);
    if(row.role!=="coefficient"||activeLimits(row).some(Boolean)||row.fixed||row.initial||row.priorMean||row.priorSD)return "";
  }
  const error=k=>Object.keys(guideErrors).find(id=>guideErrors[id]===rows.get(k).err);
  const [min,max]=activeLimits(x),[aMin,aMax]=activeLimits(a);
  const limit=min===""&&max===""?"none":min==="0"&&max===""?"positive":
    min==="0"&&max==="1"?"fraction":null;
  const state={...guide,x:error("x"),y:error("y"),rho,limit,censored:val("censoring")?"yes":"no",
    aMin,aMax,aFixed:a.fixed,aInitial:a.initial,aPriorMean:a.priorMean,aPriorSD:a.priorSD};
  for(const k of GuideConfig.fields)state[k]=val(k);
  for(const k of GuideConfig.checks)state[k]=el(k).checked?"1":"0";
  if(state.estimator==="ml")state.aPriorMean=state.aPriorSD="";
  if(state.estimator==="ml"||state.fixedScatter)state.sensitivity="0";
  if(state.uncertainty==="off")state.intervalKind="";
  return GuideConfig.url(state);
}
function updateGuideReturn(){
  const supported=guide&&selector.value==="guided"&&output&&!document.body.classList.contains("guide-preview");
  const link=supported?guideReturnLink():"";
  el("guideReturn").hidden=!supported||link===GuideConfig.url(guide);
  el("applyBack").hidden=!link;
  el("applyBack").href=link.replace(/^index\.html/,"flow.html");
  el("builderOnly").hidden=Boolean(link);
}
function generate(){
  el("fitReview").hidden=el("comparePopulationLabel").hidden=true;
  el("integrationHelp").hidden=true;
  syncRules();
  errorWidths.render();
  measurementPairs.render();
  for(const id of ["widthError","pairError","cvError","sampleError","ruleError"]){
    el(id).hidden=true;
    el(id).textContent="";
  }
  el("csv-template").hidden=true;
  el("csvHeader").textContent="";
  try{
    if(!parsed)throw Error(guide===null&&selector.value==="blank"
      ?"Review your settings in the guide or enter an equation in the builder."
      :"Complete the equation to generate Python code.");
    output=buildScript();
    el("python").innerHTML=highlight(output);
    el("status").textContent="";
  }catch(e){
    output="";
    el("integrationHelp").hidden=true;
    el("python").textContent="# Waiting for model settings";
    el("status").textContent=e.message;
  }
  el("copy").disabled=!output;
  updateGuideReturn();
}
el("variables").addEventListener("input",e=>{
  const field=e.target.dataset.field;
  if(!field||!parsed)return;
  const name=e.target.parentNode.dataset.name,r=rows.get(name);
  r[field]=e.target.value;
  if(field==="role"){
    Object.assign(r,emptyRow(r.role));
    renderRows(true);
    el("variables").querySelector(`[data-name="${name}"] [data-field="role"]`).focus();
  }
  generate();
});
el("limitRows").addEventListener("input",e=>{
  const {field}=e.target.dataset;
  if(!field||!parsed)return;
  rows.get(e.target.parentNode.dataset.name)[field]=e.target.value;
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
    measurementPairs.rename(renameFrom,n);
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
for(const input of [source,el("target"),...document.querySelectorAll(".options input,.options select,.options textarea,.checks input,.rule-fields legend input")]) input.addEventListener("input",update);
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
errorWidths.connect();
measurementPairs.connect();
loadGuide(globalThis.location?.hash);
init();
// Changing the iframe fragment reuses the document. Refresh the preset when
// that happens so that copying always gives the code currently on screen.
globalThis.addEventListener("hashchange",()=>{
  if(loadGuide(globalThis.location.hash))init();
});
