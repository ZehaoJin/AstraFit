// Exercise the public copy controls and parse the generated script, without executing it.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
let clipboard="";
let nodes;
function fakeNode(){
  const children=[],classes=new Set(),listeners={};
  return {value:"",checked:false,hidden:false,children,style:{},dataset:{},
    classList:{toggle(k,on){if(on)classes.add(k);else classes.delete(k)},remove(k){classes.delete(k)},contains:k=>classes.has(k)},
    querySelectorAll(){return []},querySelector(){return this},appendChild(t){children.push(t)},
    replaceChildren(...items){this.textContent=items.map(item=>item.textContent).join("")},
    listeners,addEventListener(type,fn){listeners[type]=fn},
    focus(){}, select(){},setSelectionRange(l,r){this.selectionStart=l;this.selectionEnd=r},
    setRangeText(t,l,r){this.value=this.value.slice(0,l)+t+this.value.slice(r)},get selectedIndex(){return 0},
    set selectedIndex(v){if(this.options)this.value=this.options[v]}};
}
const el=k=>nodes[k]??=fakeNode();
const checks=["prefit","statistics","summary","latex","stats","predict","diagnostics","latent","checkIntegration","residualPlot","sensitivity","comparePopulation"];
function openBuilder(hash=""){
  nodes={};
  for(const [k,values] of Object.entries({estimator:["map","ml"],population:["full","diagonal"],cv:["","3","5","10"]}))el(k).options=values;
  el("template").value="example";el("summary").checked=true;
  const listeners={};
  const c=vm.createContext({location:{hash},URLSearchParams,listeners,addEventListener(k,fn){listeners[k]=fn},
    document:{body:el("body"),getElementById:el,querySelectorAll(selector){
    if(selector!==".checks input")return [];
    return checks.map(id=>Object.assign(el(id),{id}));
  },createElement:fakeNode},
    navigator:{clipboard:{writeText(s){clipboard=s;}}},setTimeout:()=>{},clearTimeout:()=>{}});
  const run=s=>vm.runInContext(s,c);
  for(const f of ["formula","mixture","guide-config","error-widths","error-pairs","builder"])run(fs.readFileSync("dist/"+f+".js","utf8"));
  return run;
}
const run=openBuilder();
const scripts=[];
function copy(id){assert.equal(el(id).disabled,false);el(id).onclick();return clipboard}
function script(){const code=copy("copy");scripts.push(code);return code;}
assert.ok(script().split("\n").includes('data = pd.read_csv("synthetic_data.csv", usecols=columns)'));
assert.doesNotMatch(scripts[0],/pathlib|Path\(|path\.exists\(/);
assert.match(script(),/constraints=\{"x_3": \(0, 1\)\}/);
assert.match(script(),/strict_names=True/);
assert.match(script(),/integration="quadrature"/);
assert.doesNotMatch(script(),/target=|scatter_prior=|scatter_median=|scatter_log_sd=|estimator=|samples=|population=/);
assert.equal(el("useLimits").checked,true);
assert.equal(el("integrationHelp").hidden,true);
assert.doesNotMatch(el("variables").innerHTML,/data-field="(?:min|max)"/);
assert.match(el("limitRows").innerHTML,/aria-label="x_3 minimum"/);
assert.match(el("variables").innerHTML,/class="variable-group measurements"/);
assert.match(el("variables").innerHTML,/class="variable-group coefficients"/);
assert.doesNotMatch(el("variables").innerHTML.split('class="variable-group coefficients"')[1],/data-field="err"|class="dash"/);
assert.equal(el("limitFields").disabled,false);
assert.equal(el("gapFields").disabled,true);
assert.equal(el("domainFields").disabled,true);
el("integration").value="tangent";
el("useDomain").checked=el("useGaps").checked=true;
el("domain").value="x_2**2 + x_3**2 <= 1";el("exclude").value='{"x_3":[[0.4,0.6]]}';
run("generate()");
assert.ok(script().includes('def allowed(x):\n    return x["x_2"]**2 + x["x_3"]**2 <= 1'));
assert.match(script(),/domain=allowed,/);
assert.equal(el("integration").value,"quadrature");
assert.doesNotMatch(script(),/integration=/);
assert.equal(el("integration").disabled,true);
assert.equal(el("combineLabel").hidden,true);
assert.equal(el("gapFields").disabled,false);
assert.equal(el("domainFields").disabled,false);
el("useGaps").checked=false;run("generate()");
assert.doesNotMatch(script(),/exclude=/);
assert.equal(el("integration").disabled,true);
el("useDomain").checked=false;run("generate()");
assert.doesNotMatch(script(),/domain=allowed|exclude=|def allowed\(/);
assert.equal(el("integration").value,"tangent");
rename("x_3","fraction");
el("useDomain").checked=el("useGaps").checked=true;run("generate()");
assert.ok(script().includes('x["fraction"]**2 <= 1'));
assert.ok(script().includes('exclude={"fraction": [(0.4, 0.6)]}'));
el("domain").value="fraction > 1e-3\n(x_1 + x_2)^2 < 1";
run("generate()");
assert.equal(el("combineLabel").hidden,false);
assert.ok(script().includes('(x["fraction"] > 1e-3) & ((x["x_1"] + x["x_2"])**2 < 1)'));
el("combine").value="any";el("device").value="cuda";run("generate()");
assert.ok(script().includes(') | ('));
assert.match(script(),/device="cuda"/);
for(const expr of ["a > 0","y < 2","1 < 2","x_1 < x_2 < 5","x_1 >= ","x_1 < foo()","sin(x_1) > 0",'x_1 > 0; quit()', 'x_1 < x_3']){
  el("domain").value=expr;run("generate()");assert.equal(el("copy").disabled,true,expr);
}
el("domain").value="";run("generate()");
assert.equal(el("integration").disabled,true);
el("exclude").value="";run("generate()");
assert.doesNotMatch(script(),/integration=/);
assert.equal(el("integration").disabled,false);
run("init()");
el("limitRows").listeners.input({target:{dataset:{field:"min"},parentNode:{dataset:{name:"x_3"}},value:"2"}});
assert.ok(el("copy").disabled&&!el("ruleError").hidden);
el("useLimits").checked=false;
run("rows.get('c').fixed='-1';generate()");
assert.ok(el("limitFields").disabled&&!el("limitFields").hidden);
assert.doesNotMatch(script(),/constraints=|bounds=/);
assert.match(script(),/fixed=\{"c": -1\}/);
assert.equal(run("rows.get('x_3').min"),"2");
el("useLimits").checked=true;
run("generate()");assert.ok(el("copy").disabled);
run("init()");
el("useGaps").checked=true;
el("exclude").value='{"x_1":[[0.4,0.6]],"x_2":[[null,-1],[1,2]]}';
run("generate()");
assert.match(script(),/exclude=\{"x_1": \[\(0.4, 0.6\)\], "x_2": \[\(None, -1\), \(1, 2\)\]\}/);
for(const value of ['{"x_1":[[2,1]]}','{"x_1":[[0,1]],"x_1":[[2,3]]}','{"y":[[0,1]]}','{"a":[[1,2]]}','{"x_2":[["code()",1]]}',"not JSON"]){
  el("exclude").value=value;run("generate()");assert.equal(el("copy").disabled,true);
}
run("init()");
assert.doesNotMatch(script(),/scatter_prior=|scatter_median=|scatter_log_sd=/);
assert.doesNotMatch(script(),/statistics=False|prefit=False/);
assert.doesNotMatch(script(),/fixed_scatter|robust=|censoring=/);
el("fixedScatter").value="0";run("generate()");
assert.match(script(),/fixed_scatter=0,/);
el("fixedScatter").value="0.15";el("outlierProb").value=".04";el("outlierRatio").value="5";
el("censoring").value="source status";run("generate()");
assert.match(script(),/fixed_scatter=0.15,/);
assert.match(script(),/robust=\(0.04, 5\),/);
assert.match(script(),/"source status",\n\]/);
assert.match(script(),/censoring="source status",/);
for(const [id,input] of [["fixedScatter","-1"],["fixedScatter","0"],["fixedScatter","nan"],["fixedScatter","1+1"],["outlierProb",""],["outlierProb","1"],["outlierRatio","1"],["censoring","y_std_plus"]]){
  const before=el(id).value;el(id).value=input;run("generate()");
  assert.equal(el("copy").disabled,true,id+"="+input);el(id).value=before;
}
run("init()");
assert.doesNotMatch(script(),/fixed_scatter|robust=|censoring=/);
assert.match(copy("texCopy"),/x_\{2\}/);
assert.equal(copy("rawCopy"),el("equation").value);
function rename(old,name){
  el("variables").onclick({target:{closest:()=>({parentNode:{dataset:{name:old}}})}});
  el("identifier").value=name;el("add").onclick();
}
rename("b","intrinsic_scatter");
assert.match(el("hint").textContent,/reserved/i);
assert.ok(copy("rawCopy").includes("b*x_1"));
run("init()");
rename("x_1","intrinsic_scatter");
assert.match(script(),/"intrinsic_scatter"/);
run("rows.get('intrinsic_scatter').role='coefficient'; generate()");
assert.equal(el("copy").disabled,true);
assert.match(el("status").textContent,/reserved/i);
run("init()");
run("newName('coefficient')");
el("identifier").value="intrinsic_scatter";el("add").onclick();
assert.match(el("hint").textContent,/reserved/i);
run("init()");
rename("x_3","fraction");
assert.match(script(),/constraints=\{"fraction": \(0, 1\)\}/);
assert.match(script(),/fraction_std_plus/);
rename("c","slope");
assert.match(script(),/bounds=\{"slope": \(0, None\)\}/);
assert.match(copy("rawCopy"),/exp\(-slope\*x_2/);
rename("y","intensity");assert.match(script(),/target="intensity"/);
rename("x_1","x_2");assert.ok(el("hint").textContent);
for(const template of ["line","quadratic","power","blank"]){
 el("template").value=template;run("init()");
 if(template!=="blank")script();
 if(template==="line"){
   el("fixedScatter").value="0";run("generate()");assert.equal(el("copy").disabled,true);
 }
}
assert.equal(el("copy").disabled,true);
run("newName('coefficient')");assert.equal(el("identifier").value,"a");run("add()");
run("newName('predictor')");assert.equal(el("identifier").value,"x_1");run("add()");
assert.equal(copy("rawCopy"),"a * x_1");
assert.match(script(),/parameters=\["a"\]/);
run("newName('coefficient')");assert.equal(el("identifier").value,"b");
run("newName('predictor')");assert.equal(el("identifier").value,"x_2");
el("target").value="flux";el("equation").value="offset + slope*mass_1 + sqrt(radius)";
el("useLimits").checked=true;
run("update();rows.get('mass_1').err='mixed';rows.get('radius').err='asymmetric';rows.get('slope').min='0';generate()");
assert.equal(copy("rawCopy"),el("equation").value);
assert.equal(copy("texCopy"),String.raw`\mathrm{flux} = \mathrm{offset} + \mathrm{slope}\,\mathrm{mass}_{1} + \sqrt{\mathrm{radius}}`);
el("estimator").value="ml";el("latex").checked=true;el("cv").value="5";el("path").value='file "name".csv';run("update()");
for(const key of ['"mass_1_std"','"mass_1_std_minus"','"radius_std_plus"','target="flux"','cv=5','estimator="ml"','bounds={"slope": (0, None)}','latex(error=True)'])assert.ok(script().includes(key),key);
run("rows.get('slope').max='-2'; generate()");assert.equal(el("copy").disabled,true);
for(const eq of ["a +","import os","a + __import__('os')","a+flux", "a*foo(x)", "x^101","<img>", "a*x_1)"]){
 el("equation").value=eq;run("update()");assert.equal(el("copy").disabled,true,eq);assert.equal(el("texCopy").disabled,true,eq);
}
for(const eq of ["a*b+log10(x_n)","-sin(p/2) * x^2","3*(x+2)/exp(-x)","a * (x_1 + x_2)**2"]){
 el("equation").value=eq;run("update()");assert.ok(copy("texCopy"));script();
}

function set(fields){
  for(const [id,v] of Object.entries(fields)){
    if(typeof v==="boolean")el(id).checked=v;
    else el(id).value=v;
  }
  run("update()");
}
function invalid(id,value){
  const before=el(id).value;
  set({[id]:value});
  assert.equal(el("copy").disabled,true,id+" = "+value);
  assert.ok(el("status").textContent);
  set({[id]:before});
  assert.equal(el("copy").disabled,false,id+" restored");
}
el("template").value="example";run("init()");
set({samples:"custom",sampleCount:"512",scatterMedian:"0.400",scatterLogSD:"1e0"});
run("Object.assign(rows.get('a'),{priorMean:'0.0',priorSD:'1e1'});generate()");
assert.equal(script(),scripts[0]);
run("rows.get('b').priorMean='2';generate()");
assert.match(script(),/priors=\{"b": \(2, 10\)\}/);
set({scatterMedian:"0.3"});
assert.match(script(),/scatter_median=0.3,/);
assert.doesNotMatch(script(),/scatter_prior=|scatter_log_sd=/);
run("init()");
assert.equal(el("device").value,"cpu");
assert.equal(el("deviceIndexLabel").hidden,true);
assert.doesNotMatch(script(),/device=/);
set({device:"cuda"});
assert.equal(el("deviceIndexLabel").hidden,false);
assert.equal(el("cudaHelp").hidden,false);
assert.match(script(),/device="cuda",/);
set({deviceIndex:"0"});
assert.match(script(),/device="cuda:0",/);
set({deviceIndex:"2",uncertainty:"bootstrap"});
assert.match(script(),/device="cuda:2",/);
assert.match(script(),/result\.bootstrap\(/);
for(const value of ["-1","01","2.5","1e2","128","cuda:1"])invalid("deviceIndex",value);
set({device:"cpu",deviceIndex:"bad"});
assert.equal(el("deviceIndexLabel").hidden,true);
assert.equal(el("cudaHelp").hidden,true);
assert.doesNotMatch(script(),/device=/);
run("init()");
assert.equal(el("deviceIndex").value,"");
assert.equal(script(),scripts[0]);
set({scatterLogSD:"2",sensitivity:true});
assert.match(script(),/scatter_log_sd=2,/);
assert.match(script(),/"half_cauchy", "scatter_log_sd": 1.0/);
invalid("scatterLogSD","0");
invalid("scatterMedian","-1");
set({scatterPrior:"half_cauchy",scatterMedian:".12",sensitivity:false});
assert.equal(el("logSDLabel").hidden,true);
assert.match(script(),/scatter_prior="half_cauchy",\s+scatter_median=0.12,/);
assert.doesNotMatch(script(),/scatter_log_sd/);
invalid("scatterMedian","0");
invalid("scatterMedian","1e400");
invalid("scatterMedian","1/2");
set({priorScale:"quantile",scatterPrior:"exponential",scatterMedian:"0.2"});
assert.ok(script().includes('**af.calibrate_scatter(0.2, probability=0.95, family="exponential"),'));
assert.equal(el("probLabel").hidden,false);
invalid("priorProbability","1");invalid("priorProbability","0");
set({scatterPrior:"lognormal"});
assert.ok(script().includes('family="lognormal", log_sd=2'));
set({scatterPrior:"half_normal",priorScale:"median"});
assert.ok(script().includes('scatter_prior="half_normal"'));
assert.equal(el("probLabel").hidden,true);
set({fixedScatter:".12",sensitivity:true});
assert.equal(el("priorLabel").hidden,true);
assert.doesNotMatch(script(),/scatter_prior|scatter_median|scatter_log_sd|sensitivity/);
set({fixedScatter:"",estimator:"ml"});
assert.doesNotMatch(script(),/scatter_prior|scatter_median|scatter_log_sd|sensitivity/);
assert.equal(el("posteriorChoice").disabled,true);
set({estimator:"map",scatterPrior:"lognormal",sensitivity:false});
assert.equal(el("logSDLabel").hidden,false);
assert.match(script(),/scatter_log_sd=2,/);

run("init()");
set({starts:"2",maxIter:"300",seed:"7",prefit:false,statistics:false,
  diagnostics:true,latent:true,checkIntegration:true,residualPlot:true});
for(const kw of ["starts=2","max_iter=300","seed=7","prefit=False","statistics=False",
  "result.diagnostics","latent_sd",'check_integration(integration="auto")','checks.attrs["integration"]',"plot_residuals()"])assert.ok(script().includes(kw),kw);
assert.equal(el("integrationHelp").hidden,false);
assert.match(el("integrationHelp").textContent,/holds estimates fixed.*quadrature/);
assert.doesNotMatch(script(),/integration="normal_grid"|refine_integration/);
assert.ok(script().includes('checks.to_string(index=False)'));
set({checkIntegration:false});
assert.equal(el("integrationHelp").hidden,true);
invalid("starts","0");invalid("seed","-1");invalid("maxIter","1.5");
run("init(); Object.assign(rows.get('b'),{initial:'1',priorMean:'0.5',priorSD:'.8'});rows.get('a').fixed='1.5';generate()");
assert.match(script(),/fixed=\{"a": 1.5\}/);
assert.match(script(),/initial=\{"b": 1\}/);
assert.match(script(),/priors=\{"b": \(0.5, 0.8\)\}/);
rename("b","slope");assert.match(script(),/priors=\{"slope"/);
set({estimator:"ml"});assert.doesNotMatch(script(),/priors=/);
set({estimator:"map"});
for(const [key,value] of [["priorSD","0"],["fixed","1"],["max","0.1"],["initial","NaN"]]){
  const row=run("rows.get('slope')"),old=row[key];row[key]=value;
  run("generate()");assert.equal(el("copy").disabled,true,key);
  row[key]=old;run("generate()");assert.equal(el("copy").disabled,false);
}
run("init()");
assert.equal(el("comparePopulationLabel").hidden,false);
assert.equal(el("jointReview").hidden,false);
set({comparePopulation:true,summary:false,diagnostics:false,stats:true});
assert.ok(script().includes('"Including exact": {"population": "joint", "integration": "quadrature"}'));
assert.ok(script().includes('for warning in result.diagnostics["warnings"]'));
assert.ok(script().includes('print("ML for AIC/BIC", result.ml_coefficients'));
assert.ok(script().includes('AIC and BIC use ML'));
set({equation:"a+b*x_1",statistics:false});
assert.doesNotMatch(script(),/ml_coefficients|AIC and BIC|Including exact/);
assert.equal(el("comparePopulationLabel").hidden,true);
assert.equal(el("comparePopulation").checked,false);
assert.equal(el("powerReview").hidden,true);
set({equation:"a*x_1^(-1.5) + x_1**2 + power_1*x_1**1.3e0"});
assert.equal(el("powerReview").hidden,false);
assert.equal(el("freePowers").hidden,false);
el("freePowers").onclick();
assert.equal(el("equation").value,"a*x_1^power_2 + x_1**2 + power_1*x_1**power_3");
assert.equal(el("freePowers").hidden,true);
assert.ok(script().includes('initial={"power_2": -1.5, "power_3": 1.3}'));
set({equation:"a*x_1**1.5043",statistics:true});
el("freePowers").onclick();
assert.ok(script().includes('initial={"power_4": 1.5043}'));
assert.equal(el("powerReview").hidden,true);
run("init()");
set({population:"joint"});
assert.equal(el("jointReview").hidden,true);
assert.match(script(),/population="joint"/);
set({population:"mixture_all"});
assert.equal(el("copy").disabled,true);
assert.equal(el("mixtureNames").textContent,"x_1, x_2, x_3");
set({mixtureWeights:"[1]",mixtureMeans:"[[0,0,0]]",
  mixtureCovs:"[[[1,0,0],[0,1,0],[0,0,1]]]"});
assert.match(script(),/names=\["x_1",\s*"x_2",\s*"x_3"\]/);
run("init()");
set({population:"mixture"});
assert.equal(el("copy").disabled,true);
assert.equal(el("mixtureNames").textContent,"x_2, x_3");
set({mixtureWeights:"[0.4,0.6]",mixtureMeans:"[[-0.6,0.4],[0.6,0.6]]",
  mixtureCovs:"[[[0.4,0],[0,0.03]],[[0.4,0.01],[0.01,0.03]]]"});
assert.match(script(),/population=af.GaussianMixture\(/);
invalid("mixtureWeights","[0.1,0.2]");
invalid("mixtureMeans","[[1],[2]]");
invalid("mixtureCovs","[[[1,2],[2,1]],[[1,0],[0,1]]]");
invalid("mixtureWeights","[1, float('nan')]");
run("init()");
set({equation:"a+b*x_1",uncertainty:"posterior",scatterPrior:"half_cauchy",intervalKind:"true"});
assert.match(script(),/draws=1000, warmup=500, chains=4, seed=42/);
assert.equal(el("samplerLabel").hidden,false);
assert.match(script(),/sampler="blocked"/);
assert.match(el("intervalHelp").textContent,/updates free scatter/);
set({sampler:"mixed"});
assert.match(script(),/sampler="mixed"/);
set({sampler:"random_walk"});
assert.match(script(),/sampler="random_walk"/);
invalid("sampler","unsupported");
set({sampler:"multimodal"});
assert.equal(el("modesLabel").hidden,false);
assert.doesNotMatch(script(),/mode_starts/);
set({modeStarts:'[{"b":-1},{"b":1}]'});
assert.ok(script().includes('mode_starts=[{"b":-1},{"b":1}]'));
for(const raw of ['[]','[{}]','[{"x_1":1}]','[{"b":1e400}]','{"a":5}','[{"b":"bad"}]'])
  invalid("modeStarts",raw);
set({sampler:"blocked"});
assert.match(script(),/draws.scatter_upper_limit\(level=/);
assert.match(script(),/if draws.diagnostics\["converged"\]:\s+print\(draws.intervals/);
invalid("level","1");invalid("draws","7");invalid("warmup","-1");invalid("chains","1");
set({draws:"8",warmup:"0",chains:"2",level:".9",seed:"0"});
assert.match(script(),/draws=8, warmup=0, chains=2, seed=0/);
set({estimator:"ml"});
assert.equal(el("uncertainty").value,"off");
assert.doesNotMatch(script(),/sample_posterior|intervals/);
assert.equal(el("samplerLabel").hidden,true);
assert.doesNotMatch(script(),/sampler=/);
set({uncertainty:"bootstrap",resamples:"6",intervalKind:"measured"});
assert.match(script(),/bootstrap\(n_resamples=6, seed=0\)/);
assert.match(script(),/kind="measured", level=0.9/);
invalid("resamples","1");
set({equation:"a",estimator:"map",uncertainty:"off"});
assert.match(script(),/parameters=\["a"\]/);
run("rows.get('a').fixed='1'");
set({fixedScatter:"0.1",uncertainty:"posterior"});
assert.equal(el("copy").disabled,true);
run("init()");
assert.equal(script(),scripts[0]);
openBuilder("#fit-options");
assert.equal(script(),scripts[0]);
const normal=openBuilder("#guided?curve=curve&x=symmetric&y=symmetric&limit=none&censored=no&task=fit");
el("integration").value="normal_grid";
el("checkIntegration").checked=true;
normal("update()");
assert.match(script(),/integration="normal_grid"/);
assert.ok(script().includes('result.check_integration(integration="normal_grid", samples='));
assert.match(el("integrationHelp").textContent,/adaptive integration.*Refit/);
assert.ok(script().includes('if result.diagnostics["recommended_integration"] == "adaptive":'));
assert.doesNotMatch(script(),/refine_integration/);
el("integration").value="quadrature";
el("refineCap").value="8192";
normal("update()");
assert.ok(script().includes("result = result.refine_integration(max_samples=8192)"));
assert.ok(script().includes('if result.diagnostics["integration_method"] != "analytic":'));
assert.ok(script().includes('result.diagnostics["integration_refinement"]'));
el("refineCap").value="513";
normal("update()");
assert.ok(el("copy").disabled);
el("refineCap").value="";
el("integration").value="adaptive";
normal("update()");
assert.match(script(),/integration="adaptive"/);
el("samples").value="32";
normal("update()");
assert.ok(el("copy").disabled);
assert.equal(el("integrationHelp").hidden,true);
assert.match(el("sampleError").textContent,/at least 64/);
el("samples").value="64";
normal("update()");
assert.ok(script().includes("samples=64,"));
el("samples").value="512";
normal("rows.get('x').err='asymmetric';generate()");
assert.ok(el("copy").disabled);
el("integration").value="quadrature";
normal("rows.get('x').err='none';generate()");
assert.match(el("integrationHelp").textContent,/Exact predictors/);
assert.ok(script().includes('if not checks["samples"].any():'));
assert.doesNotMatch(script(),/integration="normal_grid"/);
const guided="#guided?curve=curve&x=split&y=symmetric&limit=fraction&censored=yes&task=compare";
openBuilder(guided);
assert.equal(el("template").value,"guided");
assert.equal(el("guideIntro").hidden,false);
assert.equal(el("observation-options").open,true);
const curved=script();
for(const part of ['"y", "y_std"','"x", "x_std_minus", "x_std_plus"','censoring="status"',
  'equation = "a*exp(-b*x**2)+c"','parameters=["a", "b", "c"]','constraints={"x": (0, 1)}',
  'integration="quadrature"','cv=5','result.cv.metrics','pd.read_csv("data.csv"'])assert.ok(curved.includes(part),part);
assert.doesNotMatch(curved,/bounds=|fixed=|robust=|priors=/);
el("template").value="example";el("template").onchange();
assert.equal(el("guideIntro").hidden,true);
assert.equal(script(),scripts[0]);
el("template").value="guided";el("template").onchange();
el("path").value="changed.csv";el("reset").onclick();
assert.equal(script(),curved);
openBuilder("#guided?task=predict&curve=line&x=symmetric&y=split&limit=positive&censored=no");
const line=script();
for(const part of ['equation = "a*x+b"','"x", "x_std"','"y", "y_std_minus", "y_std_plus"',
  'constraints={"x": (0, None)}','result.predictions["true_mean"]'])assert.ok(line.includes(part),part);
assert.doesNotMatch(line,/cv=|censoring=|integration=/);
openBuilder("#guided?curve=curve&x=exact&y=exact&limit=none&censored=yes&task=fit");
assert.doesNotMatch(script(),/integration=/);
assert.doesNotMatch(script(),/_std|constraints=|cv=|result.predictions/);
for(const hash of [guided+"&x=exact",guided+"&path=secret.csv",guided.replace("curve=curve","curve=unknown"),
  guided.replace("split","unknown"),guided.replace("symmetric","split"),guided.replace("fraction","custom"),
  guided.replace("compare","run()"),guided.replace("x=split&","")]){
  openBuilder(hash);
  assert.equal(el("guideWarning").hidden,false,hash);
  assert.equal(el("copy").disabled,true,hash);
  assert.equal(el("equation").value,"",hash);
}
// Keep the original six-field links working, including their implied defaults.
const config=require("./dist/guide-config.js");
const fragment=url=>url.slice(url.indexOf("#"));
assert.equal(config.read("#fit-options"),undefined);
assert.equal(config.validate(config.defaults),"");
assert.deepEqual(config.read(fragment(config.url(config.defaults))),config.defaults);
assert.equal([...new URLSearchParams(config.url(config.defaults).split("?")[1])].length,6);
const axes={
  task:["fit","predict","compare"],curve:["line","curve","unknown"],
  x:["exact","symmetric","split","unknown"],y:["exact","symmetric","split","unknown"],
  censored:["yes","no"],limit:["none","positive","fraction","custom"]
};
let presets=0;
const answers=Object.entries(axes).reduce((sets,[key,values])=>sets.flatMap(set=>
  values.map(value=>({...set,[key]:value}))),[{}]);
for(const a of answers){
  const url=config.url(a);
  if(Object.values(a).includes("unknown")||a.limit==="custom"||(a.censored==="yes"&&a.y==="split")){
    assert.equal(url,"");
    assert.equal(config.read("#guided?"+new URLSearchParams(a)),null);
    continue;
  }
  presets++;
  openBuilder(fragment(url));
  assert.equal(el("template").value,"guided");
  const python=script();
  for(const name of ["x","y"]){
    assert.equal(python.includes('"'+name+'_std"'),a[name]==="symmetric");
    for(const side of ["minus","plus"])assert.equal(python.includes('"'+name+'_std_'+side+'"'),a[name]==="split");
  }
  assert.equal(python.includes('censoring="status"'),a.censored==="yes");
  assert.equal(python.includes('integration="quadrature"'),a.curve==="curve"&&a.x!=="exact");
  assert.equal(python.includes("cv=5"),a.task==="compare");
  assert.equal(python.includes('result.predictions["true_mean"]'),a.task==="predict");
}
assert.equal(answers.length,1152);
assert.equal(presets,270);

// Exercise the same delegated input handler as the pair editor.
function changePair(i,field,value){
  el("pairRows").listeners.input({target:{
    value,dataset:{pairField:field},closest:()=>({dataset:{pair:String(i)}})
  }});
}
for(const patch of [{rho:"1"},{rho:"-1"},{rho:"NaN"},{rho:"0.3",x:"exact"},{rho:".5",y:"split"}]){
  assert.equal(config.url({...config.defaults,...patch}),"");
}
const pairRun=openBuilder(fragment(config.url({...config.defaults,rho:"0.6",
  uncertainty:"bootstrap",intervalKind:"measured"})));
assert.equal(script().split('correlations={("x", "y"): 0.6}').length,3);
changePair(0,"value","-0.2");
assert.match(el("applyBack").href,/rho=-0.2/);
for(const v of ["","1","-1.1","1e3000","abc"]){
  changePair(0,"value",v);
  assert.ok(el("copy").disabled&&!el("pairError").hidden);
}
changePair(0,"value","0.9");
pairRun('rows.get("x").err="asymmetric";generate()');
assert.ok(el("copy").disabled);
pairRun('rows.get("x").err="symmetric";source.value="a*x+b+z";update();rows.get("z").err="symmetric";generate()');
el("addPair").onclick();
changePair(1,"a","z");changePair(1,"b","y");changePair(1,"value","-0.9");
assert.match(el("pairError").textContent,/positive definite/);
changePair(1,"value","-0.1");
el("addPair").onclick();
assert.ok(el("addPair").disabled);
changePair(2,"a","x");changePair(2,"b","z");changePair(2,"value","0.1");
assert.ok(script().includes('("x", "z"): 0.1'));
changePair(2,"kind","covariance");
assert.ok(el("copy").disabled);
changePair(2,"value","-0.02");
assert.ok(script().includes('covariance={("x", "z"): -0.02}'));
changePair(2,"a","y");changePair(2,"b","x");
assert.match(el("pairError").textContent,/only once/);
changePair(2,"a","z");changePair(2,"source","column");
for(const v of ["","x","a","y_std","z_std_plus"]){
  changePair(2,"value",v);
  assert.ok(el("copy").disabled&&el("csv-template").hidden);
}
changePair(2,"value","cov_zx");
assert.ok(script().includes('covariance={("z", "x"): "cov_zx"}'));
assert.match(el("csvHeader").textContent,/cov_zx/);
pairRun('source.value="a*x+b";update()');
assert.match(el("pairError").textContent,/missing variable/);

// Custom measurement widths must survive a rename, a predictive interval
// request, and the presence of a fold column and correlated measurements.
function testCatalogueOptions(){
  const widthRun=openBuilder(fragment(config.url({...config.defaults,rho:"0.4",
    uncertainty:"bootstrap",intervalKind:"measured"})));
  const width=(widthName,widthField,value)=>el("widthRows").listeners.input({
    target:{value,dataset:{widthName,widthField}}
  });
  const set=(id,value)=>{el(id).value=value;widthRun("update()");};
  const header=()=>el("csvHeader").textContent;
  const blocked=()=>assert.ok(el("copy").disabled&&el("csv-template").hidden);
  const baseline=script();
  width("x","source","column");
  for(const name of ["y","x","y_std","a","y_std_-"]){
    width("x","std",name);blocked();
  }
  width("x","std",'mass, "uncertainty"');
  assert.equal(header(),'y,y_std,x,"mass, ""uncertainty"""');
  script();
  width("x","std","err_mass");
  width("y","source","constant");
  for(const n of ["","0","-1","nan","1/2","1e999"]){
    width("y","std",n);blocked();
  }
  width("y","std","0.1");
  assert.equal(header(),"y,x,err_mass");
  assert.ok(el("applyBack").hidden);
  assert.equal(script().split('errors={"y": 0.1, "x": "err_mass"}').length,3);
  set("cv","column");
  for(const name of ["","y","err_mass","x_std","b"]){
    set("cvColumn",name);blocked();
  }
  set("cvColumn","group");
  assert.equal(header(),"y,x,err_mass,group");
  assert.ok(script().includes('dtype={"group": str}'));
  assert.ok(script().includes('cv=data["group"],'));
  assert.ok(script().includes('inputs = data.drop(columns=["y", "group"])'));
  set("samples","custom");
  for(const n of ["","1","-2","3","1.5","1025","NaN","2**10"]){
    set("sampleCount",n);blocked();
  }
  for(const n of ["2","64","4096"]){
    set("sampleCount",n);assert.ok(script().includes("samples="+n+","));
  }
  set("cv","custom");
  for(const n of ["","1","-2","2.5"]){set("cvCount",n);blocked();}
  set("cvCount","6");
  assert.match(script(),/cv=6,/);
  assert.equal(header(),"y,x,err_mass");
  el("reset").onclick();
  assert.equal(script(),baseline);
  assert.equal(el("cvColumn").value+el("cvCount").value+el("sampleCount").value,"");
  set("samples","custom");set("sampleCount","8192");
  assert.ok(el("applyBack").hidden);
  set("samples","512");set("cv","column");set("cvColumn","fold");
  assert.ok(el("applyBack").hidden);
  set("cv","");assert.equal(script(),baseline);

  widthRun('measurementPairs.reset("");rows.get("x").err="asymmetric";generate()');
  width("x","source","constant");
  width("x","minus","0.1");blocked();
  width("x","plus","0.3");
  assert.ok(script().includes('errors={"x": (0.1, 0.3)}'));
  assert.equal(header(),"y,y_std,x");
  width("x","source","column");
  width("x","minus","lo");width("x","plus","lo");blocked();
  width("x","plus","hi");rename("x","mass");
  assert.ok(script().includes('errors={"mass": ("lo", "hi")}'));
  widthRun('rows.get("mass").err="mixed";generate()');
  width("mass","std","err_mass");
  assert.equal(header(),"y,y_std,mass,err_mass,lo,hi");
  const mixedCode=script();
  assert.ok(mixedCode.includes('data.rename(columns={"err_mass": "mass_std", "lo": "mass_std_minus", "hi": "mass_std_plus"})'));
  assert.doesNotMatch(mixedCode,/errors=/);
  width("mass","source","default");
  assert.equal(header(),"y,y_std,mass,mass_std,mass_std_minus,mass_std_plus");
}
testCatalogueOptions();

// Each explicit choice must round-trip and produce exactly the previewed script.
const custom={...config.defaults,task:"compare",curve:"curve",integration:"tangent",population:"diagonal",
  cv:"3",device:"cuda",starts:"3",maxIter:"750",samples:"2048",seed:"0",
  scatterMedian:"0.08",scatterLogSD:"1.5",outlierProb:".02",outlierRatio:"6",
  uncertainty:"posterior",intervalKind:"measured",level:"0.9",
  aMin:"-1",aMax:"2",aInitial:"1.3",aPriorMean:"+0.75",aPriorSD:"8e-1",
  summary:"0",diagnostics:"1",stats:"1",predict:"1",latent:"1",residualPlot:"1",
  checkIntegration:"1",sensitivity:"1",latex:"1"};
const customHash=fragment(config.url(custom));
assert.deepEqual(config.read(customHash),custom);
const guidedBuilder=openBuilder(customHash);
const customCode=script();
assert.equal(el("guideReturn").hidden,true);
el("useLimits").checked=false;
guidedBuilder("generate()");
assert.doesNotMatch(script(),/bounds=/);
assert.deepEqual(config.read(fragment(el("applyBack").href)),{...custom,aMin:"",aMax:""});
el("useLimits").checked=true;
guidedBuilder("generate()");
assert.equal(script(),customCode);
el("starts").value="4";
guidedBuilder("update()");
assert.equal(el("applyBack").hidden,false);
assert.deepEqual(config.read(fragment(el("applyBack").href)),{...custom, starts:"4"});
el("path").value="custom.csv";
guidedBuilder("update()");
assert.equal(el("applyBack").hidden,true);
assert.equal(el("applyBack").href,"");
el("reset").onclick();
guidedBuilder("rows.get('b').fixed='2';generate()");
assert.equal(el("applyBack").hidden,true);
el("reset").onclick();
assert.equal(el("coefficient-options").open,true);
assert.equal(el("optimizer").open,true);
assert.equal(el("observation-options").open,true);
// The guide omits default fit options, even though separate accuracy checks
// intentionally request another integration method.
assert.doesNotMatch(customCode.split("\n)\n")[0],/integration=|scatter_prior=/);
assert.ok(customCode.includes('result.check_integration(integration="normal_grid"'));
for(const part of ['population="diagonal"','cv=3,','device="cuda"',
  "starts=3,","max_iter=750,","samples=2048,","seed=0,","scatter_median=0.08,","scatter_log_sd=1.5,",
  "robust=(0.02, 6)",'bounds={"a": (-1, 2)}','initial={"a": 1.3}','priors={"a": (0.75, 0.8)}',
  "result.sample_posterior(",'kind="measured", level=0.9',"result.diagnostics","result.stats",
  'result.predictions["true_mean"]',"result.latent_means","result.plot_residuals()",
  'result.check_integration(integration="auto")',"result.sensitivity(","result.latex(error=True)"])
  assert.ok(customCode.includes(part),part);
assert.doesNotMatch(customCode,/result\.summary/);
el("starts").value="4";el("reset").onclick();
assert.equal(script(),customCode);

const previewHash=fragment(config.url(custom,"preview"));
const preview=openBuilder(previewHash);
assert.ok(el("body").classList.contains("guide-preview"));
assert.equal(script(),customCode);
function jump(hash){
  preview("location.hash="+JSON.stringify(hash)+";listeners.hashchange()");
}
const simple={...config.defaults,estimator:"ml",aFixed:"0",fixedScatter:"0.05",
  task:"predict",predict:"0",uncertainty:"bootstrap",intervalKind:"signal"};
jump(fragment(config.url(simple,"preview")));
const simpleCode=script();
for(const part of ['estimator="ml"','fixed={"a": 0}','fixed_scatter=0.05','result.bootstrap(','kind="signal"'])
  assert.ok(simpleCode.includes(part),part);
assert.doesNotMatch(simpleCode,/sample_posterior|scatter_prior|result.predictions|outlier|robust=|device=|priors=/);
jump(previewHash+"&path=secret.csv");
assert.ok(el("body").classList.contains("guide-preview"));
assert.equal(el("copy").disabled,true);
assert.equal(el("equation").value,"");
jump(customHash);
assert.equal(el("body").classList.contains("guide-preview"),false);
assert.equal(script(),customCode);
el("path").value="mydata.csv";
jump("#fit-options");
assert.equal(el("path").value,"mydata.csv");
const half={...config.defaults,task:"compare",cv:"",scatterPrior:"half_cauchy",integration:"quadrature"};
openBuilder(fragment(config.url(half)));
assert.match(script(),/scatter_prior="half_cauchy"/);
assert.match(script(),/integration="quadrature"/);
assert.doesNotMatch(script(),/cv=|scatter_log_sd|scatter_median=|samples=/);

for(const bad of [{starts:"0"},{maxIter:"2.3"},{seed:"-1"},{samples:"1"},{cv:"4"},{device:"cuda:0"},
  {estimator:"custom"},{population:"mixture"},{integration:"exact"},{level:"1"},{level:"0"},
  {scatterPrior:"normal"},{scatterMedian:"0"},{scatterLogSD:"1e500"},{outlierProb:".2"},{outlierRatio:"2"},
  {outlierProb:"1",outlierRatio:"2"},{outlierProb:".1",outlierRatio:"1"},
  {fixedScatter:"-1"},{fixedScatter:"0",y:"exact"},{fixedScatter:"0",outlierProb:".1",outlierRatio:"2"},
  {uncertainty:"posterior",estimator:"ml"},{uncertainty:"mcmc"},{intervalKind:"true"},
  {sensitivity:"1",estimator:"ml"},{sensitivity:"1",fixedScatter:"0.1"},{summary:"true"},
  {aMin:"1",aMax:"1"},{aMin:"0",aInitial:"-1"},{aFixed:"0",aInitial:"0"},{aFixed:"1",aMax:"2"},
  {aFixed:"0",aPriorMean:"0"},{aPriorMean:"0",estimator:"ml"},{aPriorSD:"0"},{aPriorMean:"NaN"},
  {aInitial:"0; quit()"},{aMax:"0x10"},{aMin:"Infinity"},{path:"private.csv"},{equation:"a*x"}]){
  const state={...config.defaults,...bad},query=new URLSearchParams(state);
  assert.ok(config.validate(state),JSON.stringify(bad));
  assert.equal(config.url(state),"");
  assert.equal(config.read("#guided?"+query),null);
  assert.equal(config.read("#preview?"+query),null);
}
for(const tail of ["&cv","&constructor=1","&__proto__=1","&seed=1&seed=2","&aMax=%0A","&&cv=3"])
  assert.equal(config.read(guided+tail),null);
console.log(JSON.stringify([...new Set(scripts)]));
