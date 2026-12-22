// Exercise the public copy controls and parse the generated script, without executing it.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
let clipboard="";
const nodes={};
function fakeNode(){
  const children=[];
  return {value:"",checked:false,hidden:false,children,style:{},dataset:{},classList:{toggle(){},remove(){}},
    querySelectorAll(){return []},querySelector(){return this},appendChild(t){children.push(t)},addEventListener(){},
    focus(){}, select(){},setSelectionRange(l,r){this.selectionStart=l;this.selectionEnd=r},
    setRangeText(t,l,r){this.value=this.value.slice(0,l)+t+this.value.slice(r)},get selectedIndex(){return 0},
    set selectedIndex(v){if(this.options)this.value=this.options[v]}};
}
const el=k=>nodes[k]??=fakeNode();
for(const [k,values] of Object.entries({estimator:["map","ml"],population:["full","diagonal"],cv:["","3","5","10"]}))el(k).options=values;
el("template").value="example";el("summary").checked=true;
const checks=["prefit","statistics","summary","latex","stats","predict","diagnostics","latent","checkIntegration","residualPlot","sensitivity"];
const c=vm.createContext({document:{getElementById:el,querySelectorAll(selector){
  if(selector!==".checks input")return [];
  return checks.map(id=>Object.assign(el(id),{id}));
},createElement:fakeNode},
  navigator:{clipboard:{writeText(s){clipboard=s;}}},setTimeout:()=>{},clearTimeout:()=>{}});
const run=s=>vm.runInContext(s,c);
for(let f of ["formula","mixture","builder"])run(fs.readFileSync("dist/"+f+".js","utf8"));
const scripts=[];
function copy(id){assert.equal(el(id).disabled,false);el(id).onclick();return clipboard}
function script(){const code=copy("copy");scripts.push(code);return code;}
assert.match(script(),/constraints=\{"x_3": \(0, 1\)\}/);
assert.match(script(),/strict_names=True/);
el("integration").value="tangent";
el("domain").value="x_2**2 + x_3**2 <= 1";el("exclude").value='{"x_3":[[0.4,0.6]]}';
run("generate()");
assert.ok(script().includes('def allowed(x):\n    return x["x_2"]**2 + x["x_3"]**2 <= 1'));
assert.match(script(),/domain=allowed,/);
assert.match(script(),/integration="quadrature"/);
assert.equal(el("integration").disabled,true);
assert.equal(el("combineLabel").hidden,true);
rename("x_3","fraction");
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
assert.match(script(),/integration="tangent"/);
assert.equal(el("integration").disabled,false);
run("init()");
el("exclude").value='{"x_1":[[0.4,0.6]],"x_2":[[null,-1],[1,2]]}';
run("generate()");
assert.match(script(),/exclude=\{"x_1": \[\(0.4, 0.6\)\], "x_2": \[\(None, -1\), \(1, 2\)\]\}/);
for(const value of ['{"x_1":[[2,1]]}','{"x_1":[[0,1]],"x_1":[[2,3]]}','{"y":[[0,1]]}','{"a":[[1,2]]}','{"x_2":[["code()",1]]}',"not JSON"]){
  el("exclude").value=value;run("generate()");assert.equal(el("copy").disabled,true);
}
run("init()");
assert.match(script(),/scatter_prior="lognormal",\s+scatter_median=0.4,\s+scatter_log_sd=1,/);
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
  "result.diagnostics","latent_sd","check_integration()","plot_residuals()"])assert.ok(script().includes(kw),kw);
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
set({sampler:"blocked"});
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
console.log(JSON.stringify([...new Set(scripts)]));
