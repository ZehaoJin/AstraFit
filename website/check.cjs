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
const c=vm.createContext({document:{getElementById:el,querySelectorAll(){return []},createElement:fakeNode},
  navigator:{clipboard:{writeText(s){clipboard=s;}}},setTimeout:()=>{},clearTimeout:()=>{}});
const run=s=>vm.runInContext(s,c);
for(let f of ["formula","builder"])run(fs.readFileSync("dist/"+f+".js","utf8"));
const scripts=[];
function copy(id){assert.equal(el(id).disabled,false);el(id).onclick();return clipboard}
function script(){const code=copy("copy");scripts.push(code);return code;}
assert.match(script(),/constraints=\{"x_3": \(0, 1\)\}/);
assert.match(script(),/strict_names=True/);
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
console.log(JSON.stringify([...new Set(scripts)]));
