"use strict";

// The Builder keeps measurement pairs separate from the fitted predictor population.
// Values are parsed as finite numbers or emitted as quoted CSV column names.
const measurementPairs = (() => {
  let entries=[], signature="";
  const pairKey=(a,b)=>[a,b].sort().join("/");
  const supported=n=>["symmetric","mixed"].includes(rows.get(n)?.err);
  const dimensions=()=>parsed ? [...parsed.names.filter(n=>rows.get(n).role==="predictor"),val("target")] : [];
  const blank=(a,b,value="")=>({a,b,kind:"correlations",source:"constant",constant:value,column:""});
  function reset(rho) {
    entries=rho ? [blank("x","y",rho)] : [];
    signature="";
  }
  function rename(old,name) {
    for(const pair of entries){
      if(pair.a===old)pair.a=name;
      if(pair.b===old)pair.b=name;
    }
  }
  function nextPair(names){
    // Prefer variables with usable bars, and offer response pairs first.
    const used=new Set(entries.map(p=>pairKey(p.a,p.b)));
    const candidates=[...names].reverse().sort((a,b)=>Number(supported(b))-Number(supported(a)));
    for(let i=0;i<candidates.length;i++){
      for(let j=i+1;j<candidates.length;j++){
        const a=candidates[j],b=candidates[i];
        if(!used.has(pairKey(a,b)))return blank(a,b);
      }
    }
    return null;
  }
  function controls(p,i,names){
    const menu=(field,title,labels)=>`<label>${title}<select data-pair-field="${field}">${options(labels,p[field])}</select></label>`;
    const variables=(key,title)=>{
      const labels=Object.fromEntries(names.map(n=>[n,n]));
      if(!names.includes(p[key]))labels[p[key]]=p[key]+" (missing)";
      return menu(key,title,labels);
    };
    const column=p.source==="column", corr=p.kind==="correlations";
    const placeholder=column?(corr?"rho_xy":"cov_xy"):(corr?"e.g. 0.6":"e.g. 0.02");
    const needs=[p.a,p.b].filter(n=>names.includes(n)&&!supported(n));
    const fix=needs.length&&p.a!==p.b&&names.includes(p.a)&&names.includes(p.b)
      ? `<button type="button" data-use-symmetric>Use symmetric bars for ${needs.join(" and ")}</button>` : "";
    return `<div class="error-pair" role="group" aria-label="Measurement pair ${i+1}" data-pair="${i}">
      <div class="pair-vars">
        ${variables("a","First variable")}${variables("b","Second variable")}
        <button type="button" data-remove-pair aria-label="Remove pair ${i+1}" title="Remove pair"><span>Remove</span></button>
      </div>
      <div class="pair-values">
        ${menu("kind","Quantity",{correlations:"Correlation (ρ)",covariance:"Covariance"})}
        ${menu("source","Source",{constant:"Constant",column:"CSV column"})}
        <label>${column?"Column name":corr?"Value of ρ":"Covariance value"}<input type="text" data-pair-field="value"
          ${column?'spellcheck="false"':'inputmode="decimal"'} autocomplete="off" placeholder="${placeholder}"></label>
      </div>
      ${fix}
    </div>`;
  }

  function render(force=false){
    const names=dimensions();
    const state=JSON.stringify(names.map(n=>[n,rows.get(n).err]));
    if(!force&&signature===state)return;
    signature=state;
    const host=el("pairRows");
    el("addPair").disabled=!nextPair(names);
    host.innerHTML=entries.map((p,i)=>controls(p,i,names)).join("");
    host.querySelectorAll("input").forEach((input,i)=>{input.value=entries[i][entries[i].source];});
    const help=el("pairHelp");
    const info=[];
    if(!entries.length){
      if(names.length<2)info.push("Choose an equation with at least one predictor.");
      else if(names.filter(supported).length<2)info.push("Set error bars to Symmetric or Mixed for two variables above.");
    }else{
      if(entries.some(p=>p.kind==="correlations"))info.push("Use a known ρ strictly between −1 and 1.");
      if(entries.some(p=>p.kind==="covariance"))info.push("Covariance equals ρ times the two standard deviations.");
      if(entries.some(p=>[p.a,p.b].some(n=>rows.get(n)?.err==="mixed")))
        info.push("For mixed errors, use a column with zero wherever either measurement has asymmetric or zero error.");
      else info.push("Both measurements need positive, symmetric error bars.");
      info.push("AstraFit checks each row when the script runs.");
    }
    help.textContent=info.join(" ");
    help.hidden=!info.length;
  }
  function connect(){
    const host=el("pairRows");
    el("addPair").onclick=()=>{
      const p=nextPair(dimensions());
      if(!p)return;
      entries.push(p);
      render(true);
      generate();
      host.querySelector(".error-pair:last-child input")?.focus();
    };
    host.addEventListener("click",e=>{
      const button=e.target.closest("button");
      if(!button)return;
      const i=Number(button.closest(".error-pair").dataset.pair);
      if(button.hasAttribute("data-remove-pair")){
        entries.splice(i,1);
      }else if(button.hasAttribute("data-use-symmetric")){
        const {a,b}=entries[i];
        for(const n of [a,b])if(!supported(n))rows.get(n).err="symmetric";
        renderRows(true);
      }
      render(true);
      generate();
      if(button.hasAttribute("data-use-symmetric"))
        host.querySelector(`[data-pair="${i}"] input`).focus();
      else el("addPair").focus();
    });
    host.addEventListener("input",e=>{
      const key=e.target.dataset.pairField;
      if(!key)return;
      const i=Number(e.target.closest(".error-pair").dataset.pair);
      const p=entries[i];
      if(key==="value")p[p.source]=e.target.value;
      else{
        if(key==="kind"&&p.kind!==e.target.value)p.constant=p.column="";
        p[key]=e.target.value;
        render(true);
        host.querySelector(`[data-pair="${i}"] [data-pair-field="${key}"]`).focus();
      }
      generate();
    });
  }

  function compile(names,params,all,cols){
    const mappings={correlations:[],covariance:[]};
    const seen=new Set(), columns=new Set(), constants=[];
    for(const [i,p] of entries.entries()){
      const {a,b,kind,source}=p;
      const fail=reason=>{throw Error(`Pair ${i+1} (${a}, ${b}) — ${reason}`);};
      if(!names.includes(a)||!names.includes(b))fail("Reselect the missing variable or remove this pair.");
      if(a===b)fail("Choose two different measurements.");
      const k=pairKey(a,b);
      if(seen.has(k))fail("Specify a pair only once, using either correlation or covariance.");
      seen.add(k);
      if(!supported(a)||!supported(b))fail("Both measurements need Symmetric or Mixed bars. Check that your CSV includes their uncertainties.");
      const raw=p[source].trim();
      let value;
      if(source==="column"){
        if(!raw||/[\r\n\0]/.test(raw))fail("Enter the CSV column name.");
        if(all.has(raw)||params.includes(raw)||isWidthName(raw,names))
          fail("Use a separate column for this quantity. "+raw+" is reserved.");
        columns.add(raw);
        value=quote(raw);
      }else{
        if(!raw)fail("Enter a value or select a CSV column.");
        let number;
        try {number=numericValue(raw,"this pair");}
        catch {fail("Enter a finite number, or select a CSV column.");}
        if(kind==="correlations"){
          if(Math.abs(number)>=1)fail("The correlation must be strictly between −1 and 1.");
          constants.push([a,b,number]);
        }
        value=String(number);
      }
      mappings[kind].push(`(${quote(a)}, ${quote(b)}): ${value}`);
    }
    // Other cases require row-specific widths/columns and are checked by AstraFit.
    if(constants.length&&constants.length===entries.length){
      const dims=[...new Set(entries.flatMap(p=>[p.a,p.b]))];
      const matrix=dims.map(a=>dims.map(b=>Number(a===b)));
      for(const [a,b,rho] of constants){
        const i=dims.indexOf(a),j=dims.indexOf(b);
        matrix[i][j]=matrix[j][i]=rho;
      }
      checkPositiveDefinite(matrix,"The measurement correlation matrix",1e-12);
    }
    for(const name of columns){
      all.add(name);
      cols.push("    "+quote(name)+",");
    }
    return Object.entries(mappings).filter(([,pairs])=>pairs.length)
      .map(([kind,pairs])=>[kind,"{"+pairs.join(", ")+"}"]);
  }

  // Guide links share only a scalar x–y correlation. Column names remain local.
  function guideRho(){
    if(!entries.length)return "";
    const p=entries[0];
    return entries.length===1&&p.kind==="correlations"&&p.source==="constant"&&pairKey(p.a,p.b)==="x/y"
      ?p.constant.trim():null;
  }
  return {reset,rename,connect,render,compile,guideRho};
})();
