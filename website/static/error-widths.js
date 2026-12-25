"use strict";

// AstraFit auto-detects these headers, even on measurements marked exact.
function isWidthName(column,names){
  return names.some(n=>["_std","_std_minus","_std_plus","_std_-","_std_+"].some(s=>n+s===column));
}

const errorWidths=(()=>{
  const fields={none:[],symmetric:["std"],asymmetric:["minus","plus"],mixed:["std","minus","plus"]};
  const labels={std:"Symmetric",minus:"Minus (−)",plus:"Plus (+)"};
  const standard=(n,key)=>n+"_std"+(key==="std"?"":"_"+key);
  let signature="";
  function controls(n){
    const r=rows.get(n), keys=fields[r.err], source=r.widthSource;
    const choices={default:"Default CSV columns",column:"Custom CSV columns"};
    if(r.err!=="mixed")choices.constant="Constant";
    const attrs=key=>`data-width-name="${n}" data-width-field="${key}"`;
    const constant=source==="constant";
    const inputs=keys.map(key=>{
      const title=keys.length===1 ? (constant?"Standard deviation":"Column name") : labels[key];
      const example=constant?"e.g. 0.1":standard(n,key);
      return `<label>${title}<input ${attrs(key)} aria-label="${n} ${title}" autocomplete="off"
        ${constant?'inputmode="decimal"':'spellcheck="false"'} placeholder="${example}"></label>`;
    }).join("");
    const widths=source==="default"
      ? `<div class="width-defaults">${keys.map(key=>standard(n,key)).join(", ")}</div>`
      : `<div class="width-fields ${r.err}">${inputs}</div>`;
    return `<div class="width-row" role="group" aria-label="Error bars for ${n}">
      <code>${n}</code>
      <select ${attrs("source")} aria-label="${n} error source">${options(choices,source)}</select>
      ${widths}
    </div>`;
  }

  function render(force=false){
    const names=parsed ? selectedNames().filter(n=>{
      const r=rows.get(n);
      return r.role!=="coefficient"&&r.err!=="none";
    }) : [];
    for(const n of names){
      const r=rows.get(n);
      if(r.err==="mixed"&&r.widthSource==="constant")r.widthSource="default";
    }
    const state=JSON.stringify(names.map(n=>[n,rows.get(n).err,rows.get(n).widthSource]));
    if(!force&&signature===state)return;
    signature=state;
    const host=el("widthRows");
    host.innerHTML=names.map(controls).join("");
    for(const input of host.querySelectorAll("input")){
      const r=rows.get(input.dataset.widthName);
      input.value=r[r.widthSource][input.dataset.widthField]||"";
    }
    const help=[];
    if(!names.length)help.push("Select error bars for a response or predictor above to choose its source.");
    else{
      if(names.some(n=>rows.get(n).widthSource==="column"))
        help.push("Blank names use the default headers shown.");
      if(names.some(n=>rows.get(n).widthSource==="constant"))
        help.push("Constants apply to every row in the measurement’s units.");
      if(names.some(n=>rows.get(n).err==="mixed"))
        help.push("For mixed errors, blank minus and plus cells in the CSV use that row’s symmetric width.");
      if(!help.length)help.push("Use your catalogue’s column names or set one uncertainty for every object.");
    }
    el("widthHelp").textContent=help.join(" ");
  }

  function connect(){
    const host=el("widthRows");
    host.addEventListener("input",e=>{
      const {widthName:n,widthField:key}=e.target.dataset;
      if(!key||!parsed)return;
      const r=rows.get(n);
      if(key==="source"){
        r.widthSource=e.target.value;
        render(true);
        host.querySelector(`select[data-width-name="${n}"]`).focus();
      }else r[r.widthSource][key]=e.target.value;
      generate();
    });
  }

  function compile(names,params,all,cols){
    const errors=[],renames=[];
    for(const n of names){
      const r=rows.get(n), keys=fields[r.err], columns=[n];
      const fail=why=>{throw Error(n+" — "+why);};
      if(isWidthName(n,names))fail("This variable name overlaps a measurement error column.");
      if(keys.length&&r.widthSource==="constant"){
        const values=keys.map(key=>{
          const raw=(r.constant[key]||"").trim();
          let value;
          try {value=numericValue(raw,"the uncertainty");}
          catch {fail("Use a finite number for each uncertainty.");}
          if(!(value>0))fail("Enter positive widths. For an exact measurement choose None under Error bars.");
          return String(value);
        });
        errors.push(quote(n)+": "+(values.length===1?values[0]:"("+values.join(", ")+")"));
      }else{
        const widths=keys.map(key=>{
          const expected=standard(n,key);
          const custom=r.widthSource==="column" ? (r.column[key]||"").trim() : "";
          const header=custom||expected;
          if(/[\r\n\0]/.test(header))fail("Enter one CSV column name per field.");
          const alias=key==="minus"?"_std_-":key==="plus"?"_std_+":"_std";
          if(header!==expected&&header!==n+alias&&isWidthName(header,names))
            fail(header+" is reserved for another measurement width.");
          // Only automatic detection supports the per-row fallback for mixed errors.
          if(r.err==="mixed"&&header!==expected){
            if(params.includes(expected))fail("Rename the coefficient "+expected+" to avoid a mixed error column.");
            renames.push(quote(header)+": "+quote(expected));
          }
          return header;
        });
        columns.push(...widths);
        if(r.err!=="mixed"&&widths.some((v,i)=>v!==standard(n,keys[i]))){
          const spec=widths.length===1?quote(widths[0]):"("+widths.map(quote).join(", ")+")";
          errors.push(quote(n)+": "+spec);
        }
      }
      for(const col of columns){
        if(all.has(col)||params.includes(col)||(col!==n&&names.includes(col)))
          fail("Choose a unique name for "+col+".");
        all.add(col);
      }
      cols.push("    "+columns.map(quote).join(", ")+",");
    }
    return {errors:errors.length?"{"+errors.join(", ")+"}":"",
      rename:renames.length?"data = data.rename(columns={"+renames.join(", ")+"})":""};
  }
  return {connect,render,compile};
})();
