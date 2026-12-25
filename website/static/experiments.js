"use strict";

// The chart controls are deliberately separate from the settings sent to the
// Builder. Each chart receives only its own numeric or categorical inputs.
const guidePlots = (() => {
  const choice = (key,label,options,initial) =>
    `<div class="chart-field" role="group" aria-label="${label}">
       <span>${label}</span><div class="choose">${options.map(([value,text])=>
         `<button type="button" data-control="${key}" value="${value}" aria-pressed="${String(value)===String(initial)}">${text}</button>`).join("")}
       </div></div>`;
  const range = (key,label,min,max,step,initial) =>
    `<label class="chart-field"><span>${label}<b></b></span>
       <input type="range" data-control="${key}" aria-label="${label}" min="${min}" max="${max}" step="${step}" value="${initial}">
     </label>`;
  const select = (key,label,options,initial) =>
    `<label class="chart-field"><span>${label}</span><select data-control="${key}">${options.map(([value,text])=>
      `<option value="${value}"${String(initial)===String(value)?" selected":""}>${text}</option>`).join("")}</select></label>`;
  const stat = (label,value,color="ink") =>
    `<div style="--value:var(--${color})"><span>${label}</span><strong>${value}</strong></div>`;

  function mount(host,{title,subtitle,controls,draw,toolbar="",sync}) {
    host.innerHTML=`<div class="chart-panel">
      <div class="chart-head"><h2>${title}</h2><p>${subtitle||""}</p></div>
      ${toolbar}
      <svg class="lab-graph" role="img"></svg>
      <div class="lab-stats"></div>
    </div>
    <div class="chart-side">
      <div class="control-head">Experiment <button type="button" data-restore title="Restore the example" aria-label="Reset experiment">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 10a9 9 0 1 1 2 8M3 4v6h6"/></svg>Reset</button>
      </div>
      <div class="lab-controls">${controls}</div>
      <p class="lab-note" aria-live="polite"></p>
    </div>`;
    const svg=host.querySelector(".lab-graph");
    const stats=host.querySelector(".lab-stats"), note=host.querySelector(".lab-note");
    const inputs=[...host.querySelectorAll("[data-control]")];
    const values={};
    for (const field of inputs) {
      if (field.getAttribute("aria-pressed")==="false") continue;
      values[field.dataset.control]=field.value;
    }
    const initial={...values};
    let width;
    function render() {
      width=svg.clientWidth;
      if (!width) return;
      const w=Math.max(300,Math.min(640,width));
      const shown=draw({width:w,values});
      svg.setAttribute("viewBox",`0 0 ${w} 300`);
      svg.setAttribute("aria-label",shown.label);
      svg.innerHTML=shown.art;
      stats.innerHTML=shown.stats;
      if(note.innerHTML!==shown.note) note.innerHTML=shown.note;
    }
    function update() {
      if(sync) sync(values);
      for (const field of inputs) {
        const v=values[field.dataset.control];
        if (field.tagName==="BUTTON") {
          field.setAttribute("aria-pressed",v===field.value);
        } else {
          field.value=v;
          if (field.type==="range") {
            const precision=field.step.split(".")[1]?.length||0;
            field.parentNode.querySelector("b").textContent=Number(v).toFixed(precision);
          }
        }
      }
      render();
    }
    for (const input of inputs) {
      input.addEventListener(input.tagName==="BUTTON"?"click":"input",()=>{
        values[input.dataset.control]=input.value;
        update();
      });
    }
    host.querySelector("[data-restore]").onclick=()=>{Object.assign(values,initial); update();};
    update();
    // Keep charts mounted to preserve experiments on Back and Next.
    new ResizeObserver(()=>{ if(svg.clientWidth!==width) render(); }).observe(svg);
  }
  // Tokenize example code without changing the text copied or downloaded.
  function python(node,code) {
    const pattern=/"[^"\n]*"|\b(?:import|as|if|for|in|None)\b|\b\d+(?:\.\d+)?\b|\b\w+(?=\()|#.*/g;
    const parts=[];
    let start=0;
    for(const match of code.matchAll(pattern)) {
      const token=match[0], span=document.createElement("span");
      span.className=token.startsWith('"')?"string":token.startsWith("#")?"comment":
        /^\d/.test(token)?"number":code[match.index+token.length]==="("?"fn":"keyword";
      span.textContent=token;
      parts.push(code.slice(start,match.index),span);
      start=match.index+token.length;
    }
    node.replaceChildren(...parts,code.slice(start));
  }
  return {mount,choice,range,select,stat,python};
})();
