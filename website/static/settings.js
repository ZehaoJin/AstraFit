"use strict";

// A lesson edits a draft. The summary, preview and Builder always use the
// last explicitly applied configuration, independent of all demonstration data.
const guideFit = (() => {
  const $ = selector => document.querySelector(selector);
  const key = "astra-guide-fit-v2";
  const {defaults, read, validate, url} = GuideConfig;
  let fit = {...defaults}, session = true;
  try {
    fit = read(sessionStorage.getItem(key) || "") || fit;
  } catch { session = false; }

  const errors = {symmetric:"Symmetric (±)", split:"Asymmetric (−/+)", exact:"Exact"};
  const fields = {
    task:["Goal", {fit:"Estimate a relationship", predict:"Predict responses", compare:"Compare equations"}],
    curve:["Equation", {line:"Line · a × x + b", curve:"Curve · a × exp(−b × x²) + c"}],
    x:["Error in x",errors], y:["Error in y",errors],
    rho:["x–y error correlation (ρ)","Independent by default"],
    censored:["Response limits",{no:"All rows are detections",yes:"Some upper or lower limits"}],
    population:["Predictor covariance",{full:"Full", diagonal:"Diagonal"}],
    fixedScatter:["Fixed scatter","Estimate from data"],
    outlierProb:["Outlier probability","Optional, e.g. 0.05"], outlierRatio:["Outlier width ratio","Optional, e.g. 5"],
    limit:["True x",{none:"No restriction", positive:"Zero or above", fraction:"Between 0 and 1"}],
    aMin:["Minimum a","No lower bound"], aMax:["Maximum a","No upper bound"], aFixed:["Fixed a","Estimate from data"],
    aPriorMean:["Prior mean for a","Default 0"], aPriorSD:["Prior SD for a","Default 10"],
    scatterPrior:["Scatter prior",{lognormal:"Lognormal",half_cauchy:"Half-Cauchy"}],
    scatterMedian:["Prior median in y units","0.4"], scatterLogSD:["SD of log scatter","1"],
    integration:["Integration",{tangent:"Tangent",quadrature:"Quadrature"}],
    estimator:["Estimator",{map:"MAP",ml:"Maximum likelihood"}],
    aInitial:["Starting value for a","Automatic"], starts:["Starting points","1"], maxIter:["Iterations per start","600"],
    samples:["Quadrature samples",Object.fromEntries([128,256,512,1024,2048].map(n=>[n,n]))],
    seed:["Random seed","42"], device:["Device",{cpu:"CPU",cuda:"NVIDIA CUDA"}],
    uncertainty:["Interval method",{off:"Local errors only",bootstrap:"Pairs bootstrap",posterior:"Joint posterior"}],
    level:["Interval level","0.95"],
    intervalKind:["Predictive intervals",{"":"Off",signal:"Mean signal",true:"True response",measured:"Measured response"}],
    cv:["Cross-validation",{"":"Off","3":"3 folds","5":"5 folds","10":"10 folds"}],
    summary:["Fit summary"], latex:["Equation in LaTeX"], latent:["Estimated true inputs"],
    predict:["Fitted predictions"], diagnostics:["Fit diagnostics"], checkIntegration:["Integration check"],
    sensitivity:["Compare scatter priors"], residualPlot:["Residual plot"], stats:["Fit statistics"]
  };
  const expression = s => s.curve==="line" ? "a × x + b" : "a × exp(−b × x²) + c";
  function columns(s) {
    const list = ["x","y"].flatMap(k => s[k]==="exact" ? [k] : s[k]==="split"
      ? [k,k+"_std_minus",k+"_std_plus"] : [k,k+"_std"]);
    if (s.censored==="yes") list.push("status");
    return list;
  }
  const named = (k,s) => fields[k][1][s[k]];
  function summary(s) {
    const row = (target,label,value) => `<a href="#${target}"><span>${label}</span><strong>${value}</strong></a>`;
    const outputs = GuideConfig.checks.filter(k=>s[k]==="1").map(k=>fields[k][0]);
    return `<a href="#start" class="my-equation">y = ${expression(s)}</a>` +
      row("start","x error",named("x",s)) + row("start","y error",named("y",s)) +
      (s.rho ? row("start","Error correlation",s.rho) : "") +
      (s.censored==="yes" ? row("start","Limits","status") : "") +
      row("population","True x",named("limit",s)) +
      row("start","Scatter", s.fixedScatter || "Estimated") +
      row("estimation","Estimator",named("estimator",s)) + row("integrate","Integration",named("integration",s)) +
      (s.starts!=="1" ? row("integrate","Starts",s.starts) : "") +
      row("read-fit","Intervals",named("uncertainty",s)) +
      row("predictions","Predictions",s.predict==="1"?"Fitted rows":"Off") +
      row("check","Validation",named("cv",s)) +
      row("read-fit","Outputs",outputs.length>1 ? outputs.length+" selected" : outputs[0] || "None");
  }
  function changes(s) {
    const edits=[];
    for (const page of document.querySelectorAll(".guide-page[data-fields]")) {
      for (const k of page.dataset.fields.split(" ")) {
        if (s[k]===defaults[k]) continue;
        const [label,opts]=fields[k];
        const value=!opts ? (s[k]==="1"?"On":"Off") : typeof opts==="string" ? s[k] : opts[s[k]];
        edits.push(`<a href="#${page.id}"><span>${label}</span><strong>${value}</strong></a>`);
      }
    }
    if (!edits.length) return "";
    return `<details class="applied"><summary>Changes from start (${edits.length})</summary>${edits.join("")}</details>`;
  }
  function refresh() {
    const changed=changes(fit);
    const wasOpen=$("#fit-snapshot .applied")?.open;
    $("#fit-snapshot").innerHTML = summary(fit) + changed;
    if (wasOpen && changed) $("#fit-snapshot .applied").open=true;
    const link = url(fit);
    for (const a of document.querySelectorAll("#open-builder,[data-builder],header .tabs a[href^='index.html']")) a.href=link;
    $("#fit-caption").textContent = changed
      ? (session ? "Applied settings stay in this tab. " : "Settings last until you leave this page. ") + "Run the code locally."
      : "Select a setting to edit it. Exploring an example leaves My fit unchanged.";
    $("#fit-reset").disabled=!changed;
    $("#fit-reset").title="Restore the starting settings";
    $("#current-equation").textContent="y = "+expression(fit);
    $("#show-fit").classList.toggle("modified",Boolean(changed));
  }
  function save(next) {
    fit = next;
    try {sessionStorage.setItem(key, "#"+url(fit).split("#")[1]);}
    catch {session=false;}
    refresh();
  }
  function field(k) {
    const [name, values] = fields[k], attr=`data-setting="${k}"`;
    if (!values) return `<label class="tick"><input type="checkbox" ${attr}>${name}</label>`;
    const control = typeof values==="string" ?
      `<input type="text" inputmode="decimal" autocomplete="off" ${attr} placeholder="${values}">` :
      `<select ${attr}>${Object.entries(values).map(([id,text])=>`<option value="${id}">${text}</option>`).join("")}</select>`;
    return `<label>${name}${control}</label>`;
  }
  const guidance={
    start:["Equation, errors and scatter","Leave scatter blank to estimate it. For a broad component, set both the outlier probability and the width ratio."],
    population:["Population and physical limits","With a single noisy predictor, full and diagonal covariance agree. Add predictors or set a custom domain in the Builder."],
    estimation:["Estimator, bounds and priors","The coefficient a is the slope of the line or the amplitude of the curve. Leave its bounds and fixed value empty for a free coefficient."],
    integrate:["Integration and optimization","Start with the defaults. If the search is unstable, check your units and parameter bounds, then try several starts. CUDA requires a compatible NVIDIA setup."],
    "read-fit":["Parameter summary and intervals","Local errors are included in the summary. Choose bootstrap or joint posterior sampling to request intervals."],
    predictions:["Predicted quantities","Fitted predictions evaluate the supplied rows. Predictive intervals propagate parameter uncertainty at these inputs."],
    check:["Diagnostics and comparison","Use the same folds for each candidate equation. Every training split needs at least one detection."]
  };
  function editor(page) {
    const box=$("#fit-editor");
    const dialog=$("#my-fit");
    box.replaceChildren();
    box.hidden=!page;
    $("#fit-review").hidden=Boolean(page);
    dialog.scrollTop=0;
    if (!page) {
      if(dialog.open)$("#my-fit [data-close]").focus();
      return;
    }
    const [label,help]=guidance[page.id];
    box.innerHTML=`<button type="button" class="review-back">← Review my fit</button><h3>${label}</h3>`;
    box.querySelector("button").onclick=()=>editor(null);
    const form=document.createElement("form");
    form.className="fit-edit";
    form.innerHTML=`<p>${help}</p><div class="fit-fields">${page.dataset.fields.split(" ").map(field).join("")}</div>
      <p class="fit-tip"></p><div class="apply-row"><button type="submit" data-apply>Apply to my fit</button><span role="status"></span></div>`;
    box.append(form);
    if(dialog.open)box.querySelector("button").focus();
    const controls=[...form.querySelectorAll("[data-setting]")];
    const message=form.querySelector("[role=status]");
    const tip=form.querySelector(".fit-tip");
    function draft() {
      const s={...fit};
      for (const input of controls) {
        s[input.dataset.setting] = input.type==="checkbox" ? (input.checked?"1":"0") : input.value.trim();
      }
      if (s.x!=="symmetric" || s.y!=="symmetric") s.rho="";
      if (s.task!==fit.task) {
        s.predict=s.task==="predict" ? "1":"0";
        s.cv=s.task==="compare" ? (fit.cv || "5"):"";
      }
      if (s.estimator==="ml") {
        s.aPriorMean=s.aPriorSD="";
        if (s.uncertainty==="posterior") s.uncertainty="off";
      }
      if (s.estimator==="ml" || s.fixedScatter) s.sensitivity="0";
      if (s.uncertainty==="off") s.intervalKind="";
      return s;
    }
    function sync() {
      const s=draft(), notes=[];
      const prior=s.estimator==="map", free=!s.fixedScatter;
      const disabled={
        rho:s.x!=="symmetric"||s.y!=="symmetric",
        aInitial:s.aFixed,
        aPriorMean:!prior,aPriorSD:!prior,
        scatterPrior:!prior||!free,scatterMedian:!prior||!free,
        scatterLogSD:!prior||!free||s.scatterPrior!=="lognormal",
        level:s.uncertainty==="off",intervalKind:s.uncertainty==="off",
        sensitivity:!prior||!free, population:s.x==="exact"
      };
      for(const input of controls) {
        const k=input.dataset.setting;
        input.disabled=Boolean(disabled[k]);
        if (k==="uncertainty") input.querySelector('[value="posterior"]').disabled=!prior;
        if (k==="intervalKind"&&s.uncertainty==="off") input.value="";
      }
      if (s.task!==fit.task) notes.push("Changing the goal also updates prediction and cross-validation settings.");
      if (["start","integrate"].includes(page.id) && s.curve==="curve" && s.x!=="exact" && s.integration==="tangent")
        notes.push('Noisy x and a curve? Consider <a href="#integrate">quadrature</a> if the curve bends across an error bar.');
      if (page.id==="start" && disabled.rho)
        notes.push("Correlation requires symmetric errors in both variables. Applying these settings clears ρ.");
      if (page.id==="start") notes.push("Required columns · "+columns(s).join(", "));
      if (page.id==="start" && fit.curve!==s.curve && (s.aFixed||s.aInitial||s.aMin||s.aMax||s.aPriorSD||s.aPriorMean))
        notes.push("The meaning of a changes with the equation. Review its existing bounds, prior and starting value.");
      if (page.id==="population" && s.x==="exact") notes.push("There are no noisy inputs to model.");
      if (page.id==="estimation" && s.aFixed && s.aInitial)
        notes.push('First clear the <a href="#integrate">starting value</a> for a.');
      if (page.id==="read-fit" && !prior)
        notes.push('Priors and posterior draws require <a href="#estimation">MAP</a>.');
      if (page.id==="estimation" && !free)
        notes.push('To use a scatter prior, clear <a href="#start">fixed scatter</a>.');
      if (page.id==="predictions" && s.uncertainty==="off")
        notes.push('Enable an <a href="#read-fit">interval method</a> to choose a predictive interval.');
      if (page.id==="estimation" && !prior)
        notes.push("Applying ML clears coefficient priors, posterior sampling and prior comparisons.");
      if (page.id==="start" && !free && fit.sensitivity==="1") notes.push("Fixing scatter turns off prior comparisons.");
      if (page.id==="integrate" && s.aFixed) notes.push('The coefficient a is <a href="#estimation">fixed</a>.');
      tip.innerHTML=notes.join(" ");
      tip.hidden=!notes.length;
      message.textContent="";
      form.querySelector("button").disabled=controls.every(input=>input.disabled);
    }
    for (const input of controls) {
      const value=fit[input.dataset.setting];
      if (input.type==="checkbox") input.checked=value==="1";
      else input.value=value;
    }
    form.oninput=sync;
    form.onsubmit=e=>{
      e.preventDefault();
      const next=draft(), error=validate(next);
      message.classList.toggle("error",Boolean(error));
      if (!error) {
        save(next);
        for (const input of controls) {
          const v=fit[input.dataset.setting];
          if(input.type==="checkbox")input.checked=v==="1";
          else input.value=v;
        }
        sync();
      }
      message.textContent=error||"Applied to My fit ✓";
    };
    sync();
  }
  function preview() {
    $("#my-fit").close();
    const dialog=$("#code-view"), frame=document.createElement("iframe");
    frame.title="Python generated by the Fit Builder";
    frame.src=url(fit,"preview");
    $("#preview-host").replaceChildren(frame);
    dialog.showModal();
  }
  $("#code-view [data-close]").onclick=()=>$("#code-view").close();
  $("#code-view").onclose=()=>$("#preview-host").replaceChildren();
  $("#view-code").onclick=preview;
  $("#fit-reset").onclick=()=>{
    if (!confirm("Reset all applied settings to the starting line fit?")) return;
    save({...defaults});
    window.dispatchEvent(new Event("guide-reset"));
  };
  // A compatible Builder can explicitly send changes back. Consume the
  // validated selection once so subsequent reloads keep newer edits.
  const incoming=location.hash.startsWith("#guided?") && read(location.hash);
  if (incoming) {
    save(incoming);
    history.replaceState(null,"","#run-fit");
  } else refresh();
  return {editor, preview, columns, expression, summary, state:()=>({...fit})};
})();
