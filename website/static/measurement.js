"use strict";

// Share the displayed measurements with the examples in the later topics.
function guideMeasurements(c) {
  const columns={x:c.x,y:c.y};
  if(c.sigma) columns.x_std=c.x.map(()=>c.sigma);
  if(c.split) {
    columns.y_std_minus=c.lower;
    columns.y_std_plus=c.upper;
  } else columns.y_std=c.lower;
  const rows=c.x.map((_,i)=>Object.values(columns).map(v=>v[i]));
  const names=Object.keys(columns);
  const csv=[names,...rows].map(row=>row.join(",")).join("\r\n")+"\r\n";
  return {names,rows,href:"data:text/csv;charset=utf-8,"+encodeURIComponent(csv)};
}

// All views, code and downloads are derived from one recorded fit at a time.
const measurementLab = host => {
  const {mount,choice,select,range,stat} = guidePlots;
  const page = host.closest("section");
  const get = selector => page.querySelector(selector);
  const fmt = (v,n=2) => v.toFixed(n).replace("-", "−");
  const {grid,truth,measurements} = lessonData;
  const index = new Map(measurements.map(c=>[
    [c.sigma,c.yScale,c.intrinsic,c.split,c.varying,c.rho].join("/"),c
  ]));
  const input = key => get(`[data-control="${key}"]`);
  const slider = (key,label,initial) => range(key,label,0,grid[key].length-1,1,grid[key].indexOf(initial));
  const path = (d,color="line",weight=1,dash="none") =>
    `<path d="${d}" fill="none" stroke="var(--${color})" stroke-width="${weight}" stroke-dasharray="${dash}"/>`;
  const text = (x,y,s,anchor="middle",color="muted",weight=400) =>
    `<text x="${x}" y="${y}" text-anchor="${anchor}" fill="var(--${color})" stroke="none" font-size="13" font-weight="${weight}">${s}</text>`;
  const diamond = (x,y,r=4.8) =>
    `<path class="true-position" d="M${x} ${y-r}l${r} ${r} -${r} ${r} -${r} -${r}Z" fill="var(--violet)" stroke="white" stroke-width="1"/>`;

  function downloads(c) {
    const {names,rows,href}=guideMeasurements(c);
    get("[data-preview]").innerHTML=`<table aria-label="Selected measurements rounded to four decimals">
      <thead><tr><th scope="col">Row</th>${names.map(n=>`<th scope="col">${n}</th>`).join("")}</tr></thead>
      <tbody>${rows.slice(0,5).map((row,i)=>`<tr><th scope="row">${i+1}</th>${row.map(v=>`<td>${fmt(v,4)}</td>`).join("")}</tr>`).join("")}</tbody>
      </table>`;
    get("[data-download]").href=href;
    const options = c.rho ? `, correlations={("x", "y"): ${c.rho}}` : "";
    const code = [
      "import pandas as pd",
      "import astrafit as af",
      "",
      'data = pd.read_csv("data.csv")',
      `result = af.fit("a*x+b", data${options})`,
      "print(result.summary())",
      'print(result.diagnostics["warnings"])',
      ""
    ].join("\n");
    guidePlots.python(get("[data-python]"),code);
    get("[data-replay]").href="data:text/x-python;charset=utf-8,"+encodeURIComponent(code);
    const builder=get("[data-matching-builder]");
    builder.href=GuideConfig.url({...GuideConfig.defaults,x:c.sigma?"symmetric":"exact",y:c.split?"split":"symmetric",rho:c.rho?String(c.rho):""});
    get("[data-columns]").innerHTML=[
      c.sigma?"<code>x_std</code> gives the standard deviation of the x measurement.":"Omitting <code>x_std</code> tells AstraFit that x is exact.",
      c.split?"<code>y_std_minus</code> and <code>y_std_plus</code> give the lower and upper widths of a two-piece normal error model.":
        "<code>y_std</code> gives the standard deviation of the y measurement.",
      c.split?"The y scale is the midpoint of the two widths.":"",
      c.varying?"Widths vary across rows, with the selected scale as the average.":"",
      c.rho?`The <a href="options.html#fit-correlations">correlations</a> argument supplies ρ = ${c.rho} for every object. The Fit Builder also accepts a CSV column.`:'See the <a href="api.html#inputs">input formats</a>.',
      "Row numbers are for display only."
    ].filter(Boolean).join(" ");
    get("[data-result]").innerHTML=`Expected slope <b>${fmt(c.slope)} ± ${fmt(c.se)}</b> (one local standard error) and fitted intrinsic scatter <b>${fmt(c.scatter)}</b>. The simulation used ${fmt(c.intrinsic)}.`;
    const warnings=get("[data-warnings]");
    warnings.hidden=!c.warnings.length;
    warnings.textContent="Recorded warnings — "+c.warnings.join(". ")+".";
  }

  function chart(w,c,reveal) {
    const left=31, right=w-10, top=26, bottom=254;
    // Common limits enclose every error bar. The scale stays fixed as a slider moves.
    const X=v=>left+(v+4.25)*(right-left)/8.5;
    const Y=v=>bottom-(v+6.5)*(bottom-top)/14.5;
    const trend=(a,b,color,dash="none")=>{
      const start=Math.max(-4.25,(-6.5-b)/a), end=Math.min(4.25,(8-b)/a);
      return path(`M${X(start)} ${Y(a*start+b)}L${X(end)} ${Y(a*end+b)}`,color,color==="violet"?2.2:2.8,dash);
    };
    const axes=[-4,-3,-2,-1,0,1,2,3,4].map(v=>
      path(`M${X(v)} ${top}V${bottom}`)+text(X(v),273,fmt(v,0))).join("")+
      [-6,-4,-2,0,2,4,6,8].map(v=>
        path(`M${left} ${Y(v)}H${right}`)+text(left-8,Y(v)+4,fmt(v,0),"end")).join("")+
      text(left,14,"Response y","start","ink",600)+text((left+right)/2,295,"Input x","middle","ink",600)+
      text(right,14,reveal?"◆  True positions":"●  Measurements","end",reveal?"violet":"ink",600);
    function bars(v,i) {
      const x=X(v),y=Y(c.y[i]),lo=Y(c.y[i]-c.lower[i]),hi=Y(c.y[i]+c.upper[i]);
      const from=X(v-c.sigma),to=X(v+c.sigma);
      const d=`M${x} ${lo}V${hi}M${x-3.8} ${lo}h7.6M${x-3.8} ${hi}h7.6`+
        (c.sigma?`M${from} ${y}H${to}M${from} ${y-2.6}v5.2M${to} ${y-2.6}v5.2`:"");
      // Marginal widths stay visible on both axes, including for correlated data.
      const ellipse=c.rho?`<ellipse cx="0" cy="0" rx="1" ry="1"
        transform="matrix(${to-x} ${(hi-y)*c.rho} 0 ${(hi-y)*Math.sqrt(1-c.rho**2)} ${x} ${y})"
        vector-effect="non-scaling-stroke" stroke="var(--ink)" stroke-width="1" opacity=".38"/>`:"";
      return `<path class="error-bars" d="${d}" stroke="#425575" stroke-width="1.05" opacity="${c.rho ? .32 : .50}"/>`+ellipse;
    }
    const dots=reveal?truth.map((v,i)=>diamond(X(v),Y(c.trueY[i]))).join(""):
      c.x.map((v,i)=>`<circle class="measurement-dot" cx="${X(v)}" cy="${Y(c.y[i])}" r="${w<390?2.55:2.9}" stroke="white" stroke-width=".65" fill="#243653"/>`).join("");
    return axes+(reveal?"":c.x.map(bars).join(""))+dots+
      trend(...c.naive,"orange")+trend(c.slope,c.intercept,"green")+trend(2,1,"violet","5 5");
  }

  // Use a common residual scale for the two strips. Vertical offsets only separate points.
  const residuals=get("[data-residuals]");
  let active;
  function residualPlot() {
    if(!active||!residuals.clientWidth) return;
    const c=active, w=Math.max(270,residuals.clientWidth), x=v=>w/2+v*(w-34)/15;
    const spread=values=>{
      const m=values.reduce((a,b)=>a+b)/values.length;
      return Math.sqrt(values.reduce((sum,v)=>sum+(v-m)**2,0)/(values.length-1));
    };
    const original=c.trueY.map((v,i)=>v-2*truth[i]-1);
    const observed=c.y.map((v,i)=>v-2*c.x[i]-1);
    const strip=(samples,y,label,known)=>{
      const color=known?"violet":"ink";
      return text(7,y-30,label,"start",color,600)+text(w-8,y-30,"Sample SD "+fmt(spread(samples)),"end",color)+
        path(`M10 ${y}H${w-10}`)+samples.map((v,i)=>{
          const j=y+((i*13)%11-5)*3.25;
          return known?diamond(x(v),j,4.6):`<circle cx="${x(v)}" cy="${j}" r="3.5" fill="#243653" stroke="white" stroke-width=".75"/>`;
        }).join("");
    };
    const ticks=[-6,-4,-2,0,2,4,6].map(t=>
      path(`M${x(t)} 27V70M${x(t)} 104V148`,t?"line":"muted",1,"3 3")+text(x(t),166,fmt(t,0))).join("");
    residuals.innerHTML=`<svg role="img" aria-label="Residuals from the known line. Sample standard deviation ${fmt(spread(original))} before measurement, ${fmt(spread(observed))} after measurement." viewBox="0 0 ${w} 199">
      ${ticks}${strip(original,49,"True positions",true)}${strip(observed,126,"Measurements",false)}
      ${text(w/2,190,"Residual   y − (2x + 1)","middle","ink",600)}
      </svg>`;
    const note=get("[data-variance]");
    if(c.split) {
      note.innerHTML=`<p>The error in y has two widths. For object 1 they are <b>−${fmt(c.lower[0])}</b> and <b>+${fmt(c.upper[0])}</b>. AstraFit uses the narrower side for true values below this reading and the wider side above it. A single symmetric error bar would lose that information.</p>`;
    } else {
      const sy=c.lower[0], sd=Math.sqrt(c.intrinsic**2+sy**2+4*c.sigma**2-4*c.rho*c.sigma*sy);
      const covariance=c.rho?" − 4ρσ<sub>x</sub>σ<sub>y</sub>":"";
      note.innerHTML=`<p>${c.rho?"Correlated x and y errors can reinforce or partly cancel each other.":"For independent errors, the variances add."} Squaring the slope gives the factor of 4 on the x variance.</p>
        <div class="variance-formula">Var(r) = σ<sub>int</sub>² + σ<sub>y</sub>² + 4σ<sub>x</sub>²${covariance}</div>
        <p>${c.varying?"For the first row, the":"The"} expected residual standard deviation is <b>${fmt(sd)}</b>. ${c.varying?"Each row has its own width.":"The spread in a sample of 64 objects can differ by chance."}</p>`;
    }
  }
  new ResizeObserver(residualPlot).observe(residuals);

  // This is a separate population example. Its assumptions never change the fitted rows.
  function robustExample(box) {
    box.innerHTML=`<h3>What about outliers?</h3>
      <p>A few objects far from the line can inflate the estimated scatter. If a broader population is plausible, give each object a chance of belonging to it. The two groups share the same line.</p>
      <div class="tail-grid">
        <label class="chart-field"><span>Broad population <b></b></span><input type="range" min="1" max="20" value="5" aria-label="Broad population percentage"></label>
        <label class="chart-field"><span>Width ratio <b></b></span><input type="range" min="2" max="8" value="4" aria-label="Width ratio"></label>
      </div>
      <p aria-live="polite"></p>
      <div class="snippet"><pre tabindex="0"><code></code></pre></div>`;
    const [fraction,ratio]=box.querySelectorAll("input");
    const show=()=>{
      const p=fraction.value/100,r=Number(ratio.value);
      fraction.parentNode.querySelector("b").textContent=fraction.value+"%";
      ratio.parentNode.querySelector("b").textContent=r+"×";
      box.querySelector("[aria-live]").innerHTML=`With ${fraction.value}% of objects scattered ${r} times as widely, the overall intrinsic standard deviation is <b>${fmt(Math.sqrt(1-p+p*r*r))} times</b> the core value. To try this <a href="observation.html#robust-intrinsic-scatter">robust model</a> on the same data, replace the fit call in the script below.`;
      const correlation=active?.rho?`,\n    correlations={("x", "y"): ${active.rho}}`:"";
      guidePlots.python(box.querySelector("code"),`result = af.fit(\n    "a*x+b", data, robust=(${p.toFixed(2)}, ${r}.0)${correlation}\n)`);
    };
    box.oninput=show;
    return show;
  }
  const updateRobust=robustExample(get("[data-outliers]"));
  renderLimits(get("[data-limits]"));

  function describe(c,reveal) {
    if(reveal) return c.intrinsic?
      "Diamonds show the true positions. Their spread around the dashed line is intrinsic. Both fits still use the measurements.":
      "With zero intrinsic scatter, the true positions sit on the dashed line. Measurement error accounts for all the observed spread.";
    if(c.split) return "The upper y error is three times the lower one. Correlation requires symmetric errors.";
    if(!c.sigma) return "With exact x, only y has error bars. Set a positive x error to explore correlation.";
    if(c.rho) return `The tilted ellipses show how x and y errors move ${c.rho>0?"together":"in opposite directions"}. The bars give each error separately.`;
    if(c.varying) return `The y uncertainty varies from ±${fmt(c.lower[0])} to ±${fmt(c.lower[63])}. Each object contributes its own error width.`;
    if(!c.intrinsic) return "The true positions lie exactly on the line. Switch to True positions to remove the measurement noise.";
    return `Ordinary least squares recovers <b>${Math.round(c.naive[0]*50)}%</b> of the true slope. ${c.sigma>=.4?"Reduce the x error to see why.":"Increase the x error to see the slope flatten."}`;
  }
  mount(host,{
    title:'<span class="ols-title">Ordinary least squares</span> and <span class="astra-title">AstraFit</span>',
    toolbar:choice("truth","Show positions",[["off","Measurements"],["on","True positions"]],"off"),
    controls:slider("sigma","Error in x",.9)+slider("yScale","Error scale in y",.2)+slider("intrinsic","Intrinsic scatter",.35)+
      '<div class="error-settings">'+
      select("shape","y errors",[["symmetric","Symmetric"],["asymmetric","Asymmetric"]],"symmetric")+
      select("widths","y widths",[["uniform","Uniform"],["varying","Heterogeneous"]],"uniform")+
      select("rho","x–y errors",[["0","Independent"],["0.6","Correlated +0.6"],["-0.6","Correlated −0.6"]],"0")+
      '</div>',
    sync(values){
      const unavailable=values.shape==="asymmetric"||grid.sigma[values.sigma]===0;
      input("rho").disabled=unavailable;
      input("rho").parentNode.title=unavailable?"Correlation requires symmetric errors with nonzero widths.":"Correlation of the x and y measurement errors.";
      if(unavailable)values.rho="0";
    },
    draw({width,values}){
      for(const key of ["sigma","yScale","intrinsic"]) {
        const v=fmt(grid[key][values[key]]);
        input(key).parentNode.querySelector("b").textContent=v;
        input(key).setAttribute("aria-valuetext",v);
      }
      const reveal=values.truth==="on", split=values.shape==="asymmetric",varying=values.widths==="varying";
      const c=index.get([grid.sigma[values.sigma],grid.yScale[values.yScale],grid.intrinsic[values.intrinsic],split,varying,values.rho].join("/"));
      if(active!==c){
        active=c;
        downloads(c);
        updateRobust();
        residualPlot();
      }
      const label=`64 ${reveal?"true positions":"measurements with error bars"}. x error ${c.sigma}, y scale ${c.yScale}, intrinsic scatter ${c.intrinsic}. ${values.shape} y errors with ${values.widths} widths. Correlation ${c.rho}. True slope 2. Ordinary least squares ${fmt(c.naive[0])}. AstraFit ${fmt(c.slope)}.`;
      return {art:chart(width,c,reveal),label,
        stats:stat("True slope","2.00","violet")+stat("OLS slope",fmt(c.naive[0]),"orange")+stat("AstraFit slope",fmt(c.slope),"green"),
        note:describe(c,reveal)};
    }
  });
  const jump=document.createElement("button");
  jump.type="button";
  jump.className="data-jump";
  jump.textContent="View CSV and Python ↓";
  jump.onclick=()=>{
    get(".reproduce").focus({preventScroll:true});
    get(".reproduce").scrollIntoView();
  };
  host.querySelector(".chart-side").append(jump);
};
