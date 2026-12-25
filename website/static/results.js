"use strict";

// The line fits and validation folds are replayed from the offline examples.
// Only the local Gaussian prediction bands below are calculated in the browser.
const resultLabs = (() => {
  const fmt = (v,n=2) => v.toFixed(n).replace("-", "−");
  const text = (x,y,label,anchor="middle",color="muted",weight=400) =>
    `<text x="${x}" y="${y}" fill="var(--${color})" stroke="none" text-anchor="${anchor}" font-size="13" font-weight="${weight}">${label}</text>`;
  const line = (d,color="line",width=1,dash="none") =>
    `<path d="${d}" stroke="var(--${color})" stroke-width="${width}" fill="none" stroke-dasharray="${dash}"/>`;
  const dot = (x,y,r,color) =>
    `<circle cx="${x}" cy="${y}" r="${r}" fill="var(--${color})" stroke="none"/>`;

  function estimates(host) {
    const {mount,choice,stat} = guidePlots;
    const fits = lessonData.cases.slice(0,3);
    mount(host,{
      title:"One sample, three levels of precision",
      subtitle:"64 objects · bars span one local standard error on each side",
      controls:choice("level","Highlight x error",fits.map((c,i)=>[String(i),fmt(c.sigma)]),"2") +
        choice("truth","Reference",[["fit","Fits only"],["show","Show truth"]],"show"),
      draw({width:w,values}) {
        const index=Number(values.level), c=fits[index], reveal=values.truth==="show";
        const span=(w-88)/2;
        const y=i=>77+65*i;
        const panel=(left,name,field,err,lo,hi,ticks,truth,color)=>{
          const x=v=>left+span*(v-lo)/(hi-lo);
          const center=left+span/2;
          return text(center,20,name,"middle","ink",600) +
            ticks.map(t=>line(`M${x(t)} 42V236`) + text(x(t),256,fmt(t,1))).join("") +
            (reveal ? line(`M${x(truth)} 42V236`,"violet",2,"4 5") +
              text(center,286,`True ${fmt(truth)}`,"middle","violet",600) : "") +
            fits.map((fit,i)=>{
              const v=fit[field], se=fit[err], mid=y(i), tone=i===index ? color:"muted";
              const l=x(v-se), r=x(v+se);
              return line(`M${l} ${mid}H${r}M${l} ${mid-5}v10M${r} ${mid-5}v10`,tone,i===index?2.6:1.6) +
                dot(x(v),mid,i===index?5:3.6,tone);
            }).join("");
        };
        const art=`<rect x="0" y="${y(index)-24}" width="${w}" height="48" rx="7" fill="var(--blue)" opacity=".07" stroke="none"/>`+
          text(18,20,"σₓ","middle","ink",600)+
          fits.map((fit,i)=>text(18,y(i)+5,fmt(fit.sigma,1),"middle",i===index?"ink":"muted",i===index?700:400)).join("")+
          panel(50,"Slope a","slope","se",1.35,2.65,[1.5,2,2.5],2,"blue")+
          panel(77+span,"Scatter","scatter","scatterSE",0,1.2,[0,.6,1.2],.35,"orange");
        const diff=(v,t)=>`${fmt(100*Math.abs(v/t-1),0)}% ${v>t?"above":"below"}`;
        return {
          art,
          label:`At x error ${fmt(c.sigma)}, slope ${fmt(c.slope)} ± ${fmt(c.se)} and scatter ${fmt(c.scatter)} ± ${fmt(c.scatterSE)}.`+
            (reveal?" True slope 2. True scatter 0.35.":""),
          stats:stat("Slope a",fmt(c.slope)+" ± "+fmt(c.se),"blue")+
            stat("Intercept b",fmt(c.intercept)+" ± "+fmt(c.interceptSE),"ink")+
            stat("Scatter",fmt(c.scatter)+" ± "+fmt(c.scatterSE),"orange"),
          note:reveal ? `The slope is <b>${diff(c.slope,2)}</b> its true value and the scatter is <b>${diff(c.scatter,.35)}</b> its true value. ${index===2?"The wide error bar on scatter still includes the truth.":index===1?"Both true values are within one standard error.":"Here the true scatter falls just beyond the error bar."}`:
            "The slope stays near the same value as x errors grow. Its widening bars show how much precision is lost. Reveal the simulated values to assess each estimate."
        };
      }
    });
  }

  function predictions(host) {
    const {mount,range,choice,stat}=guidePlots;
    const c=lessonData.cases[0];
    mount(host,{
      title:"Three predictions at the same x",
      subtitle:"Exact input · local Gaussian approximation · equal peak heights",
      controls:range("x","New input x", -1.5,1.5,.05,1) +
        range("noise","Future y error",0,.8,.05,.2) +
        choice("span","Shaded range",[["1","±1 SD"],["1.96","Central 95%"]],"1.96"),
      draw({width:w,values}) {
        const x=Number(values.x), sy=Number(values.noise), z=Number(values.span);
        const mean=c.slope*x+c.intercept;
        // [x,1] Cov(a,b) [x,1]ᵀ for the mean. Hold intrinsic scatter fixed.
        const signal=Math.sqrt((x*c.se)**2 + 2*x*c.slopeInterceptCov + c.interceptSE**2);
        const object=Math.hypot(signal,c.scatter), reading=Math.hypot(object,sy);
        const px=d=>w/2+d*(w-46)/4;
        const ticks=[-2,-1,0,1,2];
        const bands=[["Mean signal",signal,"blue"],["Individual object",object,"violet"],["Measured response",reading,"orange"]];
        const rangeText=sd=>`[${fmt(mean-z*sd)}, ${fmt(mean+z*sd)}]`;
        const art=bands.map(([name,sd,color],i)=>{
          const top=19+i*85, baseline=top+53;
          const path=limit=>Array.from({length:241},(_,j)=>{
            const d=limit*(j/120-1);
            return (j?"L":"M")+px(d).toFixed(2)+" "+(baseline-42*Math.exp(-.5*(d/sd)**2)).toFixed(2);
          }).join("");
          return text(5,top,name,"start",color,600)+text(w-5,top,rangeText(sd),"end","ink",600)+
            ticks.map(t=>line(`M${px(t)} ${top+8}V${baseline}`)).join("")+
            line(`M${px(-2)} ${baseline}H${px(2)}`)+
            `<path d="${path(z*sd)}V${baseline}H${px(-z*sd)}Z" fill="var(--${color})" opacity=".23" stroke="none"/>`+
            line(path(2),color,2.2)+
            line(`M${px(-z*sd)} ${baseline}H${px(z*sd)}`,color,3);
        }).join("") + ticks.map(t=>text(px(t),264,fmt(mean+t,1))).join("")+
          text(w/2,289,"Response y","middle","ink",600);
        return {
          art,
          label:`At x = ${fmt(x)}, ${bands.map(([label,sd])=>label+" "+rangeText(sd)).join(", ")}.`,
          stats:stat("Signal SD",fmt(signal,3),"blue")+stat("Object SD",fmt(object,3),"violet")+
            stat("Reading SD",fmt(reading,3),"orange"),
          note:`All three center on <b>y = ${fmt(mean)}</b>. Intrinsic scatter makes the prediction for one object wider. `+
            (sy ? "Increasing the sensor error widens only the distribution of readings." :
              "With a perfect sensor, the last two distributions coincide.")
        };
      }
    });
  }

  function assessment(host) {
    const {mount,choice,select,stat}=guidePlots;
    const {rows,comparison}=fitExample;
    const models=[["Exponential",rows.heldOut,"blue"],["Quadratic",rows.quadratic,"orange"]];
    const scores=models.map(([name])=>comparison.find(s=>s.id===name.toLowerCase()));
    const metrics={
      cv_rmse:["Held-out RMSE","RMSE measures the size of prediction errors in y units."],
      cv_nll:["Held-out mean NLL","Mean negative log likelihood rewards predictions that assign high density to the observed y."],
      bic:["Full-data BIC","BIC penalizes model complexity using the fit to all 240 observations."]
    };
    const order=rows.x_2.map((_,i)=>i).sort((i,j)=>rows.x_2[i]-rows.x_2[j]);
    const residuals=models.map(([,pred])=>rows.y.map((y,i)=>y-pred[i]));
    mount(host,{
      title:"Patterns in held-out residuals",
      subtitle:"Three-fold validation · 240 objects · points show measured y minus prediction",
      controls:choice("model","Equation",[["0","Exponential"],["1","Quadratic"]],"1")+
        choice("focus","Overlay",[["means","Bin means"],["one","Object 14"]],"means")+
        select("metric","Score · lower is better",Object.entries(metrics).map(([key,[label]])=>[key,label]),"cv_rmse"),
      draw({width:w,values}) {
        const m=Number(values.model), [name,,color]=models[m], r=residuals[m], k=values.metric;
        const one=values.focus==="one", decimals=k==="bic"?2:3;
        const x=v=>36+(w-49)*(v+3)/6, y=v=>242-(v+1.15)*49;
        const overlay=one ? line(`M${x(rows.x_2[13])} 42V242`,"violet",1.4,"4 4")+
          models.map(([,,tone],j)=>{
            const a=x(rows.x_2[13]), b=y(residuals[j][13]);
            return dot(a,b,5,tone)+line(`M${a+7} ${b}h12`,tone,1.5)+
              text(a+23,b+4,models[j][0]+" "+fmt(residuals[j][13],3),"start",tone,600);
          }).join("") :
          Array.from({length:8},(_,j)=>{
            const bin=order.slice(j*30,(j+1)*30);
            const mean=field=>bin.reduce((sum,i)=>sum+field[i],0)/bin.length;
            const a=x(mean(rows.x_2)), b=y(mean(r));
            return line(`M${x(rows.x_2[bin[0]])} ${b}H${x(rows.x_2[bin[29]])}`,"ink",2.2)+
              `<rect x="${a-3}" y="${b-3}" width="6" height="6" fill="var(--ink)" stroke="none"/>`;
          }).join("");
        const art=text(4,20,"Residual","start","ink",600)+
          text(w-4,20,one?"Object 14 · both models":"Means of 30 objects","end",one?"violet":"ink",600)+
          [-3,-2,-1,0,1,2,3].map(t=>line(`M${x(t)} 36V242`)+text(x(t),263,fmt(t,0))).join("")+
          [-1,0,1,2].map(t=>line(`M36 ${y(t)}H${w-13}`,t?"line":"muted",t?1:1.4,t?"none":"5 5")+
            text(26,y(t)+4,fmt(t,0),"end")).join("")+
          `<g opacity="${one ? .18 : .55}">${r.map((v,i)=>dot(x(rows.x_2[i]),y(v),w<400?2.6:3.3,color)).join("")}</g>`+
          overlay+text(w/2,289,"Measured x₂","middle","ink",600);
        const interpretation=m?"The quadratic tends to predict too little near x₂ = 0.":"The exponential has smaller misses and flatter bin means.";
        return {
          art,
          label:`${name} residuals versus measured x₂. ${metrics[k][0]} for the exponential ${fmt(scores[0][k],decimals)}, quadratic ${fmt(scores[1][k],decimals)}.`,
          stats:models.map(([model,,tone],j)=>stat(model,fmt(scores[j][k],decimals),tone)).join(""),
          note:one ? "The quadratic comes closer for object 14. The exponential has the lower score across all 240 objects.":
            `${interpretation} ${metrics[k][1]}`
        };
      }
    });
  }
  return {estimates,predictions,assessment};
})();
