"use strict";

// Analytic illustrations. The data fits, in contrast, are recorded in Python.
const modelLabs = (() => {
  const {mount,range,choice,stat}=guidePlots;
  const fmt=(n,p=2)=>n.toFixed(p).replace("-","−");
  const scale=(lo,hi,a,b)=>v=>a+(v-lo)*(b-a)/(hi-lo);
  const text=(x,y,s,anchor="middle",color="muted")=>
    `<text x="${x}" y="${y}" font-size="13" text-anchor="${anchor}" fill="var(--${color})">${s}</text>`;
  const path=(d,color="line",w=1,dash="none")=>
    `<path d="${d}" fill="none" stroke="var(--${color})" stroke-width="${w}" stroke-dasharray="${dash}"/>`;
  const mark=(x,y,r,color)=>
    `<circle cx="${x}" cy="${y}" r="${r}" fill="var(--${color})"/>`;
  const curve=(x,y,f,a,b)=>Array.from({length:301},(_,i)=>{
    const t=a+(b-a)*i/300;
    return (i?"L":"M")+x(t).toFixed(2)+" "+y(f(t)).toFixed(2);
  }).join("");
  function axes(width,x,y,xticks,yticks,xlabel,ylabel) {
    return xticks.map(t=>path(`M${x(t)} 39V249`)+text(x(t),268,t)).join("") +
      yticks.map(t=>path(`M41 ${y(t)}H${width-14}`)+text(33,y(t)+5,t,"end")).join("")+
      text(width/2,293,xlabel,"middle","ink")+text(4,17,ylabel,"start","ink");
  }

  function population(host) {
    mount(host,{
      title:"A noisy fraction near a boundary",
      subtitle:"Illustrative Gaussian population · mean 0.50",
      controls:range("reading","Measured fraction",.6,1.2,.01,1.04)+
        range("sd","Measurement error",.03,.25,.01,.12)+
        range("pop","Population SD",.08,.5,.01,.25)+
        choice("bound","True fraction",[[0,"Unrestricted"],[1,"0 to 1"]],1),
      draw({width,values}) {
        const obs=+values.reading, sd=+values.sd, tau=+values.pop, cut=values.bound==="1";
        const v=1/(sd**-2+tau**-2), m=v*(obs/sd**2+.5/tau**2);
        const pdf=t=>Math.exp(-.5*(t-m)**2/v)/Math.sqrt(2*Math.PI*v);
        // Simpson weights give the conditional mean and normalizer of the
        // truncated Gaussian even close to either end of the interval.
        let mass=0, sum=0;
        for(let i=0;i<=512;i++) {
          const t=i/512, w=(i===0||i===512?1:i%2?4:2)*pdf(t)/(3*512);
          mass+=w; sum+=w*t;
        }
        const mean=cut?sum/mass:m, density=t=>pdf(t)/(cut?mass:1);
        const top=density(cut?Math.min(1,m):m);
        const X=scale(-.25,1.5,41,width-14), Y=scale(0,1.1*top,249,39);
        const left=cut?0:-.25, right=cut?1:1.5;
        const d=curve(X,Y,density,left,right);
        const art=axes(width,X,Y,[0,.25,.5,.75,1,1.25],[],"True fraction ξ","Density")+
          (cut?`<rect x="${X(1)}" width="${width-14-X(1)}" y="39" height="210" fill="var(--muted)" opacity=".09"/>`+
            path(curve(X,Y,pdf,-.25,1.5),"muted",1.5,"4 4"):"")+
          `<path d="${d}V249H${X(left)}Z" fill="var(--blue)" opacity=".17"/>`+path(d,"blue",2.6)+
          path(`M${X(obs)} 35V249`,"orange",2.4,"5 4")+path(`M${X(mean)} 35V249`,"blue",2)+
          path(`M${width-149} 13h14`,"blue",2)+text(width-130,17,"Mean","start")+
          path(`M${width-85} 13h14`,"orange",2,"4 3")+text(width-66,17,"Reading","start");
        return {art,label:`Measurement ${fmt(obs)}, estimated mean ${fmt(mean,3)} ${cut?"after":"without"} restriction to [0, 1].`,
          stats:stat("Reading",fmt(obs),"orange")+stat("Unrestricted mean",fmt(m,3),"muted")+stat("Selected mean",fmt(mean,3),"blue"),
          note:cut?`The restriction removes ${fmt(100*(1-mass),1)}% of the unrestricted probability. The grey dashed curve shows the original density. The remaining area is rescaled to one.`:
            "The population pulls a noisy measurement toward 0.50. Narrow the population to see how much the inferred mean depends on that assumption."};
      }
    });
  }

  function numerical(host) {
    // Upper half of Φ⁻¹((i+½)/n). Reflect about zero to include the lower half.
    const quantiles={
      5:[.52440051,1.28155157],
      9:[.28221615,.5894558,.96742157,1.59321882],
      17:[.14798711,.29930691,.45785193,.62890422,.82079209,1.0491314,1.35170224,1.88950996]
    };
    mount(host,{
      title:"Tangent approximation and the full curve",
      subtitle:"Gaussian inputs centered at 0 · shaded region spans ±2 standard deviations",
      controls:range("width","Uncertainty in true x (SD)",.0,1,.05,.70)+
        range("bend","Curvature coefficient c",0,1,.05,.8)+
        choice("nodes","Illustrative integration points",[[5,"5"],[9,"9"],[17,"17"]],9),
      draw({width,values}) {
        const s=+values.width, c=+values.bend, count=+values.nodes;
        const X=scale(-2.2,2.2,41,width-14),Y=scale(-1.2,7.3,249,39);
        const f=t=>1+t+c*t*t;
        const half=quantiles[count].map(z=>s*z);
        const points=[...half.map(t=>-t).reverse(),0,...half];
        const approx=points.reduce((sum,t)=>sum+f(t),0)/count;
        const exact=1+c*s*s;
        const art=axes(width,X,Y,[-2,-1,0,1,2],[-1,1,3,5,7],"True input ξ","y")+
          `<rect x="${X(-2*s)}" y="39" width="${X(2*s)-X(-2*s)}" height="210" fill="var(--blue)" opacity=".07"/>`+
          path("M45 13h18","blue",2.5)+text(69,17,"1 + ξ + cξ²","start","ink")+
          path(`M${width-99} 13h18`,"orange",2,"5 3")+text(width-75,17,"Tangent","start","ink")+
          path(curve(X,Y,f,-2,2),"blue",2.5)+path(`M${X(-2)} ${Y(-1)}L${X(2)} ${Y(3)}`,"orange",2.5,"5 5")+
          points.map(t=>path(`M${X(t)} ${Y(1+t)}V${Y(f(t))}`,"muted",1.2,"3 4")+mark(X(t),Y(f(t)),4,"blue")).join("");
        return {art,label:`Mean response from the tangent 1 versus exact mean ${fmt(exact,3)}. Dots give ${fmt(approx,3)}.`,
          stats:stat("Tangent mean","1.000","orange")+stat("Mean of dots",fmt(approx,3),"muted")+stat("Exact mean",fmt(exact,3),"blue"),
          note:!s?"With an exact input, every dot falls on the point where the line touches the curve. Both methods agree.":
            !c?"At zero curvature, the tangent and the equation coincide across the full range of inputs.":
            `The tangent underestimates the mean by ${fmt(exact-1,3)}. Averaging the ${count} dots on the curve reduces the error to ${exact-approx<.001?"less than 0.001":fmt(exact-approx,3)}. ${count===17?"Try fewer dots to see the effect.":"Add more dots to sample farther into the tails."}`};
      }
    });
  }

  return {population,numerical};
})();
