"use strict";

// Two restricted Gaussian cases with analytic answers. The plotted paths
// sample the functions, but the reported estimates never depend on pixel size.
const inferenceLabs = (() => {
  const sigmaY = Math.hypot(0.35, 0.20);
  const fmt = (v, n=2) => v.toFixed(n).replace("-", "−");
  const bell = (x, mu, sd) => Math.exp(-0.5 * ((x - mu) / sd) ** 2);
  const density = (x, mu, sd) => bell(x, mu, sd) / (sd * Math.sqrt(2 * Math.PI));
  const text = (x, y, label, anchor="start", color="muted", weight=400) =>
    `<text x="${x}" y="${y}" text-anchor="${anchor}" fill="var(--${color})" stroke="none" font-size="13" font-weight="${weight}">${label}</text>`;
  const line = (path, color="line", width=1, dash="none") =>
    `<path d="${path}" stroke="var(--${color})" fill="none" stroke-width="${width}" stroke-dasharray="${dash}"/>`;

  function plot(width, low, high, left=12) {
    const right = width - 12;
    const x = v => left + (right-left) * (v-low) / (high-low);
    const curve = (f, baseline, height, color, opacity=0, dash="none") => {
      const steps = Math.ceil(right-left);
      const path = Array.from({length:steps+1}, (_,i) => {
        const value = low + i*(high-low)/steps;
        return (i ? "L" : "M") + x(value).toFixed(2) + " " + (baseline - height*f(value)).toFixed(2);
      }).join("");
      const fill = opacity ?
        `<path d="${path}V${baseline}H${left}Z" fill="var(--${color})" opacity="${opacity}" stroke="none"/>` : "";
      return fill + line(path, color, 2.4, dash);
    };
    return {left, right, x, curve};
  }

  function likelihood(host) {
    const {mount, choice, range, stat} = guidePlots;
    mount(host, {
      title:"One observation, many possible inputs",
      subtitle:"Independent Gaussian errors · intercept fixed at 1",
      controls:choice("object","Simulated object",[["36","36"],["11","11"]],"36") +
        choice("sigma","Measurement error in x",[["0.4","±0.40"],["0.9","±0.90"]],"0.9") +
        range("slope","Trial slope a",1,3,0.05,2),
      draw({width,values}) {
        const i = Number(values.object)-1, sx = Number(values.sigma), a = Number(values.slope);
        const observedX = lessonData.cases.find(c => c.sigma === sx).x[i];
        const observedY = lessonData.y[i];
        // Keep the generating population fixed: ξ ~ N(0, 1.25²).
        const shrink = 1.25**2 / (1.25**2 + sx**2);
        const m = shrink * observedX, sd = sx * Math.sqrt(shrink);
        const input = v => density(v,m,sd);
        const response = v => density(observedY,1+a*v,sigmaY);
        const marginal = density(observedY,1+a*m,Math.hypot(sigmaY,a*sd));
        const score = marginal < 0.001 ? marginal.toExponential(2) : fmt(marginal,3);
        const {left,right,x,curve} = plot(width,-1.65,4.5);
        const ticks = [-1,0,1,2,3,4];
        const lane = (baseline, name, formula, f, color, opacity) =>
          text(left,baseline-57,name,"start",color,600) +
          text(right,baseline-57,formula,"end","muted") +
          ticks.map(v => line(`M${x(v)} ${baseline-49}V${baseline}`)).join("") +
          line(`M${left} ${baseline}H${right}`) +
          curve(f,baseline,45,color,opacity);
        const art = lane(74,"Plausible true inputs","p(ξ | x)",input,"violet",0.08) +
          lane(158,"Response likelihood","p(y | ξ, a)",response,"orange",0.08) +
          lane(242,"Weighted likelihood","p(ξ | x) × p(y | ξ, a)",v => input(v)*response(v),"blue",0.28) +
          ticks.map(v => text(x(v),262,fmt(v,0),"middle")).join("") +
          text(width/2,289,"True input ξ","middle","ink",600);

        return {
          art,
          label:`Object ${i+1}. The input density peaks at ${fmt(m)}. The response likelihood peaks at ${fmt((observedY-1)/a)}. The integral of their product is ${score}.`,
          stats:stat("Measured x",fmt(observedX),"violet") + stat("Measured y",fmt(observedY),"orange") + stat("p(y | x, a)",score,"blue"),
          note:`The x reading and population favor ξ near <b>${fmt(m)}</b>. The y reading favors ξ near <b>${fmt((observedY-1)/a)}</b>. The shaded area below their product is <b>${score}</b>.`
        };
      }
    });
  }

  function estimation(host) {
    const {mount, choice, range, stat} = guidePlots;
    mount(host,{
      title:"How the prior shifts the slope",
      subtitle:"Exact x · intercept and scatter fixed · each curve scaled to its peak",
      controls:choice("n","Objects included",[["4","4"],["16","16"],["64","64"]],"4") +
        range("mean","Prior mean",1.25,2.75,0.05,1.35) +
        range("sd","Prior standard deviation",0.05,0.60,0.05,0.20),
      draw({width,values}) {
        const n = Number(values.n), mu = Number(values.mean), tau = Number(values.sd);
        // Exact inputs and known intercept, intrinsic scatter and y error.
        let xx=0, xy=0;
        for (let i=0;i<n;i++) {
          const xi = lessonData.truth[i];
          xx += xi*xi;
          xy += xi*(lessonData.y[i]-1);
        }
        const ml = xy/xx, variance = sigmaY**2/xx;
        const priorWeight = variance / (variance+tau**2);
        const map = priorWeight*mu + (1-priorWeight)*ml;
        const posteriorSD = Math.sqrt((1-priorWeight)*variance);

        const {left,right,x,curve} = plot(width,0.25,3.75,33);
        const legend = (pos, name, color, dash) =>
          line(`M${pos} 15h18`,color,2.5,dash) + text(pos+23,20,name,"start",color,600);
        const art = legend(4,"Prior","violet","3 4") + legend((width-95)/2-11,"Likelihood","orange","7 4") +
          legend(width-91,"Posterior","blue") +
          [0,0.5,1].map(v =>
            line(`M${left} ${240-188*v}H${right}`) +
            text(left-8,245-188*v,String(v),"end")).join("") +
          [0.5,1,1.5,2,2.5,3,3.5].map(v =>
            line(`M${x(v)} 52V240`) + text(x(v),262,String(v),"middle")).join("") +
          text(width/2,289,"Slope a","middle","ink",600) +
          curve(v => bell(v,mu,tau),240,188,"violet",0,"3 4") +
          curve(v => bell(v,ml,Math.sqrt(variance)),240,188,"orange",0,"7 4") +
          curve(v => bell(v,map,posteriorSD),240,188,"blue",0.12) +
          `<circle cx="${x(ml)}" cy="52" r="5" fill="var(--orange)" stroke="white" stroke-width="1.5"/>
           <circle cx="${x(map)}" cy="52" r="4" fill="var(--blue)" stroke="white" stroke-width="1.5"/>`;

        return {
          art,
          label:`First ${n} objects. ML slope ${fmt(ml,3)}, prior center ${fmt(mu)}, MAP slope ${fmt(map,3)}.`,
          stats:stat("Prior mean",fmt(mu),"violet") + stat("ML slope",fmt(ml,3),"orange") + stat("MAP slope",fmt(map,3),"blue"),
          note:`Here MAP gives <b>${fmt(100*priorWeight,1)}%</b> weight to the prior mean and the rest to the ML slope. ${n===64?"Tighten the prior to increase its influence.":"Add more objects to see how a narrower likelihood changes the balance."}`
        };
      }
    });
  }

  return {likelihood, estimation};
})();
