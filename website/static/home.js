"use strict";

// Illustrations are local SVGs. Only the first plot represents recorded observations.
(() => {
  const $ = id => document.getElementById(id);
  const B='var(--blue)',R='var(--red)',I='var(--ink)',G='var(--axis)',P='var(--panel)',M='var(--muted)';
  const rnd=v=>Math.round(100*v)/100;
  const line=(x,y,X,Y,c=G,w=1,extra='')=>'<line x1="'+rnd(x)+'" y1="'+rnd(y)+'" x2="'+rnd(X)+'" y2="'+rnd(Y)+'" stroke="'+c+'" stroke-width="'+w+'" '+extra+'/>';
  const txt=(x,y,s,c=I,style='',anchor='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" fill="'+c+'" '+style+'>'+s+'</text>';
  const dot=(x,y,r,c,e='')=>'<circle cx="'+rnd(x)+'" cy="'+rnd(y)+'" r="'+r+'" fill="'+c+'" '+e+'/>';
  const path=(arr,color=B,w=1,more='')=>'<polyline points="'+arr.map(a=>a.map(rnd).join(',')).join(' ')+'" fill="none" stroke="'+color+'" stroke-width="'+w+'" '+more+'/>';
  const chart=(w,h,label,s,cl='')=>'<svg class="science '+cl+'" role="img" aria-label="'+label+'" viewBox="0 0 '+w+' '+h+'">'+s+'</svg>';
  const axis='class="axis"',strong='class="heavy"',dash='stroke-dasharray="8 6"';

  const fmt=n=>String(n).replace('-','−');
  const seq=(n,f)=>Array.from({length:n+1},(_,i)=>f(i/n,i));

  function thumbnail(n){let s='',sin=Math.sin,ex=Math.exp;
  if(n===1){
   const p=(t,v)=>[4+t*90+40*v,62-14*v-35*ex(-(((t-.55)*5)**2))-7*sin(t*5+v*2)];
   for(let i=0;i<=12;i++)s+=path(seq(50,t=>p(t,i/12)),i===6?R:B,i===6?2:1.25);
   for(let i=0;i<=18;i++)s+=path(seq(12,v=>p(i/18,v)),B,.75);
  }
  if(n===2){
   s+=path([[3,64],[124,10]],B,1.65);
   for(const [x,y,w] of [[12,52,9],[27,62,8],[39,41,11],[53,50,10],[62,27,12],[77,34,9],[93,15,12],[103,32,10],[116,10,10]]){s+=path([[x-w,y],[x+w,y]],B,1)+path([[x,y-w],[x,y+w]],B,1)+dot(x,y,2.85,R)}
  }
  if(n===3){
   const bell=x=>65-56*ex(-(((x-65)/26)**2));
   for(let x=42;x<=90;x+=3)s+=path([[x,65],[x,bell(x)]],B,1.2);
   s+=path(seq(80,t=>[3+124*t,bell(3+124*t)]),B,1.7)+path([[2,65],[128,65]],I,.8);
   for(let x of [41,91])s+=path([[x,5],[x,67]],R,1.8);
  }
  if(n===4){
   const pf=[[7,9],[25,30],[49,47],[78,57],[124,61]];
   s+=path(pf,B,2);
   for(const [x,y] of [[25,14],[52,23],[76,13],[78,40],[96,27],[101,51],[124,34]])s+=dot(x,y,2.9,R);
   for(const [x,y] of pf)s+=dot(x,y,3.55,B);
  }
  if(n===5){
   for(let i=0;i<6;i++)s+='<ellipse cx="66" cy="37" rx="'+(9+9*i)+'" ry="'+(4+4.2*i)+'" transform="rotate(-18 66 37)" fill="none" stroke="'+B+'" stroke-width="1.2"/>';
   let a=[[5,12],[78,6],[41,54],[88,26],[54,36],[66,37]];
   s+=path(a,R,1.7);a.forEach(([x,y])=>s+=dot(x,y,2.35,R))
  }
  if(n===6){
   for(let j=0;j<3;j++){
   const pts=[[6,27],[65,4],[122,23],[62,47],[6,27]].map(([x,y])=>[x,y+11*(2-j)]);
   s+='<polygon points="'+pts.slice(0,4).map(x=>x.join()).join(' ')+'" fill="'+P+'" stroke="'+(j===1?R:B)+'" stroke-width="1.5"/>';
   for(let i=1;i<9;i++){let a=i/9,y=11*(2-j);s+=path([[6+a*59,27-a*23+y],[62+a*60,47-a*24+y]],j===1?R:B,1)+path([[6+a*56,27+20*a+y],[65+57*a,4+19*a+y]],j===1?R:B,.95)}
   }
  }return s};


  function errors(){
   const c=JSON.parse($("measurements").textContent),x=u=>64+(u+4.25)*68,y=v=>305-(v+6.5)*19.75;
   let s='<defs><clipPath id="plotClip"><rect x="64" y="16" width="578" height="289"/></clipPath></defs>';
   for(let i=-4;i<=4;i++){s+=line(x(i),16,x(i),305,G,1);if(i%2===0)s+=txt(x(i),330,fmt(i),M,axis)}
   for(let j=-6;j<=8;j+=2){s+=line(64,y(j),642,y(j),G,1);s+=txt(53,y(j)+6,fmt(j),M,axis,'end')}
   s+=line(64,305,642,305,I,1.1)+line(64,16,64,305,I,1.1);
   s+='<g clip-path="url(#plotClip)">';
   const fit=(m,a,col,w,extra='')=>line(x(-5),y(a-5*m),x(5),y(a+5*m),col,w,extra);
   c.x.forEach((v,i)=>{const cy=y(c.y[i]),cx=x(v);
   s+=line(x(v-c.sigma),cy,x(v+c.sigma),cy,I,1.1,'opacity=".45"')+line(cx,y(c.y[i]-c.yScale),cx,y(c.y[i]+c.yScale),I,1.2,'opacity=".78"');
   });
   s+=fit(...c.naive,R,3.3)+fit(c.slope,c.intercept,B,4)+fit(2,1,I,2.3,dash);
   c.x.forEach((v,i)=>{s+=dot(x(v),y(c.y[i]),3.8,I,'stroke="'+P+'" stroke-width="1.2" class="datum"')});
   s+='</g>'+txt(356,354,'Predictor x',I,'class="axislabel"')+txt(0,0,'Response y',I,'class="axislabel" transform="translate(17 161) rotate(-90)"');
   $("least-squares").textContent=c.naive[0].toFixed(2);
   $("fit-slope").textContent=c.slope.toFixed(2);
   return chart(666,362,'64 measurements. True slope 2.00, ordinary least squares fit 1.00 and AstraFit 2.10.',s,'errplot');
  }

  // A two-predictor Gaussian drawn back to front to hide occluded grid lines.
  function surface(){

   const f=(u,v)=>Math.exp(-(3.3*u*u+5.4*v*v));
   const p=(u,v,z)=>[324+156*u+119*v,207+44*u-59*v-z*175];
   const arr=(n,fn)=>Array.from({length:n+1},(_,i)=>fn(2*i/n-1,i));
   const at=(u,v)=>p(u,v,f(u,v));
   const floor=0;
   let s='';

   for(let i=-1;i<=1;i+=.25){
    s+=path([p(i,-1,floor),p(i,1,floor)],G,1,dash)+path([p(-1,i,floor),p(1,i,floor)],G,1,dash)
   }
   s+=path([p(-1,-1,1.04),p(-1,-1,floor),p(1,-1,floor),p(1,1,floor)],I,1.5);
   const label=(u,v,z,dx,dy,a)=>{const [x,y]=p(u,v,z);return txt(x+dx,y+dy,a,I,'class="variable"')};
   s+=label(-1,-1,1.04,0,-9,'y')+label(0,-1,floor,-21,39,'x₁')+label(1,0,floor,25,30,'x₂');
   const n=38,m=70;
   for(let i=n;i>=0;i--){
   const v=i*2/n-1,last=arr(m,u=>at(u,v+2/n)),row=arr(m,u=>at(u,v));
   if(i<n){
   const boundary=row.concat(last.slice().reverse());
   s+=path(boundary,'none',0).replace('fill="none"','fill="'+P+'"');
   for(let j=0;j<m;j+=2){
   const a=j*2/m-1,peakHeight=f(a,v),dz=(f(a+.02,v)-peakHeight)/.02;
   const shade=.03+.17*(1-peakHeight)+Math.max(0,-.23*dz);
   const face=[row[j],row[j+1],row[j+2],last[j+2],last[j+1],last[j]];
   s+=path(face,'none',0).replace('fill="none"','fill="'+B+'" opacity="'+rnd(shade)+'"');
   s+=path([row[j],last[j]],B,1.05);
   }
   s+=path([row[m],last[m]],B,1);
   }
   s+=path(row,i===n/2?R:B,(i===0||i===n||i===n/2?1.9:1.08));
   }
   return chart(640,348,'Gaussian surface with two predictors and one response',s,'mesh')
  }

  function rule(j){
   const y=x=>138-107*Math.exp(-.5*((x-104)/42)**2);
   let s='<defs><pattern id="ink'+j+'" width="5" height="5" patternUnits="userSpaceOnUse"><path d="M-1 1 1 -1 M0 5 5 0 M4 6 6 4" stroke="'+B+'" stroke-width="1.25"/></pattern></defs>';
   const fill='url(#ink'+j+')',opacity=1;
   if(j===2){
   s+=dot(104,83,62,fill,'fill-opacity="'+opacity+'" stroke="'+B+'" stroke-width="2.2" stroke-dasharray="5 3"');
   s+=line(22,83,188,83,I,1.3)+line(104,8,104,161,I,1.3)+txt(190,101,'x₁',I,'class="variable"')+txt(124,18,'x₂',I,'class="variable"');
   for(let [x,v] of [[70,44],[128,91],[116,124],[78,108],[142,62],[101,69]])s+=dot(x,v,4,B);
   for(let [x,v] of [[36,129],[159,32]])s+=line(x-5,v-5,x+5,v+5,R,2.6)+line(x-5,v+5,x+5,v-5,R,2.6);
   }else{
   const a=Array.from({length:191},(_,k)=>[k+9,y(k+9)]);
   s+=path(a,M,1.4,'stroke-dasharray="4 4"');
   for(const [l,r] of (j===0?[[48,160]]:[[9,84],[124,199]])){
    const q=a.filter(([x])=>x>=l&&x<=r);
    s+=path([[l,138],...q,[r,138]],B,1.6).replace('fill="none"','fill="'+fill+'" fill-opacity="'+opacity+'"');
   }
   for(let u of [-1,1]){const x=104+u*(j===0?56:20);s+=line(x,20,x,141,R,2.2)+txt(x+(j?u*11:0),163,j?(u<0?'0.4':'0.6'):(u<0?'0':'1'),I,axis)}
   s+=line(6,138,202,138,I,1.5);
   }
   return chart(208,170,['Constrain x to the closed unit interval','Exclude the open interval (0.4, 0.6)','User-defined domain within a unit disk'][j],s,'boundary');
  }

  function pareto(){
   const points=[[85,47],[135,110],[188,165],[275,198],[405,214],[550,221]];
   let s=txt(34,18,'Prediction error',I,strong,'start')+line(35,35,35,241,I,1.4)+line(35,241,620,241,I,1.4)+txt(620,270,'Equation complexity',I,strong,'end');
   for(const [x,y] of [[135,55],[188,130],[230,124],[242,159],[275,60],[275,124],[339,188],[347,103],[383,132],[405,163],[450,118],[460,196],[501,186],[550,100],[568,124],[590,178]])s+=dot(x,y,5.5,M,'opacity=".54"');
   s+=path(points,B,3);
   for(const [x,y] of points)s+=dot(x,y,7,B,'stroke="'+P+'" stroke-width="1.6"');
   s+=txt(309,43,'Pareto front',B,'class="lead-label"','start')+path([[303,38],[236,38],[195,152]],B,1.4);
   return chart(650,283,'Illustrative Pareto front showing the trade-off between prediction error and expression complexity',s,'frontier');
  }

  function mark(j){
   let s='';
   if(j===0){
   for(let i=0;i<4;i++)s+='<ellipse cx="63" cy="43" rx="'+(12+i*14)+'" ry="'+(6+i*7)+'" transform="rotate(-19 63 43)" fill="none" stroke="'+B+'" stroke-width="1.45"/>';
   const t=[[4,16],[70,8],[39,54],[86,32],[63,43]];
   s+=path(t,R,2);t.forEach(([x,y])=>s+=dot(x,y,3,R));
   }else if(j===1){
   for(let i=0;i<3;i++)s+=path(Array.from({length:116},(_,k)=>[k+4,68-46*Math.exp(-((k-57)**2)/(2*(16+9*i)**2))]),i===1?B:M,i===1?2.5:1.5,i===1?'':dash);
   s+=line(4,68,120,68,I,1)+line(61,15,61,70,R,1.8);
   }else{
   s+=path(Array.from({length:110},(_,k)=>[k+7,66-50*Math.sin(k/109*Math.PI)]),B,2.5);
   s+=line(8,54,114,0,R,2.1,dash);
   for(let x of [28,44,60,76,92])s+=line(x,68,x,66-50*Math.sin((x-7)/109*Math.PI),B,1.3);
   }return chart(126,84,'',s,'checkicon');
  }

  const buttons = [...document.querySelectorAll("#features button")];
  const panels = buttons.map(button => $(button.getAttribute('aria-controls')));
  const painters = [
    () => { $("trend").innerHTML = errors(); },
    () => { $("surface").innerHTML = surface(); },
    () => { for (let j = 0; j < 3; ++j) $("limit-"+j).innerHTML = rule(j); },
    () => { $("frontier").innerHTML = pareto(); },
    () => { for (let j = 0; j < 3; ++j) $("check-"+j).innerHTML = mark(j); }
  ];
  let current = -1;
  function select(index) {
    if (current === index) return;
    current = index;
    // Draw each illustration once, when first requested.
    if (painters[index]) {
      painters[index]();
      painters[index] = null;
    }
    buttons.forEach((button, i) => {
      button.setAttribute("aria-selected", String(i === index));
      button.tabIndex = i === index ? 0 : -1;
      panels[i].hidden = i !== index;
    });
  }
  buttons.forEach((button, i) => {
    button.querySelector("svg").innerHTML = thumbnail([2,1,3,4,5,6][i]);
    button.addEventListener("pointerenter", e => {
      if (e.pointerType === "mouse" && !e.buttons) select(i);
    });
    button.addEventListener("click", () => select(i));
    button.addEventListener("focus", () => select(i));
    button.addEventListener("keydown", event => {
      const step = matchMedia("(max-width: 699px)").matches ? 3 : 1;
      const next = {ArrowRight:i+1, ArrowLeft:i-1, ArrowUp:i-step, ArrowDown:i+step,
                    Home:0, End:buttons.length-1}[event.key];
      if (next !== undefined) {
        event.preventDefault();
        buttons[(next + buttons.length) % buttons.length].focus({preventScroll:true});
      }
    });
  });
  select(0);

  const film = $("film");
  if (film) {
    const player = film.querySelector("video");
    $("watch").addEventListener("click", () => {
      film.showModal();
      player.play().catch(() => {}); // Native controls remain available.
    });
    $("close-film").addEventListener("click", () => film.close());
    film.addEventListener("click", e => { if (e.target === film) film.close(); });
    film.addEventListener("close", () => player.pause());
  }

  for (const button of document.querySelectorAll("[data-copy]")) {
    const source = $(button.dataset.copy);
    const original = button.innerHTML;
    button.addEventListener("click", async () => {
      let copied = false;
      try {
        await navigator.clipboard.writeText(source.textContent.trim());
        copied = true;
      } catch {
        const selection = window.getSelection();
        selection.selectAllChildren(source);
        try { copied = document.execCommand("copy"); } catch {}
        if (copied) selection.removeAllRanges();
      }
      clearTimeout(button.feedback);
      const status = $("copy-status");
      status.textContent = copied ? "Copied" : "Text selected. Press Ctrl+C or ⌘C.";
      if (copied) button.textContent = "Copied ✓";
      button.feedback = setTimeout(() => {
        if (copied) button.innerHTML = original;
        status.textContent = "";
      }, copied ? 1500 : 4500);
    });
  }
})();
