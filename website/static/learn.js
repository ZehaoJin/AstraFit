"use strict";

(() => {
  const $=selector=>document.querySelector(selector);
  const chapters=[...document.querySelectorAll("[data-chapter]")];
  const pages=[...document.querySelectorAll(".guide-page")];
  const figures={measurement:measurementLab,...modelLabs,...inferenceLabs,...resultLabs};
  const pad=n=>String(n).padStart(2,"0");
  const shell=$(".learn"), toc=$("#chapters"), mobile=$("#show-outline");
  const turn=$("#lesson-next"), back=$("#lesson-back");
  const myFit=$("#my-fit"), guideTitle=document.title;
  const aliases={
    "my-data":"start",errors:"start",csv:"start",goal:"start",capabilities:"start","scatter-intro":"start",
    physical:"population","true-inputs":"population",priors:"estimation","sensitivity-test":"estimation",
    "search-fit":"integrate",computing:"integrate",accuracy:"integrate",precision:"read-fit",ranges:"read-fit",
    validation:"check",residuals:"check","compare-models":"check"
  };
  let current;

  chapters.forEach((chapter,i)=>{
    const group=document.createElement("div");
    group.className="chapter";
    group.innerHTML=`<h2><span>${pad(i+1)}</span>${chapter.dataset.chapter}</h2>
      <div class="chapter-links">${[...chapter.children].map(item=>`<a href="#${item.id}">${item.dataset.short}</a>`).join("")}</div>`;
    toc.append(group);
  });
  function outline(open) {
    mobile.setAttribute("aria-expanded",open);
    $("#lesson-list").classList.toggle("expanded",open);
  }
  mobile.onclick=()=>{
    const open=mobile.getAttribute("aria-expanded")!=="true";
    outline(open);
    if(open) $("#chapters a[aria-current]").focus({preventScroll:true});
  };
  $("#show-fit").onclick=()=>myFit.showModal();
  turn.addEventListener("click",e=>{
    if(turn.hash!=="#run-fit"||e.ctrlKey||e.metaKey||e.shiftKey||e.altKey)return;
    e.preventDefault();
    myFit.showModal();
  });
  myFit.querySelector("[data-close]").onclick=()=>myFit.close();
  // A close event can arrive after the dialog has already reopened.
  myFit.addEventListener("close",()=>{if(!myFit.open)guideFit.editor(null);});
  myFit.addEventListener("click",e=>{
    const link=e.target.closest("a[href^='#']");
    if(!link||e.ctrlKey||e.metaKey||e.shiftKey||e.altKey)return;
    e.preventDefault();
    guideFit.editor(document.getElementById(link.hash.slice(1)));
  });
  shell.addEventListener("keydown",e=>{
    if(e.key==="Escape"&&mobile.getAttribute("aria-expanded")==="true") {
      outline(false);
      mobile.focus();
    }
  });
  $("#lesson-list").addEventListener("click",e=>{if(e.target.closest("a"))outline(false);});
  shell.addEventListener("click", e=>{
    if(!e.target.closest("#lesson-list, #show-outline")) outline(false);
  });

  // Keep working examples visible. Open the full library source on demand.
  function inlineSource(page) {
    const more=page.querySelector(".deeper");
    if(page.id!=="start") {
      addTopicExample(page);
      more.querySelector(".further").before(page.querySelector(".topic-example"));
    }
    for(const box of page.querySelectorAll(".snippet:not(:has(.snippet-bar))")){
      const bar=document.createElement("div");
      bar.className="snippet-bar";
      bar.innerHTML='<span>Python</span><button type="button" class="copy-snippet"><span>Copy code</span></button>';
      box.prepend(bar);
      const button=bar.querySelector("button");
      button.onclick=()=>copySnippet(button);
    }
    // Give each figure a direct route to its matching example, even on narrow screens.
    const example=page.querySelector(".topic-example, .reproduce");
    if (example && !page.querySelector(".data-jump")) {
      const jump=document.createElement("button");
      jump.className="data-jump";
      jump.type="button";
      jump.textContent="View Python example ↓";
      jump.onclick=()=>{
        example.tabIndex=-1;
        example.focus({preventScroll:true});
        example.scrollIntoView({block:"start"});
      };
      page.querySelector(".chart-side").append(jump);
    }
    const snippets=$("#"+page.dataset.trace+" .implementation").cloneNode(true);
    for(const button of snippets.querySelectorAll(".copy-snippet")){
      button.addEventListener("click",()=>copySnippet(button));
    }
    more.append(snippets);
    // The long first lesson has two supplementary experiments. Keep them
    // below the CSV and code so readers can reproduce the plot immediately.
    if(page.id==="start") {
      const explanation=page.querySelector(".explain");
      const replay=page.querySelector(".reproduce");
      const supplements=document.createElement("div");
      supplements.className="supplements";
      supplements.append(...page.querySelectorAll("[data-outliers], [data-limits]"));
      more.before(explanation,replay,supplements);
      more.querySelector("h2").textContent="Implementation and source";
    }
  }
  function go(focus) {
    const hash=location.hash.slice(1);
    if(document.getElementById(hash)?.matches(".stages > section")) {
      if(current) {
        const link=$(".flow .guide-back");
        link.href="#"+current.id;
        link.textContent="← Back to "+current.dataset.short;
      }
      document.title="Code walkthrough · AstraFit";
      return;
    }
    const target=Object.hasOwn(aliases,hash)?aliases[hash]:hash;
    const page=pages.find(p=>p.id===target)||pages[0];
    if (current && current!==page) current.hidden=true;
    current=page;
    shell.hidden=false;
    page.hidden=false;
    const chapter=page.parentElement;
    const ix=chapters.indexOf(chapter), position=pages.indexOf(page);
    document.title=page.dataset.short+" · "+guideTitle;
    [...toc.children].forEach((group,i)=>{
      group.classList.toggle("active",ix===i);
      for(const link of group.querySelectorAll("a")) {
        if (link.hash==="#"+page.id) link.setAttribute("aria-current","step");
        else link.removeAttribute("aria-current");
      }
    });
    $("#guide-position").innerHTML=`<span>${chapter.dataset.chapter}</span><b>${position+1} of ${pages.length}</b>`;
    back.hidden=position===0;
    if(position>0) {
      back.href="#"+pages[position-1].id;
      back.textContent="← "+pages[position-1].dataset.short;
    }
    const next=pages[position+1];
    turn.href=next?"#"+next.id:"#run-fit";
    turn.textContent=next ? next.dataset.short+" →" : "Review my fit →";
    const host=page.querySelector("[data-lab]");
    if(!host.childElementCount) {
      figures[host.dataset.lab](host);
      inlineSource(page);
    }
    outline(false);
    if(hash==="csv"||hash==="my-data"){
      page.querySelector(".reproduce").focus();
      page.querySelector(".reproduce").scrollIntoView();
    } else {
      if(focus) page.querySelector("h1").focus({preventScroll:true});
      window.scrollTo(0,0);
    }
    if(hash==="run-fit") {
      history.replaceState(null,"","#start");
      if(!myFit.open)myFit.showModal();
    } else if (hash!==target) {
      history.replaceState(null,"","#"+target);
    }
  }
  window.addEventListener("hashchange",()=>go(true));
  window.addEventListener("guide-reset",()=>go(false));
  go(false);
})();
