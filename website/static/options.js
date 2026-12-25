"use strict";

(() => {
  const one = selector => document.querySelector(selector);
  const all = selector => [...document.querySelectorAll(selector)];
  const input = one("#find-option");
  const select = one("#select-stage");
  const filters = all("[data-filter]");
  const types = all("[data-type]");
  const sections = all("[data-kind]");
  const normalize = text => text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
  const entries = all(".entry").map(el => {
    // Search the documented API and signatures, excluding incidental matches in source code.
    const terms = [...el.querySelectorAll(":scope > summary > *, .entry-body > p, .signature, .example-line")];
    return {el, stage:el.dataset.stage, kind:el.parentElement.dataset.kind,
            text:normalize(terms.map(x => x.textContent).join(" "))};
  });
  let type = "all", stage = "all";
  for (const link of filters) select.add(new Option(link.firstChild.textContent, link.dataset.filter));

  function filter() {
    const terms = normalize(input.value).split(" ");
    const counts = {all:0};
    let visible = 0;
    for (const item of entries) {
      const match = (type === "all" || type === item.kind) && terms.every(word => item.text.includes(word));
      if (match) {
        counts.all++;
        counts[item.stage] = (counts[item.stage] || 0) + 1;
      }
      item.el.hidden = !(match && (stage === "all" || stage === item.stage));
      if (!item.el.hidden) visible++;
    }
    for (const link of filters) {
      link.querySelector("span").textContent = counts[link.dataset.filter] || 0;
      if (link.dataset.filter === stage) link.setAttribute("aria-current", "true");
      else link.removeAttribute("aria-current");
    }
    select.value = stage;
    for (const b of types) b.setAttribute("aria-pressed", b.dataset.type === type);
    for (const section of sections) section.hidden = !section.querySelector(".entry:not([hidden])");
    one("#match-count").textContent = visible + (visible === 1 ? " entry" : " entries");
    one("#no-entries").hidden = visible !== 0;
  }

  function stageSelection(value) {
    stage = value;
    history.replaceState(null, "", "#stage-" + stage);
    filter();
    if (one(".catalog-layout").getBoundingClientRect().top < 0) {
      one(".catalog-layout").scrollIntoView({block:"start"});
    }
  }
  for (const link of filters) link.addEventListener("click", e => {
    if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    stageSelection(link.dataset.filter);
  });
  select.onchange = () => stageSelection(select.value);
  input.oninput = () => {
    if (!location.hash.startsWith("#stage-")) history.replaceState(null, "", "#stage-" + stage);
    filter();
    if (one(".catalog-layout").getBoundingClientRect().top < 0) one(".catalog-layout").scrollIntoView();
  };
  for (const button of types) button.onclick = () => {
    type = button.dataset.type;
    stageSelection(stage);
  };
  one("#clear-filter").onclick = () => {
    type = "all";
    input.value = "";
    stageSelection("all");
    input.focus();
  };

  function reveal() {
    const target = document.getElementById(location.hash.slice(1));
    input.value = "";
    type = "all";
    stage = target?.dataset.filter || "all";
    filter();
    if (target?.classList.contains("entry")) {
      target.open = true;
      target.scrollIntoView({block:"start"});
    } else {
      window.scrollTo(0, 0);
    }
  }
  window.addEventListener("hashchange", reveal);
  reveal();
  if (location.hash) window.addEventListener("load", () => requestAnimationFrame(reveal), {once:true});
})();
