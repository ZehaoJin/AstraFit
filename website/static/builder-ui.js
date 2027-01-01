// The same controls and generator serve the full editor and the guide's code preview.
(() => {
  "use strict";
  const byId = id => document.getElementById(id);
  const sections = [...document.querySelectorAll("#editor > section")];
  const inGuide = () => document.body.classList.contains("guide-preview");
  // Allow the expression to wrap on a narrow screen, but keep a single Python expression.
  const equation = byId("equation");
  equation.addEventListener("input", () => {
    if (!equation.value.includes("\n")) return;
    const {selectionStart, selectionEnd} = equation;
    equation.value = equation.value.replaceAll("\n", " ");
    equation.setSelectionRange(selectionStart, selectionEnd);
  }, true);
  const isChecked = id => byId(id).checked;
  const selected = id => byId(id).selectedOptions[0]?.textContent;
  const summaries = {
    "physical-support": () => {
      const enabled = ["useLimits", "useGaps", "useDomain"].filter(isChecked);
      return enabled.map(id => byId(id).parentNode.textContent.trim()).join(" · ") || "No limits";
    },
    "fit-options": () => [
      selected("estimator"), selected("integration").split(" ·")[0],
      byId("device").value === "cuda" ? "GPU" : "CPU"
    ].join(" · "),
    "scatter-options": () => byId("fixedScatter").value.trim()
      ? "Fixed" : byId("estimator").value === "ml" ? "Estimated" : selected("scatterPrior").replace(" (default)", ""),
    intervals: () => selected("uncertainty"),
    "script-outputs": () => {
      const count = byId("script-outputs").querySelectorAll(".checks label:not([hidden]) input:checked").length;
      return count + (count === 1 ? " output" : " outputs");
    }
  };

  for (const [index, section] of sections.entries()) {
    const heading = section.querySelector("h2");
    const number = document.createElement("span");
    number.className = "step";
    number.setAttribute("aria-hidden", "true");
    number.textContent = String(index + 1).padStart(2, "0");
    heading.prepend(number);
    if (!summaries[section.id]) continue;

    const toggle = document.createElement("button");
    const panel = document.createElement("div");
    const state = document.createElement("small");
    panel.id = section.id + "-controls";
    panel.className = "controls";
    const row = heading.closest(".between");
    if (row) {
      // Keep reference links inside the expanded panel.
      row.replaceWith(heading);
      panel.append(...row.children);
    }
    panel.append(...[...section.children].filter(node => node !== heading));
    section.append(panel);
    section.classList.add("fold");
    toggle.type = "button";
    toggle.setAttribute("aria-controls", panel.id);
    toggle.append(...heading.childNodes, state);
    heading.append(toggle);
    const expand = open => {
      panel.hidden = !open;
      toggle.setAttribute("aria-expanded", String(open));
    };
    toggle.addEventListener("click", () => expand(panel.hidden));
    expand(Boolean(panel.querySelector("details[open]")));
  }

  const workspace = document.querySelector(".workspace");
  const switcher = document.querySelector(".view-switch");
  function setView(showCode, scroll = true) {
    document.body.classList.toggle("show-code", showCode);
    byId("edit-view").setAttribute("aria-pressed", String(!showCode));
    byId("code-view").setAttribute("aria-pressed", String(showCode));
    if (scroll && workspace.getBoundingClientRect().top < switcher.offsetHeight) {
      workspace.scrollIntoView({block: "start"});
    }
  }
  byId("edit-view").onclick = () => setView(false);
  byId("code-view").onclick = () => setView(true);
  byId("copy-header").onclick = () => copy("copy-header", byId("csvHeader").textContent);
  byId("template").addEventListener("change", () => setView(false, false));
  byId("reset").addEventListener("click", () => setView(false, false));

  function reveal(target) {
    if (!target || inGuide()) return;
    setView(Boolean(target.closest("#output")), false);
    const fold = target.closest(".fold");
    const toggle = fold?.querySelector("button[aria-expanded=false]");
    if (toggle) toggle.click();
    if (target.matches("details")) target.open = true;
    target.scrollIntoView({block: "start"});
  }
  function followHash() {
    if (location.hash.startsWith("#guided?")) setView(false, false);
    reveal(byId(location.hash.slice(1)));
  }
  addEventListener("hashchange", followHash);
  // Clicking the current search result again does not fire hashchange.
  document.addEventListener("click", event => {
    const link = event.target.closest('a[href^="#"]');
    if (link && link.hash && link.hash === location.hash) followHash();
  });
  followHash();

  function feedback() {
    for (const [id, format] of Object.entries(summaries)) {
      byId(id).querySelector("h2 small").textContent = format();
    }
    const blocked = byId("copy").disabled;
    byId("code-view").textContent = blocked ? "Review settings" : "Python code";
    byId("code-view").classList.toggle("blocked", blocked);
  }
  // The generator replaces the script on every successful or rejected edit.
  new MutationObserver(feedback).observe(byId("python"), {childList: true});
  feedback();
  byId("freePowers").addEventListener("click", () => {
    if (byId("coefficient-options").open) reveal(byId("coefficient-options"));
  });
})();
