"use strict";

// Loaded as ordinary scripts so searches also work when opened from disk.
function searchDocs(sections, query) {
  const normalize = s => s.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
  const phrase = normalize(query);
  if (!phrase) return [];
  const words = [...new Set(phrase.split(" "))];
  const hits = [];
  for (const section of sections) {
    const title = normalize(section.title);
    const page = normalize(section.page);
    const text = normalize(section.text);
    const tokens = (title + " " + page + " " + text).split(" ");
    if (!words.every(w => tokens.some(token => token.startsWith(w)))) continue;
    let score = title === phrase ? 120 : title.includes(phrase) ? 80 : 0;
    if (text.includes(phrase)) {
      score += 34 + Math.min(8, text.split(phrase).length - 2);
      if (text.startsWith(phrase)) score += 22;
    }
    if (section.title === section.page && !title.includes(phrase)) score -= 10;
    if (page === "api reference" && /[._(]/.test(query)) score += 8;
    if (section.text.toLowerCase().includes(query.trim().toLowerCase())) score += 16;
    for (const w of words) {
      if (title.split(" ").some(t => t.startsWith(w))) score += 12;
      if (page.split(" ").includes(w)) score += 5;
      if (tokens.includes(w)) score += 3;
    }
    hits.push({section, score});
  }
  return hits.sort((a, b) => b.score - a.score).map(hit => hit.section);
}

async function copySnippet(button) {
  const code = button.closest(".snippet").querySelector("pre code");
  const label = button.querySelector("span");
  let copied = false;
  try {
    await navigator.clipboard.writeText(code.textContent);
    copied = true;
  } catch {
    // File previews or browsers without clipboard permission can still select text.
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(code);
    selection.removeAllRanges();
    selection.addRange(range);
    try { copied = document.execCommand("copy"); } catch { /* Leave the selection intact. */ }
    if (copied) selection.removeAllRanges();
  }
  label.textContent = copied ? "Copied!" : "Selected — press " + (/Mac/.test(navigator.platform) ? "⌘C" : "Ctrl+C");
  clearTimeout(button.feedback);
  button.feedback = setTimeout(() => { label.textContent = "Copy code"; }, copied ? 1700 : 4500);
}

function setupDocs(sections) {
  const one = selector => document.querySelector(selector);
  // Search entries are relative to the site root, including on nested pages.
  const root = new URL(".", one('script[src$="search-index.js"]').src);
  const publicSite = ["https:", "http:"].includes(location.protocol);
  function destination(path) {
    if (publicSite) {
      path = path.replace(/^index\.html#top$/, "./").replace(/^index\.html#/, "./#")
                 .replace(/^for-agents\/index\.html/, "for-agents/");
    }
    return new URL(path, root);
  }
  if (publicSite) {
    for (const a of document.querySelectorAll('a[href$="index.html#top"], a[href$="for-agents/index.html"]')) {
      a.href = destination(a.getAttribute("href").replace(/^\.\.\//, ""));
    }
  }
  const dialog = one("#search-dialog");
  const input = one("#search-text");
  const results = one("#search-results");
  const status = one("#search-status");
  let active = -1;

  const menu = one(".site-menu");
  const closeMenu = () => menu.setAttribute("aria-expanded", "false");
  menu.addEventListener("click", () => {
    const open = menu.getAttribute("aria-expanded") === "true";
    menu.setAttribute("aria-expanded", String(!open));
    if (!open) one("#sections a").focus({preventScroll: true});
  });
  document.addEventListener("click", event => {
    if (!menu.contains(event.target)) closeMenu();
  });
  document.addEventListener("focusin", event => {
    if (!event.target.closest("nav")) closeMenu();
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && menu.getAttribute("aria-expanded") === "true") {
      closeMenu();
      menu.focus();
    }
  });

  for (const btn of document.querySelectorAll(".copy-snippet")) {
    btn.addEventListener("click", () => copySnippet(btn));
  }
  // Open a folded topic even when the result links directly into another page.
  function revealTopic() {
    const topic = document.getElementById(location.hash.slice(1));
    if (topic?.matches("details")) {
      topic.open = true;
      topic.scrollIntoView({block: "start"});
    }
  }
  window.addEventListener("hashchange", revealTopic);
  // The guide's introductory link opens its inline video. A repeated click
  // after closing the same fragment should also reopen it.
  const walkthrough = one("#walkthrough");
  const watch = one('article a[href="#walkthrough"]');
  if (walkthrough && watch) {
    walkthrough.classList.add("inline-player");
    watch.addEventListener("click", () => { walkthrough.open = true; });
    walkthrough.addEventListener("toggle", () => {
      if (!walkthrough.open) {
        walkthrough.querySelector("video").pause();
        watch.focus({preventScroll: true});
      }
    });
  }
  revealTopic();

  function setActive(index) {
    const links = results.children;
    if (active >= 0 && links[active]) links[active].setAttribute("aria-selected", "false");
    if (!links.length) {
      active = -1;
      input.removeAttribute("aria-activedescendant");
      return;
    }
    active = (index + links.length) % links.length;
    const next = links[active];
    next.setAttribute("aria-selected", "true");
    input.setAttribute("aria-activedescendant", next.id);
    next.scrollIntoView({block: "nearest"});
  }

  function render() {
    const q = input.value.trim();
    const terms = q.toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
    const matches = q ? searchDocs(sections, q) : sections.filter(s =>
      ["install", "build-equation", "load-data", "fitting", "results", "rate-models", "measurements"].includes(s.url.split("#")[1]));
    // Build the pattern only from letters and digits, keeping API names together.
    const phrase = terms.join("[\\s._-]+");
    const parts = [...terms].sort((a,b) => b.length-a.length).join("|");
    const pattern = terms.length ? new RegExp("(?<![\\p{L}\\p{N}])(" + phrase + "|" + parts + ")", "giu") : null;
    function highlight(node, text) {
      if (!pattern) { node.textContent = text; return; }
      text.split(pattern).forEach((part, i) => {
        if (i % 2) {
          const mark = document.createElement("mark");
          mark.textContent = part;
          node.append(mark);
        } else node.append(part);
      });
    }
    results.replaceChildren();
    results.scrollTop = 0;
    status.textContent = !q ? "Quick links" : !matches.length ? "No results. Try a term like “bounds” or “from_arrays”." :
      matches.length + (matches.length === 1 ? " matching section" : " matching sections");
    for (const [i, s] of matches.entries()) {
      const link = document.createElement("a");
      link.href = destination(s.url);
      link.id = "doc-match-" + i;
      link.setAttribute("role", "option");
      link.setAttribute("aria-selected", "false");
      link.tabIndex = -1;
      const name = document.createElement("strong");
      const page = document.createElement("small");
      page.textContent = s.page;
      highlight(name, s.title);
      link.append(page, name);
      if (q && s.text) {
        const snippet = document.createElement("span");
        const exact = s.text.toLowerCase().indexOf(q.toLowerCase());
        const pos = exact >= 0 ? exact : Math.max(0, s.text.search(pattern));
        let start = Math.max(0, pos - 48);
        if (start) start = s.text.lastIndexOf(" ", start) + 1;
        const end = start + 155;
        highlight(snippet, (start ? "…" : "") + s.text.slice(start, end) + (end < s.text.length ? "…" : ""));
        link.append(snippet);
      }
      // A local anchor keeps the user's equation and current fit settings intact.
      if (link.hash && link.pathname === location.pathname) {
        link.href = link.hash;
      }
      link.addEventListener("click", () => {
        dialog.close();
        if (link.hash === location.hash && link.pathname === location.pathname) revealTopic();
      });
      results.append(link);
    }
    setActive(0);
  }
  function openSearch() {
    if (!dialog.open) dialog.showModal();
    input.focus();
    input.select();
    render();
  }
  one(".search-open").addEventListener("click", openSearch);
  one(".search-close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", e => {
    if (e.target === dialog && !dialog.matches(":hover")) dialog.close();
  });
  document.addEventListener("keydown", e => {
    if (e.defaultPrevented || e.isComposing || e.altKey) return;
    if (document.querySelector("dialog[open]:not(#search-dialog)")) return;
    const editing = e.target.matches?.("input, select, textarea, [contenteditable]");
    if ((e.key === "/" && !editing && !e.metaKey && !e.ctrlKey) ||
        (e.key.toLowerCase() === "k" && (e.metaKey || e.ctrlKey))) {
      e.preventDefault();
      openSearch();
    }
  });
  input.addEventListener("input", render);
  input.addEventListener("keydown", e => {
    if (e.isComposing) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      setActive(active + (e.key === "ArrowDown" ? 1 : -1));
    } else if (e.key === "Enter" && active >= 0) {
      e.preventDefault();
      results.children[active].click();
    } else if (e.key === "Escape") {
      e.preventDefault();
      dialog.close();
    }
  });
}

// Keep both lists available at narrow widths without hiding the chapter.
function setupReading() {
  const book = document.querySelector(".docs .book details");
  if (!book) return;
  const outline = document.querySelector(".docs .outline details");
  const narrow = matchMedia("(max-width: 760px)");
  const compact = matchMedia("(max-width: 1100px)");
  function adapt() {
    book.open = !narrow.matches || location.hash === "#more-guides";
    outline.open = !compact.matches;
  }
  adapt();
  narrow.addEventListener("change", adapt);
  compact.addEventListener("change", adapt);
  for (const list of [book, outline]) {
    list.addEventListener("toggle", () => {
      if (narrow.matches && list.open) (list === book ? outline : book).open = false;
    });
    list.addEventListener("click", event => {
      if (event.target.closest("a") && (narrow.matches || (list === outline && compact.matches))) {
        list.open = false;
      }
    });
  }
  const links = [...outline.querySelectorAll("a")];
  const headings = links.map(a => document.getElementById(decodeURIComponent(a.hash.slice(1))));
  let current = -1;
  function update() {
    const position = headings.findLastIndex(h => h && h.getBoundingClientRect().top <= 80);
    if (position === current) return;
    links[current]?.removeAttribute("aria-current");
    current = position;
    const link = links[current];
    if (!link) return;
    link.setAttribute("aria-current", "location");
    if (!compact.matches && outline.open) {
      const box = outline.parentElement;
      const rect = box.getBoundingClientRect(), active = link.getBoundingClientRect();
      if (active.bottom > rect.bottom) box.scrollTop += active.bottom - rect.bottom;
      if (active.top < rect.top) box.scrollTop += active.top - rect.top;
    }
  }
  const chapter = book.querySelector('[aria-current="page"]');
  if (chapter && book.open) {
    const box = book.parentElement;
    if (chapter.offsetTop > box.clientHeight - 60) box.scrollTop = chapter.offsetTop - box.clientHeight / 2;
  }
  update();
  window.addEventListener("scroll", update, {passive: true});
  window.addEventListener("hashchange", () => {
    if (location.hash === "#more-guides") book.open = true;
    update();
  });
}

if (typeof document !== "undefined") {
  setupDocs(astraSections);
  setupReading();
}
if (typeof module !== "undefined") module.exports = {searchDocs, copySnippet};
