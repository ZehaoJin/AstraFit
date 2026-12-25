"use strict";

// This page replays recorded Python output. No browser-side fitting or file reads.
(() => {
  const $ = selector => document.querySelector(selector);
  const all = selector => [...document.querySelectorAll(selector)];
  const {rows, mass, trace, errors, checks, comparison} = fitExample;
  const warningBox = $("#recorded-warnings");
  warningBox.hidden = !fitExample.warnings.length;
  warningBox.textContent = fitExample.warnings.join(" ");
  const panels = all(".stages > section");
  const nodes = all(".map .node");
  const columns = ["a", "b", "c", "d", "Scatter"];
  const mobile = matchMedia("(max-width: 850px)");
  const rowInput = $("#observation");
  const rowCount = rows.y.length;
  const slider = $("#iteration");
  const last = trace.length - 1;
  const outside = x => x < 0 || x > 1;
  const xDomain = [-.26, 1.1];
  let current = 0, row = rowInput.valueAsNumber - 1, method = 0;

  const fmt = (x, digits = 3) => x.toFixed(digits).replace("-", "−");
  const cells = items => items.map(([name, value, bar]) =>
    `<div><span>${name}</span><strong>${value}</strong>${bar ? `<small>${bar}</small>` : ""}</div>`
  ).join("");
  const tableRow = (name, values) =>
    `<tr><th scope="row">${name}</th>${values.map(v => `<td>${v}</td>`).join("")}</tr>`;

  $("#estimates").innerHTML = columns.map((name, i) =>
    tableRow(name, [fmt([1.5, 1, .8, 1.6, .12][i]), fmt(trace[last][i + 1], 5), fmt(errors[i], 5)])
  ).join("");
  $("#scores").innerHTML = comparison.map(({id, cv_rmse, cv_nll, bic}) =>
    tableRow(id === "exponential" ? "Exponential" : "Quadratic", [fmt(cv_rmse), fmt(cv_nll), fmt(bic)])
  ).join("");

  // Recalculate coordinates on resize so chart labels keep their size on small screens.
  function axes(svg, [min, max], ymax, xticks, yticks, formatY = String, ymin = 0) {
    const width = svg.clientWidth, height = svg.clientHeight;
    const left = 38, right = width - 15, bottom = height - 25, top = 13;
    const x = v => left + (v - min) * (right - left) / (max - min);
    const y = v => bottom - (v - ymin) * (bottom - top) / (ymax - ymin);
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.innerHTML = yticks.map(v => `<path class="gridline" d="M${left} ${y(v)}H${right}"/>
      <text x="${left - 8}" y="${y(v)+4}" text-anchor="end">${formatY(v)}</text>`).join("") +
      xticks.map(v => `<text text-anchor="middle" x="${x(v)}" y="${bottom+18}">${String(v).replace("-", "−")}</text>`).join("");
    return {x, y, left, right, top, bottom};
  }

  function scatter() {
    const svg = $("#scatter");
    const {x, y, left, right, top, bottom} = axes(svg, xDomain, 4,
      [-.2, 0, .2, .4, .6, .8, 1], [0, 1, 2, 3, 4]);
    const cx = x(rows.x_3[row]), cy = y(rows.y[row]);
    const points = rows.x_3.map((value, i) =>
      `<circle class="${outside(value) ? "out-of-range" : "sample"}" cx="${x(value)}" cy="${y(rows.y[i])}" r="3.4" data-row="${i}">
        <title>Row ${i+1} · x₃ ${fmt(value)} · y ${fmt(rows.y[i])}</title></circle>`);
    svg.insertAdjacentHTML("beforeend", `<rect class="exclude" x="${left}" y="${top}" width="${x(0)-left}" height="${bottom-top}"/>
      <rect class="exclude" x="${x(1)}" y="${top}" width="${right-x(1)}" height="${bottom-top}"/>
      <path class="boundary" d="M${x(0)} ${top}V${bottom}M${x(1)} ${top}V${bottom}"/>
      ${points.join("")}
      <g class="marker"><path d="M${left} ${cy}H${right}M${cx} ${top}V${bottom}"/>
        <circle cx="${cx}" cy="${cy}" r="6"/></g>`);
    svg.onclick = event => {
      if (event.target.dataset.row != null) return selectRow(+event.target.dataset.row);
      const box = svg.getBoundingClientRect();
      let best = 15, found = row;
      rows.x_3.forEach((value, i) => {
        const dist = Math.hypot(x(value) - event.clientX + box.left, y(rows.y[i]) - event.clientY + box.top);
        if (dist < best) { best = dist; found = i; }
      });
      if (found !== row) selectRow(found);
    };
  }

  function distribution() {
    const svg = $("#distribution");
    const bins = mass[row];
    const peak = Math.ceil(Math.max(...bins) * 20) / 20;
    const {x, y, top, bottom} = axes(svg, xDomain, peak,
      [-.2, 0, .2, .4, .6, .8, 1], [0, peak/2, peak], v => +(v*100).toFixed(1) + "%");
    const bars = bins.map((p, i) => `<rect class="bin" x="${x(i/bins.length)}" y="${y(p)}"
      width="${x(1/bins.length)-x(0)-.5}" height="${bottom-y(p)}">
      <title>${fmt(i/bins.length,2)}–${fmt((i+1)/bins.length,2)} · ${fmt(p*100,2)}%</title></rect>`).join("");
    svg.insertAdjacentHTML("beforeend", bars +
      `<path class="mean" d="M${x(rows.latent3[row])} ${top}V${bottom}"/>
       <path class="reading" d="M${x(rows.x_3[row])} ${top}V${bottom}"/>`);
    svg.setAttribute("aria-label", $("#latent-description").textContent);
  }

  function replay() {
    const i = slider.valueAsNumber;
    const svg = $("#path");
    const {x, y, bottom} = axes(svg, [0, last], 322, [0, 5, 10, 15, last],
      [300, 305, 310, 315, 320], String, 300);
    const points = trace.map(([loss], j) => `${x(j)},${y(loss)}`);
    svg.insertAdjacentHTML("beforeend", `<polyline class="trail" points="${points.join(" ")}"/>
      <polyline class="past" points="${points.slice(0,i+1).join(" ")}"/>
      <g class="marker"><path d="M${x(i)} ${y(trace[i][0])}V${bottom}"/>
      <circle cx="${x(i)}" cy="${y(trace[i][0])}" r="6"/></g>`);
    $("#parameters").innerHTML = cells(columns.map((c, j) => [c, fmt(trace[i][j+1], 4)]));
    $("#objective").textContent = fmt(trace[i][0], 6);
    $("#iteration-label").textContent = i === 0 ? "Prefit" : `Iteration ${i} / ${last}`;
    slider.setAttribute("aria-valuetext", `${$("#iteration-label").textContent}, scatter ${fmt(trace[i][5], 5)}`);
  }

  function forecast() {
    const svg = $("#forecast"), width = svg.clientWidth;
    const measured = rows.measured_mean[row], sd = rows.measured_sd[row];
    const items = [["True mean", rows.true_mean[row]], ["Measured mean", measured], ["Observed y", rows.y[row]]];
    const low = Math.min(measured - sd, rows.y[row]), high = Math.max(measured + sd, rows.y[row]);
    const x = v => 13 + (v-low) * (width-26) / (high-low);
    svg.setAttribute("viewBox", `0 0 ${width} 180`);
    svg.setAttribute("aria-label", $("#prediction").textContent);
    svg.innerHTML = items.map(([name, value], i) => {
      const y = 38 + i * 57;
      return `<text x="0" y="${y-20}">${name}</text>
        <text text-anchor="end" x="${width-1}" y="${y-20}">${fmt(value, 5)}</text>
        <path class="gridline" d="M0 ${y}H${width}"/>
        ${i === 1 ? `<path class="interval" d="M${x(measured-sd)} ${y}H${x(measured+sd)}"/>` : ""}
        <circle class="${["signal", "sample", "actual"][i]}" cx="${x(value)}" cy="${y}" r="5"/>`;
    }).join("") + `<text x="0" y="178">${fmt(low)}</text><text x="${width}" y="178" text-anchor="end">${fmt(high)}</text>`;
  }

  function draw() {
    if ($(".flow").hidden) return;
    const plot = {measurements:scatter, predictors:distribution, optimizer:replay, predict:forecast};
    plot[panels[current].id]?.();
  }

  function methodDescription() {
    const check = checks[method];
    const description = method ? "The default tangent approximates the curve locally." :
      "The guide uses quadrature to evaluate the original curve.";
    const prediction = (method ? rows.tangent : rows.measured_mean)[row];
    $("#method-result").textContent = `${description} At ${check.grid} points, the refit gives scatter ${fmt(check.scatter,5)} and an expected reading of ${fmt(prediction,5)} for row ${row+1}. Checking against direct integration at 1,024 points changes measured means by at most ${fmt(check.maxChange,6)} across all rows.`;
  }

  function selectRow(index) {
    row = index;
    rowInput.value = row + 1;
    $("#row-back").disabled = row === 0;
    $("#row-forward").disabled = row === rowCount - 1;
    all(".row-id").forEach(label => label.textContent = `Row ${row+1}`);
    const val = (name, n = 3) => fmt(rows[name][row], n);
    $("#observed-values").innerHTML = cells([
      ["x₁", rows.x_1[row], "Exact"], ["x₂", val("x_2"), "±" + val("x_2_std")],
      ["x₃", val("x_3"), "−" + val("x_3_std_minus") + " / +" + val("x_3_std_plus")],
      ["y", val("y"), "−0.10 / +0.05"]
    ]);
    $("#latent-description").textContent = `For row ${row+1}, measured x₃ is ${val("x_3",5)}. The estimated true x₃ has mean ${val("latent3",5)} and SD ${val("sd3",5)}. The mean for x₂ shifts from ${val("x_2",5)} to ${val("latent2",5)}.`;
    $("#densities").innerHTML = cells([["Predictors", fmt(rows.joint[row]-rows.conditional[row], 4)]]) +
      "<span>+</span>" + cells([["Conditional", val("conditional", 4)]]) +
      "<span>=</span>" + cells([["Joint", val("joint", 4)]]);
    $("#prediction").textContent = `Row ${row+1} has a predicted true mean of ${val("true_mean",5)}. Its expected reading is ${val("measured_mean",5)}, with SD ${val("measured_sd",5)}. The observed value is ${val("y",5)}.`;
    $("#fold").textContent = `Row ${row+1} belongs to fold ${rows.fold[row] + 1} of 3. With this row held out, the exponential predicts ${val("heldOut",4)} and the quadratic predicts ${val("quadratic",4)}. The instrument read ${val("y",4)}.`;
    methodDescription();
    draw();
  }

  rowInput.addEventListener("change", () => selectRow(rowInput.validity.valid && rowInput.value ? rowInput.valueAsNumber - 1 : row));
  rowInput.addEventListener("keydown", event => {
    if (event.key === "Enter") rowInput.blur();
  });
  $("#row-back").onclick = () => selectRow(row-1);
  $("#row-forward").onclick = () => selectRow(row+1);
  $("#outside").onclick = () => {
    const next = rows.x_3.findIndex((x, i) => outside(x) && i > row);
    selectRow(next === -1 ? rows.x_3.findIndex(outside) : next);
  };
  slider.max = last;
  slider.value = last;
  slider.oninput = replay;
  all(".switch button").forEach(button => {
    button.onclick = () => {
      for (const item of button.parentElement.children) item.setAttribute("aria-pressed", item === button);
      if (button.dataset.interval) {
        for (const id of ["posterior", "bootstrap"]) $("#" + id).hidden = button.dataset.interval !== id;
      } else {
        method = +button.dataset.method;
        methodDescription();
      }
    };
  });
  $("#bootstrap").hidden = true;

  function showStep(scroll) {
    const index = nodes.findIndex(a => a.hash === location.hash);
    $(".flow").hidden = index < 0;
    $(".learn").hidden = index >= 0;
    if (index < 0) return;
    current = index;
    panels.forEach((panel, i) => panel.hidden = i !== current);
    nodes.forEach((a, i) => {
      if (i === current) a.setAttribute("aria-current", "step");
      else a.removeAttribute("aria-current");
    });
    $("#previous").disabled = !current;
    $("#next").firstChild.textContent = current === panels.length-1 ? "Restart " : "Next ";
    $("#progress").textContent = `Step ${current+1} of ${panels.length}`;
    $(".row-control").classList.toggle("inactive", !panels[current].querySelector(".row-id, #scatter, #densities, #fold"));
    draw();
    if (scroll) {
      const target = mobile.matches ? $(".stages") : $(".flow-layout");
      if (mobile.matches || target.getBoundingClientRect().top < 0) target.scrollIntoView({block:"start"});
    }
  }
  function go(i) {
    const hash = nodes[i].hash;
    if (location.hash !== hash) history.pushState(null, "", hash);
    showStep(true);
  }
  nodes.forEach((a, i) => a.addEventListener("click", event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    go(i);
    if (mobile.matches) $("#show-map").focus({preventScroll:true});
  }));
  $("#previous").onclick = () => go(current - 1);
  $("#next").onclick = () => go((current+1) % panels.length);
  $("#show-map").onclick = () => {
    $(".map").scrollIntoView({block:"start"});
    nodes[current].focus({preventScroll:true});
  };
  function positionControls() {
    const controls = $(".row-control");
    if (mobile.matches) $(".step-bar").after(controls);
    else $(".flow .intro").append(controls);
    showStep(false);
  }
  window.addEventListener("hashchange", () => showStep(true));
  mobile.addEventListener("change", positionControls);
  new ResizeObserver(draw).observe($(".stages"));
  positionControls();
  selectRow(row);
  if (!$(".flow").hidden) requestAnimationFrame(() => {
    if (mobile.matches) showStep(true);
    else window.scrollTo(0, 0);
  });
})();
