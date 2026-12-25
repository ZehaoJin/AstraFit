"use strict";

// A separate six-source example with an exactly known x and no intrinsic scatter.
function renderLimits(host) {
  const csv = [
    "x,y,y_std,status",
    "1,3.0,0.5,upper",
    "2,3.3,0.5,detected",
    "3,3.9,0.5,detected",
    "4,5.0,0.5,detected",
    "5,4.7,0.5,detected",
    "6,6.0,0.5,detected"
  ].join("\r\n");
  host.classList.add("limit-example");
  host.innerHTML = `
    <h3>What if the catalogue reports only an upper limit?</h3>
    <p>A radio survey reports flux densities above 3 mJy. For a fainter reading, it keeps the source and records <b>y &lt; 3 mJy</b>. We know which side of the threshold the reading fell on. This is called <b>censoring</b>.</p>
    <div class="limit-demo">
      <svg class="limit-plot" role="img"></svg>
      <div class="limit-panel">
        <label class="chart-field">
          <span>Predicted flux density <b class="limit-mean"></b></span>
          <input type="range" min="1.5" max="4.5" step="0.1" value="2.5" aria-label="Predicted flux density in millijanskys">
        </label>
        <p aria-live="polite"><b class="limit-chance"></b> chance of a reading below 3 mJy</p>
        <p>The shaded area gives this source’s contribution to the likelihood. Here the measurement error is Gaussian with a standard deviation of 0.5 mJy.</p>
      </div>
    </div>
    <p>In the first row, <code>upper</code> tells AstraFit that 3.0 is the threshold. In the second, <code>detected</code> means the instrument measured 3.3 mJy. This example fixes intrinsic scatter at zero to isolate measurement noise.</p>
    <div class="limit-files">
      <div class="limit-csv">
        <a download="limits.csv" href="data:text/csv;charset=utf-8,${encodeURIComponent(csv+"\r\n")}">Download limits.csv</a>
        <pre><code>${csv}</code></pre>
      </div>
      <div class="snippet">
        <div class="snippet-bar"><span>Python</span><button type="button" class="copy-snippet"><span>Copy code</span></button></div>
        <pre tabindex="0"><code><span class="keyword">import</span> pandas <span class="keyword">as</span> pd
<span class="keyword">import</span> astrafit <span class="keyword">as</span> af

data = pd.read_csv(<span class="string">"limits.csv"</span>)
result = af.fit(
    <span class="string">"a*x+b"</span>, data,
    censoring=<span class="string">"status"</span>,
    fixed_scatter=<span class="number">0</span>)
print(result.summary())</code></pre>
      </div>
    </div>
    <p>If the survey drops faint sources entirely, those rows are missing. Accounting for this <a href="observation.html#limits-on-measured-responses">selection effect</a> requires a separate model.</p>`;
  const svg = host.querySelector(".limit-plot");
  const slider = host.querySelector("input");
  host.querySelector(".copy-snippet").onclick = event => copySnippet(event.currentTarget);

  // Simpson integration from the mean to the threshold. At most 3 SD here.
  function probability(z) {
    const h = z / 64;
    let sum = 0;
    for (let i = 0; i <= 64; i++) {
      const weight = i === 0 || i === 64 ? 1 : i % 2 ? 4 : 2;
      sum += weight * Math.exp(-0.5 * (h*i)**2);
    }
    return 0.5 + h * sum / (3 * Math.sqrt(2*Math.PI));
  }

  function draw() {
    const mu = Number(slider.value), sd = 0.5, threshold = 3;
    const mean = mu.toFixed(1) + " mJy";
    const chance = (100 * probability((threshold-mu)/sd)).toFixed(1) + "%";
    slider.setAttribute("aria-valuetext", mean);
    host.querySelector(".limit-mean").textContent = mean;
    host.querySelector(".limit-chance").textContent = chance;
    svg.setAttribute("aria-label", `For predicted flux density ${mean}, the shaded probability below 3 mJy is ${chance}.`);
    const width = Math.max(250,svg.clientWidth);
    const x = v => 12 + (width-24) * v / 6;
    const curve = n => Array.from({length:n+1}, (_,i) => {
      const t = i/40;
      const y = 135 - 100 * Math.exp(-0.5 * ((t-mu)/sd)**2);
      return (i ? "L" : "M") + x(t).toFixed(2) + " " + y.toFixed(2);
    }).join("");
    svg.setAttribute("viewBox", `0 0 ${width} 186`);
    svg.innerHTML = `
      <path d="M12 135H${width-12}" stroke="var(--rule)" stroke-width="1.2"/>
      <path d="${curve(120)}V135H12Z" fill="var(--blue)" fill-opacity=".27"/>
      <path d="${curve(240)}" fill="none" stroke="var(--blue)" stroke-width="2.5"/>
      <path d="M${x(threshold)} 24V135" stroke="var(--orange)" stroke-width="2" stroke-dasharray="4 4"/>
      <text x="${width/2}" y="15" fill="var(--orange)" font-weight="600">Threshold 3 mJy</text>
      ${[0,1,2,3,4,5,6].map(t => `<text x="${x(t)}" y="154">${t}</text>`).join("")}
      <text x="${width/2}" y="180" fill="var(--ink)">Measured flux density (mJy)</text>`;
  }
  slider.addEventListener("input", draw);
  let lastWidth;
  new ResizeObserver(() => {
    if (svg.clientWidth && svg.clientWidth !== lastWidth) {
      lastWidth = svg.clientWidth;
      draw();
    }
  }).observe(svg);
  draw();
}
