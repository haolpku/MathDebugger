const resultData = {
  "q-detect": [
    ["Claude 3.5", 76.31, "closed"], ["GPT-o4-mini", 74.81, "closed"],
    ["GPT-o1", 73.19, "closed"], ["Qwen2.5-72B", 72.31, "open"],
    ["DeepSeek-R1", 71.25, "open"]
  ],
  "q-type": [
    ["GPT-4o", 79.13, "closed"], ["Qwen2.5-72B", 77.62, "open"],
    ["GPT-o1", 76.38, "closed"], ["LLaMA-3.3-70B", 75.38, "open"],
    ["DeepSeek-R1", 70.37, "open"]
  ],
  "a-detect": [
    ["Qwen2.5-72B", 82.37, "open"], ["Qwen2.5-7B", 81.50, "open"],
    ["GPT-4o", 80.75, "closed"], ["LLaMA-3.3-70B", 79.25, "open"],
    ["GPT-o4-mini", 78.12, "closed"]
  ],
  "a-type": [
    ["GPT-o3", 64.42, "closed"], ["GPT-o1", 62.58, "closed"],
    ["GPT-o4-mini", 61.96, "closed"], ["Gemini 2.5", 61.96, "closed"],
    ["Qwen2.5-7B", 58.75, "open"]
  ]
};

function renderChart(key) {
  const chart = document.querySelector("#result-chart");
  chart.innerHTML = resultData[key].map(([model, value, family]) => `
    <div class="bar-row">
      <span>${model}</span>
      <div class="bar-track"><div class="bar ${family}" data-width="${value}"></div></div>
      <b>${value.toFixed(1)}</b>
    </div>`).join("");
  requestAnimationFrame(() => {
    chart.querySelectorAll(".bar").forEach(bar => { bar.style.width = `${bar.dataset.width}%`; });
  });
}

document.querySelectorAll(".tab").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(item => {
      item.classList.remove("active");
      item.setAttribute("aria-selected", "false");
    });
    document.querySelectorAll(".sample-panel").forEach(panel => {
      panel.classList.remove("active");
      panel.hidden = true;
    });
    tab.classList.add("active");
    tab.setAttribute("aria-selected", "true");
    const panel = document.querySelector(`#${tab.dataset.panel}`);
    panel.hidden = false;
    panel.classList.add("active");
  });
});

document.querySelectorAll(".result-tab").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".result-tab").forEach(item => item.classList.remove("active"));
    tab.classList.add("active");
    renderChart(tab.dataset.result);
  });
});

document.querySelector("#copy-bibtex").addEventListener("click", async event => {
  const text = document.querySelector("#bibtex-code").innerText;
  try {
    await navigator.clipboard.writeText(text);
    event.currentTarget.textContent = "Copied ✓";
    setTimeout(() => { event.currentTarget.textContent = "Copy"; }, 1800);
  } catch {
    event.currentTarget.textContent = "Select text";
  }
});

renderChart("q-detect");
