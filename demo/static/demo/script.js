// demo/static/demo/script.js
// -----------------------------------------------------------------------------
// All frontend behaviour for the single-page demo:
//   - reads embedded JSON (loss history, before/after samples) and draws them
//   - wires up the temperature slider label
//   - sends the "Generate" click to /generate/ and renders the response:
//       generated text, prompt tokenization, next-char probability bar chart,
//       and the attention heatmap for the first generated character.
// -----------------------------------------------------------------------------

// ---- CSRF helper -------------------------------------------------------
// Django protects POST requests with a CSRF token stored in a cookie.
// We read it here and send it back as a header, which is the standard way
// to CSRF-protect an AJAX (fetch) request in Django.
function getCookie(name) {
  const match = document.cookie.match(new RegExp("(^| )" + name + "=([^;]+)"));
  return match ? decodeURIComponent(match[2]) : null;
}
const CSRF_TOKEN = getCookie("csrftoken");

// ---- Temperature slider -------------------------------------------------
const tempSlider = document.getElementById("temperature");
const tempValue = document.getElementById("temperature-value");
if (tempSlider) {
  tempSlider.addEventListener("input", () => {
    tempValue.textContent = parseFloat(tempSlider.value).toFixed(2);
  });
}

// ---- Render token chips (used for both the static demo + live prompt) ---
function renderTokenChips(containerId, tokens) {
  const el = document.getElementById(containerId);
  if (!el) return;
  el.innerHTML = "";
  tokens.forEach((t) => {
    const chip = document.createElement("span");
    chip.className = "token-chip";
    const shown = t.char === "\n" ? "\\n" : t.char === " " ? "␣" : t.char;
    chip.innerHTML = `${shown}<span class="id">#${t.id}</span>`;
    el.appendChild(chip);
  });
}
renderTokenChips("demo-tokenization", window.DEMO_TOKENIZATION || []);

// ---- Loss curve (Chart.js line chart) -----------------------------------
function drawLossChart(lossHistory) {
  const canvas = document.getElementById("loss-chart");
  if (!canvas || !lossHistory || lossHistory.length === 0) return;
  new Chart(canvas, {
    type: "line",
    data: {
      labels: lossHistory.map((p) => p.iter),
      datasets: [
        {
          label: "train loss",
          data: lossHistory.map((p) => p.train_loss),
          borderColor: "#6ea8fe",
          backgroundColor: "transparent",
          tension: 0.15,
          pointRadius: 0,
        },
        {
          label: "val loss",
          data: lossHistory.map((p) => p.val_loss),
          borderColor: "#f5a623",
          backgroundColor: "transparent",
          tension: 0.15,
          pointRadius: 0,
        },
      ],
    },
    options: {
      responsive: true,
      scales: {
        x: { title: { display: true, text: "training iteration" } },
        y: { title: { display: true, text: "cross-entropy loss" } },
      },
    },
  });
}
drawLossChart(window.LOSS_HISTORY || []);

// ---- Next-character probability bar chart -------------------------------
let probChart = null;
function drawProbChart(topProbs) {
  const canvas = document.getElementById("prob-chart");
  if (!canvas) return;
  const labels = topProbs.map((p) => (p.char === "\n" ? "\\n" : p.char === " " ? "␣" : p.char));
  const values = topProbs.map((p) => p.prob);

  if (probChart) probChart.destroy();
  probChart = new Chart(canvas, {
    type: "bar",
    data: {
      labels,
      datasets: [{ label: "P(next char)", data: values, backgroundColor: "#6ea8fe" }],
    },
    options: {
      responsive: true,
      plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true, max: 1 } },
    },
  });
}

// ---- Attention heatmap (plain CSS grid -- no charting library needed for
// a matrix/heatmap, Chart.js has no built-in heatmap chart type) ----------
function drawAttentionHeatmap(matrix, tokens) {
  const container = document.getElementById("attn-heatmap");
  if (!container) return;
  container.innerHTML = "";

  const n = tokens.length;
  container.style.gridTemplateColumns = `repeat(${n + 1}, 18px)`;

  const showTok = (t) => (t === "\n" ? "\\n" : t === " " ? "␣" : t);

  // Top-left empty corner cell.
  const corner = document.createElement("div");
  corner.className = "attn-axis-label";
  container.appendChild(corner);

  // Column headers = the characters being attended TO.
  tokens.forEach((t) => {
    const cell = document.createElement("div");
    cell.className = "attn-axis-label";
    cell.style.display = "flex";
    cell.style.alignItems = "center";
    cell.style.justifyContent = "center";
    cell.textContent = showTok(t);
    container.appendChild(cell);
  });

  // Each row = the character doing the attending (query position).
  matrix.forEach((row, i) => {
    const rowLabel = document.createElement("div");
    rowLabel.className = "attn-axis-label";
    rowLabel.style.display = "flex";
    rowLabel.style.alignItems = "center";
    rowLabel.style.justifyContent = "center";
    rowLabel.textContent = showTok(tokens[i]);
    container.appendChild(rowLabel);

    row.forEach((weight) => {
      const cell = document.createElement("div");
      cell.className = "attn-cell";
      // weight in [0,1]; map straight to a blue intensity.
      const intensity = Math.round(weight * 255);
      cell.style.background = `rgb(${255 - intensity}, ${255 - Math.round(intensity * 0.4)}, 255)`;
      cell.title = `${weight.toFixed(3)}`;
      container.appendChild(cell);
    });
  });
}

// ---- Generate button -----------------------------------------------------
const generateBtn = document.getElementById("generate-btn");
const promptInput = document.getElementById("prompt-input");
const outputBox = document.getElementById("output-box");
const statusBadge = document.getElementById("status-badge");

async function handleGenerate() {
  const prompt = promptInput.value;
  const temperature = parseFloat(tempSlider.value);
  const topK = parseInt(document.getElementById("top-k").value, 10);
  const maxNewTokens = parseInt(document.getElementById("max-new-tokens").value, 10);

  generateBtn.disabled = true;
  statusBadge.textContent = "generating...";
  statusBadge.className = "badge";

  try {
    const res = await fetch("/generate/", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-CSRFToken": CSRF_TOKEN,
      },
      body: JSON.stringify({
        prompt,
        temperature,
        top_k: topK,
        max_new_tokens: maxNewTokens,
      }),
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Generation failed");

    outputBox.textContent = data.generated_text;
    renderTokenChips("prompt-tokenization", data.prompt_tokenization);

    if (data.first_step) {
      drawProbChart(data.first_step.top_probs);
      drawAttentionHeatmap(data.first_step.attention, data.first_step.attention_tokens);
    }

    statusBadge.textContent = "done";
    statusBadge.className = "badge ok";
  } catch (err) {
    statusBadge.textContent = "error: " + err.message;
    statusBadge.className = "badge err";
  } finally {
    generateBtn.disabled = false;
  }
}

if (generateBtn) generateBtn.addEventListener("click", handleGenerate);
