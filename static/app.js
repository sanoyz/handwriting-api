const canvas = document.getElementById("board");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");
const wordEl = document.getElementById("word");
const charDetailsEl = document.getElementById("charDetails");
const metricsEl = document.getElementById("metrics");

let strokes = [];
let current = null;
let drawing = false;

// Mimic Tkinter's time.time() * 1000
function getTimestamp() {
  return Date.now(); 
}

function pt(e) {
  const r = canvas.getBoundingClientRect();
  return { 
    x: e.clientX - r.left, 
    y: e.clientY - r.top, 
    timestamp: getTimestamp() 
  };
}

canvas.addEventListener("mousedown", (e) => {
  drawing = true;
  current = [pt(e)];
  ctx.beginPath();
  ctx.moveTo(current[0].x, current[0].y);
});

canvas.addEventListener("mousemove", (e) => {
  if (!drawing) return;
  const p = pt(e);
  current.push(p);
  ctx.lineWidth = 4;
  ctx.lineCap = "round";
  ctx.lineTo(p.x, p.y);
  ctx.stroke();
});

canvas.addEventListener("mouseup", () => {
  if (!drawing) return;
  drawing = false;
  if (current && current.length > 1) {
    // Add final point on mouseup
    current.push({ x: event.x, y: event.y, timestamp: getTimestamp() });
    strokes.push(current);
  }
  current = null;
  statusEl.textContent = `Strokes: ${strokes.length}`;
});

// Touch support
canvas.addEventListener("touchstart", (e) => { e.preventDefault();
  canvas.dispatchEvent(new MouseEvent("mousedown", { clientX: e.touches[0].clientX, clientY: e.touches[0].clientY }));
});
canvas.addEventListener("touchmove", (e) => { e.preventDefault();
  canvas.dispatchEvent(new MouseEvent("mousemove", { clientX: e.touches[0].clientX, clientY: e.touches[0].clientY }));
});
canvas.addEventListener("touchend", (e) => { e.preventDefault();
  canvas.dispatchEvent(new MouseEvent("mouseup"));
});

document.getElementById("clear").addEventListener("click", () => {
  strokes = [];
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  wordEl.textContent = "—";
  charDetailsEl.textContent = "";
  metricsEl.textContent = "";
  statusEl.textContent = "Canvas cleared.";
});

document.getElementById("recognize").addEventListener("click", async () => {
  if (!strokes.length) { statusEl.textContent = "Draw something first!"; return; }
  statusEl.textContent = "Recognizing...";
  try {
    const res = await fetch("/recognize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ strokes }),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    wordEl.textContent = data.word || "?";
    charDetailsEl.textContent = data.characters
      .map(c => `#${c.position + 1} '${c.character}' conf=${c.confidence.toFixed(3)} strokes=${c.stroke_count}`)
      .join("\n");
    metricsEl.textContent = Object.entries(data.metrics)
      .map(([k, v]) => `${k}: ${typeof v === "number" ? v.toFixed(3) : v}`).join("\n");
    statusEl.textContent = `Done: '${data.word}'`;
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  }
});