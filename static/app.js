const canvas = document.getElementById("board");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");
const wordEl = document.getElementById("word");
const charDetailsEl = document.getElementById("charDetails");
const metricsEl = document.getElementById("metrics");

let strokes = [];
let current = null;
let drawing = false;
let startTime = 0;

// Helper to get precise coordinates
function pt(e) {
  const rect = canvas.getBoundingClientRect();
  
  // Calculate normalized coordinates (0 to 1) based on canvas size
  const x = (e.clientX - rect.left) / rect.width;
  const y = (e.clientY - rect.top) / rect.height;
  
  // Use a relative timestamp in milliseconds
  const timestamp = performance.now();

  return { x, y, timestamp };
}

canvas.addEventListener("mousedown", (e) => {
  drawing = true;
  startTime = performance.now();
  current = [pt(e)];
  ctx.beginPath();
  ctx.moveTo(current[0].x * canvas.width, current[0].y * canvas.height); // Scale back for drawing
});

canvas.addEventListener("mousemove", (e) => {
  if (!drawing) return;
  const p = pt(e);
  current.push(p);
  
  // Draw on screen
  ctx.lineWidth = 4;
  ctx.lineCap = "round";
  ctx.lineTo(p.x * canvas.width, p.y * canvas.height); // Scale back for drawing
  ctx.stroke();
});

canvas.addEventListener("mouseup", () => {
  if (!drawing) return;
  drawing = false;
  
  // Only add stroke if it has enough points
  if (current && current.length > 1) {
    strokes.push(current);
  }
  current = null;
  statusEl.textContent = `Strokes: ${strokes.length}`;
});

// Touch support
canvas.addEventListener("touchstart", (e) => {
  e.preventDefault();
  const t = e.touches[0];
  canvas.dispatchEvent(new MouseEvent("mousedown", { clientX: t.clientX, clientY: t.clientY }));
});
canvas.addEventListener("touchmove", (e) => {
  e.preventDefault();
  const t = e.touches[0];
  canvas.dispatchEvent(new MouseEvent("mousemove", { clientX: t.clientX, clientY: t.clientY }));
});
canvas.addEventListener("touchend", (e) => {
  e.preventDefault();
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
  if (!strokes.length) {
    statusEl.textContent = "Draw something first!";
    return;
  }
  
  statusEl.textContent = "Recognizing...";
  
  // Important: We send the strokes with normalized coordinates (0 to 1)
  // and relative timestamps to the backend.
  try {
    const res = await fetch("/recognize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ strokes }),
    });
    
    if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    
    const data = await res.json();
    wordEl.textContent = data.word || "?";
    
    charDetailsEl.textContent = data.characters
      .map((c) => `#${c.position + 1}  '${c.character}'  conf=${c.confidence.toFixed(3)}  strokes=${c.stroke_count}`)
      .join("\n");
      
    metricsEl.textContent = Object.entries(data.metrics)
      .map(([k, v]) => `${k}: ${typeof v === "number" ? v.toFixed(3) : v}`)
      .join("\n");
      
    statusEl.textContent = `Done: '${data.word}'`;
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  }
});