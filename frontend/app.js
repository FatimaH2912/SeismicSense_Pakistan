const $ = i => document.getElementById(i); let CAT = null, R = null, last = null, raf = null, playing = false, t = 0, tPrev = 0, rtt = 0, audio = null, soundDone = {};
const EPLEN = 20;
const api = async (u, body) => { const t0 = performance.now(); const r = await fetch(u, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {}); if (!r.ok) throw new Error((await r.text()).slice(0, 200)); const j = await r.json(); j._rtt = performance.now() - t0; return j; };

/* ---------------- tabs ---------------- */
document.querySelectorAll("#nav button").forEach(b => b.onclick = () => { document.querySelectorAll("#nav button").forEach(x => x.classList.toggle("on", x === b)); document.querySelectorAll(".tab").forEach(s => s.classList.toggle("hide", s.id !== b.dataset.t)); if (b.dataset.t === "bench") bench(); if (b.dataset.t === "map") drawMap(); if (b.dataset.t === "up") runlog(); if (b.dataset.t === "sim" && R) draw(t); });

/* ---------------- setup ---------------- */
async function init() {
  CAT = await api("/api/catalog");
  CAT.quakes.forEach(q => $("quake").add(new Option(q.label, q.key)));
  CAT.noises.forEach(n => { const l = document.createElement("label"); l.innerHTML = `<input type="checkbox" value="${n.key}"> <span>${n.icon} ${n.label}</span>`; l.title = n.desc; l.querySelector("input").onchange = e => l.classList.toggle("on", e.target.checked); $("noises").appendChild(l); });
  CAT.presets.forEach(p => { const b = document.createElement("button"); b.textContent = p.name; if (p.name.startsWith("FALSE")) b.className = "fa"; b.onclick = () => { applyPreset(p); run(); }; $("presets").appendChild(b); });
  $("quake").onchange = () => { $("qdesc").textContent = (CAT.quakes.find(q => q.key === $("quake").value) || {}).desc || ""; };
  $("strength").oninput = () => $("strv").textContent = strength().toFixed(2) + "×"; $("onset").oninput = () => $("onv").textContent = (+$("onset").value).toFixed(1) + " s"; $("db").oninput = () => $("dbv").textContent = $("db").value + " dB";
  $("quake").value = "local_moderate"; $("quake").onchange(); $("run").onclick = run; $("replay").onclick = () => R && play(); $("file").onchange = upload;
  $("aboutBody").innerHTML = about();
  idle(); applyPreset(CAT.presets[0]); run();      // start with a visible example
}
const strength = () => Math.pow(2, +$("strength").value);
function applyPreset(p) { $("quake").value = p.quake; $("quake").onchange(); $("db").value = p.noise_db; $("db").oninput(); $("strength").value = Math.log2(p.strength); $("strength").oninput(); document.querySelectorAll("#noises input").forEach(c => { c.checked = p.noises.includes(c.value); c.onchange({ target: c }); }); }

async function run() {
  const body = { quake: $("quake").value, strength: strength(), onset: +$("onset").value, noises: [...document.querySelectorAll("#noises input:checked")].map(c => c.value), noise_db: +$("db").value };
  $("run").disabled = true; $("info").textContent = "Simulating…";
  try { R = await api("/api/simulate", body); rtt = R._rtt; $("replay").disabled = false; play(); } catch (e) { $("info").textContent = "Error: " + e.message; } $("run").disabled = false;
}
async function upload(e) {
  const f = e.target.files[0]; if (!f) return; const txt = await f.text(); const s = txt.split(/[\r\n,;\s]+/).map(Number).filter(v => Number.isFinite(v));
  try { R = await api("/api/analyze", { samples: s }); rtt = R._rtt; $("upmsg").textContent = `Analysed ${s.length} samples from ${f.name}. Open the Live simulator tab to watch the playback.`; $("replay").disabled = false; document.querySelector('[data-t="sim"]').click(); play(); } catch (err) { $("upmsg").textContent = "Error: " + err.message; }
}

/* ---------------- playback ---------------- */
function play() {
  cancelAnimationFrame(raf); soundDone = {}; const sp = +$("speed").value; t = 0; tPrev = 0; playing = true;
  if (sp === 0) { t = EPLEN; draw(t); playing = false; return; }
  let t0 = performance.now(); const step = now => { t = Math.min(EPLEN, (now - t0) / 1000 * sp); draw(t); if (t < EPLEN) raf = requestAnimationFrame(step); else playing = false; }; raf = requestAnimationFrame(step);
}
function beep(good) { if (!$("snd").checked) return; try { audio = audio || new (window.AudioContext || window.webkitAudioContext)(); const o = audio.createOscillator(), g = audio.createGain(); o.frequency.value = good ? 880 : 220; o.type = good ? "sine" : "sawtooth"; g.gain.value = .12; o.connect(g); g.connect(audio.destination); o.start(); o.stop(audio.currentTime + (good ? .35 : .6)); } catch (e) { } }

function detState(m, tt) {
  const d = R[m], p = R.p_time, al = d.alerts.filter(a => a <= tt), end = tt >= EPLEN - 1e-6;
  if (p != null) {
    const early = d.early_alerts.filter(a => a <= tt);
    if (d.status === "detected" && d.alert_time <= tt) return { cls: "alert", st: "ALERT ✔", tm: d.latency.toFixed(2) + " s", mt: `alert at t = ${d.alert_time.toFixed(2)} s · ${d.latency.toFixed(2)} s after P-onset` + (d.early_alerts.length ? ` · ⚠ also ${d.early_alerts.length} early false alert(s)` : "") };
    if (end && d.status === "missed") return { cls: "bad", st: "MISSED ✖", tm: "—", mt: d.early_alerts.length ? "only an early false alert fired" : "no alert after the earthquake began" };
    const base = { cls: tt >= p ? "run" : "", st: tt >= p ? "Earthquake in progress…" : "Monitoring…", tm: tt >= p ? (tt - p).toFixed(2) + " s" : "–", mt: tt >= p ? "timer running since P-onset (stops at alert)" : "waiting for signal" };
    if (early.length) { base.cls = "bad"; base.st = "⚠ early false alert"; base.mt = `fired at t = ${early[0].toFixed(2)} s, before the quake` } return base;
  }
  if (al.length) return { cls: "bad", st: "FALSE ALARM ✖", tm: "t = " + al[0].toFixed(1) + " s", mt: "no earthquake in this signal – noise triggered the detector" };
  return end ? { cls: "alert", st: "Correctly silent ✔", tm: "–", mt: "no alert on noise-only signal" } : { cls: "", st: "Monitoring…", tm: "–", mt: "background noise only" };
}
function cardUpdate(id, ids, m, tt) {
  const s = detState(m, tt); $(id).className = "card " + s.cls; $(ids[0]).textContent = s.st; $(ids[1]).textContent = s.tm;
  const d = R[m]; $(ids[2]).textContent = s.mt + ` · compute ${d.compute_ms} ms` + (m === "cnn" ? ` (${d.per_window_ms} ms/window)` : "");
}

/* ---------------- drawing ---------------- */
function setup(c) {
  // The canvas is position:absolute inside a box whose size comes from the page layout (flex), so drawing can never change its own size.
  const box = c.parentElement, dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(200, Math.floor(box.clientWidth)), h = Math.max(120, Math.floor(box.clientHeight));
  const bw = Math.round(w * dpr), bh = Math.round(h * dpr);
  if (c.width !== bw || c.height !== bh) { c.width = bw; c.height = bh; }
  const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h); return [g, w, h];
}
function axes(g, w, h, ymin, ymax) { g.strokeStyle = "#273241"; g.fillStyle = "#8fa0b3"; g.font = "11px sans-serif"; g.lineWidth = 1; for (let s = 0; s <= 20; s += 2) { const x = 30 + (w - 36) * s / EPLEN; g.beginPath(); g.moveTo(x, 4); g.lineTo(x, h - 14); g.stroke(); g.fillText(s + "s", x - 8, h - 2); } }
const X = (s, w) => 30 + (w - 36) * s / EPLEN;
function vline(g, w, h, s, col, label, dash) { if (s == null) return; g.save(); g.strokeStyle = col; g.fillStyle = col; g.lineWidth = 2; if (dash) g.setLineDash([5, 4]); g.beginPath(); g.moveTo(X(s, w), 4); g.lineTo(X(s, w), h - 14); g.stroke(); g.setLineDash([]); g.font = "11px sans-serif"; g.fillText(label, Math.min(X(s, w) + 3, w - 70), 14 + (label.startsWith("AI") ? 0 : 12)); g.restore(); }
function line(g, w, h, xs, ys, tt, ymin, ymax, col, step) { g.strokeStyle = col; g.lineWidth = 1.2; g.beginPath(); let started = false; for (let i = 0; i < xs.length; i++) { if (xs[i] > tt) break; const x = X(xs[i], w), y = 4 + (h - 18) * (1 - (ys[i] - ymin) / (ymax - ymin)); if (!started) { g.moveTo(x, y); started = true; } else { if (step) g.lineTo(x, g.__y); g.lineTo(x, y); } g.__y = y; } g.stroke(); }
let activePlot = 0;
const CAPS = ["what the sensor records (1–20 Hz filtered)", "alert when the curve crosses the dashed line", "alert after 2 consecutive windows above 0.5"];
function plotWave(tt) { const ts = R.wave.map((_, i) => i * R.dt); const [g, w, h] = setup($("c1")); axes(g, w, h); g.strokeStyle = "#1d2835"; g.beginPath(); g.moveTo(30, h / 2 - 7); g.lineTo(w - 6, h / 2 - 7); g.stroke(); line(g, w, h, ts, R.wave, tt, -1, 1, "#7dd3c0");
  if (R.p_time != null) vline(g, w, h, R.p_time, "#ff5d5d", "P onset", true); if (R.s_time != null) vline(g, w, h, R.s_time, "#ffb454", "S onset", true);
  R.cnn.alerts.filter(a => a <= tt).forEach(a => vline(g, w, h, a, "#34d399", "AI alert")); R.stalta.alerts.filter(a => a <= tt).forEach(a => vline(g, w, h, a, "#60a5fa", "STA/LTA alert")); vline(g, w, h, tt, "#ffffff55", ""); }
function plotRatio(tt) { const ts = R.wave.map((_, i) => i * R.dt); const [g, w, h] = setup($("c2")); axes(g, w, h); const ymax = Math.max(10, ...R.ratio); const ty = 4 + (h - 18) * (1 - R.stalta.threshold / ymax); g.setLineDash([5, 4]); g.strokeStyle = "#60a5fa"; g.beginPath(); g.moveTo(30, ty); g.lineTo(w - 6, ty); g.stroke(); g.setLineDash([]); line(g, w, h, ts, R.ratio, tt, 0, ymax, "#60a5fa"); g.fillStyle = "#60a5fa"; g.fillText("threshold " + R.stalta.threshold, 34, ty - 3);
  if (R.p_time != null) vline(g, w, h, R.p_time, "#ff5d5d", "P onset", true); R.stalta.alerts.filter(a => a <= tt).forEach(a => vline(g, w, h, a, "#60a5fa", "STA/LTA alert")); vline(g, w, h, tt, "#ffffff55", ""); }
function plotProb(tt) { const [g, w, h] = setup($("c3")); axes(g, w, h); const ty = 4 + (h - 18) * .5; g.setLineDash([5, 4]); g.strokeStyle = "#34d399"; g.beginPath(); g.moveTo(30, ty); g.lineTo(w - 6, ty); g.stroke(); g.setLineDash([]); line(g, w, h, R.win_t, R.win_prob, tt, 0, 1, "#34d399", true); g.fillStyle = "#34d399"; g.fillText("0.5", 6, ty + 4);
  if (R.p_time != null) vline(g, w, h, R.p_time, "#ff5d5d", "P onset", true); R.cnn.alerts.filter(a => a <= tt).forEach(a => vline(g, w, h, a, "#34d399", "AI alert")); vline(g, w, h, tt, "#ffffff55", ""); }
const PLOTS = [plotWave, plotRatio, plotProb];
function idle() { const [g, w, h] = setup($(["c1", "c2", "c3"][activePlot])); axes(g, w, h); g.fillStyle = "#8fa0b3"; g.font = "14px sans-serif"; g.textAlign = "center"; g.fillText("Pick a scenario and press ▶ Generate & run (or click a preset)", w / 2, h / 2); g.textAlign = "left"; }
document.querySelectorAll("#ptabs button").forEach(b => b.onclick = () => { activePlot = +b.dataset.p; document.querySelectorAll("#ptabs button").forEach(x => x.classList.toggle("on", x === b)); ["c1", "c2", "c3"].forEach((id, i) => $(id).classList.toggle("hide", i !== activePlot)); $("pcap").textContent = CAPS[activePlot]; if (R) draw(t); else idle(); });
$("pcap").textContent = CAPS[0];
function draw(tt) {
  if (!R) return; $("clk").textContent = tt.toFixed(2) + " s";
  try { PLOTS[activePlot](tt); } catch (e) { $("info").textContent = "Plot error: " + e.message; console.error(e); }
  cardUpdate("cardAI", ["aiState", "aiTimer", "aiMeta"], "cnn", tt); cardUpdate("cardST", ["stState", "stTimer", "stMeta"], "stalta", tt);
  for (const m of ["cnn", "stalta"]) { const a = R[m].alerts.find(a => a <= tt && a > tPrev - 1e-9 && !soundDone[m + a]); if (a !== undefined && m === "cnn") { soundDone[m + a] = 1; beep(R.p_time == null || a >= R.p_time - 0.5); } }
  tPrev = tt;
  $("info").textContent = `${R.scenario} · noise: ${R.noises.length ? R.noises.join(", ") + " @ " + R.noise_db + " dB" : "background only"} · ` + (R.snr_db != null ? `SNR ${R.snr_db.toFixed(1)} dB · ` : "") + `server ${R.server_ms ?? "–"} ms · round-trip ${rtt.toFixed(0)} ms`;
}
window.addEventListener("resize", () => { if (R && !$("sim").classList.contains("hide")) draw(t); if (!$("map").classList.contains("hide")) drawMap(); if (!R) idle(); });

/* ---------------- benchmark ---------------- */
const pct = v => v == null ? "–" : (v * 100).toFixed(0) + "%";
const bar = (v, c) => `<span class="bar" style="width:${Math.round(v * 90)}px;background:${c}"></span>${pct(v)}`;
async function bench() {
  const b = await api("/api/benchmark"); let h = `<div class="panel wide"><p class="hint">${b.note}</p>`;
  h += `<h2>Robustness: F1 vs noise strength (1 random noise source, half quakes / half noise-only)</h2><table><tr><th>Noise dB</th><th>AI F1</th><th>STA/LTA F1</th><th>AI false alarms</th><th>STA/LTA false alarms</th><th>AI latency</th><th>STA/LTA latency</th></tr>` + b.by_level.map(r => `<tr><td>${r.noise_db}</td><td>${bar(r.cnn.f1, "#34d399")}</td><td>${bar(r.stalta.f1, "#60a5fa")}</td><td>${pct(r.cnn.false_alarm_rate)}</td><td>${pct(r.stalta.false_alarm_rate)}</td><td>${r.cnn.latency_s ?? "–"} s</td><td>${r.stalta.latency_s ?? "–"} s</td></tr>`).join("") + `</table>`;
  h += `<h2 style="margin-top:18px">Detection rate and alert latency by earthquake type (noise: 1 random source @10 dB)</h2><table><tr><th>Earthquake type</th><th>AI detected</th><th>AI latency</th><th>STA/LTA detected</th><th>STA/LTA latency</th></tr>` + b.by_quake.map(r => `<tr><td>${r.label}</td><td>${bar(r.cnn.detect_rate, "#34d399")}</td><td>${r.cnn.latency_s ?? "–"} s</td><td>${bar(r.stalta.detect_rate, "#60a5fa")}</td><td>${r.stalta.latency_s ?? "–"} s</td></tr>`).join("") + `</table>`;
  h += `<h2 style="margin-top:18px">False-alarm rate by noise source (no earthquake, noise @15 dB)</h2><table><tr><th>Noise source</th><th>AI false alarms</th><th>STA/LTA false alarms</th></tr>` + b.by_noise.map(r => `<tr><td>${r.label}</td><td>${bar(r.cnn.false_alarm_rate, "#ff5d5d")}</td><td>${bar(r.stalta.false_alarm_rate, "#ff5d5d")}</td></tr>`).join("") + `</table>`;
  const cv = b.real_cv.filter(r => r.train_mode === "aug"); if (cv.length) { const M = [...new Set(cv.map(r => r.model))], L = ["Clean", "Low", "Medium", "High"]; h += `<h2 style="margin-top:18px">Real recorded data (California), 5-fold CV, noise-augmented training – F1</h2><table><tr><th>Model</th>${L.map(l => `<th>${l}</th>`).join("")}</tr>` + M.map(m => `<tr><td>${m}</td>${L.map(l => `<td>${(cv.find(r => r.model === m && r.level === l) || {}).f1_mean ?? "–"}</td>`).join("")}</tr>`).join("") + `</table>`; }
  $("benchBody").innerHTML = h + `</div>`;
}

/* ---------------- map ---------------- */
const PK = [[61.6, 25.1], [61.8, 26.2], [63.2, 26.6], [63.2, 27.2], [62.8, 28.0], [61.7, 28.8], [60.9, 29.8], [61.8, 30.8], [62.4, 31.3], [64.0, 29.5], [66.4, 30.9], [67.8, 31.5], [69.3, 31.9], [70.3, 33.2], [71.1, 34.1], [71.5, 35.5], [71.4, 36.6], [72.8, 36.9], [74.8, 37.0], [75.9, 36.7], [77.0, 35.5], [75.5, 34.6], [74.4, 34.6], [74.0, 32.8], [74.6, 31.0], [73.9, 30.0], [71.9, 27.9], [70.2, 27.9], [69.5, 26.7], [68.1, 23.7], [67.4, 24.8], [66.7, 25.4], [64.5, 25.2], [62.4, 25.2]];
async function drawMap() {
  const ev = await api("/api/earthquakes"), c = $("cm"), [g, w, h] = setup(c), x0 = 59, x1 = 78, y0 = 23, y1 = 38, mx = lo => 20 + (w - 40) * (lo - x0) / (x1 - x0), my = la => h - 20 - (h - 40) * (la - y0) / (y1 - y0);
  g.strokeStyle = "#273241"; g.fillStyle = "#8fa0b3"; g.font = "11px sans-serif"; for (let lo = 60; lo <= 78; lo += 4) { g.beginPath(); g.moveTo(mx(lo), 10); g.lineTo(mx(lo), h - 20); g.stroke(); g.fillText(lo + "°E", mx(lo) - 12, h - 6); } for (let la = 24; la <= 38; la += 2) { g.beginPath(); g.moveTo(20, my(la)); g.lineTo(w - 20, my(la)); g.stroke(); g.fillText(la + "°N", 0, my(la) + 3); }
  g.beginPath(); PK.forEach((p, i) => i ? g.lineTo(mx(p[0]), my(p[1])) : g.moveTo(mx(p[0]), my(p[1]))); g.closePath(); g.fillStyle = "#1b2a38"; g.fill(); g.strokeStyle = "#5b7a99"; g.stroke();
  const pts = ev.map(e => ({ e, x: mx(e.lon), y: my(e.lat), r: Math.max(3, (e.mag - 3.5) * 3.6) })); pts.forEach(p => { g.beginPath(); g.arc(p.x, p.y, p.r, 0, 7); g.fillStyle = "rgba(255,122,69,.5)"; g.fill(); g.strokeStyle = "#ff7a45"; g.stroke(); });
  c.onmousemove = ev2 => { const r = c.getBoundingClientRect(), x = ev2.clientX - r.left, y = ev2.clientY - r.top; const p = pts.filter(p => Math.hypot(p.x - x, p.y - y) < p.r + 4).sort((a, b) => b.e.mag - a.e.mag)[0]; $("mtip").textContent = p ? `${p.e.date} · ${p.e.location} (${p.e.province}) · Mw ${p.e.mag} · deaths ${p.e.deaths}` : ""; };
}

/* ---------------- run log ---------------- */
async function runlog() { const r = await api("/api/runs"); $("runlog").innerHTML = `<table><tr><th>#</th><th>Scenario</th><th>Noise</th><th>dB</th><th>AI</th><th>AI latency</th><th>STA/LTA</th><th>STA/LTA latency</th></tr>` + r.map(x => `<tr><td>${x.id}</td><td style="text-align:left">${x.scenario}</td><td style="text-align:left">${x.noises || "–"}</td><td>${x.noise_db ?? "–"}</td><td>${x.cnn}</td><td>${x.cnn_latency != null ? x.cnn_latency.toFixed(2) + " s" : "–"}</td><td>${x.stalta}</td><td>${x.stalta_latency != null ? x.stalta_latency.toFixed(2) + " s" : "–"}</td></tr>`).join("") + `</table>`; }

function about() {
  return `<h3>How the timer works</h3><p>The timer starts when the earthquake's first P-wave reaches the sensor (the red dashed line – known because the signal is simulated) and stops when a detector raises an alert. The AI alert needs two consecutive positive 3-second windows, so its latency includes that design delay; STA/LTA reacts to the first energy jump but is fooled far more easily by noise. Compute time per window is shown separately and is only a few milliseconds.</p>
  <h3>Suggested live demo (≈5 min)</h3><ol><li><b>Quiet night, local M4.5</b> – both detectors alert; compare timers.</li><li><b>Quake during heavy traffic</b> and <b>drilling + generator</b> – raise noise to 25+ dB and watch STA/LTA false-alarm or miss.</li><li><b>FALSE-ALARM TEST: quarry blast</b> – the hard case for both detectors (impulsive but not an earthquake).</li><li><b>Distant great quake</b> – emergent signal, slow alerts for everyone.</li><li><b>Real recorded quake</b> – an actual California record, then open <b>Benchmark</b> for the numbers.</li></ol>
  <h3>Data</h3><p><b>Dummy data:</b> <code>data/demo/demo_train.npz</code> – 2400 synthetic 20-s episodes (8 earthquake types × 10 noise sources). <b>Real data:</b> 254 recorded earthquakes + 488 real noise records (PhaseNet, STEAD sample, CI.CLC/CCC). The demo AI was trained on both. Pakistan historical events (map) come from Wikipedia's list.</p>
  <h3>Honest limits</h3><p>Synthetic signals are stylised and easier/different from real Pakistani recordings; benchmark numbers on synthetic scenes are for demonstration only. The real-data evaluation is on California records. This is a research prototype, not a warning system.</p>`;
}
init();