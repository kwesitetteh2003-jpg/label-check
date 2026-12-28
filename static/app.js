const $ = (id) => document.getElementById(id);
const state = { session: null, data: null, editing: null };

const STATUS_TEXT = {
  needs_check: "Needs Check",
  verified: "Verified",
  unreadable: "Unreadable — Retake Photo",
};
const SAMPLE_FILES = { amoxicillin: "sample_amoxicillin_clear.png", metformin: "sample_metformin_clear.png", tricky: "sample_tricky_blurry.png" };

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function loadSamples() {
  const res = await fetch("/api/samples");
  const samples = await res.json();
  $("samples").innerHTML = samples.map((s) => `
    <button class="sample" data-sample="${s.id}" id="sample-${s.id}">
      <img src="${s.url}" alt="${esc(s.title)}" />
      <div class="t">${esc(s.title)}</div>
      <div class="s">${esc(s.subtitle)}</div>
    </button>`).join("");
  document.querySelectorAll(".sample").forEach((b) => b.addEventListener("click", () => analyzeSample(b.dataset.sample)));
  const h = await (await fetch("/api/health")).json();
  $("modelChip").textContent = "QVAC " + h.model_id.replace("qvac/", "");
}

function setBusy(on) {
  $("scanning").hidden = !on;
  if (on) {
    $("photoEmpty").hidden = true;
    $("stage").hidden = false;
  }
}

async function analyzeSample(id) {
  document.querySelectorAll(".sample").forEach((b) => b.classList.toggle("active", b.dataset.sample === id));
  $("photo").src = "/samples/" + SAMPLE_FILES[id];
  const fd = new FormData();
  fd.append("sample", id);
  await runAnalyze(fd);
}

async function analyzeFile(file) {
  document.querySelectorAll(".sample").forEach((b) => b.classList.remove("active"));
  $("photo").src = URL.createObjectURL(file);
  const fd = new FormData();
  fd.append("file", file);
  await runAnalyze(fd);
}

async function runAnalyze(fd) {
  setBusy(true);
  $("boxes").innerHTML = "";
  try {
    const res = await fetch("/api/analyze", { method: "POST", body: fd });
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    const data = await res.json();
    state.session = data.session_id;
    state.data = data;
    state.editing = null;
    render();
  } catch (e) {
    alert("Analysis failed: " + e.message);
  } finally {
    setBusy(false);
  }
}

function render() {
  const d = state.data;
  if (!d) return;
  const a = d.analysis;
  $("photoEmpty").hidden = true;
  $("stage").hidden = false;
  $("photo").src = a.image.preview;
  drawBoxes();
  renderMeters(a.quality);
  renderFields();
  renderInspector();
}

function drawBoxes() {
  const a = state.data.analysis;
  const [W, H] = a.image.size;
  const labels = { drug_name: "Drug name", strength: "Strength", expiry: "Expiry", dosage: "Dosage" };
  const seen = new Set();
  const html = [];
  for (const f of a.fields) {
    const key = f.box.join(",");
    if (seen.has(key)) continue;
    seen.add(key);
    const same = a.fields.filter((g) => g.box.join(",") === key);
    const bad = same.some((g) => state.data.review[g.key].status === "unreadable");
    const [x, y, w, h] = f.box;
    const label = same.map((g) => labels[g.key]).join(" / ") + (bad ? " · unreadable" : "");
    // Tuck the tag inside the box when another region sits just above it.
    const crowded = a.fields.some((g) => {
      if (g.box.join(",") === key) return false;
      const [gx, gy, gw, gh] = g.box;
      const gBottom = gy + gh;
      return gBottom <= y + 6 && y - gBottom < H * 0.05 && gx < x + w && gx + gw > x;
    });
    const low = y / H < 0.06 || crowded;
    html.push(`<div class="box ${bad ? "bad" : ""} ${low ? "low" : ""}" style="left:${(x / W) * 100}%;top:${(y / H) * 100}%;width:${(w / W) * 100}%;height:${(h / H) * 100}%"><span class="tag ${(x + w / 2) / W > 0.55 ? "right" : ""}">${esc(label)}</span></div>`);
  }
  $("boxes").innerHTML = html.join("");
}

function renderMeters(q) {
  $("meters").hidden = false;
  const s = q.sharpness_score;
  $("sharpLabel").textContent = `${q.sharpness_label} · ${Math.round(s)}/100`;
  $("sharpBar").style.width = `${Math.max(4, s)}%`;
  $("sharpBar").className = "bar-fill" + (s >= 65 ? "" : s >= 33 ? " warn" : " bad");
  const glare = q.glare_streak && q.glare_streak.detected;
  $("glareLabel").textContent = q.glare_label;
  $("glareBar").style.width = glare ? "78%" : "8%";
  $("glareBar").className = "bar-fill" + (glare ? " warn" : "");
  const low = q.brightness_label === "Low light";
  $("lightLabel").textContent = `${q.brightness_label} · ${Math.round(q.brightness)}`;
  $("lightBar").style.width = `${Math.min(100, (q.brightness / 200) * 100)}%`;
  $("lightBar").className = "bar-fill" + (low ? " warn" : "");
}

function renderFields() {
  const d = state.data;
  const a = d.analysis;
  const review = d.review;
  const unreadable = a.fields.filter((f) => review[f.key].status === "unreadable");
  const banner = $("banner");
  if (unreadable.length) {
    banner.hidden = false;
    banner.className = "banner bad";
    banner.innerHTML = `<span class="bi">⚠️</span><div><b>Unreadable — retake photo in brighter light</b>
      Label Check will not guess the ${unreadable.map((f) => f.label.toLowerCase()).join(", ")}.
      ${esc(unreadable[0].reason)} Final sign-off stays blocked until the photo is retaken or a person reads the pack and types the value.</div>`;
  } else if (d.signed_off) {
    banner.hidden = false;
    banner.className = "banner ok";
    banner.innerHTML = `<span class="bi">✅</span><div><b>Label check signed off</b>Every field was confirmed by a person against the photo.</div>`;
  } else {
    banner.hidden = true;
  }

  $("fields").innerHTML = a.fields.map((f) => {
    const r = review[f.key];
    const st = r.status;
    const editing = state.editing === f.key;
    let valueHtml;
    if (st === "unreadable" && !r.value) {
      valueHtml = `<div class="fvalue missing">Unreadable — retake photo in brighter light</div>`;
    } else {
      valueHtml = `<div class="fvalue">${esc(r.value ?? "Not found")}</div>`;
    }
    let reason = f.reason;
    if (r.human === "confirmed") reason = "Confirmed by a person against the crop.";
    if (r.human === "corrected") reason = `Corrected by a person. VisionPsy2 read: ${f.model_value ?? "nothing"}.`;
    const actions = editing
      ? `<div class="edit-row"><input id="edit-${f.key}" value="${esc(r.value ?? "")}" placeholder="Type the value printed on the pack" />
           <button class="btn confirm" data-save="${f.key}">Save</button><button class="btn" data-cancel="1">Cancel</button></div>`
      : `<div class="actions">
           ${st !== "verified" ? `<button class="btn confirm" data-confirm="${f.key}" ${st === "unreadable" || !r.value ? "disabled" : ""}>Confirm</button>` : ""}
           <button class="btn" data-edit="${f.key}">${st === "unreadable" ? "Enter from pack" : "Edit / Correct"}</button>
         </div>`;
    return `<div class="field ${st}" id="field-${f.key}">
      <div class="crop"><img src="${f.crop}" alt="${esc(f.label)} crop" /></div>
      <div class="fbody">
        <div class="frow"><span class="flabel">${esc(f.label)}</span><span class="pill ${st}" id="status-${f.key}">${STATUS_TEXT[st]}</span></div>
        ${valueHtml}
        <div class="freason">${esc(reason)}</div>
        ${actions}
      </div>
    </div>`;
  }).join("");

  $("fields").querySelectorAll("[data-confirm]").forEach((b) => b.addEventListener("click", () => act("/api/review/confirm", { field: b.dataset.confirm })));
  $("fields").querySelectorAll("[data-edit]").forEach((b) => b.addEventListener("click", () => { state.editing = b.dataset.edit; renderFields(); $("edit-" + b.dataset.edit)?.focus(); }));
  $("fields").querySelectorAll("[data-cancel]").forEach((b) => b.addEventListener("click", () => { state.editing = null; renderFields(); }));
  $("fields").querySelectorAll("[data-save]").forEach((b) => b.addEventListener("click", () => {
    const v = $("edit-" + b.dataset.save).value;
    act("/api/review/correct", { field: b.dataset.save, value: v });
  }));

  const so = $("signoff");
  so.hidden = false;
  const verified = a.fields.filter((f) => review[f.key].status === "verified").length;
  const btn = $("signoffBtn");
  btn.disabled = !d.can_sign_off || d.signed_off;
  btn.textContent = d.signed_off ? "Signed off" : "Sign off label check";
  const t = $("signoffText");
  if (d.signed_off) { t.className = "signoff-text ok"; t.textContent = "Signed off by the checker."; }
  else if (unreadable.length) { t.className = "signoff-text bad"; t.textContent = "Sign-off blocked: a field is unreadable. Retake the photo or enter the value from the pack."; }
  else if (d.can_sign_off) { t.className = "signoff-text ok"; t.textContent = "All 4 fields verified by a person. Ready to sign off."; }
  else { t.className = "signoff-text"; t.textContent = `${verified} of 4 fields verified. Confirm each field against its crop.`; }
}

async function act(url, body) {
  const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ session_id: state.session, ...body }) });
  const data = await res.json();
  if (!res.ok) { alert(data.detail); return; }
  state.data = data;
  state.editing = null;
  render();
}

$("signoffBtn").addEventListener("click", () => act("/api/review/signoff", {}));

function renderInspector() {
  const a = state.data.analysis;
  const m = a.model;
  $("inspectorSummary").textContent = `${m.latency_s.toFixed(2)} s · on-device`;
  $("inspectorBody").innerHTML = `
    <dl class="kv">
      <dt>Model</dt><dd>${esc(m.id)} (Apache 2.0)</dd>
      <dt>Runtime</dt><dd>${esc(m.runtime)}</dd>
      <dt>Latency</dt><dd>${m.latency_s.toFixed(2)} s model · ${a.total_s.toFixed(2)} s total including quality checks</dd>
      <dt>Privacy</dt><dd>${esc(m.privacy)}</dd>
      <dt>Prompt</dt><dd>${esc(m.prompt)}</dd>
      <dt>Batch (model)</dt><dd>${esc(a.batch ?? "—")}</dd>
      <dt>Region locator</dt><dd>Tesseract word boxes, used only to crop regions (${a.regions_located_words} words located). Values come from VisionPsy2.</dd>
    </dl>
    <div class="flabel" style="margin-top:14px">Raw VisionPsy2 response</div>
    <pre class="raw" id="rawResponse">${esc(m.raw)}</pre>`;
}

$("fileInput").addEventListener("change", (e) => { if (e.target.files[0]) analyzeFile(e.target.files[0]); });
loadSamples();
