"use strict";
const $ = (id) => document.getElementById(id);
const token = document.querySelector('meta[name="studio-token"]').content;
const state = { images: [], index: -1, image: null, result: null, region: null, view: "original", busy: false, model: null, cuda: false, imageRequest: 0 };
const canvas = $("imageCanvas");
const ctx = canvas.getContext("2d");
let toastTimer, dragStart = null, browseTarget = null, browseParent = null;

async function api(path, data) {
  const options = { headers: { "X-Studio-Token": token } };
  if (data !== undefined) { options.method = "POST"; options.headers["Content-Type"] = "application/json"; options.body = JSON.stringify(data); }
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({ error: `请求失败 (${response.status})，请检查终端窗口。` }));
  if (!response.ok) throw new Error(body.error || `请求失败 (${response.status})`);
  return body;
}
function asset(path) { return `${path}${path.includes("?") ? "&" : "?"}token=${encodeURIComponent(token)}`; }
function toast(message, error = false) {
  clearTimeout(toastTimer); $("toast").textContent = message; $("toast").className = error ? "error" : ""; $("toast").hidden = false;
  toastTimer = setTimeout(() => { $("toast").hidden = true; }, error ? 10000 : 4500);
}
function report(error) { toast(error.message || String(error), true); }
function ready() {
  $("generateButton").disabled = state.busy || !state.model || !state.image || !state.region || !($("defectName").value.trim() || $("englishPrompt").value.trim());
  $("resultTab").disabled = state.busy || !state.result;
  $("clearRegion").disabled = state.busy || !state.region;
  $("previousImage").disabled = state.busy || state.index <= 0;
  $("nextImage").disabled = state.busy || state.index >= state.images.length - 1;
  $("translateButton").disabled = state.busy || !$("defectName").value.trim();
  $("readyHint").textContent = !state.model ? "请先加载 SD3 模型" : !state.image ? "请选择一张图片" : !state.region ? "在原图上拖动鼠标，框选需要生成的位置" : "生成结果自动另存，原始图片保持不变";
}
function setBusy(value) {
  state.busy = value;
  document.querySelectorAll("[data-lock]").forEach((element) => { element.disabled = value; });
  ready();
}
async function runJob(path, data) {
  setBusy(true); $("jobProgress").hidden = false; $("progressFill").style.width = "0%"; $("jobMessage").textContent = "正在准备…";
  $("cancelButton").hidden = path !== "/api/generate";
  try {
    const { job_id: id } = await api(path, data);
    while (true) {
      const current = await api("/api/state");
      if (!current.job || current.job.id !== id) throw new Error("任务状态发生变化，请刷新页面后重试。");
      const job = current.job;
      $("progressFill").style.width = `${job.progress}%`; $("jobMessage").textContent = job.message;
      if (job.status === "done") return job.result;
      if (job.status === "error" || job.status === "cancelled") throw new Error(job.message);
      await new Promise((resolve) => setTimeout(resolve, 800));
    }
  } finally { setBusy(false); $("cancelButton").hidden = true; }
}
function modelChanged() { state.model = null; $("modelStatus").textContent = "待加载"; $("modelStatus").className = "tag"; ready(); }
$("loadModel").onclick = async () => {
  if (!state.cuda && $("memoryMode").value !== "cpu") { report(new Error("当前环境是 CPU 版 PyTorch。请先安装 CUDA 版本，或选择“仅 CPU”（非常慢）。安装说明见使用文档。")); return; }
  modelChanged();
  try {
    state.model = await runJob("/api/load", { model_path: $("modelPath").value, memory_mode: $("memoryMode").value });
    $("modelStatus").textContent = "已就绪"; $("modelStatus").className = "tag ready"; $("loadedModel").textContent = `已加载：${state.model.path}`; toast("模型已加载，可以开始生成。"); ready();
  } catch (error) { report(error); }
};
["modelPath", "memoryMode"].forEach((id) => { $(id).addEventListener("input", modelChanged); });

async function browse(path) {
  $("browseError").textContent = "";
  try {
    const result = await api(`/api/browse?path=${encodeURIComponent(path || "")}`);
    $("browsePath").value = result.path; browseParent = result.parent;
    $("folderEntries").replaceChildren(); $("shortcuts").replaceChildren();
    result.shortcuts.forEach((item) => { const button = document.createElement("button"); button.textContent = item.name; button.onclick = () => browse(item.path); $("shortcuts").append(button); });
    result.entries.forEach((item) => {
      const button = document.createElement("button"); button.className = "folder-entry";
      const icon = document.createElement("span"); icon.textContent = item.directory ? "▱" : "◇";
      button.append(icon, document.createTextNode(item.name));
      button.onclick = () => item.directory ? browse(item.path) : choosePath(item.path);
      $("folderEntries").append(button);
    });
    if (!$("folderEntries").children.length) { const text = document.createElement("p"); text.className = "hint"; text.textContent = "当前文件夹没有可进入的子目录。可以选择此文件夹。"; $("folderEntries").append(text); }
  } catch (error) { $("browseError").textContent = error.message; }
}
function choosePath(path) {
  $(browseTarget).value = path; $("folderDialog").close();
  if (browseTarget === "modelPath") modelChanged();
  if (browseTarget === "imageFolder") readFolder().catch(report);
}
document.querySelectorAll("[data-browse]").forEach((button) => { button.onclick = () => {
  browseTarget = button.dataset.browse; $("browserTitle").textContent = button.getAttribute("aria-label"); $("folderDialog").showModal(); browse($(browseTarget).value || "");
}; });
$("closeBrowser").onclick = () => $("folderDialog").close();
$("parentFolder").onclick = () => browse(browseParent);
$("gotoFolder").onclick = () => browse($("browsePath").value);
$("browsePath").onkeydown = (event) => { if (event.key === "Enter") browse($("browsePath").value); };
$("selectFolder").onclick = () => choosePath($("browsePath").value);

async function readFolder() {
  const result = await api("/api/folder", { path: $("imageFolder").value });
  state.images = result.images; state.index = -1; $("imageFolder").value = result.path; $("imageCount").textContent = `${result.images.length} 张`;
  $("galleryList").replaceChildren();
  result.images.forEach((item, index) => {
    const button = document.createElement("button"); button.className = "thumb"; button.dataset.lock = ""; button.title = item.name;
    const image = document.createElement("img"); image.src = asset(`/api/image/${item.id}?thumbnail=1`); image.loading = "lazy"; image.alt = item.name;
    const name = document.createElement("span"); name.textContent = item.name; button.append(image, name); button.onclick = () => selectImage(index).catch(report); $("galleryList").append(button);
  });
  await selectImage(0);
}
$("readFolder").onclick = () => readFolder().catch(report);
function loadImage(url) { return new Promise((resolve, reject) => { const image = new Image(); image.onload = () => resolve(image); image.onerror = () => reject(new Error("图片无法打开，可能已损坏或移动，请选择另一张。")); image.src = url; }); }
async function selectImage(index) {
  if (state.busy || index < 0 || index >= state.images.length) return;
  const request = ++state.imageRequest;
  const image = await loadImage(asset(`/api/image/${state.images[index].id}`));
  if (request !== state.imageRequest) return;
  state.index = index; state.image = image; state.result = null; state.region = null; state.view = "original";
  $("emptyCanvas").hidden = true; canvas.hidden = false; $("resultSummary").hidden = true;
  document.querySelectorAll(".thumb").forEach((button, item) => button.classList.toggle("active", item === index));
  $("imageInfo").textContent = `${state.images[index].name} · ${image.naturalWidth} × ${image.naturalHeight}`;
  updateView(); ready();
}
$("previousImage").onclick = () => selectImage(state.index - 1).catch(report);
$("nextImage").onclick = () => selectImage(state.index + 1).catch(report);
function draw() {
  const image = state.view === "result" && state.result ? state.result : state.image;
  if (!image) return;
  canvas.width = image.naturalWidth; canvas.height = image.naturalHeight; ctx.drawImage(image, 0, 0);
  const area = $("canvasArea");
  const scale = $("zoom").value === "fit" ? Math.min((area.clientWidth - 36) / canvas.width, (area.clientHeight - 36) / canvas.height, 1) : Number($("zoom").value);
  canvas.style.width = `${canvas.width * scale}px`; canvas.style.height = `${canvas.height * scale}px`;
  if (state.region && state.view === "original") {
    const [x, y, width, height] = state.region, ratio = Number($("defectRatio").value) / 100;
    const cx = x + width / 2, cy = y + height / 2;
    ctx.strokeStyle = "#d27944"; ctx.lineWidth = 1.5 / scale; ctx.setLineDash([5 / scale, 4 / scale]); ctx.strokeRect(x, y, width, height); ctx.setLineDash([]);
    ctx.fillStyle = "rgba(219,117,56,.25)"; ctx.fillRect(cx - width * ratio / 2, cy - height * ratio / 2, width * ratio, height * ratio);
    ctx.lineWidth = 1 / scale; ctx.strokeRect(cx - width * ratio / 2, cy - height * ratio / 2, width * ratio, height * ratio);
    ctx.beginPath(); ctx.moveTo(cx - 7 / scale, cy); ctx.lineTo(cx + 7 / scale, cy); ctx.moveTo(cx, cy - 7 / scale); ctx.lineTo(cx, cy + 7 / scale); ctx.stroke();
    $("regionInfo").textContent = `选框 ${Math.round(width)} × ${Math.round(height)} · 中心 (${Math.round(cx)}, ${Math.round(cy)})`;
  } else { $("regionInfo").textContent = state.view === "result" ? "原始分辨率 · 蒙版外像素保持不变" : "按住鼠标拖动，框选缺陷位置"; }
}
function updateView() { $("originalTab").classList.toggle("active", state.view === "original"); $("resultTab").classList.toggle("active", state.view === "result"); draw(); }
$("originalTab").onclick = () => { state.view = "original"; updateView(); };
$("resultTab").onclick = () => { state.view = "result"; updateView(); };
$("clearRegion").onclick = () => { state.region = null; state.view = "original"; updateView(); ready(); };
$("zoom").onchange = draw; window.addEventListener("resize", draw);
function point(event) { const rect = canvas.getBoundingClientRect(); return [Math.max(0, Math.min(canvas.width, (event.clientX - rect.left) * canvas.width / rect.width)), Math.max(0, Math.min(canvas.height, (event.clientY - rect.top) * canvas.height / rect.height))]; }
canvas.onpointerdown = (event) => { if (state.busy || state.view !== "original" || !state.image || event.button !== 0) return; dragStart = point(event); canvas.setPointerCapture(event.pointerId); event.preventDefault(); };
canvas.onpointermove = (event) => { if (!dragStart) return; const current = point(event); state.region = [Math.min(dragStart[0], current[0]), Math.min(dragStart[1], current[1]), Math.abs(current[0] - dragStart[0]), Math.abs(current[1] - dragStart[1])]; draw(); };
canvas.onpointerup = (event) => { if (!dragStart) return; dragStart = null; canvas.releasePointerCapture(event.pointerId); if (state.region && (state.region[2] < 8 || state.region[3] < 8)) { state.region = null; toast("选框太小，请至少框选 8 × 8 像素。", true); } draw(); ready(); };
canvas.onpointercancel = () => { dragStart = null; state.region = null; draw(); ready(); };
$("defectRatio").oninput = () => { $("ratioValue").textContent = `${$("defectRatio").value}%`; draw(); };
$("strength").oninput = () => { $("strengthValue").textContent = (Number($("strength").value) / 100).toFixed(2); };
function nameChanged() { $("englishPrompt").value = ""; $("translationInfo").textContent = "名称已更新，生成时会自动翻译。"; ready(); }
$("defectName").oninput = nameChanged; $("englishPrompt").oninput = ready;
document.querySelectorAll("[data-defect]").forEach((button) => { button.onclick = () => { $("defectName").value = button.dataset.defect; nameChanged(); }; });
async function translateName() {
  const result = await runJob("/api/translate", { name: $("defectName").value, model_dir: $("translationFolder").value, allow_download: $("allowDownload").checked });
  $("englishPrompt").value = result.prompt; $("translationInfo").textContent = `${result.english} · ${result.source}`; $("promptDetails").open = true; ready(); return result;
}
$("translateButton").onclick = () => translateName().catch(report);
$("cancelButton").onclick = () => api("/api/cancel", {}).catch(report);
$("generateButton").onclick = async () => {
  try {
    if (!$("englishPrompt").value.trim()) await translateName();
    const result = await runJob("/api/generate", {
      image_id: state.images[state.index].id, region: state.region, name: $("defectName").value,
      prompt: $("englishPrompt").value, ratio: Number($("defectRatio").value) / 100,
      strength: Number($("strength").value) / 100, steps: Number($("steps").value),
      resolution: Number($("resolution").value), guidance: Number($("guidance").value),
      seed: Number($("seed").value), output_dir: $("outputFolder").value,
    });
    state.result = await loadImage(asset(`/api/result/${result.id}`)); state.view = "result";
    $("resultSummary").hidden = false; $("savedPath").textContent = `${result.path} · 种子 ${result.seed}`;
    $("downloadResult").href = asset(`/api/result/${result.id}?download=1`); updateView(); ready(); toast("生成完成，图片已自动保存。");
  } catch (error) { report(error); }
};
$("helpButton").onclick = () => $("helpDialog").showModal(); $("closeHelp").onclick = () => $("helpDialog").close();
async function init() {
  const system = await api("/api/system"); state.cuda = system.cuda; $("deviceBadge").textContent = system.cuda ? `${system.device} · CUDA 就绪` : "CPU 测试模式 · 按层读取权重";
  if (!system.cuda) {
    $("memoryMode").value = "cpu";
    $("steps").value = "5"; $("guidance").value = "1";
    $("strength").value = "20"; $("strengthValue").textContent = "0.20";
  }
  $("deviceBadge").classList.toggle("warning", !system.cuda);
  $("outputFolder").value = system.default_output; $("translationFolder").value = system.default_translation;
  $("modelPath").value = system.default_model;
  const current = await api("/api/state"); state.model = current.model;
  if (state.model) { $("modelPath").value = state.model.path; $("memoryMode").value = state.model.memory_mode; $("modelStatus").textContent = "已就绪"; $("modelStatus").className = "tag ready"; }
  if (current.folder) { $("imageFolder").value = current.folder; await readFolder(); }
  if (current.job && current.job.status === "running") { toast("上一次任务仍在后台运行，请等待完成后再操作。"); }
  ready();
}
init().catch(report);
