const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

// Tab switching
$$(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$(".tab-btn").forEach((b) => b.classList.remove("active"));
    $$(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`#tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "data") {
      loadDataDashboard();
    }
  });
});

// System info polling
async function refreshSystemInfo() {
  try {
    const res = await fetch("/api/system-info");
    const data = await res.json();
    const gpu = data.gpu_name || "CPU Mode";
    const vram = data.cuda_available ? `${data.vram_used_gb}/${data.vram_total_gb} GB VRAM` : "No CUDA";
    const active = data.active_model ? ` | Model: ${data.active_model}` : "";
    $("#sys-text").textContent = `${gpu} (${vram})${active}`;
  } catch {
    $("#sys-text").textContent = "Không kết nối được backend";
  }
}
refreshSystemInfo();

$("#btn-unload").addEventListener("click", async () => {
  await fetch("/api/model/unload", { method: "POST" });
  refreshSystemInfo();
});

// Helper for drag & drop file input
let studioRefLocalUrl = null;
let videoSelectedFile = null;
function setupDropzone(dropzoneId, inputId, emptyId, wrapId, previewId, clearId, onClearExtra, onFileSelected) {
  const dz = $(dropzoneId);
  const inp = $(inputId);
  const empty = $(emptyId);
  const wrap = $(wrapId);
  const prev = $(previewId);
  const clearBtn = $(clearId);
  if (!dz || !inp || !empty || !wrap || !prev || !clearBtn) return;

  const showFile = (file) => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    prev.src = url;
    empty.classList.add("hidden");
    wrap.classList.remove("hidden");
    if (onFileSelected) onFileSelected(file);
  };

  dz.addEventListener("click", (e) => {
    if (e.target !== clearBtn) inp.click();
  });
  ["dragenter", "dragover"].forEach((evt) => {
    dz.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dz.classList.add("dragover");
    });
  });
  dz.addEventListener("dragleave", (e) => {
    e.preventDefault();
    e.stopPropagation();
    dz.classList.remove("dragover");
  });
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    e.stopPropagation();
    dz.classList.remove("dragover");
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files.length) {
      const file = files[0];
      try {
        const dt = new DataTransfer();
        dt.items.add(file);
        inp.files = dt.files;
      } catch {
        // Fallback: keep file reference in callback even if browser blocks inp.files assignment
      }
      showFile(file);
      if (onClearExtra) onClearExtra();
    }
  });
  inp.addEventListener("change", () => {
    if (inp.files && inp.files.length) {
      showFile(inp.files[0]);
      if (onClearExtra) onClearExtra();
    }
  });
  clearBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    inp.value = "";
    prev.src = "";
    wrap.classList.add("hidden");
    empty.classList.remove("hidden");
    if (onFileSelected) onFileSelected(null);
    if (onClearExtra) onClearExtra();
  });
}

setupDropzone(
  "#studio-dropzone",
  "#studio-ref-file",
  "#studio-ref-empty",
  "#studio-ref-preview-wrap",
  "#studio-ref-preview",
  "#studio-ref-clear",
  () => { studioRefLocalUrl = null; }
);

setupDropzone(
  "#search-dropzone",
  "#search-ref-file",
  "#search-ref-empty",
  "#search-ref-preview-wrap",
  "#search-ref-preview",
  "#search-ref-clear"
);

// Sliders live labels
$("#border-px").addEventListener("input", (e) => ($("#border-val").textContent = e.target.value));
$("#ip-adapter-scale").addEventListener("input", (e) => ($("#ip-scale-val").textContent = Number(e.target.value).toFixed(2)));
$("#strength").addEventListener("input", (e) => ($("#strength-val").textContent = Number(e.target.value).toFixed(2)));
$("#img-guidance").addEventListener("input", (e) => ($("#img-guid-val").textContent = Number(e.target.value).toFixed(1)));
$("#min-similarity").addEventListener("input", (e) => ($("#sim-val").textContent = e.target.value));

// Pose preset chips
$$("#pose-presets .chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    $("#studio-prompt").value = chip.dataset.prompt;
  });
});

// Model hints
const MODEL_HINTS = {
  "sdxl-ip-adapter": "Giữ nguyên nhân vật/nét vẽ từ ảnh mẫu và tạo động tác mới theo prompt (~8 giây).",
  "sdxl-turbo": "Nhanh (4-8 steps), sắc nét, thích hợp tạo sticker mới từ prompt.",
  "instruct-pix2pix": "Chỉnh sửa theo câu lệnh (bắt buộc tải ảnh mẫu lên).",
  "flux-kontext": "Bám sát nhân vật & động tác nhất (4-bit NF4). Yêu cầu có HF_TOKEN trong .env.",
};
$("#model-select").addEventListener("change", (e) => {
  $("#model-hint").textContent = MODEL_HINTS[e.target.value] || "";
});

// Generate / Edit Sticker
$("#btn-generate").addEventListener("click", async () => {
  const prompt = $("#studio-prompt").value.trim();
  if (!prompt) {
    alert("Vui lòng nhập prompt hoặc yêu cầu chỉnh sửa động tác!");
    return;
  }

  const sizes = Array.from($$("input[name='sizes']:checked")).map((c) => c.value);
  if (!sizes.length) {
    alert("Vui lòng chọn ít nhất 1 kích thước!");
    return;
  }

  const fd = new FormData();
  fd.append("prompt", prompt);
  fd.append("model_key", $("#model-select").value);
  fd.append("sizes", sizes.join(","));
  fd.append("remove_bg", $("#remove-bg").checked);
  fd.append("border_px", $("#border-px").value);
  fd.append("sharpen", $("#sharpen").checked);
  fd.append("enhance_prompt", $("#enhance-prompt").checked);
  fd.append("ip_adapter_scale", $("#ip-adapter-scale").value);
  fd.append("strength", $("#strength").value);
  fd.append("image_guidance_scale", $("#img-guidance").value);
  fd.append("seed", $("#seed").value);
  fd.append("output_format", $("#output-format").value);

  const fileInput = $("#studio-ref-file");
  if (fileInput.files.length) {
    fd.append("reference_image", fileInput.files[0]);
  } else if (studioRefLocalUrl) {
    fd.append("reference_local_url", studioRefLocalUrl);
  }

  const btn = $("#btn-generate");
  const status = $("#studio-status");
  btn.disabled = true;
  status.className = "status-box";
  status.textContent = "⏳ Đang tải model & xử lý trên GPU... (Lần đầu chạy có thể mất vài phút để tải model về ổ D:)";
  status.classList.remove("hidden");

  try {
    const res = await fetch("/api/sticker/generate", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Lỗi tạo sticker");

    status.textContent = `✅ Hoàn tất trong ${data.elapsed_sec}s | Model: ${data.model} | Seed: ${data.seed} | Prompt AI: "${data.prompt_used}"`;
    $("#btn-sticker-zip").href = `/api/sticker/download-zip/${data.batch_id}`;
    $("#btn-sticker-zip").classList.remove("hidden");

    const grid = $("#studio-results");
    grid.innerHTML = data.files
      .map(
        (f) => `
      <div class="sticker-card">
        <div class="img-box checkerboard">
          <img src="${f.url}" alt="${f.size}x${f.size}" />
        </div>
        <div class="meta">
          <strong>${f.size}×${f.size}px</strong>
          <a class="btn-secondary" href="${f.url}" download="${f.filename}">⬇ Tải về</a>
        </div>
      </div>`
      )
      .join("");
    refreshSystemInfo();
  } catch (err) {
    status.className = "status-box error";
    status.textContent = `❌ ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

// Animated Sticker / Image-to-GIF (Preset + Offline AnimateDiff-Lightning)
setupDropzone(
  "#anim-dropzone",
  "#anim-ref-file",
  "#anim-ref-empty",
  "#anim-ref-preview-wrap",
  "#anim-ref-preview",
  "#anim-ref-clear"
);

const ANIM_MODE_HINTS = {
  preset: "Tải ảnh sticker tĩnh lên, chọn kiểu chuyển động mượt mà (nhún nhảy, lắc lư, đập nhẹ...) — giữ nguyên 100% nét gốc.",
  ai_img2img: "Tải ảnh lên + mô tả chuyển động. AI (AnimateDiff-Lightning) sẽ tạo chuyển động mới tự nhiên từ ảnh mẫu.",
  text: "Tạo sticker chuyển động hoàn toàn mới từ prompt chữ bằng AnimateDiff-Lightning offline.",
};

function updateAnimModeUI() {
  const mode = $("#anim-mode").value;
  $("#anim-mode-hint").textContent = ANIM_MODE_HINTS[mode] || "";
  $("#anim-image-group").classList.toggle("hidden", mode === "text");
  $("#anim-preset-group").classList.toggle("hidden", mode !== "preset");
  $("#anim-ai-group").classList.toggle("hidden", mode === "preset");
  $("#anim-strength-wrap").classList.toggle("hidden", mode !== "ai_img2img");
  $("#anim-interp-wrap").classList.toggle("hidden", mode === "preset");
  $("#anim-enhance-wrap").classList.toggle("hidden", mode === "preset");
  $("#anim-advanced-wrap").classList.toggle("hidden", mode === "preset");
  updateAnimAuraColorUI();
}
function updateAnimAuraColorUI() {
  const mode = $("#anim-mode").value;
  const preset = $("#anim-motion-preset").value;
  const isAura = mode === "preset" && preset.startsWith("aura_") && !preset.startsWith("aura_rainbow");
  $("#anim-aura-color-wrap").classList.toggle("hidden", !isAura);
}
$("#anim-mode").addEventListener("change", updateAnimModeUI);
$("#anim-motion-preset").addEventListener("change", updateAnimAuraColorUI);
updateAnimModeUI();

$("#anim-border-px").addEventListener("input", (e) => ($("#anim-border-val").textContent = e.target.value));
$("#anim-intensity").addEventListener("input", (e) => ($("#anim-intensity-val").textContent = Number(e.target.value).toFixed(1)));
$("#anim-strength").addEventListener("input", (e) => ($("#anim-strength-val").textContent = Number(e.target.value).toFixed(2)));
$$("#anim-presets .chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    $("#anim-prompt").value = chip.dataset.prompt;
  });
});

$("#btn-anim-generate").addEventListener("click", async () => {
  const mode = $("#anim-mode").value;
  const prompt = $("#anim-prompt").value.trim();
  const refFile = $("#anim-ref-file").files[0];

  if ((mode === "preset" || mode === "ai_img2img") && !refFile) {
    alert("Vui lòng tải lên 1 ảnh sticker để tạo GIF / WebP!");
    return;
  }
  if (mode === "text" && !prompt) {
    alert("Vui lòng nhập prompt mô tả sticker chuyển động!");
    return;
  }

  const fd = new FormData();
  fd.append("anim_mode", mode);
  fd.append("prompt", prompt);
  fd.append("motion_preset", $("#anim-motion-preset").value);
  fd.append("aura_color", $("#anim-aura-color").value);
  fd.append("intensity", $("#anim-intensity").value);
  fd.append("strength", $("#anim-strength").value);
  fd.append("model_key", $("#anim-model").value);
  fd.append("num_frames", $("#anim-num-frames").value);
  fd.append("fps", $("#anim-fps").value);
  fd.append("output_size", $("#anim-size").value);
  fd.append("loop_mode", $("#anim-loop-mode").value);
  fd.append("smooth_interp", $("#anim-smooth-interp").checked);
  fd.append("remove_bg", $("#anim-remove-bg").checked);
  fd.append("border_px", $("#anim-border-px").value);
  fd.append("sharpen", $("#anim-sharpen").checked);
  fd.append("enhance_prompt", $("#anim-enhance").checked);
  fd.append("guidance_scale", $("#anim-guidance").value);
  fd.append("seed", $("#anim-seed").value);
  if (refFile && mode !== "text") {
    fd.append("reference_image", refFile);
  }

  const btn = $("#btn-anim-generate");
  const status = $("#anim-status");
  const qaBox = $("#anim-qa-box");
  const dlBar = $("#anim-download-bar");
  btn.disabled = true;
  dlBar.classList.add("hidden");
  qaBox.classList.add("hidden");
  status.className = "status-box";
  status.textContent = mode === "preset"
    ? "⏳ Đang tách nền, tạo chuyển động mượt và xuất GIF/WebP..."
    : "⏳ Đang tạo chuyển động bằng AnimateDiff-Lightning trên GPU, kiểm tra frame lỗi & làm mượt quang học...";
  status.classList.remove("hidden");

  try {
    const res = await fetch("/api/animated/generate", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Lỗi tạo sticker chuyển động");

    const qa = data.qa || {};
    status.textContent = `✅ Hoàn tất trong ${data.elapsed_sec}s | ${data.raw_frames} frame gốc → ${data.total_frames} frame mượt @ ${data.fps} FPS | Chế độ: ${data.mode}`;

    qaBox.className = "qa-box";
    qaBox.innerHTML = `
      <span>🛡️ Độ mượt chuyển động: <strong>${qa.smoothness_score ?? 100}/100</strong></span>
      <span>🔧 Frame lỗi đã tự sửa: <strong>${qa.bad_frames_repaired ?? 0}</strong></span>
      <span>📊 Sai khác TB/Max: <strong>${qa.mean_frame_diff ?? 0} / ${qa.max_frame_diff ?? 0}</strong></span>
    `;
    qaBox.classList.remove("hidden");

    const now = new Date();
    const pad2 = (n) => String(n).padStart(2, "0");
    const stamp = `${now.getFullYear()}${pad2(now.getMonth() + 1)}${pad2(now.getDate())}_${pad2(now.getHours())}${pad2(now.getMinutes())}${pad2(now.getSeconds())}`;
    const label = (data.motion_preset || data.mode || "sticker").replace(/[^a-zA-Z0-9_-]+/g, "_");
    const baseName = `sticker_${label}_${data.batch_id}_${stamp}`;

    const gifLink = $("#btn-anim-gif");
    const webpLink = $("#btn-anim-webp");
    const zipLink = $("#btn-anim-zip");
    gifLink.href = data.files.gif;
    gifLink.setAttribute("download", `${baseName}.gif`);
    webpLink.href = data.files.webp;
    webpLink.setAttribute("download", `${baseName}.webp`);
    zipLink.href = data.files.frames_zip;
    zipLink.setAttribute("download", `${baseName}_frames.zip`);
    dlBar.classList.remove("hidden");

    const frameCards = Array.from({ length: data.total_frames }, (_, idx) => {
      const n = idx + 1;
      const num3 = String(n).padStart(3, "0");
      const frameFile = `frame_${num3}.png`;
      const frameUrl = `/api/animated/frame/${data.batch_id}/${frameFile}`;
      const dlName = `${baseName}_${frameFile}`;
      return `
        <div class="sticker-card">
          <div class="img-box checkerboard" style="height: 120px; padding: 6px;">
            <img src="${frameUrl}" alt="Frame ${n}" loading="lazy" />
          </div>
          <div class="meta" style="padding: 6px 8px;">
            <strong>Frame #${n}</strong>
            <a class="btn-secondary" href="${frameUrl}" download="${dlName}" style="padding: 4px 8px;">⬇ Tải</a>
          </div>
        </div>`;
    }).join("");

    $("#anim-results").innerHTML = `
      <div class="anim-preview-grid">
        <div class="sticker-card">
          <div class="img-box checkerboard" style="height: 280px;">
            <img src="${data.files.gif}?t=${Date.now()}" alt="Animated GIF" />
          </div>
          <div class="meta">
            <strong>GIF động (Tương thích cao)</strong>
            <span>${data.total_frames} frame</span>
          </div>
        </div>
        <div class="sticker-card">
          <div class="img-box checkerboard" style="height: 280px;">
            <img src="${data.files.webp}?t=${Date.now()}" alt="Animated WebP" />
          </div>
          <div class="meta">
            <strong>WebP động (RGBA mượt)</strong>
            <span>${data.output_size}×${data.output_size}px</span>
          </div>
        </div>
      </div>
      <div class="sticker-card mt-12">
        <div class="meta">
          <strong>Bảng kiểm tra Keyframes (Contact Sheet)</strong>
          <a class="btn-secondary" href="${data.files.contact_sheet}" download="${baseName}_contact_sheet.png" style="padding: 4px 10px;">⬇ Tải Contact Sheet</a>
        </div>
        <div class="checkerboard" style="padding: 10px; text-align: center;">
          <img src="${data.files.contact_sheet}?t=${Date.now()}" alt="Keyframes Contact Sheet" style="max-width: 100%; border-radius: 6px;" />
        </div>
      </div>
      <div class="sticker-card mt-12">
        <div class="meta">
          <strong>Tải riêng từng Frame (${data.total_frames} ảnh PNG nền trong suốt)</strong>
          <a class="btn-secondary" href="${data.files.frames_zip}" download="${baseName}_frames.zip" style="padding: 4px 10px;">📦 Tải tất cả (.ZIP)</a>
        </div>
        <div class="sticker-results" style="padding: 12px; grid-template-columns: repeat(auto-fill, minmax(125px, 1fr)); gap: 10px;">
          ${frameCards}
        </div>
      </div>
    `;
    refreshSystemInfo();
  } catch (err) {
    status.className = "status-box error";
    status.textContent = `❌ ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

// ==================== BATCH RESIZE & RENAME (GIF / WebP) ====================
let resizeQueue = []; // [{ id, file, url }]
let resizeSeqCounter = 0;

function sanitizePartJS(name, fallback = "sticker") {
  const cleaned = String(name || "")
    .replace(/[<>:"/\\|?*\x00-\x1f]/g, "_")
    .trim()
    .replace(/\s+/g, "_")
    .replace(/_+/g, "_")
    .replace(/^[._ ]+|[._ ]+$/g, "");
  return cleaned || fallback;
}

function getResizeDateStr() {
  const d = new Date();
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}`;
}

function formatPreviewFilename(pattern, origName, index, targetW, targetH, outFmt, usedNames, dateStr) {
  const lastDot = origName.lastIndexOf(".");
  const origStem = lastDot > 0 ? origName.slice(0, lastDot) : origName;
  const origExt = lastDot > 0 ? origName.slice(lastDot + 1).toLowerCase() : "gif";
  const ext = outFmt === "keep" ? (origExt === "webp" ? "webp" : "gif") : outFmt;
  const pat = (pattern || "").trim() || "{name}_{w}x{h}";
  const safeOrig = sanitizePartJS(origStem, `sticker_${index}`);

  let rendered = pat.replace(/\{([a-zA-Z_]+)(?::([^{}]+))?\}/g, (match, key, fmt) => {
    const map = {
      name: safeOrig,
      n: index,
      w: targetW,
      h: targetH,
      orig_w: "W",
      orig_h: "H",
      date: dateStr,
      ext,
    };
    if (!(key in map)) return match;
    const val = map[key];
    if (key === "n" && fmt) {
      const m = fmt.match(/^0?(\d+)d$/);
      if (m) return String(val).padStart(parseInt(m[1], 10), "0");
    }
    return String(val);
  });
  rendered = rendered.replace(/\.(gif|webp)$/i, "");
  const safeStem = sanitizePartJS(rendered, `sticker_${index}`);
  let candidate = `${safeStem}.${ext}`;
  let c = 2;
  while (usedNames.has(candidate.toLowerCase())) {
    candidate = `${safeStem}_${c}.${ext}`;
    c++;
  }
  usedNames.add(candidate.toLowerCase());
  return candidate;
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function escapeHtml(s) {
  return String(s || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderResizeQueue() {
  const listEl = $("#resize-queue-list");
  const countEl = $("#resize-queue-count");
  const clearBtn = $("#btn-resize-clear");

  if (!resizeQueue.length) {
    countEl.textContent = "Chưa chọn file nào";
    clearBtn.classList.add("hidden");
    listEl.innerHTML = "";
    return;
  }

  countEl.textContent = `Đã chọn ${resizeQueue.length} file (xem trước tên mới bên dưới)`;
  clearBtn.classList.remove("hidden");

  const pattern = $("#resize-pattern").value;
  const startIdx = parseInt($("#resize-start-index").value, 10) || 0;
  const targetW = parseInt($("#resize-width").value, 10) || 240;
  const targetH = parseInt($("#resize-height").value, 10) || 240;
  const outFmt = $("#resize-output-format").value;
  const dateStr = getResizeDateStr();
  const used = new Set();

  listEl.innerHTML = resizeQueue
    .map((item, i) => {
      const previewName = formatPreviewFilename(
        pattern,
        item.file.name,
        startIdx + i,
        targetW,
        targetH,
        outFmt,
        used,
        dateStr
      );
      return `
        <div class="resize-queue-item">
          <img class="resize-queue-thumb checkerboard" src="${item.url}" alt="" />
          <div class="resize-queue-names">
            <span class="resize-queue-orig" title="${escapeHtml(item.file.name)}">${escapeHtml(item.file.name)} • ${formatBytes(item.file.size)}</span>
            <span class="resize-queue-new" title="${escapeHtml(previewName)}">→ ${escapeHtml(previewName)}</span>
          </div>
          <button type="button" class="btn-danger-sm btn-resize-remove" data-id="${item.id}" title="Bỏ file này">✕</button>
        </div>`;
    })
    .join("");

  $$(".btn-resize-remove").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = Number(btn.dataset.id);
      const found = resizeQueue.find((x) => x.id === id);
      if (found) URL.revokeObjectURL(found.url);
      resizeQueue = resizeQueue.filter((x) => x.id !== id);
      renderResizeQueue();
    });
  });
}

function addFilesToResizeQueue(fileList) {
  const accepted = [];
  for (const f of fileList) {
    const ext = f.name.split(".").pop().toLowerCase();
    if (ext === "gif" || ext === "webp" || f.type === "image/gif" || f.type === "image/webp") {
      accepted.push(f);
    }
  }
  if (!accepted.length) {
    alert("Vui lòng chọn file .GIF hoặc .WebP!");
    return;
  }
  for (const f of accepted) {
    resizeQueue.push({
      id: ++resizeSeqCounter,
      file: f,
      url: URL.createObjectURL(f),
    });
  }
  renderResizeQueue();
}

const resizeDropzone = $("#resize-dropzone");
const resizeFileInput = $("#resize-files");
resizeDropzone.addEventListener("click", () => resizeFileInput.click());
resizeDropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  resizeDropzone.classList.add("dragover");
});
resizeDropzone.addEventListener("dragleave", () => resizeDropzone.classList.remove("dragover"));
resizeDropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  resizeDropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) addFilesToResizeQueue(e.dataTransfer.files);
});
resizeFileInput.addEventListener("change", () => {
  if (resizeFileInput.files.length) {
    addFilesToResizeQueue(resizeFileInput.files);
    resizeFileInput.value = "";
  }
});

$("#btn-resize-clear").addEventListener("click", () => {
  resizeQueue.forEach((x) => URL.revokeObjectURL(x.url));
  resizeQueue = [];
  renderResizeQueue();
});

$("#resize-quality").addEventListener("input", (e) => {
  $("#resize-quality-val").textContent = e.target.value;
});

$$("#resize-size-presets .chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    $("#resize-width").value = chip.dataset.w;
    $("#resize-height").value = chip.dataset.h;
    renderResizeQueue();
  });
});

$$("#resize-pattern-presets .chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    $("#resize-pattern").value = chip.dataset.pat;
    renderResizeQueue();
  });
});

["#resize-pattern", "#resize-start-index", "#resize-width", "#resize-height", "#resize-output-format"].forEach((sel) => {
  $(sel).addEventListener("input", renderResizeQueue);
  $(sel).addEventListener("change", renderResizeQueue);
});

$("#btn-resize-run").addEventListener("click", async () => {
  if (!resizeQueue.length) {
    alert("Vui lòng chọn ít nhất 1 file GIF hoặc WebP!");
    return;
  }

  const fd = new FormData();
  for (const item of resizeQueue) {
    fd.append("files", item.file, item.file.name);
  }
  fd.append("width", $("#resize-width").value || "240");
  fd.append("height", $("#resize-height").value || "240");
  fd.append("fit_mode", $("#resize-fit-mode").value);
  fd.append("output_format", $("#resize-output-format").value);
  fd.append("rename_pattern", $("#resize-pattern").value || "{name}_{w}x{h}");
  fd.append("start_index", $("#resize-start-index").value || "1");
  fd.append("webp_quality", $("#resize-quality").value || "90");
  fd.append("sharpen", $("#resize-sharpen").checked);
  fd.append("zip_name", $("#resize-zip-name").value.trim());

  const btn = $("#btn-resize-run");
  const status = $("#resize-status");
  const zipBtn = $("#btn-resize-zip");
  btn.disabled = true;
  zipBtn.classList.add("hidden");
  status.className = "status-box";
  status.textContent = `⏳ Đang resize ${resizeQueue.length} file GIF/WebP động (giữ nguyên toàn bộ frame & chuyển động)...`;
  status.classList.remove("hidden");

  try {
    const res = await fetch("/api/resize/batch", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Lỗi resize hàng loạt");

    const errNote = data.error_count ? ` | ⚠️ Lỗi: ${data.error_count} file` : "";
    status.textContent = `✅ Hoàn tất ${data.success_count}/${data.total_input} file trong ${data.elapsed_sec}s${errNote} | ZIP: ${data.zip_filename}`;
    zipBtn.href = data.zip_url;
    zipBtn.setAttribute("download", data.zip_filename);
    zipBtn.classList.remove("hidden");

    const grid = $("#resize-results");
    grid.innerHTML = data.results
      .map(
        (r) => `
      <div class="sticker-card">
        <div class="img-box checkerboard">
          <img src="${r.url}?t=${Date.now()}" alt="${escapeHtml(r.new_filename)}" />
        </div>
        <div class="resize-card-info">
          <strong title="${escapeHtml(r.new_filename)}">${escapeHtml(r.new_filename)}</strong>
          <span>${r.orig_w}×${r.orig_h} → <b>${r.width}×${r.height}px</b> (${r.format.toUpperCase()})</span>
          <span>${r.n_frames} frame • ${(r.total_duration_ms / 1000).toFixed(2)}s • ${formatBytes(r.size_bytes)}</span>
        </div>
        <div class="meta">
          <span class="tag-ok">Giữ full chuyển động</span>
          <a class="btn-secondary" href="${r.url}" download="${escapeHtml(r.new_filename)}">⬇ Tải</a>
        </div>
      </div>`
      )
      .join("");
  } catch (err) {
    status.className = "status-box error";
    status.textContent = `❌ ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

// ==================== EXTRACT FRAMES (GIF / WebP / MP4) ====================
let extractSelectedFile = null;
let extractPreviewUrl = null;
let extractAllFrames = [];

function clearExtractSelection() {
  if (extractPreviewUrl) {
    URL.revokeObjectURL(extractPreviewUrl);
    extractPreviewUrl = null;
  }
  extractSelectedFile = null;
  $("#extract-file").value = "";
  $("#extract-preview-img").src = "";
  $("#extract-preview-img").classList.add("hidden");
  const vid = $("#extract-preview-vid");
  vid.pause();
  vid.removeAttribute("src");
  vid.load();
  vid.classList.add("hidden");
  $("#extract-file-meta").textContent = "";
  $("#extract-preview-wrap").classList.add("hidden");
  $("#extract-empty").classList.remove("hidden");
}

function showExtractFile(file) {
  if (!file) return;
  if (extractPreviewUrl) URL.revokeObjectURL(extractPreviewUrl);
  extractSelectedFile = file;
  extractPreviewUrl = URL.createObjectURL(file);

  const isVideo = /\.(mp4|mov|m4v|webm)$/i.test(file.name) || (file.type || "").startsWith("video/");
  const imgEl = $("#extract-preview-img");
  const vidEl = $("#extract-preview-vid");
  if (isVideo) {
    imgEl.classList.add("hidden");
    vidEl.src = extractPreviewUrl;
    vidEl.classList.remove("hidden");
  } else {
    vidEl.pause();
    vidEl.classList.add("hidden");
    imgEl.src = extractPreviewUrl;
    imgEl.classList.remove("hidden");
  }
  $("#extract-file-meta").textContent = `${file.name} • ${formatBytes(file.size)}`;
  $("#extract-empty").classList.add("hidden");
  $("#extract-preview-wrap").classList.remove("hidden");
}

const extractDz = $("#extract-dropzone");
const extractInp = $("#extract-file");
extractDz.addEventListener("click", (e) => {
  if (e.target !== $("#extract-clear")) extractInp.click();
});
extractDz.addEventListener("dragover", (e) => {
  e.preventDefault();
  extractDz.classList.add("dragover");
});
extractDz.addEventListener("dragleave", () => extractDz.classList.remove("dragover"));
extractDz.addEventListener("drop", (e) => {
  e.preventDefault();
  extractDz.classList.remove("dragover");
  if (e.dataTransfer.files.length) showExtractFile(e.dataTransfer.files[0]);
});
extractInp.addEventListener("change", () => {
  if (extractInp.files.length) showExtractFile(extractInp.files[0]);
});
$("#extract-clear").addEventListener("click", (e) => {
  e.stopPropagation();
  clearExtractSelection();
});

function renderExtractFramesGrid(frames, limit) {
  const shown = limit ? frames.slice(0, limit) : frames;
  const grid = $("#extract-results");
  grid.innerHTML = shown
    .map(
      (f) => `
    <div class="sticker-card">
      <div class="img-box checkerboard" style="height:160px;">
        <img src="${f.url}" alt="${escapeHtml(f.filename)}" loading="lazy" />
      </div>
      <div class="meta">
        <strong title="${escapeHtml(f.filename)}" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:130px;">#${f.index} • ${escapeHtml(f.filename)}</strong>
        <a class="btn-secondary" href="${f.url}" download="${escapeHtml(f.filename)}">⬇</a>
      </div>
    </div>`
    )
    .join("");

  const moreWrap = $("#extract-more-wrap");
  if (limit && frames.length > limit) {
    $("#btn-extract-show-all").textContent = `Hiện tất cả ${frames.length} frame (đang hiện ${limit})`;
    moreWrap.classList.remove("hidden");
  } else {
    moreWrap.classList.add("hidden");
  }
}

$("#btn-extract-show-all").addEventListener("click", () => {
  renderExtractFramesGrid(extractAllFrames, 0);
});

$("#btn-extract-run").addEventListener("click", async () => {
  if (!extractSelectedFile) {
    alert("Vui lòng chọn file GIF, WebP động hoặc MP4!");
    return;
  }

  const fd = new FormData();
  fd.append("file", extractSelectedFile, extractSelectedFile.name);
  fd.append("output_format", $("#extract-format").value);
  fd.append("every_n", $("#extract-every-n").value || "1");
  fd.append("max_frames", $("#extract-max-frames").value || "300");
  fd.append("name_prefix", $("#extract-prefix").value.trim());

  const btn = $("#btn-extract-run");
  const status = $("#extract-status");
  const zipBtn = $("#btn-extract-zip");
  btn.disabled = true;
  zipBtn.classList.add("hidden");
  $("#extract-more-wrap").classList.add("hidden");
  status.className = "status-box";
  status.textContent = "⏳ Đang tách frame và đóng gói file ZIP...";
  status.classList.remove("hidden");

  try {
    const res = await fetch("/api/frames/extract", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Lỗi tách frame");

    extractAllFrames = data.frames || [];
    status.textContent = `✅ Hoàn tất trong ${data.elapsed_sec}s | ${data.source_format.toUpperCase()} ${data.width}×${data.height}px (${data.duration_sec}s @ ${data.fps} FPS) | Đã tách ${data.extracted_count}/${data.total_source_frames} frame → ${data.zip_filename} (${formatBytes(data.zip_bytes)})`;
    zipBtn.href = data.zip_url;
    zipBtn.setAttribute("download", data.zip_filename);
    zipBtn.classList.remove("hidden");

    renderExtractFramesGrid(extractAllFrames, 60);
  } catch (err) {
    status.className = "status-box error";
    status.textContent = `❌ ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

// 2D Vector Code Sticker
$$("#vec-presets .chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    $("#vec-prompt").value = chip.dataset.prompt;
    $("#vec-svg-code").value = "";
  });
});

async function runVectorSticker(useCodeOnly) {
  const prompt = $("#vec-prompt").value.trim();
  const svgCode = useCodeOnly ? $("#vec-svg-code").value.trim() : "";
  if (!useCodeOnly && !prompt) {
    alert("Vui lòng nhập yêu cầu đồ hoạ 2D!");
    return;
  }
  if (useCodeOnly && !svgCode) {
    alert("Ô mã SVG đang trống!");
    return;
  }

  const fd = new FormData();
  fd.append("prompt", prompt);
  fd.append("svg_code", svgCode);
  fd.append("sizes", $("#vec-sizes").value || "512,1024");
  fd.append("border_px", $("#vec-border").value || "16");

  const status = $("#vec-status");
  status.className = "status-box";
  status.textContent = "⏳ Đang render đồ hoạ 2D Vector...";
  status.classList.remove("hidden");

  try {
    const res = await fetch("/api/vector/sticker", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Lỗi render SVG");

    $("#vec-svg-code").value = data.svg_code;
    status.textContent = `✅ Hoàn tất trong ${data.elapsed_sec}s! Bạn có thể sửa trực tiếp mã SVG bên trái rồi bấm "Render từ Code đang sửa".`;
    $("#btn-vec-zip").href = `/api/sticker/download-zip/${data.batch_id}`;
    $("#btn-vec-zip").classList.remove("hidden");

    $("#vec-results").innerHTML = data.files
      .map(
        (f) => `
      <div class="sticker-card">
        <div class="img-box checkerboard">
          <img src="${f.url}" alt="${f.size}x${f.size}" />
        </div>
        <div class="meta">
          <strong>${f.size}×${f.size}px</strong>
          <a class="btn-secondary" href="${f.url}" download="${f.filename}">⬇ Tải về</a>
        </div>
      </div>`
      )
      .join("");
  } catch (err) {
    status.className = "status-box error";
    status.textContent = `❌ ${err.message}`;
  }
}

$("#btn-vec-gen").addEventListener("click", () => runVectorSticker(false));
$("#btn-vec-render").addEventListener("click", () => runVectorSticker(true));

// AI Visual Search
$("#btn-search").addEventListener("click", async () => {
  const keyword = $("#search-keyword").value.trim();
  const refFile = $("#search-ref-file").files[0];
  if (!keyword && !refFile) {
    alert("Vui lòng nhập từ khoá hoặc tải lên ảnh mẫu!");
    return;
  }

  const fd = new FormData();
  fd.append("keyword", keyword);
  fd.append("use_vlm", $("#use-vlm").checked);
  fd.append("include_pinterest", $("#src-pinterest").checked);
  fd.append("include_web", $("#src-web").checked);
  fd.append("min_similarity", $("#min-similarity").value);
  fd.append("top_k", $("#top-k").value);
  if (refFile) fd.append("reference_image", refFile);

  const btn = $("#btn-search");
  const status = $("#search-status");
  btn.disabled = true;
  status.className = "status-box";
  status.textContent = "⏳ AI đang tự sinh từ khoá đa dạng, quét Pinterest/Web và so sánh độ tương đồng...";
  status.classList.remove("hidden");
  $("#btn-search-zip").classList.add("hidden");

  try {
    const res = await fetch("/api/search/visual", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Lỗi tìm kiếm");

    status.textContent = `✅ Đã quét ${data.total_scanned} ảnh, lọc ra ${data.returned_count} ảnh giống nhất.`;
    $("#search-meta").textContent = `Từ khoá AI tự sinh (${data.expanded_queries.length}):`;
    $("#expanded-queries").innerHTML = data.expanded_queries
      .map((q) => `<span class="chip chip-static">🔎 ${q}</span>`)
      .join("");

    if (data.returned_count > 0) {
      $("#btn-search-zip").href = `/api/search/download-zip/${data.search_id}`;
      $("#btn-search-zip").classList.remove("hidden");
    }

    const grid = $("#search-results");
    if (!data.results.length) {
      grid.innerHTML = `<div class="empty-state">Không tìm thấy ảnh nào đạt ngưỡng tương đồng. Hãy thử giảm ngưỡng % xuống.</div>`;
    } else {
      grid.innerHTML = data.results
        .map(
          (item) => `
        <div class="search-card">
          <div class="thumb">
            <img src="${item.local_url}" alt="Match" loading="lazy" />
            <span class="badge-src">${item.source}</span>
            ${item.similarity !== undefined ? `<span class="badge-sim">${item.similarity}% giống</span>` : ""}
          </div>
          <div class="info">
            <div><strong>${item.width}×${item.height}</strong></div>
            <div>Từ khoá: ${item.matched_query}</div>
          </div>
          <div class="actions">
            <a class="btn-secondary" href="${item.local_url}" download="${item.filename}">⬇ Tải</a>
            <button type="button" class="btn-secondary btn-use-studio" data-url="${item.local_url}">🎨 Sửa Sticker</button>
          </div>
        </div>`
        )
        .join("");

      $$(".btn-use-studio").forEach((b) => {
        b.addEventListener("click", () => {
          studioRefLocalUrl = b.dataset.url;
          $("#studio-ref-file").value = "";
          $("#studio-ref-preview").src = studioRefLocalUrl;
          $("#studio-ref-empty").classList.add("hidden");
          $("#studio-ref-preview-wrap").classList.remove("hidden");
          $$(".tab-btn")[0].click();
        });
      });
    }
    refreshSystemInfo();
  } catch (err) {
    status.className = "status-box error";
    status.textContent = `❌ ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

// ==================== DATA PIPELINE & CATALOG ====================
async function loadDataDashboard() {
  try {
    const res = await fetch("/api/data/summary");
    const s = await res.json();
    $("#kpi-total").textContent = s.total_assets;
    $("#kpi-anim").textContent = s.animated_assets;
    $("#kpi-mb").textContent = `${s.total_mb} MB`;
    $("#kpi-dups").textContent = `${s.duplicate_files} (${s.duplicate_groups} nhóm)`;
    $("#kpi-reclaim").textContent = `${s.reclaimable_mb} MB`;
    $("#kpi-corrupt").textContent = s.corrupt_assets;

    const colBody = $("#tbl-collections");
    colBody.innerHTML = s.by_collection.length
      ? s.by_collection
          .map(
            (c) => `<tr>
              <td><strong>${c.collection}</strong></td>
              <td>${c.asset_type}</td>
              <td>${c.count}</td>
              <td>${c.animated_count}</td>
              <td>${c.size_mb}</td>
            </tr>`
          )
          .join("")
      : `<tr><td colspan="5" class="muted">Chưa có dữ liệu — bấm "Quét &amp; Nạp ETL".</td></tr>`;

    const psBody = $("#tbl-pipeline-stats");
    psBody.innerHTML = s.pipeline_stats.length
      ? s.pipeline_stats
          .map(
            (p) => `<tr>
              <td><strong>${p.pipeline_name}</strong></td>
              <td>${p.model_key}</td>
              <td>${p.success_runs}/${p.total_runs}</td>
              <td>${p.avg_elapsed_sec ?? "-"}</td>
              <td>${p.avg_smoothness ?? "-"}</td>
              <td>${p.total_repaired_frames}</td>
            </tr>`
          )
          .join("")
      : `<tr><td colspan="6" class="muted">Chưa ghi nhận lần chạy nào.</td></tr>`;

    const runsBody = $("#tbl-recent-runs");
    runsBody.innerHTML = s.recent_runs.length
      ? s.recent_runs
          .map(
            (r) => `<tr>
              <td>${(r.created_at || "").replace("T", " ").slice(0, 19)}</td>
              <td><strong>${r.pipeline_name}</strong></td>
              <td>${r.model_key || "-"}</td>
              <td title="${(r.prompt_raw || "").replace(/"/g, "&quot;")}">${(r.prompt_raw || "-").slice(0, 38)}</td>
              <td class="${r.status === "success" ? "tag-ok" : "tag-err"}">${r.status}</td>
              <td>${r.elapsed_sec ?? "-"}</td>
              <td>${r.total_frames ?? r.output_count ?? "-"}</td>
              <td>${r.smoothness_score ?? "-"}</td>
            </tr>`
          )
          .join("")
      : `<tr><td colspan="8" class="muted">Chưa có log chạy pipeline.</td></tr>`;

    await loadCatalogAssets();
  } catch (err) {
    console.error("Failed to load data dashboard:", err);
  }
}

async function loadCatalogAssets() {
  const type = $("#data-filter-type").value;
  const q = $("#data-search-q").value.trim();
  const params = new URLSearchParams({ limit: "100" });
  if (type) params.set("asset_type", type);
  if (q) params.set("q", q);

  const res = await fetch(`/api/data/assets?${params.toString()}`);
  const data = await res.json();
  const body = $("#tbl-assets");
  body.innerHTML = data.assets.length
    ? data.assets
        .map(
          (a) => `<tr>
            <td><strong>${a.filename}</strong></td>
            <td>${a.collection}</td>
            <td>${a.asset_type}</td>
            <td>${(a.format || "-").toUpperCase()}</td>
            <td>${a.width}×${a.height}</td>
            <td>${a.n_frames}</td>
            <td>${(a.file_size_bytes / 1024).toFixed(1)}</td>
            <td><code>${(a.sha256 || "").slice(0, 10)}</code></td>
            <td class="${a.is_corrupt ? "tag-err" : "tag-ok"}">${a.is_corrupt ? "LỖI" : "OK"}</td>
          </tr>`
        )
        .join("")
    : `<tr><td colspan="9" class="muted">Không tìm thấy tài sản nào khớp bộ lọc.</td></tr>`;
}

$("#btn-data-filter").addEventListener("click", loadCatalogAssets);
$("#data-filter-type").addEventListener("change", loadCatalogAssets);

$("#btn-data-scan").addEventListener("click", async () => {
  const btn = $("#btn-data-scan");
  const status = $("#data-status");
  btn.disabled = true;
  status.className = "status-box";
  status.textContent = "⏳ Đang chạy ETL: quét toàn bộ thư mục stickers/ & outputs/, kiểm tra toàn vẹn & tính SHA-256 / dHash...";
  status.classList.remove("hidden");
  try {
    const res = await fetch("/api/data/scan", { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Lỗi ETL scan");
    status.textContent = `✅ Hoàn tất ETL trong ${data.elapsed_sec}s | Đã lập chỉ mục: ${data.scanned} file | Hỏng: ${data.corrupt} | Dọn bản ghi cũ: ${data.pruned_stale}`;
    await loadDataDashboard();
  } catch (err) {
    status.className = "status-box error";
    status.textContent = `❌ ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

// ==================== TAB: IMAGE TO VIDEO (MP4) ====================
setupDropzone(
  "#video-dropzone",
  "#video-input-file",
  "#video-input-empty",
  "#video-input-preview-wrap",
  "#video-input-preview",
  "#video-input-clear",
  null,
  (f) => { videoSelectedFile = f; }
);

$("#video-motion")?.addEventListener("input", (e) => {
  $("#video-motion-val").textContent = e.target.value;
});
$("#video-noise")?.addEventListener("input", (e) => {
  $("#video-noise-val").textContent = e.target.value;
});
$("#video-steps")?.addEventListener("input", (e) => {
  $("#video-steps-val").textContent = e.target.value;
});

$("#btn-video-generate")?.addEventListener("click", async () => {
  const fileInput = $("#video-input-file");
  const status = $("#video-status");
  const btn = $("#btn-video-generate");
  const chosenFile = videoSelectedFile || (fileInput.files && fileInput.files[0]) || null;

  if (!chosenFile) {
    status.className = "status-box error";
    status.textContent = "⚠️ Vui lòng tải lên 1 bức ảnh trước khi tạo video MP4.";
    status.classList.remove("hidden");
    return;
  }

  btn.disabled = true;
  status.className = "status-box";
  status.textContent = "⏳ Đang chạy SVD-XT (fp16) + nội suy quang học DIS để xuất MP4 mượt (~60–180s trên RTX 3060)...";
  status.classList.remove("hidden");

  const fd = new FormData();
  fd.append("image", chosenFile);
  fd.append("model_key", "svd-xt");
  fd.append("resolution", $("#video-resolution").value);
  fd.append("loop_mode", $("#video-loop-mode").value);
  fd.append("motion_bucket_id", $("#video-motion").value);
  fd.append("noise_aug_strength", $("#video-noise").value);
  fd.append("interp_factor", $("#video-interp").value);
  fd.append("fps", $("#video-fps").value);
  fd.append("num_inference_steps", $("#video-steps").value);
  fd.append("seed", $("#video-seed").value || "-1");

  try {
    const res = await fetch("/api/video/generate", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Lỗi tạo video MP4");

    $("#video-result-empty").classList.add("hidden");
    $("#video-result-wrap").classList.remove("hidden");

    const player = $("#video-player");
    player.src = `${data.files.mp4}?t=${Date.now()}`;
    player.load();

    const dlMp4 = $("#video-download-mp4");
    dlMp4.href = data.files.mp4;
    dlMp4.download = data.mp4_filename || "video.mp4";

    const dlPrev = $("#video-download-preview");
    dlPrev.href = data.files.preview;
    dlPrev.download = `preview_${data.batch_id}.png`;

    $("#video-meta").textContent =
      `✅ ${data.width}×${data.height} | ${data.raw_frames}→${data.total_frames} frame (${data.interp_factor}×) @ ${data.fps} fps ` +
      `| Thời lượng: ${data.duration_sec}s | Dung lượng: ${data.size_mb} MB | Độ mượt: ${data.smoothness_score}/100 | Seed: ${data.seed} | ${data.elapsed_sec}s`;

    status.textContent = `✅ Xuất video MP4 thành công trong ${data.elapsed_sec}s!`;
    refreshSystemInfo();
  } catch (err) {
    status.className = "status-box error";
    status.textContent = `❌ ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});
