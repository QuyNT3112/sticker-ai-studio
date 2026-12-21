const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

// Tab switching
$$(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$(".tab-btn").forEach((b) => b.classList.remove("active"));
    $$(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`#tab-${btn.dataset.tab}`).classList.add("active");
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
function setupDropzone(dropzoneId, inputId, emptyId, wrapId, previewId, clearId, onClearExtra) {
  const dz = $(dropzoneId);
  const inp = $(inputId);
  const empty = $(emptyId);
  const wrap = $(wrapId);
  const prev = $(previewId);
  const clearBtn = $(clearId);

  const showFile = (file) => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    prev.src = url;
    empty.classList.add("hidden");
    wrap.classList.remove("hidden");
  };

  dz.addEventListener("click", (e) => {
    if (e.target !== clearBtn) inp.click();
  });
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    if (e.dataTransfer.files.length) {
      inp.files = e.dataTransfer.files;
      showFile(inp.files[0]);
      if (onClearExtra) onClearExtra();
    }
  });
  inp.addEventListener("change", () => {
    if (inp.files.length) {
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
