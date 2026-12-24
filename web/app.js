/* Meme Booth — Direction B (Indie Zine / Instant Photo Booth) Controller */
(() => {
  let catalog = [];
  let catalogById = {};
  let currentFilter = "all";
  let lastShownMemeId = null;
  let lastManualMemeId = null;
  let lastTrainedSig = "";
  let lastCamRes = "";
  let toastTimer = null;

  const PRESET_LABELS = {
    "640x360": "640×360 (360p)",
    "640x480": "640×480 (480p)",
    "960x540": "960×540 (540p)",
    "1280x720": "1280×720 (HD)",
    "1920x1080": "1920×1080 (Full HD)",
  };

  const stage = document.getElementById("spatialStage");
  const camCard = document.getElementById("camCard");
  const liveLed = document.getElementById("liveLed");
  const vfTallyTag = document.getElementById("vfTallyTag");
  const camResLabel = document.getElementById("camResLabel");
  const memeCard = document.getElementById("memeCard");
  const memeImg = document.getElementById("memeImg");
  const memeIdle = document.getElementById("memeIdle");
  const memeTitle = document.getElementById("memeTitle");
  const memeCategory = document.getElementById("memeCategory");
  const memePoseDesc = document.getElementById("memePoseDesc");
  const memeSourceBadge = document.getElementById("memeSourceBadge");
  const memeConfTag = document.getElementById("memeConfTag");
  const btnExitPreview = document.getElementById("btnExitPreview");
  const btnTopExitPreview = document.getElementById("btnTopExitPreview");

  const resControl = document.getElementById("resControl");
  const resSelect = document.getElementById("resSelect");
  const resPopover = document.getElementById("resPopover");
  const resWidthInput = document.getElementById("resWidthInput");
  const resHeightInput = document.getElementById("resHeightInput");
  const btnApplyCustomRes = document.getElementById("btnApplyCustomRes");
  const btnCloseCustomRes = document.getElementById("btnCloseCustomRes");

  const fpsPill = document.getElementById("fpsPill");
  const statusDot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");
  const holdFill = document.getElementById("holdFill");

  const debugChips = document.getElementById("debugChips");
  const dbgHands = document.getElementById("dbgHands");
  const dbgGesture = document.getElementById("dbgGesture");
  const dbgEmotion = document.getElementById("dbgEmotion");
  const dbgAU = document.getElementById("dbgAU");
  const dbgCup = document.getElementById("dbgCup");
  const dbgRaw = document.getElementById("dbgRaw");

  const jobOverlay = document.getElementById("jobOverlay");
  const jobBadge = document.getElementById("jobBadge");
  const jobTitle = document.getElementById("jobTitle");
  const jobSub = document.getElementById("jobSub");
  const jobFill = document.getElementById("jobFill");

  const btnFaceExpr = document.getElementById("btnFaceExpr");
  const btnDebug = document.getElementById("btnDebug");
  const btnCalib = document.getElementById("btnCalib");
  const btnSnap = document.getElementById("btnSnap");
  const indexTitle = document.getElementById("indexTitle");
  const filterAllBtn = document.getElementById("filterAllBtn");
  const memeGrid = document.getElementById("memeGrid");
  const toastEl = document.getElementById("toast");

  function showToast(msg) {
    if (!msg) return;
    toastEl.textContent = msg;
    toastEl.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.add("hidden"), 3000);
  }

  async function sendControl(key, value) {
    try {
      const res = await fetch("/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ key, value }),
      });
      const data = await res.json();
      if (data.toast) showToast(data.toast);
      return data;
    } catch (_) {
      showToast("Không gửi được lệnh tới server cục bộ");
    }
  }

  // ==================== Resolution Selector & Custom Popover ====================
  function syncResolutionDropdown(camW, camH) {
    if (!camW || !camH) return;
    const key = `${camW}x${camH}`;
    camResLabel.textContent = `${camW}×${camH}`;
    if (key === lastCamRes) return;
    lastCamRes = key;

    // Don't hijack selection while user has custom popover open
    if (!resPopover.classList.contains("hidden")) return;

    let opt = Array.from(resSelect.options).find((o) => o.value === key);
    if (!opt) {
      // Remove any previous dynamic custom resolution option before adding the active one
      const prevDyn = resSelect.querySelector('option[data-dynamic="1"]');
      if (prevDyn) prevDyn.remove();
      opt = document.createElement("option");
      opt.value = key;
      opt.dataset.dynamic = "1";
      opt.textContent = PRESET_LABELS[key] || `${camW}×${camH} (Tùy chỉnh)`;
      const customOpt = resSelect.querySelector('option[value="custom"]');
      resSelect.insertBefore(opt, customOpt);
    }
    resSelect.value = key;
    resWidthInput.value = String(camW);
    resHeightInput.value = String(camH);
  }

  function openCustomResPopover() {
    resPopover.classList.remove("hidden");
    resWidthInput.focus();
    resWidthInput.select();
  }

  function closeCustomResPopover() {
    resPopover.classList.add("hidden");
    if (lastCamRes && Array.from(resSelect.options).some((o) => o.value === lastCamRes)) {
      resSelect.value = lastCamRes;
    }
  }

  resSelect.addEventListener("change", () => {
    const val = resSelect.value;
    if (val === "custom") {
      openCustomResPopover();
      return;
    }
    resPopover.classList.add("hidden");
    sendControl("resolution", val);
  });

  function applyCustomResolution() {
    const w = parseInt(resWidthInput.value, 10);
    const h = parseInt(resHeightInput.value, 10);
    if (!Number.isFinite(w) || !Number.isFinite(h) || w < 160 || w > 3840 || h < 120 || h > 2160) {
      showToast("Nhập Rộng (160–3840) và Cao (120–2160) hợp lệ");
      return;
    }
    resPopover.classList.add("hidden");
    sendControl("resolution", `${w}x${h}`);
  }

  btnApplyCustomRes.addEventListener("click", applyCustomResolution);
  btnCloseCustomRes.addEventListener("click", closeCustomResPopover);
  [resWidthInput, resHeightInput].forEach((inp) => {
    inp.addEventListener("keydown", (e) => {
      if (e.key === "Enter") applyCustomResolution();
      if (e.key === "Escape") closeCustomResPopover();
    });
  });

  document.addEventListener("click", (e) => {
    if (!resPopover.classList.contains("hidden") && !resControl.contains(e.target)) {
      closeCustomResPopover();
    }
  });

  // ==================== Top Bar Controls ====================
  document.querySelectorAll("[data-mode-btn]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.modeBtn;
      stage.dataset.mode = mode;
      document.querySelectorAll("[data-mode-btn]").forEach((b) => b.classList.toggle("active", b === btn));
      sendControl("mode", mode);
    });
  });

  document.querySelectorAll("[data-engine-btn]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const engine = btn.dataset.engineBtn;
      document.querySelectorAll("[data-engine-btn]").forEach((b) => b.classList.toggle("active", b === btn));
      sendControl("engine", engine);
    });
  });

  btnFaceExpr.addEventListener("click", () => sendControl("toggle", "face_expr"));
  btnDebug.addEventListener("click", () => sendControl("toggle", "debug"));
  btnCalib.addEventListener("click", () => sendControl("calibrate", "1"));
  btnSnap.addEventListener("click", () => sendControl("snapshot", "1"));
  btnExitPreview.addEventListener("click", () => sendControl("preview", ""));
  btnTopExitPreview.addEventListener("click", () => sendControl("preview", ""));

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (!resPopover.classList.contains("hidden")) {
        closeCustomResPopover();
      } else if (lastManualMemeId) {
        sendControl("preview", "");
      }
    }
  });

  // ==================== Filter Tabs & 15-Pose Grid ====================
  document.querySelectorAll("#filterChips .filter-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      currentFilter = btn.dataset.filter;
      document.querySelectorAll("#filterChips .filter-tab").forEach((b) => b.classList.toggle("active", b === btn));
      renderGrid(window.__lastTrainedCounts || {}, lastShownMemeId);
    });
  });

  function matchesFilter(meme, trainedCounts) {
    if (currentFilter === "all") return true;
    if (currentFilter === "trained") return (trainedCounts[meme.id] || 0) >= 5;
    if (currentFilter === "other") {
      return !["Cử Chỉ 1 Tay", "1 Tay + Mặt", "2 Tay", "Biểu Cảm Mặt"].includes(meme.category);
    }
    return meme.category === currentFilter;
  }

  function renderGrid(trainedCounts, activeId) {
    const items = catalog.filter((m) => matchesFilter(m, trainedCounts));
    memeGrid.innerHTML = "";

    items.forEach((m) => {
      const idx = String(catalog.indexOf(m) + 1).padStart(2, "0");
      const cnt = trainedCounts[m.id] || 0;
      const isThisPreview = lastManualMemeId === m.id;

      const cell = document.createElement("article");
      cell.className = "pose-cell" + (activeId === m.id ? " is-live" : "");
      cell.dataset.memeId = m.id;

      cell.innerHTML = `
        <div class="cell-top">
          <img class="cell-thumb" src="/${m.file}" alt="${m.name}" loading="lazy" />
          <div class="cell-meta">
            <div class="cell-index-row">
              <span class="cell-num">#${idx}</span>
              <span class="cell-cat">${m.category}</span>
              ${cnt >= 5 ? `<span class="cell-trained">${cnt} mẫu</span>` : ""}
            </div>
            <div class="cell-name">${m.name}</div>
          </div>
        </div>
        <p class="cell-pose">${m.pose_vi}</p>
        <div class="cell-actions">
          <button class="cell-btn btn-teach" data-act="record">Dạy 2 giây</button>
          <button class="cell-btn ${isThisPreview ? "btn-preview-active" : ""}" data-act="preview">${isThisPreview ? "Tắt xem thử" : "Xem thử"}</button>
          ${cnt > 0 ? `<button class="cell-btn btn-clear" data-act="clear" title="Xóa mẫu đã dạy">Xóa</button>` : ""}
        </div>
      `;

      cell.querySelector('[data-act="record"]').addEventListener("click", () => sendControl("record", m.id));
      cell.querySelector('[data-act="preview"]').addEventListener("click", () => {
        sendControl("preview", lastManualMemeId === m.id ? "" : m.id);
      });
      const clr = cell.querySelector('[data-act="clear"]');
      if (clr) clr.addEventListener("click", () => sendControl("clear_train", m.id));

      memeGrid.appendChild(cell);
    });
  }

  // ==================== Live SSE State Sync ====================
  function updateShowcase(state) {
    const manualId = state.manual_meme_id || null;
    const shownId = manualId || state.active_meme_id;
    const isPreview = Boolean(manualId);
    const info = shownId ? catalogById[shownId] : null;

    if (state.mode && stage.dataset.mode !== state.mode) {
      stage.dataset.mode = state.mode;
      document.querySelectorAll("[data-mode-btn]").forEach((b) => b.classList.toggle("active", b.dataset.modeBtn === state.mode));
    }
    if (state.engine) {
      document.querySelectorAll("[data-engine-btn]").forEach((b) => b.classList.toggle("active", b.dataset.engineBtn === state.engine));
    }

    const dbgOn = Boolean(state.debug);
    btnDebug.classList.toggle("active", dbgOn);
    btnDebug.setAttribute("aria-pressed", String(dbgOn));
    debugChips.classList.toggle("hidden", !dbgOn);

    if (typeof state.face_expressions === "boolean") {
      btnFaceExpr.classList.toggle("active", state.face_expressions);
      btnFaceExpr.setAttribute("aria-pressed", String(state.face_expressions));
    }

    fpsPill.textContent = `${Math.round(state.fps || 0)} fps`;
    syncResolutionDropdown(state.cam_w, state.cam_h);

    const locked = Boolean(shownId);
    liveLed.classList.toggle("is-live", locked || Boolean(state.job));
    camCard.classList.toggle("triggered", locked);
    stage.classList.toggle("has-meme", locked);
    vfTallyTag.textContent = isPreview ? "Đang xem thử" : (locked ? "Đã khóa dáng" : "Chờ tư thế");

    statusText.textContent = state.toast || state.reason || "Đang chờ tạo dáng tay, cơ thể hoặc cầm ly...";
    statusDot.classList.toggle("active", locked);
    holdFill.style.width = `${Math.round((state.hold_progress || 0) * 100)}%`;

    if (dbgOn) {
      dbgHands.textContent = `Tay: ${state.hands}`;
      dbgGesture.textContent = `Cử chỉ: ${state.ml_gestures || "—"}`;
      if (dbgEmotion) dbgEmotion.textContent = `Cảm xúc: ${state.top_emotion || "—"}${state.is_talking ? " (nói)" : ""}`;
      if (dbgAU) dbgAU.textContent = `AU: ${state.active_aus || "—"}`;
      dbgCup.textContent = `Ly: ${state.cups}${state.cup_held ? " (đang cầm)" : ""}`;
      dbgRaw.textContent = `Thô: ${state.raw_meme_id || "—"} (${Math.round((state.confidence || 0) * 100)}%)`;
    }

    if (state.job) {
      jobOverlay.classList.remove("hidden");
      jobOverlay.classList.toggle("prep", state.job.phase === "prep");
      jobBadge.textContent = state.job.phase === "prep" ? "Chuẩn bị" : "Đang ghi mẫu";
      jobTitle.textContent = state.job.title;
      jobSub.textContent = state.job.subtitle;
      jobFill.style.width = `${Math.round((state.job.progress || 0) * 100)}%`;
    } else {
      jobOverlay.classList.add("hidden");
    }

    btnExitPreview.classList.toggle("hidden", !isPreview);
    btnTopExitPreview.classList.toggle("hidden", !isPreview);

    if (info) {
      memeCard.classList.remove("is-idle");
      memeCard.classList.add("active-lock");
      memeIdle.classList.add("hidden");
      memeImg.classList.remove("hidden");

      if (shownId !== lastShownMemeId) {
        memeImg.style.animation = "none";
        memeImg.src = `/${info.file}`;
        void memeImg.offsetWidth;
        memeImg.style.animation = "";
      }

      memeTitle.textContent = info.name;
      memeCategory.textContent = info.category;
      memeCategory.classList.remove("hidden");
      memePoseDesc.textContent = info.pose_vi;

      if (isPreview) {
        memeSourceBadge.textContent = "Xem thử";
        memeSourceBadge.className = "print-source src-preview";
        memeConfTag.textContent = "";
      } else if (state.source === "personal") {
        memeSourceBadge.textContent = "Mô hình cá nhân";
        memeSourceBadge.className = "print-source src-personal";
        memeConfTag.textContent = `${Math.round((state.confidence || 0) * 100)}%`;
      } else {
        memeSourceBadge.textContent = "Nhận diện tự động";
        memeSourceBadge.className = "print-source src-auto";
        memeConfTag.textContent = `${Math.round((state.confidence || 0) * 100)}%`;
      }
    } else {
      memeCard.classList.add("is-idle");
      memeCard.classList.remove("active-lock");
      memeImg.classList.add("hidden");
      memeIdle.classList.remove("hidden");
      memeTitle.textContent = "Chờ tạo dáng";
      memeCategory.classList.add("hidden");
      memePoseDesc.textContent = "Hỗ trợ 15 tư thế tay/cơ thể/cầm ly + 6 biểu cảm mặt (EmotiEffLib + LibreFace AU, tự khóa khi đang nói chuyện).";
      memeSourceBadge.textContent = "Sẵn sàng";
      memeSourceBadge.className = "print-source";
      memeConfTag.textContent = "";
    }

    const trainedCounts = state.trained_counts || {};
    window.__lastTrainedCounts = trainedCounts;
    const trainedSig = JSON.stringify(trainedCounts);
    const manualChanged = manualId !== lastManualMemeId;
    lastManualMemeId = manualId;

    if (trainedSig !== lastTrainedSig || manualChanged) {
      lastTrainedSig = trainedSig;
      renderGrid(trainedCounts, shownId);
    } else if (shownId !== lastShownMemeId) {
      document.querySelectorAll(".pose-cell").forEach((el) => {
        el.classList.toggle("is-live", el.dataset.memeId === shownId);
      });
    }

    lastShownMemeId = shownId;
  }

  async function init() {
    const res = await fetch("/api/catalog");
    catalog = await res.json();
    catalogById = Object.fromEntries(catalog.map((m) => [m.id, m]));
    if (indexTitle) indexTitle.textContent = `Danh mục ${catalog.length} tư thế & biểu cảm`;
    if (filterAllBtn) filterAllBtn.textContent = `Tất cả (${catalog.length})`;
    renderGrid({}, null);

    try {
      const st = await (await fetch("/api/state")).json();
      if (st && Object.keys(st).length) updateShowcase(st);
    } catch (_) {}

    const es = new EventSource("/events");
    es.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data);
        if (data && Object.keys(data).length) updateShowcase(data);
      } catch (_) {}
    };
    es.onerror = () => {
      statusText.textContent = "Đang kết nối lại server cục bộ...";
    };
  }

  init();
})();
