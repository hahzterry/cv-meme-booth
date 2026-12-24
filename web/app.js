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
  let latestState = null;
  let viewMode = "meme";
  let connected = false;
  let eventSource = null;
  let captureBusy = false;
  let capturedUrl = null;
  let capturedInfo = null;
  const byId = (id) => document.getElementById(id);
  const escapeHTML = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
  const poseName = (m) => viewMode === "guest" ? (m.guest_name || m.name) : m.name;
  const searchText = byId("poseSearch");
  const photoDialog = byId("photoDialog");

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

  const camControl = document.getElementById("camControl");
  const btnCamSource = document.getElementById("btnCamSource");
  const camSourceLabel = document.getElementById("camSourceLabel");
  const camPopover = document.getElementById("camPopover");
  const btnRefreshCams = document.getElementById("btnRefreshCams");
  const localCamList = document.getElementById("localCamList");
  const phoneQrBox = document.getElementById("phoneQrBox");
  const phoneConnBadge = document.getElementById("phoneConnBadge");
  const phoneUrlText = document.getElementById("phoneUrlText");
  const btnUsePhoneWeb = document.getElementById("btnUsePhoneWeb");
  const btnStopPhoneSrv = document.getElementById("btnStopPhoneSrv");
  const camUrlInput = document.getElementById("camUrlInput");
  const btnConnectUrl = document.getElementById("btnConnectUrl");
  const usbStatusChips = document.getElementById("usbStatusChips");
  const usbInstallMsg = document.getElementById("usbInstallMsg");
  const usbHints = document.getElementById("usbHints");
  const usbFacingSel = document.getElementById("usbFacingSel");
  const btnInstallAndroidUsb = document.getElementById("btnInstallAndroidUsb");
  const btnStartAndroidUsb = document.getElementById("btnStartAndroidUsb");
  const btnStopAndroidUsb = document.getElementById("btnStopAndroidUsb");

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
    if (!connected) { showToast("Start the local booth server to use camera controls."); return; }
    try {
      const res = await fetch("/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ key, value }),
      });
      if (!res.ok) throw new Error("Control request failed");
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      if (data.toast) showToast(data.toast);
      return data;
    } catch (_) {
      showToast("Could not send command to the local server");
    }
  }

  // ==================== Camera Source Picker (Local + Mode A URL + Mode B Phone QR + Mode C Android USB) ====================
  let camPollTimer = null;

  function renderCamerasInfo(info) {
    if (!info) return;
    if (info.active_label) {
      camSourceLabel.textContent = info.active_label;
    }

    // 1. Local cameras list
    const locals = info.local || [];
    localCamList.innerHTML = "";
    if (!locals.length) {
      localCamList.innerHTML = `<div class="res-pop-hint">No local cameras found.</div>`;
    } else {
      locals.forEach((c) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "cam-item" + (info.active_source === c.id ? " active" : "");
        const tag = c.virtual ? `${c.path} · Virtual` : c.path;
        btn.innerHTML = `<span>${escapeHTML(c.name)}</span><span class="cam-item-sub">${escapeHTML(tag)}</span>`;
        btn.addEventListener("click", async () => {
          const resp = await sendControl("camera_source", c.id);
          if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
          closeCamPopover();
        });
        localCamList.appendChild(btn);
      });
    }

    // 2. Mode B — Phone Browser QR + HTTPS
    const ph = info.phone || {};
    if (ph.running && ph.qr_svg) {
      const qrImage = document.createElement("img");
      qrImage.alt = "Scan to connect phone camera";
      qrImage.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(ph.qr_svg);
      phoneQrBox.replaceChildren(qrImage);
      phoneUrlText.textContent = ph.url || "—";
    } else if (!ph.running) {
      phoneQrBox.textContent = "Phone server is off";
      phoneUrlText.textContent = "Open this tab or use the button below to enable HTTPS /phone";
    }
    phoneConnBadge.classList.toggle("connected", Boolean(ph.connected));
    phoneConnBadge.textContent = ph.connected ? `Connected · ${ph.phone_fps || 0} fps` : (ph.running ? "Waiting for QR scan..." : "Off");

    // 3. Mode A — Last URL
    if (info.last_url && !camUrlInput.value) {
      camUrlInput.value = info.last_url;
    }

    // 4. Mode C — Android USB (Linux scrcpy + auto distro installer)
    const usb = info.android_usb || {};
    const distro = usb.distro || {};
    const distroLabel = distro.name ? `${distro.name}${distro.pkg_manager ? " · " + distro.pkg_manager : ""}` : "Linux";
    usbStatusChips.innerHTML = "";
    const chipItems = [
      [distroLabel, Boolean(usb.supported_os)],
      ["adb", Boolean(usb.has_adb)],
      ["scrcpy", Boolean(usb.has_scrcpy)],
      ["v4l2loopback", Boolean(usb.sinks && usb.sinks.length)],
      [`USB (${(usb.adb_devices || []).length})`, Boolean(usb.adb_devices && usb.adb_devices.length)],
    ];
    chipItems.forEach(([lbl, ok]) => {
      const sp = document.createElement("span");
      sp.className = "usb-chip" + (ok ? " ok" : "");
      sp.textContent = `${lbl}: ${ok ? "OK" : "Missing"}`;
      usbStatusChips.appendChild(sp);
    });

    if (usbInstallMsg) {
      const stName = usb.install_state || "idle";
      const msgTxt = usb.install_message || "";
      if (stName !== "idle" && msgTxt) {
        usbInstallMsg.textContent = msgTxt;
        usbInstallMsg.classList.remove("hidden", "is-done", "is-error");
        if (stName === "done") usbInstallMsg.classList.add("is-done");
        else if (stName === "error") usbInstallMsg.classList.add("is-error");
      } else {
        usbInstallMsg.classList.add("hidden");
      }
    }

    usbHints.innerHTML = "";
    (usb.hints || []).forEach((h) => {
      const div = document.createElement("div");
      div.className = "usb-hint-code";
      div.textContent = h;
      usbHints.appendChild(div);
    });

    const isInstalling = Boolean(usb.installing);
    const needsSetup = Boolean(usb.supported_os && (usb.needs_install || usb.needs_modprobe));
    if (btnInstallAndroidUsb) {
      btnInstallAndroidUsb.classList.toggle("hidden", !needsSetup && !isInstalling);
      btnInstallAndroidUsb.disabled = isInstalling;
      if (isInstalling) {
        btnInstallAndroidUsb.textContent = "Installing...";
      } else if (usb.needs_install) {
        btnInstallAndroidUsb.textContent = `Install packages (${distro.name || "Linux"})`;
      } else {
        btnInstallAndroidUsb.textContent = "Load virtual camera";
      }
    }
    btnStartAndroidUsb.disabled = isInstalling;
    btnStopAndroidUsb.classList.toggle("hidden", !usb.running);
    btnStartAndroidUsb.textContent = usb.running ? "Restart USB camera" : "Start USB camera";
  }

  async function fetchCamerasInfo() {
    try {
      const r = await fetch("/api/cameras");
      if (r.ok) renderCamerasInfo(await r.json());
    } catch (_) {}
  }

  function openCamPopover() {
    resPopover.classList.add("hidden");
    camPopover.classList.remove("hidden");
    btnCamSource.setAttribute("aria-expanded", "true");
    fetchCamerasInfo();
    clearInterval(camPollTimer);
    camPollTimer = setInterval(fetchCamerasInfo, 1800);
  }

  function closeCamPopover() {
    camPopover.classList.add("hidden");
    btnCamSource.setAttribute("aria-expanded", "false");
    clearInterval(camPollTimer);
    camPollTimer = null;
  }

  btnCamSource.addEventListener("click", () => {
    if (camPopover.classList.contains("hidden")) openCamPopover();
    else closeCamPopover();
  });

  document.querySelectorAll("[data-cam-tab]").forEach((tab) => {
    tab.addEventListener("click", async () => {
      const target = tab.dataset.camTab;
      document.querySelectorAll("[data-cam-tab]").forEach((t) => t.classList.toggle("active", t === tab));
      document.querySelectorAll("[data-cam-pane]").forEach((p) => p.classList.toggle("hidden", p.dataset.camPane !== target));
      if (target === "phone") {
        // Auto-start companion HTTPS phone server so QR code appears immediately!
        const resp = await sendControl("phone_server", "start");
        if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
        else fetchCamerasInfo();
      } else {
        fetchCamerasInfo();
      }
    });
  });

  btnRefreshCams.addEventListener("click", async () => {
    const resp = await sendControl("refresh_cameras", "1");
    if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
    else fetchCamerasInfo();
  });

  btnUsePhoneWeb.addEventListener("click", async () => {
    const resp = await sendControl("camera_source", "phone_web");
    if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
  });

  btnStopPhoneSrv.addEventListener("click", async () => {
    const resp = await sendControl("phone_server", "stop");
    if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
  });

  btnConnectUrl.addEventListener("click", async () => {
    const u = camUrlInput.value.trim();
    if (!u) {
      showToast("Enter a camera stream URL (e.g. http://192.168.1.x:8080/video)");
      return;
    }
    const resp = await sendControl("camera_source", `url:${u}`);
    if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
    closeCamPopover();
  });

  camUrlInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") btnConnectUrl.click();
  });

  if (btnInstallAndroidUsb) {
    btnInstallAndroidUsb.addEventListener("click", async () => {
      const resp = await sendControl("camera_source", "android_usb_install");
      if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
    });
  }

  btnStartAndroidUsb.addEventListener("click", async () => {
    const resp = await sendControl("camera_source", `android_usb:${usbFacingSel.value}`);
    if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
  });

  btnStopAndroidUsb.addEventListener("click", async () => {
    const resp = await sendControl("camera_source", "android_usb_stop");
    if (resp && resp.cameras) renderCamerasInfo(resp.cameras);
  });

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
      opt.textContent = PRESET_LABELS[key] || `${camW}×${camH} (Custom)`;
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
      showToast("Enter valid width (160–3840) and height (120–2160)");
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
    if (!camPopover.classList.contains("hidden") && !camControl.contains(e.target)) {
      closeCamPopover();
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
  btnSnap.addEventListener("click", capturePhoto);
  const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  function clearCapture() {
    if (capturedUrl) URL.revokeObjectURL(capturedUrl);
    capturedUrl = null;
    capturedInfo = null;
    byId("photoPreview").removeAttribute("src");
  }
  photoDialog.addEventListener("close", clearCapture);
  byId("closePhoto").addEventListener("click", () => photoDialog.close());
  byId("retakePhoto").addEventListener("click", () => { photoDialog.close(); clearCapture(); capturePhoto(); });
  function download(url, name) {
    const link = document.createElement("a");
    link.href = url; link.download = name; document.body.appendChild(link); link.click(); link.remove();
  }
  byId("downloadPhoto").addEventListener("click", () => {
    if (capturedUrl) download(capturedUrl, "meme-booth-" + Date.now() + ".jpg");
  });
  byId("downloadCard").addEventListener("click", async () => {
    if (!capturedUrl || !capturedInfo) return;
    try {
      const img = byId("photoPreview");
      await img.decode();
      const c = document.createElement("canvas"); c.width = 750; c.height = 1050;
      const ctx = c.getContext("2d");
      ctx.fillStyle = "#110e15"; ctx.fillRect(0,0,750,1050);
      ctx.fillStyle = "#EB5EA0"; ctx.fillRect(24,24,702,1002);
      ctx.fillStyle = "#110e15"; ctx.fillRect(31,31,688,988);
      const x=50,y=112,w=650,h=735;
      const scale = Math.max(w/img.naturalWidth,h/img.naturalHeight);
      ctx.save(); ctx.beginPath(); ctx.rect(x,y,w,h); ctx.clip();
      ctx.drawImage(img,x+(w-img.naturalWidth*scale)/2,y+(h-img.naturalHeight*scale)/2,img.naturalWidth*scale,img.naturalHeight*scale); ctx.restore();
      ctx.fillStyle = "#EB5EA0"; ctx.font = "bold 28px system-ui"; ctx.textAlign = "center";
      ctx.fillText("MEME BOOTH STUDIO",375,77,650);
      ctx.fillStyle = "#FFFFFF"; ctx.font = "bold 42px system-ui";
      ctx.fillText(capturedInfo.pose,375,918,650);
      ctx.fillStyle = "#efc4cf"; ctx.font = "26px system-ui";
      ctx.fillText(capturedInfo.event || "EVENT PORTRAIT",375,968,650);
      const blob = await new Promise(resolve => c.toBlob(resolve,"image/png"));
      if (!blob) throw new Error("Unable to export card");
      const url = URL.createObjectURL(blob); download(url,"meme-booth-card-"+Date.now()+".png");
      setTimeout(() => URL.revokeObjectURL(url),30000);
    } catch (_) { showToast("Unable to create your card. Please retake the photo."); }
  });
  async function capturePhoto() {
    if (!connected) { showToast("Connect the local booth camera to take a photo."); return; }
    if (captureBusy) return;
    captureBusy = true; btnSnap.disabled = true;
    const count = byId("captureCountdown");
    try {
      count.classList.remove("hidden");
      for (let n=3;n>0;n--) { count.textContent = n; await delay(1000); }
      count.textContent = "Smile!";
      const r = await fetch("/api/snapshot.jpg", { cache:"no-store" });
      if (!r.ok || !r.headers.get("Content-Type")?.includes("image/jpeg")) throw new Error("No live camera frame. Check your camera connection.");
      const blob = await r.blob();
      clearCapture();
      capturedUrl = URL.createObjectURL(blob);
      const match = latestState?.active_meme_id && catalogById[latestState.active_meme_id];
      capturedInfo = {pose:match?.guest_name || "Event Portrait", event:byId("eventName").value.trim()};
      byId("photoPreview").src = capturedUrl;
      await byId("photoPreview").decode();
      photoDialog.showModal();
    } catch (e) { clearCapture(); showToast(e.message || "Photo unavailable. Try again."); }
    finally { count.classList.add("hidden"); captureBusy = false; btnSnap.disabled = !connected; }
  }
  byId("viewMode").addEventListener("change", (e) => {
    viewMode = e.target.value;
    document.body.dataset.view = viewMode;
    byId("modeNote").textContent = viewMode === "guest" ? "Guest mode uses original portraits and neutral pose names." : "Reference images are for authorized demonstrations. Captured portraits and cards use original guest photography.";
    if (latestState) { lastShownMemeId = null; updateShowcase(latestState); }
    renderGrid(window.__lastTrainedCounts || {},lastShownMemeId);
  });
  document.body.dataset.view = viewMode;
  searchText.addEventListener("input", () => renderGrid(window.__lastTrainedCounts || {},lastShownMemeId));
  btnExitPreview.addEventListener("click", () => sendControl("preview", ""));
  btnTopExitPreview.addEventListener("click", () => sendControl("preview", ""));

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (!camPopover.classList.contains("hidden")) {
        closeCamPopover();
      } else if (!resPopover.classList.contains("hidden")) {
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
      return !["One-Hand Gestures", "Hand + Face", "Two Hands", "Facial Expressions"].includes(meme.category);
    }
    return meme.category === currentFilter;
  }

  const posePreviewDialog = byId("posePreviewDialog");
  byId("closePosePreview").addEventListener("click", () => posePreviewDialog.close());
  function showOfflinePreview(m) {
    byId("posePreviewTitle").textContent = poseName(m);
    const image = byId("posePreviewImage");
    image.classList.toggle("hidden", viewMode !== "meme");
    if (viewMode === "meme") { image.src = "./" + m.file; image.alt = m.name; }
    else { image.removeAttribute("src"); image.alt = ""; }
    byId("posePreviewInstructions").textContent = m.pose_en;
    posePreviewDialog.showModal();
  }
  function renderGrid(trainedCounts, activeId) {
    const query = searchText.value.trim().toLowerCase();
    const items = catalog.filter((m) => matchesFilter(m, trainedCounts) && [poseName(m),m.category,m.pose_en].join(" ").toLowerCase().includes(query));
    byId("poseCount").textContent = items.length + " of " + catalog.length + " poses";
    memeGrid.innerHTML = "";
    if (!items.length) { const empty = document.createElement("p"); empty.className="empty-results"; empty.textContent="No matching poses. Try another search or filter."; memeGrid.appendChild(empty); }

    items.forEach((m) => {
      const idx = String(catalog.indexOf(m) + 1).padStart(2, "0");
      const cnt = trainedCounts[m.id] || 0;
      const isThisPreview = lastManualMemeId === m.id;

      const cell = document.createElement("article");
      cell.className = "pose-cell" + (activeId === m.id ? " is-live" : "");
      cell.dataset.memeId = m.id;

      cell.innerHTML = `
        <div class="cell-top">
          ${viewMode === "meme" ? `<img class="cell-thumb" src="./${escapeHTML(m.file)}" alt="${escapeHTML(m.name)}" loading="lazy" />` : `<span class="cell-thumb pose-icon" aria-hidden="true">${{"Facial Expressions":"◉","One-Hand Gestures":"✦","Two Hands":"✳","Hand + Face":"◈","Full Body":"◇","Held Cup":"✧","Hands + Head":"◉","Two-Hand Motion":"↕"}[m.category] || "✦"}</span>`}
          <div class="cell-meta">
            <div class="cell-index-row">
              <span class="cell-num">#${idx}</span>
              <span class="cell-cat">${escapeHTML(m.category)}</span>
              ${cnt >= 5 ? `<span class="cell-trained">${Number(cnt)} samples</span>` : ""}
            </div>
            <div class="cell-name">${escapeHTML(poseName(m))}</div>
          </div>
        </div>
        <p class="cell-pose">${escapeHTML(m.pose_en)}</p>
        <div class="cell-actions">
          <button class="cell-btn btn-teach" data-act="record" ${connected ? "" : "disabled title=\"Requires local booth server\""}>Train pose</button>
          <button class="cell-btn ${isThisPreview ? "btn-preview-active" : ""}" data-act="preview">${isThisPreview ? "Exit preview" : "Preview"}</button>
          ${cnt > 0 ? `<button class="cell-btn btn-clear" data-act="clear" title="Clear training samples">Clear</button>` : ""}
        </div>
      `;

      cell.querySelector('[data-act="record"]').addEventListener("click", () => sendControl("record", m.id));
      cell.querySelector('[data-act="preview"]').addEventListener("click", () => {
        if (!connected) { showOfflinePreview(m); return; }
        sendControl("preview", lastManualMemeId === m.id ? "" : m.id);
      });
      const clr = cell.querySelector('[data-act="clear"]');
      if (clr) clr.addEventListener("click", () => { if (confirm("Clear training for this pose?")) sendControl("clear_train", m.id); });

      memeGrid.appendChild(cell);
    });
  }

  // ==================== Live SSE State Sync ====================
  function updateShowcase(state) {
    latestState = state;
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
    if (state.camera_label) {
      camSourceLabel.textContent = state.camera_label;
    }

    const locked = Boolean(shownId);
    liveLed.classList.toggle("is-live", locked || Boolean(state.job));
    camCard.classList.toggle("triggered", locked);
    stage.classList.toggle("has-meme", locked);
    vfTallyTag.textContent = isPreview ? "Previewing" : (locked ? "Pose matched" : "Waiting for pose");

    statusText.textContent = state.toast || state.reason || "Waiting for a hand, body or cup pose...";
    statusDot.classList.toggle("active", locked);
    holdFill.style.width = `${Math.round((state.hold_progress || 0) * 100)}%`;

    if (dbgOn) {
      dbgHands.textContent = `Hands: ${state.hands}`;
      dbgGesture.textContent = `Gesture: ${state.ml_gestures || "—"}`;
      dbgGesture.classList.toggle("chip-active", Boolean(state.gesture_active));
      if (dbgEmotion) dbgEmotion.textContent = `Expression: ${state.top_emotion || "—"}${state.is_talking ? " (speaking)" : ""}`;
      if (dbgAU) dbgAU.textContent = `AU: ${state.active_aus || "—"}`;
      dbgCup.textContent = `Cup: ${state.cups}${state.cup_held ? " (held)" : ""}`;
      dbgRaw.textContent = `Raw: ${state.raw_meme_id || "—"} (${Math.round((state.confidence || 0) * 100)}%)`;
    }

    if (state.job) {
      jobOverlay.classList.remove("hidden");
      jobOverlay.classList.toggle("prep", state.job.phase === "prep");
      jobBadge.textContent = state.job.phase === "prep" ? "Get ready" : "Recording samples";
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
      memeImg.classList.toggle("hidden", viewMode !== "meme");
      byId("guestMatch").classList.toggle("hidden", viewMode !== "guest");
      byId("guestMatchName").textContent = info.guest_name || info.name;
      byId("guestMatchTitle").textContent = isPreview ? "Pose preview" : "Pose matched";

      if (shownId !== lastShownMemeId) {
        memeImg.style.animation = "none";
        if (viewMode === "meme") memeImg.src = `./${info.file}`;
        void memeImg.offsetWidth;
        memeImg.style.animation = "";
      }

      memeTitle.textContent = poseName(info);
      memeCategory.textContent = info.category;
      memeCategory.classList.remove("hidden");
      memePoseDesc.textContent = info.pose_en;

      if (isPreview) {
        memeSourceBadge.textContent = "Preview";
        memeSourceBadge.className = "print-source src-preview";
        memeConfTag.textContent = "";
      } else if (state.source === "personal") {
        memeSourceBadge.textContent = "Personal model";
        memeSourceBadge.className = "print-source src-personal";
        memeConfTag.textContent = `${Math.round((state.confidence || 0) * 100)}%`;
      } else {
        memeSourceBadge.textContent = "Automatic match";
        memeSourceBadge.className = "print-source src-auto";
        memeConfTag.textContent = `${Math.round((state.confidence || 0) * 100)}%`;
      }
    } else {
      memeCard.classList.add("is-idle");
      memeCard.classList.remove("active-lock");
      memeImg.classList.add("hidden");
      byId("guestMatch").classList.add("hidden");
      memeIdle.classList.remove("hidden");
      memeTitle.textContent = "Ready for your pose";
      memeCategory.classList.add("hidden");
      memePoseDesc.textContent = "Match 15 hand, body and cup poses plus 6 facial expressions. Face matching pauses while you speak.";
      memeSourceBadge.textContent = "Ready";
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

  function setConnected(value) {
    const changed = connected !== value;
    connected = value;
    document.body.dataset.connection = value ? "connected" : "offline";
    btnSnap.disabled = !value || captureBusy;
    [btnCamSource,resSelect,btnFaceExpr,btnDebug,btnCalib].forEach(el => { el.disabled = !value; });
    document.querySelectorAll("[data-mode-btn], [data-engine-btn]").forEach(el => { el.disabled = !value; });
    const camera = byId("camStream");
    camera.classList.toggle("hidden", !value);
    byId("offlineCamera").classList.toggle("hidden", value);
    if (value && !camera.getAttribute("src")) camera.setAttribute("src","/cam.mjpg");
    if (!value) {
      camera.removeAttribute("src");
      liveLed.classList.remove("is-live");
      statusText.textContent = "Catalog preview · Start the local Python booth for live matching";
      vfTallyTag.textContent = "Preview only";
    }
    if (changed) renderGrid(window.__lastTrainedCounts || {}, lastShownMemeId);
  }
  function useCatalog(items) {
    if (!Array.isArray(items) || !items.length) return;
    catalog = items;
    catalogById = Object.fromEntries(catalog.map(m => [m.id,m]));
    indexTitle.textContent = catalog.length + " poses & expressions";
    filterAllBtn.textContent = "All (" + catalog.length + ")";
    renderGrid(window.__lastTrainedCounts || {},lastShownMemeId);
  }
  async function connectBooth() {
    // A static host can return HTML on missing API routes. Never treat that as a live booth.
    try {
      const res = await fetch("/api/catalog", {cache:"no-store"});
      if (!res.ok) throw new Error("No local booth");
      const items = await res.json();
      if (!Array.isArray(items) || items.length !== 21) throw new Error("No local booth");
      useCatalog(items);
      const r = await fetch("/api/state", {cache:"no-store"});
      if (!r.ok) throw new Error("No local booth");
      const state = await r.json();
      if (!state || typeof state !== "object" || Array.isArray(state)) throw new Error("Invalid local state");
      if (Object.keys(state).length) { setConnected(true); updateShowcase(state); }
      eventSource = new EventSource("/events");
      eventSource.onmessage = ev => {
        try {
          const data = JSON.parse(ev.data);
          if (data && typeof data === "object" && Object.keys(data).length) { setConnected(true); updateShowcase(data); }
        } catch (_) {}
      };
      eventSource.onerror = () => {
        setConnected(false);
        eventSource.close();
        eventSource = null;
        setTimeout(connectBooth, 3000);
      };
    } catch (_) { setConnected(false); setTimeout(connectBooth,3000); }
  }
  useCatalog(window.MEME_BOOTH_CATALOG || []);
  setConnected(false);
  // Browsing the web folder as a file does not require a local API.
  if (window.location?.protocol !== "file:") connectBooth();
})();
