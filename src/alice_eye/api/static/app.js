(() => {
  "use strict";

  const DECISION_COLORS = {
    matched: "#047857",
    spoof: "#b91c1c",
    unknown: "#b45309",
    low_quality: "#475569",
  };

  const DECISION_LABELS = {
    matched: "Cocok",
    spoof: "Spoof",
    unknown: "Tidak Dikenal",
    low_quality: "Kualitas Rendah",
  };

  let attendanceRecords = [];
  let usersList = [];
  let attendanceTimer = null;
  let verifyStream = null;
  let verifyAutoTimer = null;
  let verifyBusy = false;
  let enrollStream = null;
  let enrollBlob = null;

  const $ = (id) => document.getElementById(id);

  // Theme
  function initTheme() {
    const saved = localStorage.getItem("alice_eye_theme");
    const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    const theme = saved || (prefersDark ? "dark" : "light");
    document.documentElement.setAttribute("data-theme", theme);
    $("theme-toggle").addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme");
      const next = current === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("alice_eye_theme", next);
    });
  }

  // Formatting helpers
  function escapeHtml(value) {
    return String(value ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function formatPct(score) {
    if (typeof score !== "number" || Number.isNaN(score)) return "-";
    return `${(score * 100).toFixed(1)}%`;
  }

  function formatTime(iso) {
    if (!iso) return "-";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso);
    return d.toLocaleString("id-ID", {
      day: "2-digit",
      month: "short",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }

  function showAlert(el, message, type = "error") {
    el.textContent = message;
    el.className = `alert alert-${type}`;
    el.classList.remove("hidden");
  }

  function hideAlert(el) {
    el.classList.add("hidden");
    el.textContent = "";
  }

  // Tabs
  function initTabs() {
    const tabButtons = document.querySelectorAll(".tab-btn");
    const panels = document.querySelectorAll(".panel");

    tabButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        tabButtons.forEach((b) => {
          const active = b === btn;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", String(active));
        });
        panels.forEach((p) => {
          const active = p.id === `panel-${target}`;
          p.classList.toggle("active", active);
          p.hidden = !active;
        });

        if (target !== "verify") stopVerifyWebcam();
        if (target !== "enroll") stopEnrollWebcam();
        if (target === "attendance") loadAttendance();
        if (target === "enroll") loadUsers();
      });
    });
  }

  // Health & Status
  async function loadSystemStatus() {
    const dot = $("health-dot");
    const label = $("health-label");
    const modelInfo = $("model-info");

    try {
      const res = await fetch("/api/v1/status");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      dot.className = "health-dot ok";
      label.textContent = "API Aktif";
      modelInfo.textContent = `Model: ${data.model_pack} | Min similarity ${(data.similarity_threshold * 100).toFixed(0)}% | Liveness ${(data.liveness_threshold * 100).toFixed(0)}%`;
    } catch (_err) {
      dot.className = "health-dot err";
      label.textContent = "API Offline";
      modelInfo.textContent = "Tidak dapat terhubung ke server";
    }
  }

  // Attendance
  async function loadAttendance() {
    const limit = $("attendance-limit").value;
    const camera = $("attendance-camera-filter").value;
    const errEl = $("attendance-error");

    const params = new URLSearchParams({ limit });
    if (camera) params.set("camera_id", camera);

    try {
      const res = await fetch(`/api/v1/attendance?${params.toString()}`);
      if (!res.ok) {
        const detail = await res.json().catch(() => ({}));
        throw new Error(detail.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      attendanceRecords = Array.isArray(data.records) ? data.records : [];
      hideAlert(errEl);
      updateCameraFilterOptions(attendanceRecords);
      renderAttendance();
      $("attendance-updated-at").textContent = `Diperbarui ${new Date().toLocaleTimeString("id-ID")}`;
    } catch (err) {
      showAlert(errEl, `Gagal memuat log kehadiran: ${err.message}`);
    }
  }

  function updateCameraFilterOptions(records) {
    const select = $("attendance-camera-filter");
    const current = select.value;
    const known = new Set(Array.from(select.options).map((o) => o.value).filter(Boolean));
    records.forEach((r) => {
      if (r.camera_id) known.add(r.camera_id);
    });

    const sorted = Array.from(known).sort();
    select.innerHTML = '<option value="">Semua kamera</option>';
    sorted.forEach((cam) => {
      const opt = document.createElement("option");
      opt.value = cam;
      opt.textContent = cam;
      if (cam === current) opt.selected = true;
      select.appendChild(opt);
    });
  }

  function renderAttendance() {
    const query = $("attendance-search").value.trim().toLowerCase();
    const tbody = $("attendance-tbody");

    const filtered = attendanceRecords.filter((rec) => {
      if (!query) return true;
      const haystack = [
        rec.full_name,
        rec.external_id,
        rec.role,
        rec.camera_id,
        rec.user_id,
      ]
        .filter(Boolean)
        .join(" ")
        .toLowerCase();
      return haystack.includes(query);
    });

    // Stats
    const cameras = new Set(filtered.map((r) => r.camera_id));
    $("stat-total-logs").textContent = String(filtered.length);
    $("stat-cameras").textContent = String(cameras.size);
    if (filtered.length > 0) {
      const avgConf = filtered.reduce((acc, r) => acc + (r.confidence_score || 0), 0) / filtered.length;
      const avgLive = filtered.reduce((acc, r) => acc + (r.liveness_score || 0), 0) / filtered.length;
      $("stat-avg-conf").textContent = formatPct(avgConf);
      $("stat-avg-live").textContent = formatPct(avgLive);
    } else {
      $("stat-avg-conf").textContent = "-";
      $("stat-avg-live").textContent = "-";
    }

    if (filtered.length === 0) {
      tbody.innerHTML = '<tr><td colspan="7" class="empty-cell">Belum ada data kehadiran yang cocok.</td></tr>';
      return;
    }

    tbody.innerHTML = filtered
      .map((rec) => {
        const displayName = rec.full_name ? escapeHtml(rec.full_name) : `<span class="mono">${escapeHtml(String(rec.user_id).slice(0, 8))}</span>`;
        const extId = rec.external_id ? `<span class="mono">${escapeHtml(rec.external_id)}</span>` : "-";
        const role = rec.role ? escapeHtml(rec.role) : "-";
        return `
          <tr>
            <td><strong>${displayName}</strong></td>
            <td>${extId}</td>
            <td>${role}</td>
            <td><span class="mono">${escapeHtml(rec.camera_id)}</span></td>
            <td class="num">${formatPct(rec.confidence_score)}</td>
            <td class="num">${formatPct(rec.liveness_score)}</td>
            <td class="tabular">${escapeHtml(formatTime(rec.timestamp))}</td>
          </tr>
        `;
      })
      .join("");
  }

  function initAttendance() {
    $("refresh-attendance-btn").addEventListener("click", loadAttendance);
    $("attendance-limit").addEventListener("change", loadAttendance);
    $("attendance-camera-filter").addEventListener("change", loadAttendance);
    $("attendance-search").addEventListener("input", renderAttendance);

    const toggle = $("auto-refresh-toggle");
    const syncTimer = () => {
      if (attendanceTimer) {
        clearInterval(attendanceTimer);
        attendanceTimer = null;
      }
      if (toggle.checked) {
        attendanceTimer = setInterval(() => {
          if (!$("panel-attendance").hidden) loadAttendance();
        }, 5000);
      }
    };
    toggle.addEventListener("change", syncTimer);
    syncTimer();
  }

  // Verify Face
  async function verifyBlob(blob, previewSource) {
    if (verifyBusy) return;
    verifyBusy = true;
    const errEl = $("verify-error");
    hideAlert(errEl);

    const cameraId = $("verify-camera-id").value.trim() || "web-console";
    const recordAttendance = $("verify-record-attendance").checked;
    const form = new FormData();
    form.append("file", blob, "frame.jpg");
    form.append("camera_id", cameraId);
    form.append("record_attendance", String(recordAttendance));

    try {
      const res = await fetch("/api/v1/verify", { method: "POST", body: form });
      if (!res.ok) {
        const detail = await res.json().catch(() => ({}));
        throw new Error(detail.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      drawVerificationOverlay(previewSource, data.faces || []);
      renderVerificationResults(data);
    } catch (err) {
      showAlert(errEl, `Verifikasi gagal: ${err.message}`);
    } finally {
      verifyBusy = false;
    }
  }

  function drawVerificationOverlay(source, faces) {
    const canvas = $("verify-canvas");
    const placeholder = $("verify-placeholder");
    const ctx = canvas.getContext("2d");

    const w = source.videoWidth || source.naturalWidth || source.width;
    const h = source.videoHeight || source.naturalHeight || source.height;
    if (!w || !h) return;

    canvas.width = w;
    canvas.height = h;
    ctx.drawImage(source, 0, 0, w, h);

    const lineW = Math.max(2, Math.round(w / 280));
    const fontSize = Math.max(13, Math.round(w / 42));
    ctx.font = `600 ${fontSize}px -apple-system, BlinkMacSystemFont, sans-serif`;

    faces.forEach((face) => {
      const [x1, y1, x2, y2] = face.bbox;
      const color = DECISION_COLORS[face.decision] || "#475569";
      const bw = x2 - x1;
      const bh = y2 - y1;

      ctx.strokeStyle = color;
      ctx.lineWidth = lineW;
      ctx.strokeRect(x1, y1, bw, bh);

      let label = DECISION_LABELS[face.decision] || face.decision;
      if (face.decision === "matched" && face.match) {
        label = `${face.match.full_name} (${(face.match.similarity * 100).toFixed(0)}%)`;
      } else if (face.decision === "spoof" && typeof face.liveness_score === "number") {
        label = `Spoof (${(face.liveness_score * 100).toFixed(0)}%)`;
      } else if (face.decision === "unknown" && typeof face.best_candidate_similarity === "number") {
        label = `Tidak dikenal (${(face.best_candidate_similarity * 100).toFixed(0)}%)`;
      }

      const padX = 6;
      const textW = ctx.measureText(label).width;
      const boxH = fontSize + 8;
      const boxY = Math.max(0, y1 - boxH);

      ctx.fillStyle = color;
      ctx.fillRect(x1, boxY, textW + padX * 2, boxH);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, x1 + padX, boxY + fontSize - 1);
    });

    placeholder.classList.add("hidden");
    canvas.classList.remove("hidden");
  }

  function renderVerificationResults(data) {
    const timingsEl = $("verify-timings");
    const totalEl = $("verify-total-ms");
    const listEl = $("verify-faces-list");

    const timings = data.timings_ms || {};
    if (typeof timings.total === "number") {
      totalEl.textContent = `Total ${timings.total.toFixed(1)} ms`;
    } else {
      totalEl.textContent = "";
    }

    const stageKeys = ["detect", "quality", "liveness", "embed", "search"];
    const chips = stageKeys
      .filter((k) => typeof timings[k] === "number")
      .map((k) => `<span class="timing-chip">${k}: ${timings[k].toFixed(1)} ms</span>`);
    if (chips.length > 0) {
      timingsEl.innerHTML = chips.join("");
      timingsEl.classList.remove("hidden");
    } else {
      timingsEl.classList.add("hidden");
    }

    const faces = data.faces || [];
    if (faces.length === 0) {
      listEl.innerHTML = '<div class="empty-box">Tidak ada wajah terdeteksi pada gambar ini.</div>';
      return;
    }

    listEl.innerHTML = faces
      .map((face, idx) => {
        const decision = face.decision || "unknown";
        const badgeLabel = DECISION_LABELS[decision] || decision;
        const title = face.match ? escapeHtml(face.match.full_name) : `Wajah #${idx + 1}`;
        const similarity = face.match
          ? formatPct(face.match.similarity)
          : formatPct(face.best_candidate_similarity);
        const liveness = formatPct(face.liveness_score);
        const sharp = typeof face.laplacian_var === "number" ? face.laplacian_var.toFixed(1) : "-";
        const size = Array.isArray(face.face_size) ? `${face.face_size[0]}x${face.face_size[1]} px` : "-";
        const extra = face.match
          ? `${escapeHtml(face.match.external_id)} (${escapeHtml(face.match.role)})`
          : face.quality_reason
          ? `Alasan: ${escapeHtml(face.quality_reason)}`
          : "Tidak ada kecocokan di database";
        const logInfo = face.attendance_log_id ? `Tercatat (Log #${face.attendance_log_id})` : "Tidak dicatat";

        return `
          <div class="face-item">
            <div class="face-item-head">
              <div>
                <div class="face-item-name">${title}</div>
                <div class="small muted">${extra}</div>
              </div>
              <span class="badge badge-${escapeHtml(decision)}">${escapeHtml(badgeLabel)}</span>
            </div>
            <dl class="face-metrics">
              <div><dt>Similarity</dt><dd>${similarity}</dd></div>
              <div><dt>Liveness</dt><dd>${liveness}</dd></div>
              <div><dt>Ukuran Wajah</dt><dd>${escapeHtml(size)}</dd></div>
              <div><dt>Ketajaman</dt><dd>${sharp}</dd></div>
              <div><dt>Deteksi</dt><dd>${formatPct(face.det_score)}</dd></div>
              <div><dt>Absensi</dt><dd>${escapeHtml(logInfo)}</dd></div>
            </dl>
          </div>
        `;
      })
      .join("");
  }

  function handleVerifyFile(file) {
    if (!file || !file.type.startsWith("image/")) return;
    stopVerifyWebcam();
    const img = new Image();
    const url = URL.createObjectURL(file);
    img.onload = () => {
      URL.revokeObjectURL(url);
      verifyBlob(file, img);
    };
    img.src = url;
  }

  async function startVerifyWebcam() {
    const errEl = $("verify-error");
    hideAlert(errEl);
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showAlert(errEl, "Browser ini tidak mendukung akses kamera.");
      return;
    }

    try {
      verifyStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
      const video = $("webcam-video");
      video.srcObject = verifyStream;
      video.classList.remove("hidden");
      $("verify-canvas").classList.add("hidden");
      $("verify-placeholder").classList.add("hidden");

      $("webcam-start-btn").classList.add("hidden");
      $("webcam-capture-btn").classList.remove("hidden");
      $("webcam-auto-btn").classList.remove("hidden");
      $("webcam-stop-btn").classList.remove("hidden");
    } catch (err) {
      showAlert(errEl, `Tidak dapat membuka kamera: ${err.message}`);
    }
  }

  function captureVerifyFrame() {
    const video = $("webcam-video");
    if (!verifyStream || video.readyState < 2) return;
    const offscreen = document.createElement("canvas");
    offscreen.width = video.videoWidth;
    offscreen.height = video.videoHeight;
    offscreen.getContext("2d").drawImage(video, 0, 0);
    offscreen.toBlob(
      (blob) => {
        if (blob) verifyBlob(blob, video);
      },
      "image/jpeg",
      0.9
    );
  }

  function stopVerifyWebcam() {
    if (verifyAutoTimer) {
      clearInterval(verifyAutoTimer);
      verifyAutoTimer = null;
    }
    $("webcam-auto-btn").textContent = "Auto-Scan: Mati";
    if (verifyStream) {
      verifyStream.getTracks().forEach((t) => t.stop());
      verifyStream = null;
    }
    $("webcam-video").srcObject = null;
    $("webcam-video").classList.add("hidden");
    $("webcam-start-btn").classList.remove("hidden");
    $("webcam-capture-btn").classList.add("hidden");
    $("webcam-auto-btn").classList.add("hidden");
    $("webcam-stop-btn").classList.add("hidden");
  }

  function initVerify() {
    $("verify-file-input").addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (file) handleVerifyFile(file);
      e.target.value = "";
    });

    const dropzone = $("verify-dropzone");
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("drag-over");
    });
    dropzone.addEventListener("dragleave", () => {
      dropzone.classList.remove("drag-over");
    });
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag-over");
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (file) handleVerifyFile(file);
    });

    $("webcam-start-btn").addEventListener("click", startVerifyWebcam);
    $("webcam-capture-btn").addEventListener("click", captureVerifyFrame);
    $("webcam-stop-btn").addEventListener("click", stopVerifyWebcam);
    $("webcam-auto-btn").addEventListener("click", () => {
      if (verifyAutoTimer) {
        clearInterval(verifyAutoTimer);
        verifyAutoTimer = null;
        $("webcam-auto-btn").textContent = "Auto-Scan: Mati";
      } else {
        captureVerifyFrame();
        verifyAutoTimer = setInterval(captureVerifyFrame, 1500);
        $("webcam-auto-btn").textContent = "Auto-Scan: Aktif";
      }
    });
  }

  // Enroll & Users
  async function loadUsers() {
    const errEl = $("users-error");
    try {
      const res = await fetch("/api/v1/users");
      if (!res.ok) {
        const detail = await res.json().catch(() => ({}));
        throw new Error(detail.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      usersList = Array.isArray(data.users) ? data.users : [];
      hideAlert(errEl);
      renderUsers();
    } catch (err) {
      showAlert(errEl, `Gagal memuat daftar pengguna: ${err.message}`);
    }
  }

  function renderUsers() {
    const query = $("users-search").value.trim().toLowerCase();
    const tbody = $("users-tbody");
    const filtered = usersList.filter((u) => {
      if (!query) return true;
      return `${u.full_name} ${u.external_id} ${u.role} ${u.id_type}`
        .toLowerCase()
        .includes(query);
    });

    $("users-count").textContent = String(filtered.length);
    if (filtered.length === 0) {
      tbody.innerHTML = '<tr><td colspan="6" class="empty-cell">Belum ada pengguna terdaftar.</td></tr>';
      return;
    }

    tbody.innerHTML = filtered
      .map(
        (u) => `
        <tr>
          <td><strong>${escapeHtml(u.full_name)}</strong></td>
          <td class="mono">${escapeHtml(u.external_id)}</td>
          <td>${escapeHtml(u.id_type)}</td>
          <td>${escapeHtml(u.role)}</td>
          <td class="mono">${escapeHtml(u.model_pack || "-")}</td>
          <td>${escapeHtml(u.status)}</td>
        </tr>
      `
      )
      .join("");
  }

  function setEnrollPreview(blob, label) {
    enrollBlob = blob;
    const url = URL.createObjectURL(blob);
    const img = $("enroll-preview-img");
    img.onload = () => URL.revokeObjectURL(url);
    img.src = url;
    $("enroll-file-name").textContent = label;
    $("enroll-preview-wrap").classList.remove("hidden");
  }

  function stopEnrollWebcam() {
    if (enrollStream) {
      enrollStream.getTracks().forEach((t) => t.stop());
      enrollStream = null;
    }
    $("enroll-video").srcObject = null;
    $("enroll-cam-wrap").classList.add("hidden");
  }

  function initEnroll() {
    $("refresh-users-btn").addEventListener("click", loadUsers);
    $("users-search").addEventListener("input", renderUsers);

    $("enroll-file-input").addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      stopEnrollWebcam();
      setEnrollPreview(file, file.name);
      e.target.value = "";
    });

    $("enroll-cam-btn").addEventListener("click", async () => {
      const feedback = $("enroll-feedback");
      hideAlert(feedback);
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        showAlert(feedback, "Browser ini tidak mendukung akses kamera.");
        return;
      }
      try {
        enrollStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
        $("enroll-video").srcObject = enrollStream;
        $("enroll-cam-wrap").classList.remove("hidden");
      } catch (err) {
        showAlert(feedback, `Tidak dapat membuka kamera: ${err.message}`);
      }
    });

    $("enroll-cam-close-btn").addEventListener("click", stopEnrollWebcam);

    $("enroll-snap-btn").addEventListener("click", () => {
      const video = $("enroll-video");
      if (!enrollStream || video.readyState < 2) return;
      const canvas = document.createElement("canvas");
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      canvas.getContext("2d").drawImage(video, 0, 0);
      canvas.toBlob(
        (blob) => {
          if (blob) {
            setEnrollPreview(blob, "Hasil jepretan kamera");
            stopEnrollWebcam();
          }
        },
        "image/jpeg",
        0.92
      );
    });

    $("enroll-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const feedback = $("enroll-feedback");
      const btn = $("enroll-submit-btn");
      hideAlert(feedback);

      if (!enrollBlob) {
        showAlert(feedback, "Pilih foto wajah atau ambil foto dari kamera terlebih dahulu.");
        return;
      }

      const form = new FormData();
      form.append("external_id", $("enroll-external-id").value.trim());
      form.append("full_name", $("enroll-full-name").value.trim());
      form.append("role", $("enroll-role").value.trim() || "member");
      form.append("id_type", $("enroll-id-type").value);
      form.append("file", enrollBlob, "enroll.jpg");

      btn.disabled = true;
      btn.textContent = "Menyimpan...";
      try {
        const res = await fetch("/api/v1/enroll", { method: "POST", body: form });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(data.detail || `HTTP ${res.status}`);
        }
        showAlert(
          feedback,
          `Berhasil mendaftarkan ${data.full_name} (${data.external_id}) dengan model ${data.model_pack}.`,
          "success"
        );
        $("enroll-form").reset();
        $("enroll-role").value = "member";
        $("enroll-preview-wrap").classList.add("hidden");
        enrollBlob = null;
        loadUsers();
      } catch (err) {
        showAlert(feedback, `Pendaftaran gagal: ${err.message}`);
      } finally {
        btn.disabled = false;
        btn.textContent = "Simpan Pendaftaran";
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initTabs();
    initAttendance();
    initVerify();
    initEnroll();
    loadSystemStatus();
    loadAttendance();
  });
})();
