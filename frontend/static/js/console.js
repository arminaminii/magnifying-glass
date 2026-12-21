(() => {
  const drawer = document.getElementById("uploadPanel");
  const toggleBtn = document.getElementById("toggleUploadDrawer");
  const uploadBtn = document.getElementById("uploadBtn");
  const fileInput = document.getElementById("fileInput");
  const caseTitle = document.getElementById("caseTitle");
  const progressEl = document.getElementById("uploadProgress");

  const getCsrf = () => (document.cookie.match(/csrftoken=([^;]+)/) || [])[1] || "";

  if (toggleBtn && drawer) {
    toggleBtn.addEventListener("click", () => drawer.classList.toggle("open"));
  }

  if (uploadBtn && fileInput) {
    uploadBtn.addEventListener("click", async () => {
      if (!fileInput.files.length) return;
      uploadBtn.disabled = true;
      progressEl.textContent = "در حال ارسال و تحلیل لایه‌های ۰ تا ۲...";
      const fd = new FormData();
      fd.append("case_title", caseTitle.value || "ارزیابی سند");
      Array.from(fileInput.files).forEach((f) => fd.append("files", f));
      try {
        const res = await fetch("/api/v1/submissions/", { method: "POST", headers: { "X-CSRFToken": getCsrf() }, body: fd });
        const data = await res.json();
        if (!res.ok) {
          progressEl.textContent = data.error || "خطا";
        } else {
          const firstSub = data.submissions?.[0];
          if (firstSub && firstSub.status !== "completed" && firstSub.sse_stream_url && window.EventSource) {
            const wrap = document.getElementById("sseBarWrap");
            const fill = document.getElementById("sseBarFill");
            const stage = document.getElementById("sseStageText");
            if (wrap) wrap.style.display = "block";
            const es = new EventSource(firstSub.sse_stream_url);
            es.onmessage = (ev) => {
              try {
                const payload = JSON.parse(ev.data);
                if (fill) fill.style.width = `${payload.progress_percent || 10}%`;
                if (stage) stage.textContent = `${payload.status_label_fa || payload.status} (${payload.progress_percent || 0}%)`;
                if (payload.status === "completed" || payload.status === "failed") {
                  es.close();
                  const pg = payload.split_pages?.[0];
                  window.location.href = pg ? `/?page=${pg.page_id}` : "/";
                }
              } catch (_) {}
            };
            es.onerror = () => { es.close(); window.location.reload(); };
          } else {
            const firstPage = firstSub?.split_pages?.[0];
            window.location.href = firstPage ? `/?page=${firstPage.page_id}` : "/";
          }
        }
      } finally {
        uploadBtn.disabled = false;
      }
    });
  }

  const reportEl = document.getElementById("activeReport");
  const canvas = document.getElementById("canvas");
  const viewport = document.getElementById("viewport");
  if (!reportEl || !canvas || !viewport) return;
  const report = JSON.parse(reportEl.textContent);
  if (!report) return;

  const ctx = canvas.getContext("2d");
  const opacityEl = document.getElementById("opacityRange");
  const splitEl = document.getElementById("splitRange");
  const zoomLabel = document.getElementById("zoomLabel");
  const fitBtn = document.getElementById("fitBtn");
  const workerOverlay = document.createElement("canvas");
  const worker = window.Worker ? new Worker("/static/js/canvas_worker.js") : null;
  const serverLayerCache = {};

  let img = new Image(), loaded = false, activeLayer = "combined", selectedEv = null;
  let activeServerOverlayImg = null;
  let scale = 1, ox = 0, oy = 0, dragging = false, lx = 0, ly = 0;

  const roleColor = { source_bg: "#3b82f6", source_digit: "#2563eb", target: "#ef4444", standalone: "#a855f7" };

  function resize() {
    const r = viewport.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.floor(r.width * dpr));
    canvas.height = Math.max(1, Math.floor(r.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    render();
  }

  function fit() {
    if (!loaded) return;
    const r = viewport.getBoundingClientRect();
    scale = Math.max(0.1, Math.min((r.width - 40) / img.naturalWidth, (r.height - 40) / img.naturalHeight, 2));
    ox = (r.width - img.naturalWidth * scale) / 2;
    oy = (r.height - img.naturalHeight * scale) / 2;
    if (zoomLabel) zoomLabel.textContent = `${Math.round(scale * 100)}%`;
    render();
  }

  function drawArrow(x1, y1, x2, y2) {
    ctx.save();
    ctx.strokeStyle = "#38bdf8";
    ctx.fillStyle = "#38bdf8";
    ctx.lineWidth = 2.5 / scale;
    ctx.setLineDash([7 / scale, 5 / scale]);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    ctx.setLineDash([]);
    const ang = Math.atan2(y2 - y1, x2 - x1);
    const head = 10 / scale;
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - head * Math.cos(ang - Math.PI / 6), y2 - head * Math.sin(ang - Math.PI / 6));
    ctx.lineTo(x2 - head * Math.cos(ang + Math.PI / 6), y2 - head * Math.sin(ang + Math.PI / 6));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function render() {
    const r = viewport.getBoundingClientRect();
    ctx.clearRect(0, 0, r.width, r.height);
    if (!loaded) return;
    ctx.save();
    ctx.translate(ox, oy); ctx.scale(scale, scale);
    ctx.drawImage(img, 0, 0);

    const alpha = parseFloat(opacityEl?.value || "0.55");
    const splitRatio = parseFloat(splitEl?.value ?? "1");
    const clipW = img.naturalWidth * Math.max(0, Math.min(1, splitRatio));
    if (activeLayer !== "original" && alpha > 0 && clipW > 0) {
      ctx.save();
      ctx.beginPath(); ctx.rect(0, 0, clipW, img.naturalHeight); ctx.clip();
      ctx.globalAlpha = alpha;
      if (activeServerOverlayImg && activeServerOverlayImg.complete && activeServerOverlayImg.naturalWidth > 0) {
        ctx.drawImage(activeServerOverlayImg, 0, 0, img.naturalWidth, img.naturalHeight);
      } else if (workerOverlay.width > 0) {
        ctx.drawImage(workerOverlay, 0, 0, img.naturalWidth, img.naturalHeight);
      }
      ctx.restore();
      if (splitRatio < 0.99 && splitRatio > 0.01) {
        ctx.save(); ctx.strokeStyle = "#facc15"; ctx.lineWidth = 2 / scale;
        ctx.beginPath(); ctx.moveTo(clipW, 0); ctx.lineTo(clipW, img.naturalHeight); ctx.stroke(); ctx.restore();
      }
    }

    (report.med_roi_masks || []).forEach((m) => {
      if (!m || m.length !== 4) return;
      ctx.save();
      ctx.strokeStyle = "#22d3ee";
      ctx.setLineDash([6 / scale, 4 / scale]);
      ctx.lineWidth = 2 / scale;
      ctx.strokeRect(m[0], m[1], m[2] - m[0], m[3] - m[1]);
      ctx.restore();
    });

    const byId = Object.fromEntries((report.evidences || []).map((e) => [e.id, e]));
    (report.evidence_links || []).forEach((lnk) => {
      const s = byId[lnk.source_id], t = byId[lnk.target_id];
      if (!s?.bbox?.length || !t?.bbox?.length) return;
      drawArrow((s.bbox[0] + s.bbox[2]) / 2, (s.bbox[1] + s.bbox[3]) / 2, (t.bbox[0] + t.bbox[2]) / 2, (t.bbox[1] + t.bbox[3]) / 2);
    });

    (report.evidences || []).forEach((ev) => {
      if (!ev.bbox || ev.bbox.length !== 4) return;
      const [x1, y1, x2, y2] = ev.bbox;
      ctx.strokeStyle = roleColor[ev.role_in_graph] || "#f59e0b";
      ctx.lineWidth = (selectedEv === ev.id ? 4.5 : 2.5) / scale;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    });
    ctx.restore();
  }

  if (worker) {
    worker.onmessage = (e) => {
      workerOverlay.width = e.data.width; workerOverlay.height = e.data.height;
      workerOverlay.getContext("2d").putImageData(new ImageData(e.data.pixels, e.data.width, e.data.height), 0, 0);
      render();
    };
  }

  function reqOverlay() {
    activeServerOverlayImg = null;
    if (activeLayer === "original" || !loaded) return render();

    const layerInfo = (report.layers_manifest || {})[activeLayer];
    if (layerInfo && layerInfo.mode === "server_png" && layerInfo.url) {
      if (serverLayerCache[activeLayer]) {
        activeServerOverlayImg = serverLayerCache[activeLayer];
        render();
        return;
      }
      const ov = new Image();
      ov.onload = () => {
        serverLayerCache[activeLayer] = ov;
        if (activeLayer === layerInfo.layerName || activeServerOverlayImg === null) {
          activeServerOverlayImg = ov;
          render();
        }
      };
      ov.src = layerInfo.url;
      return;
    }

    if (worker) {
      worker.postMessage({ width: img.naturalWidth, height: img.naturalHeight, layerName: activeLayer, evidences: report.evidences || [] });
    }
  }

  document.querySelectorAll(".layer-btn").forEach((btn) => btn.addEventListener("click", () => {
    document.querySelectorAll(".layer-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeLayer = btn.dataset.layer;
    reqOverlay();
  }));
  opacityEl?.addEventListener("input", render);
  splitEl?.addEventListener("input", render);
  fitBtn?.addEventListener("click", fit);

  document.querySelectorAll(".ev-card").forEach((card) => card.addEventListener("click", () => {
    selectedEv = card.dataset.evId;
    document.querySelectorAll(".ev-card").forEach((c) => c.classList.toggle("active", c.dataset.evId === selectedEv));
    const ev = (report.evidences || []).find((x) => x.id === selectedEv);
    if (ev?.bbox?.length === 4 && loaded) {
      const r = viewport.getBoundingClientRect();
      ox = r.width / 2 - ((ev.bbox[0] + ev.bbox[2]) / 2) * scale;
      oy = r.height / 2 - ((ev.bbox[1] + ev.bbox[3]) / 2) * scale;
    }
    render();
  }));

  viewport.addEventListener("wheel", (e) => {
    e.preventDefault();
    if (!loaded) return;
    const r = viewport.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    const next = Math.max(0.1, Math.min(8, scale * (e.deltaY < 0 ? 1.12 : 0.89)));
    ox = mx - ((mx - ox) / scale) * next; oy = my - ((my - oy) / scale) * next; scale = next;
    if (zoomLabel) zoomLabel.textContent = `${Math.round(scale * 100)}%`;
    render();
  }, { passive: false });
  viewport.addEventListener("mousedown", (e) => { dragging = true; lx = e.clientX; ly = e.clientY; });
  window.addEventListener("mousemove", (e) => { if (!dragging) return; ox += e.clientX - lx; oy += e.clientY - ly; lx = e.clientX; ly = e.clientY; render(); });
  window.addEventListener("mouseup", () => { dragging = false; });

  const fbForm = document.getElementById("feedbackForm");
  fbForm?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const verdict = document.getElementById("verdictSelect").value;
    const notes = document.getElementById("verdictNotes").value;
    const res = await fetch(`/api/v1/pages/${report.page_id}/feedback/`, {
      method: "POST", headers: { "Content-Type": "application/json", "X-CSRFToken": getCsrf() },
      body: JSON.stringify({ verdict, notes }),
    });
    const data = await res.json();
    const msg = document.getElementById("feedbackMsg");
    if (res.ok) {
      msg.textContent = `ثبت شد: ${data.verdict_label_fa}`;
      const list = document.getElementById("feedbackList");
      const div = document.createElement("div"); div.className = "fb-item";
      div.innerHTML = `<strong>${data.verdict_label_fa}</strong> (${data.analyst})<br>${data.notes || ""}`;
      list.prepend(div);
    } else { msg.textContent = data.error || "خطا"; }
  });

  img.onload = () => { loaded = true; resize(); fit(); reqOverlay(); };
  img.src = report.image_url;
  window.addEventListener("resize", resize);
})();
