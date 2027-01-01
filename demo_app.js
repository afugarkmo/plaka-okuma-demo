/* ==========================================================================
   KMO Local ALPR v4 Mobile Demo Controller (demo_app.js)
   ========================================================================== */
(function () {
  'use strict';

  const E = window.KmoAlprEngine;

  const state = {
    activeTab: 'photo',
    photoQueue: [], // { id, name, canvas, thumbUrl, results, timing, engine }
    activePhotoId: null,
    manualCropMode: false,
    dragStart: null,
    dragCurrent: null,
    stream: null,
    liveTimer: null,
    liveSessionId: 0,
    liveBusy: false,
    liveVotes: new Map(),
    liveHistory: [],
    torchOn: false
  };

  function $(id) {
    return document.getElementById(id);
  }

  function esc(str) {
    return String(str || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  let toastTimer = null;
  function toast(msg, kind) {
    const el = $('toast');
    if (!el) return;
    el.textContent = msg;
    el.className = 'toast' + (kind === 'ok' ? ' ok' : kind === 'err' ? ' err' : '');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add('hidden'), 2800);
  }

  function playChime() {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      const ctx = new AC();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.frequency.value = 880;
      gain.gain.setValueAtTime(0.06, ctx.currentTime);
      osc.start();
      osc.stop(ctx.currentTime + 0.12);
      osc.onended = () => ctx.close && ctx.close().catch(() => {});
    } catch (e) {}
  }

  function updateNetworkPill() {
    const pill = $('netStatusPill');
    if (!pill) return;
    if (navigator.onLine) {
      pill.textContent = '● Çevrimiçi';
      pill.className = 'pill pill-online';
    } else {
      pill.textContent = '✈ Çevrimdışı';
      pill.className = 'pill pill-offline';
    }
  }

  async function refreshCacheUI() {
    if (!E) return;
    const info = await E.getCacheStatus();
    const pill = $('modelStatusPill');
    const card = $('preloadCard');
    const title = $('preloadTitle');
    const sub = $('preloadSub');
    const btn = $('btnPreloadModels');
    const diagCache = $('diagCache');
    const mb = (info.totalBytes / (1024 * 1024)).toFixed(1);

    if (info.ready) {
      if (pill) { pill.textContent = `Yerel Hazır (${mb} MB)`; pill.className = 'pill pill-ready'; }
      if (card) card.classList.add('is-ready');
      if (title) title.textContent = 'Modeller cihazda önbelleklendi ✅';
      if (sub) sub.textContent = `${mb} MB kayıtlı — Artık Uçak Modunda bile %100 çevrimdışı çalışır.`;
      if (btn) btn.textContent = '✓ Hazır';
      if (diagCache) diagCache.textContent = `Hazır (${mb} MB, ${info.cachedCount} dosya)`;
    } else {
      if (pill) { pill.textContent = 'Model Bekliyor'; pill.className = 'pill pill-warn'; }
      if (card) card.classList.remove('is-ready');
      if (title) title.textContent = 'Çevrimdışı kullanım için modelleri indir';
      if (sub) sub.textContent = 'Toplam 12.5 MB (YOLOv9-t 512 + CCT-s-v2 Global) — Telefona 1 kez kaydedilir.';
      if (btn) btn.textContent = '📥 Hazırla';
      if (diagCache) diagCache.textContent = info.supported ? 'İndirilmedi' : 'Desteklenmiyor';
    }
  }

  function updateDiagTiming(engineName, detSize, timing) {
    if ($('diagEngine')) {
      $('diagEngine').textContent = engineName === 'onnx' ? 'ONNX WASM (Yerel)' : engineName === 'tesseract' ? 'Tesseract (Yedek)' : '-';
    }
    if ($('diagDetSize')) {
      $('diagDetSize').textContent = detSize ? `${detSize}×${detSize}` : '-';
    }
    if ($('diagTiming') && timing) {
      $('diagTiming').textContent = `Toplam ${timing.totalMs} ms (Tespit ${timing.detMs} ms, OCR ${timing.ocrMs} ms, ${timing.tileCount} tarama)`;
    }
  }

  function setPhotoBusy(busy, msg) {
    const banner = $('photoStatusBanner');
    const txt = $('photoStatusText');
    const spin = $('photoSpinner');
    if (!banner) return;
    if (!msg && !busy) {
      banner.classList.add('hidden');
      return;
    }
    banner.classList.remove('hidden');
    if (spin) spin.style.display = busy ? 'inline-block' : 'none';
    if (txt) txt.textContent = msg || '';
  }

  async function preloadModelsFlow() {
    const btn = $('btnPreloadModels');
    const track = $('preloadProgressTrack');
    const fill = $('preloadProgressFill');
    const sub = $('preloadSub');
    if (btn) btn.disabled = true;
    if (track) track.classList.remove('hidden');

    const ok = await E.preloadModels((msg, pct) => {
      if (sub) sub.textContent = msg;
      if (fill && typeof pct === 'number') fill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
    });

    if (btn) btn.disabled = false;
    await refreshCacheUI();
    if (ok) {
      toast('Modeller cihaz hafızasına alındı. Çevrimdışı test edebilirsiniz!', 'ok');
      setTimeout(() => { if (track) track.classList.add('hidden'); }, 900);
    } else {
      toast('ONNX modelleri yüklenemedi, yedek OCR kullanılacak.', 'err');
    }
  }

  /* ==========================================================================
     Tabs & Lifecycle
     ========================================================================== */
  function switchTab(tab) {
    state.activeTab = tab;
    $('tabBtnPhoto').classList.toggle('active', tab === 'photo');
    $('tabBtnCamera').classList.toggle('active', tab === 'camera');
    $('tabPhoto').classList.toggle('active', tab === 'photo');
    $('tabCamera').classList.toggle('active', tab === 'camera');
    $('tabBtnPhoto').setAttribute('aria-selected', String(tab === 'photo'));
    $('tabBtnCamera').setAttribute('aria-selected', String(tab === 'camera'));

    if (tab === 'camera') {
      startLiveCamera();
    } else {
      stopLiveCamera();
    }
  }

  /* ==========================================================================
     Photo Queue, Preview Canvas & Manual ROI Crop
     ========================================================================== */
  function getActivePhoto() {
    return state.photoQueue.find(p => p.id === state.activePhotoId) || null;
  }

  function renderThumbQueue() {
    const card = $('photoQueueCard');
    const strip = $('photoThumbStrip');
    const count = $('photoQueueCount');
    if (!card || !strip) return;
    if (state.photoQueue.length <= 1) {
      card.classList.add('hidden');
      return;
    }
    card.classList.remove('hidden');
    if (count) count.textContent = String(state.photoQueue.length);
    strip.innerHTML = state.photoQueue.map(p => {
      const badge = p.results ? `${p.results.length} plk` : '...';
      return `<div class="thumb-item ${p.id === state.activePhotoId ? 'active' : ''}" data-pid="${esc(p.id)}">
        <img src="${p.thumbUrl}" alt="${esc(p.name)}">
        <span class="thumb-badge">${esc(badge)}</span>
      </div>`;
    }).join('');
    strip.querySelectorAll('.thumb-item').forEach(el => {
      el.addEventListener('click', () => {
        state.activePhotoId = el.getAttribute('data-pid');
        state.manualCropMode = false;
        syncManualCropUI();
        renderActivePhoto();
        renderThumbQueue();
      });
    });
  }

  function drawPreviewCanvas() {
    const item = getActivePhoto();
    const canvas = $('photoCanvas');
    if (!item || !canvas) return;
    const src = item.canvas;
    canvas.width = src.width;
    canvas.height = src.height;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(src, 0, 0);

    const lineScale = Math.max(2, Math.round(src.width / 320));
    const fontSize = Math.max(18, Math.round(src.width / 38));

    // Draw raw detections subtly if not read
    const results = item.results || [];
    const dets = item.allDetections || [];
    dets.forEach((b) => {
      const matched = results.find(r => r.box && Math.abs(r.box.x - b.x) < 6 && Math.abs(r.box.y - b.y) < 6);
      if (matched) return;
      ctx.strokeStyle = 'rgba(245, 158, 11, 0.65)';
      ctx.lineWidth = lineScale;
      ctx.setLineDash([lineScale * 3, lineScale * 2]);
      ctx.strokeRect(b.x, b.y, b.width, b.height);
      ctx.setLineDash([]);
    });

    // Draw recognized plates prominently
    results.forEach((r, idx) => {
      if (!r.box) return;
      const b = r.box;
      ctx.strokeStyle = r.isForeign ? '#3b82f6' : '#10b981';
      ctx.lineWidth = lineScale + 1;
      if (Array.isArray(r.quad) && r.quad.length === 4) {
        ctx.beginPath();
        ctx.moveTo(r.quad[0].x, r.quad[0].y);
        for (let qi = 1; qi < 4; qi++) ctx.lineTo(r.quad[qi].x, r.quad[qi].y);
        ctx.closePath();
        ctx.stroke();
      } else {
        ctx.strokeRect(b.x, b.y, b.width, b.height);
      }

      const label = `#${idx + 1} ${r.plate}`;
      ctx.font = `800 ${fontSize}px Inter, Arial, sans-serif`;
      const tw = ctx.measureText(label).width + fontSize * 0.7;
      const th = fontSize * 1.45;
      const ly = Math.max(2, b.y - th - 2);
      ctx.fillStyle = r.isForeign ? 'rgba(37, 99, 235, 0.92)' : 'rgba(16, 185, 129, 0.92)';
      ctx.fillRect(b.x, ly, tw, th);
      ctx.fillStyle = r.isForeign ? '#eff6ff' : '#052e16';
      ctx.fillText(label, b.x + fontSize * 0.35, ly + fontSize * 1.05);
    });

    // Draw active manual crop rectangle
    if (state.manualCropMode && state.dragStart && state.dragCurrent) {
      const rx = Math.min(state.dragStart.x, state.dragCurrent.x);
      const ry = Math.min(state.dragStart.y, state.dragCurrent.y);
      const rw = Math.abs(state.dragCurrent.x - state.dragStart.x);
      const rh = Math.abs(state.dragCurrent.y - state.dragStart.y);
      ctx.fillStyle = 'rgba(245, 158, 11, 0.18)';
      ctx.fillRect(rx, ry, rw, rh);
      ctx.strokeStyle = '#fbbf24';
      ctx.lineWidth = lineScale + 1;
      ctx.strokeRect(rx, ry, rw, rh);
    }
  }

  function renderResultCards(container, list, emptyMsg) {
    if (!container) return;
    if (!list || list.length === 0) {
      container.innerHTML = `<div style="font-size:0.82rem; color:#94a3b8; text-align:center; padding:8px;">${esc(emptyMsg || 'Plaka tespit edilemedi. "✂️ Plakayı Elle İşaretle" ile doğrudan seçebilirsiniz.')}</div>`;
      return;
    }

    container.innerHTML = list.map((r, idx) => {
      const countryClass = r.isForeign ? 'badge-foreign' : 'badge-tr';
      const flag = r.isForeign ? '🌍' : '🇹🇷';
      const regPct = r.regionProb ? ` %${Math.round(r.regionProb * 100)}` : '';
      const ocrPct = Math.round((r.ocrConf || 0) * 100);
      const detPct = Math.round((r.detScore || 0) * 100);
      const tiltTxt = typeof r.estimatedTiltDeg === 'number' && Math.abs(r.estimatedTiltDeg) >= 3 ? `Eğim ${r.estimatedTiltDeg > 0 ? '+' : ''}${r.estimatedTiltDeg}°` : 'Düz';
      const charHtml = (r.charConfs || []).map(cp => {
        if (cp.sep) return `<span class="char-sep">${esc(cp.ch)}</span>`;
        const p = Math.round((cp.prob || 0) * 100);
        const cls = p >= 85 ? 'char-high' : p >= 65 ? 'char-mid' : 'char-low';
        return `<span class="char-pill ${cls}">${esc(cp.ch)}<small>${p}%</small></span>`;
      }).join('');

      return `<div class="result-item">
        <div class="result-top">
          ${r.cropDataUrl ? `<img src="${r.cropDataUrl}" class="plate-thumb" alt="${esc(r.plate)}">` : ''}
          <div class="plate-main">
            <div class="plate-input-row">
              <input type="text" class="plate-edit-input" value="${esc(r.plate)}" aria-label="Okunan plaka ${idx + 1}">
              <button type="button" class="btn btn-sm btn-primary btn-copy-plate">📋</button>
            </div>
            <div class="badge-row">
              <span class="badge ${countryClass}">${flag} ${esc(r.countryLabel || r.region || 'Bilinmeyen')}${regPct}</span>
              ${!r.isForeign && r.hasBlueStrip ? `<span class="badge badge-metric">TR Şeridi</span>` : ''}
              ${(r.variantUsed && /(retinex-glare|anti-glare|shadow-lift|wb-sharp)/.test(r.variantUsed)) || r.nightRecovered ? `<span class="badge badge-metric">🌙 Gece/Parlama</span>` : ''}
              ${r.rotatedFrameDeg ? `<span class="badge badge-metric">Çapraz Kurtarma</span>` : ''}
              <span class="badge badge-metric">OCR %${ocrPct}</span>
              <span class="badge badge-metric">Det %${detPct}</span>
              <span class="badge badge-metric">${esc(tiltTxt)}</span>
              ${r.variantCount ? `<span class="badge badge-metric">${r.variantCount} deneme</span>` : ''}
            </div>
          </div>
        </div>
        ${charHtml ? `<div class="char-strip">${charHtml}</div>` : ''}
      </div>`;
    }).join('');

    container.querySelectorAll('.result-item').forEach(card => {
      const inp = card.querySelector('.plate-edit-input');
      const btn = card.querySelector('.btn-copy-plate');
      if (btn && inp) {
        btn.addEventListener('click', () => {
          const val = String(inp.value || '').trim().toUpperCase();
          if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(val).then(() => toast(`Kopyalandı: ${val}`, 'ok')).catch(() => fallbackCopy(val));
          } else {
            fallbackCopy(val);
          }
        });
      }
    });
  }

  function fallbackCopy(val) {
    try {
      const ta = document.createElement('textarea');
      ta.value = val;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
      toast(`Kopyalandı: ${val}`, 'ok');
    } catch (e) {
      toast('Kopyalanamadı', 'err');
    }
  }

  function renderActivePhoto() {
    const item = getActivePhoto();
    if (!item) {
      $('previewCard').classList.add('hidden');
      $('resultsCard').classList.add('hidden');
      return;
    }
    $('previewCard').classList.remove('hidden');
    $('previewMeta').textContent = `${item.name} (${item.canvas.width}×${item.canvas.height})`;
    drawPreviewCanvas();

    $('resultsCard').classList.remove('hidden');
    const list = item.results || [];
    $('resultsCount').textContent = String(list.length);
    if (item.timing) {
      $('resultsTiming').textContent = `${item.timing.totalMs} ms • ${item.timing.tileCount} kare • ${item.engine === 'onnx' ? `YOLOv9-${item.detSize || 512}` : 'Tesseract'}`;
    } else {
      $('resultsTiming').textContent = '';
    }
    renderResultCards($('resultsList'), list);
  }

  function syncManualCropUI() {
    const btn = $('btnToggleManualCrop');
    const hint = $('manualCropHint');
    const canvas = $('photoCanvas');
    if (btn) btn.classList.toggle('is-active', state.manualCropMode);
    if (hint) hint.classList.toggle('hidden', !state.manualCropMode);
    if (canvas) canvas.classList.toggle('crop-mode', state.manualCropMode);
  }

  async function scanPhotoItem(item) {
    setPhotoBusy(true, `Analiz ediliyor: ${item.name}...`);
    try {
      const res = await E.recognizeFromCanvas(
        item.canvas,
        {
          forceFullGrid: Boolean($('chkMultiCarGrid') && $('chkMultiCarGrid').checked)
        },
        (msg) => setPhotoBusy(true, msg)
      );
      const nightUsed = Boolean(res.lighting && res.lighting.nightRecoveryUsed);
      item.results = (res.candidates || []).map(c => ({ ...c, nightRecovered: nightUsed }));
      item.allDetections = res.allDetections || [];
      item.timing = res.timing;
      item.engine = res.engine;
      item.detSize = res.detSize;
      updateDiagTiming(res.engine, res.detSize, res.timing);
      await refreshCacheUI();

      if (item.id === state.activePhotoId) renderActivePhoto();
      renderThumbQueue();

      if (item.results.length > 0) {
        playChime();
        setPhotoBusy(false, '');
        toast(`${item.results.length} plaka bulundu: ${item.results.map(r => r.plate).join(', ')}`, 'ok');
      } else {
        setPhotoBusy(false, 'Plaka otomatik bulunamadı — "✂️ Plakayı Elle İşaretle" ile kutu çizerek okuyabilirsiniz.');
      }
    } catch (err) {
      console.error('scanPhotoItem error:', err);
      setPhotoBusy(false, err && err.message ? err.message : 'Plaka okuma hatası.');
      toast('Okuma sırasında hata oluştu.', 'err');
    }
  }

  async function handleFiles(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;

    setPhotoBusy(true, `Fotoğraflar hazırlanıyor (${files.length})...`);
    const newItems = [];
    for (let i = 0; i < files.length; i++) {
      const f = files[i];
      try {
        setPhotoBusy(true, `Fotoğraf çözülüyor (${i + 1}/${files.length}): ${f.name}...`);
        const src = await E.loadImageSource(f);
        const canvas = E.downscaleToCanvas(src, 1280);
        if (src && typeof src.close === 'function') src.close();
        const thumbCanvas = E.downscaleToCanvas(canvas, 180);
        const item = {
          id: `p_${Date.now()}_${i}_${Math.random().toString(36).slice(2, 6)}`,
          name: f.name || `Fotoğraf ${i + 1}`,
          canvas,
          thumbUrl: thumbCanvas.toDataURL('image/jpeg', 0.72),
          results: null,
          allDetections: [],
          timing: null,
          engine: ''
        };
        newItems.push(item);
      } catch (err) {
        console.error('Image load error:', f.name, err);
        toast(`${f.name} okunamadı`, 'err');
      }
    }

    if (newItems.length === 0) {
      setPhotoBusy(false, 'Hiçbir görsel çözümlenemedi.');
      return;
    }

    state.photoQueue = [...newItems, ...state.photoQueue].slice(0, 12);
    state.activePhotoId = newItems[0].id;
    state.manualCropMode = false;
    syncManualCropUI();
    renderThumbQueue();
    renderActivePhoto();

    for (let i = 0; i < newItems.length; i++) {
      await scanPhotoItem(newItems[i]);
    }
  }

  /* ==========================================================================
     Pointer Events for Manual ROI Crop
     ========================================================================== */
  function canvasPointFromEvent(ev) {
    const canvas = $('photoCanvas');
    const rect = canvas.getBoundingClientRect();
    const x = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * canvas.width;
    const y = ((ev.clientY - rect.top) / Math.max(1, rect.height)) * canvas.height;
    return {
      x: Math.max(0, Math.min(canvas.width, x)),
      y: Math.max(0, Math.min(canvas.height, y))
    };
  }

  function bindManualCropEvents() {
    const canvas = $('photoCanvas');
    if (!canvas) return;
    canvas.addEventListener('pointerdown', (ev) => {
      if (!state.manualCropMode) return;
      ev.preventDefault();
      canvas.setPointerCapture(ev.pointerId);
      state.dragStart = canvasPointFromEvent(ev);
      state.dragCurrent = state.dragStart;
      drawPreviewCanvas();
    });
    canvas.addEventListener('pointermove', (ev) => {
      if (!state.manualCropMode || !state.dragStart) return;
      ev.preventDefault();
      state.dragCurrent = canvasPointFromEvent(ev);
      drawPreviewCanvas();
    });
    const finish = async (ev) => {
      if (!state.manualCropMode || !state.dragStart || !state.dragCurrent) return;
      ev.preventDefault();
      const s = state.dragStart;
      const e = state.dragCurrent;
      state.dragStart = null;
      state.dragCurrent = null;

      const rect = {
        x: Math.min(s.x, e.x),
        y: Math.min(s.y, e.y),
        width: Math.abs(e.x - s.x),
        height: Math.abs(e.y - s.y)
      };
      if (rect.width < 18 || rect.height < 10) {
        drawPreviewCanvas();
        return;
      }

      const item = getActivePhoto();
      if (!item) return;
      state.manualCropMode = false;
      syncManualCropUI();
      setPhotoBusy(true, 'Seçilen bölge okunuyor...');
      const res = await E.recognizeManualCrop(
        item.canvas,
        rect,
        {},
        (m) => setPhotoBusy(true, m)
      );
      if (res.candidates && res.candidates.length > 0) {
        const merged = [...res.candidates, ...(item.results || [])];
        const dedup = new Map();
        merged.forEach(c => { if (!dedup.has(c.compact)) dedup.set(c.compact, c); });
        item.results = Array.from(dedup.values());
        item.timing = res.timing;
        updateDiagTiming(res.engine, res.detSize, res.timing);
        playChime();
        setPhotoBusy(false, '');
        toast(`Elle seçilen plaka okundu: ${res.candidates[0].plate}`, 'ok');
      } else {
        setPhotoBusy(false, 'Seçilen bölgede net plaka okunamadı. Biraz daha geniş kutu çizin.');
      }
      renderActivePhoto();
      renderThumbQueue();
    };
    canvas.addEventListener('pointerup', finish);
    canvas.addEventListener('pointercancel', finish);
  }

  /* ==========================================================================
     Synthetic Test Scene Generator (1-tap verification)
     ========================================================================== */
  function drawPlateGraphic(ctx, x, y, w, h, text, bandText, bandColor, angleDeg, bgColor) {
    ctx.save();
    ctx.translate(x + w / 2, y + h / 2);
    if (angleDeg) ctx.rotate((angleDeg * Math.PI) / 180);

    // Subtle bumper background around plate
    ctx.fillStyle = '#334155';
    ctx.beginPath();
    ctx.roundRect(-w * 0.56, -h * 0.65, w * 1.12, h * 1.3, 14);
    ctx.fill();

    // Plate frame
    ctx.fillStyle = bgColor || '#f8fafc';
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = Math.max(3, h * 0.06);
    ctx.beginPath();
    ctx.roundRect(-w / 2, -h / 2, w, h, 8);
    ctx.fill();
    ctx.stroke();

    // Left blue band
    const bw = bandText ? w * 0.11 : 0;
    if (bw > 0) {
      ctx.fillStyle = bandColor || '#1d4ed8';
      ctx.beginPath();
      ctx.roundRect(-w / 2 + 2, -h / 2 + 2, bw, h - 4, [6, 0, 0, 6]);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.font = `700 ${Math.round(h * 0.28)}px Arial, sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'bottom';
      ctx.fillText(bandText, -w / 2 + bw / 2 + 2, h / 2 - h * 0.12);
    }

    // Characters
    ctx.fillStyle = '#0b1120';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const fontSize = Math.round(h * 0.64);
    ctx.font = `900 ${fontSize}px "Arial Narrow", "Roboto Condensed", Arial, sans-serif`;
    ctx.fillText(text, bw / 2, h * 0.03, w - bw - h * 0.28);

    ctx.restore();
  }

  async function runSyntheticSample(key) {
    const c = document.createElement('canvas');
    c.width = 1200;
    c.height = 750;
    const ctx = c.getContext('2d');
    const grad = ctx.createLinearGradient(0, 0, 0, c.height);
    grad.addColorStop(0, '#475569');
    grad.addColorStop(1, '#1e293b');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, c.width, c.height);

    // Subtle road lines
    ctx.fillStyle = '#334155';
    ctx.fillRect(0, 520, 1200, 230);

    let name = 'Test';
    if (key === 'tr_clean') {
      name = 'TR • 34 ABC 1234';
      drawPlateGraphic(ctx, 260, 310, 680, 150, '34 ABC 1234', 'TR', '#1d4ed8', 0);
    } else if (key === 'tr_tilted') {
      name = 'Eğik 20° • 06 KMO 789';
      drawPlateGraphic(ctx, 260, 300, 680, 150, '06 KMO 789', 'TR', '#1d4ed8', -20);
    } else if (key === 'de_trier') {
      name = 'DE • TR AB 123';
      drawPlateGraphic(ctx, 260, 310, 680, 150, 'TR AB 123', 'D', '#1d4ed8', 0);
    } else if (key === 'bg_plate') {
      name = 'BG • CB 1234 AB';
      drawPlateGraphic(ctx, 260, 310, 680, 150, 'CB 1234 AB', 'BG', '#1d4ed8', 0);
    } else if (key === 'az_plate') {
      name = 'AZ • 99 AA 123';
      drawPlateGraphic(ctx, 260, 310, 680, 150, '99 AA 123', 'AZ', '#0284c7', 0);
    } else if (key === 'multi_car') {
      name = 'Çoklu Araç Kaza Sahnesi';
      drawPlateGraphic(ctx, 90, 220, 440, 100, '34 KMO 1234', 'TR', '#1d4ed8', -6);
      drawPlateGraphic(ctx, 680, 280, 410, 92, 'CB 1234 AB', 'BG', '#1d4ed8', 8);
      drawPlateGraphic(ctx, 360, 500, 360, 82, 'TR AB 123', 'D', '#1d4ed8', 0);
    } else if (key === 'night_glare') {
      name = 'Gece Flaş Parlaması • 34 KMO 2027';
      ctx.fillStyle = '#05070d';
      ctx.fillRect(0, 0, c.width, c.height);
      drawPlateGraphic(ctx, 260, 310, 680, 150, '34 KMO 2027', 'TR', '#1d4ed8', 0, '#f1f5f9');
      // Intense radial flash hotspot washing out right half of retroreflective plate
      const glare = ctx.createRadialGradient(730, 385, 25, 730, 385, 260);
      glare.addColorStop(0, 'rgba(255, 255, 255, 0.82)');
      glare.addColorStop(0.5, 'rgba(255, 255, 255, 0.45)');
      glare.addColorStop(1, 'rgba(255, 255, 255, 0)');
      ctx.fillStyle = glare;
      ctx.fillRect(0, 0, c.width, c.height);
    } else if (key === 'night_dark') {
      name = 'Karanlık / Far Gölgesi • PB 4567 KH';
      ctx.fillStyle = '#07090f';
      ctx.fillRect(0, 0, c.width, c.height);
      drawPlateGraphic(ctx, 260, 310, 680, 150, 'PB 4567 KH', 'BG', '#1e3a8a', 4, '#5a616d');
      ctx.fillStyle = 'rgba(0, 0, 0, 0.42)';
      ctx.fillRect(0, 0, c.width, c.height);
    } else if (key === 'night_steep') {
      name = '40° Çapraz Gece • 34 DYC 499';
      ctx.fillStyle = '#090c14';
      ctx.fillRect(0, 0, c.width, c.height);
      drawPlateGraphic(ctx, 270, 300, 660, 145, '34 DYC 499', 'TR', '#1d4ed8', 40, '#e8dcc0');
    }

    const thumb = E.downscaleToCanvas(c, 180).toDataURL('image/jpeg', 0.72);
    const item = {
      id: `s_${Date.now()}`,
      name,
      canvas: c,
      thumbUrl: thumb,
      results: null,
      allDetections: [],
      timing: null,
      engine: ''
    };
    state.photoQueue = [item, ...state.photoQueue].slice(0, 12);
    state.activePhotoId = item.id;
    renderThumbQueue();
    renderActivePhoto();
    await scanPhotoItem(item);
  }

  /* ==========================================================================
     Live Camera Loop
     ========================================================================== */
  function clearLiveOverlay() {
    const ov = $('liveOverlay');
    if (!ov) return;
    ov.getContext('2d').clearRect(0, 0, ov.width, ov.height);
  }

  function drawLiveOverlay(video, frameBox, boxes, labels) {
    const ov = $('liveOverlay');
    if (!ov || !video) return;
    const cw = video.clientWidth || 320;
    const ch = video.clientHeight || 240;
    if (ov.width !== cw || ov.height !== ch) {
      ov.width = cw;
      ov.height = ch;
    }
    const ctx = ov.getContext('2d');
    ctx.clearRect(0, 0, cw, ch);
    const sx = cw / Math.max(1, frameBox.width);
    const sy = ch / Math.max(1, frameBox.height);
    for (let i = 0; i < boxes.length; i++) {
      const b = boxes[i];
      const rx = b.x * sx, ry = b.y * sy, rw = b.width * sx, rh = b.height * sy;
      ctx.strokeStyle = '#10b981';
      ctx.lineWidth = 3;
      ctx.strokeRect(rx, ry, rw, rh);
      if (labels[i]) {
        ctx.font = 'bold 13px sans-serif';
        const tw = ctx.measureText(labels[i]).width + 10;
        const ly = Math.max(2, ry - 22);
        ctx.fillStyle = 'rgba(16, 185, 129, 0.92)';
        ctx.fillRect(rx, ly, tw, 20);
        ctx.fillStyle = '#052e16';
        ctx.fillText(labels[i], rx + 5, ly + 14);
      }
    }
  }

  function captureVisibleVideo(video, maxDim) {
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const cw = video.clientWidth || vw;
    const ch = video.clientHeight || vh;
    const vr = vw / Math.max(1, vh);
    const br = cw / Math.max(1, ch);
    let visW = vw, visH = vh, ox = 0, oy = 0;
    if (vr > br) { visW = vh * br; ox = (vw - visW) / 2; }
    else { visH = vw / br; oy = (vh - visH) / 2; }
    const scale = Math.max(visW, visH) > maxDim ? maxDim / Math.max(visW, visH) : 1;
    const dw = Math.max(16, Math.round(visW * scale));
    const dh = Math.max(16, Math.round(visH * scale));
    const c = document.createElement('canvas');
    c.width = dw;
    c.height = dh;
    c.getContext('2d').drawImage(video, ox, oy, visW, visH, 0, 0, dw, dh);
    return c;
  }

  function pushLiveHistory(res) {
    const existingIdx = state.liveHistory.findIndex(x => x.compact === res.compact);
    if (existingIdx >= 0) state.liveHistory.splice(existingIdx, 1);
    state.liveHistory.unshift(res);
    state.liveHistory = state.liveHistory.slice(0, 10);
    const card = $('liveHistoryCard');
    if (card) card.classList.remove('hidden');
    if ($('liveHistoryCount')) $('liveHistoryCount').textContent = String(state.liveHistory.length);
    renderResultCards($('liveHistoryList'), state.liveHistory);
  }

  async function runLiveTick(sessionId) {
    if (state.liveSessionId !== sessionId || state.liveBusy || state.activeTab !== 'camera') return;
    const video = $('liveVideo');
    if (!video || !video.videoWidth) {
      state.liveTimer = setTimeout(() => runLiveTick(sessionId), 260);
      return;
    }

    state.liveBusy = true;
    const t0 = performance.now();
    try {
      const frame = captureVisibleVideo(video, 960);
      const boxes = await E.detectPlatesOnnx(frame, 0.28);
      if (state.liveSessionId !== sessionId) return;

      if (boxes.length > 0) {
        const top = boxes.slice(0, 3);
        const labels = [];
        let best = null;
        for (let i = 0; i < top.length; i++) {
          const r = await E.readBoxMultiVariantOnnx(frame, top[i], {
            deepTta: false
          });
          labels.push(r ? r.plate : 'Plaka');
          if (r && (!best || r.ocrConf > best.ocrConf)) best = r;
        }
        drawLiveOverlay(video, frame, top, labels);

        if (best) {
          const cnt = (state.liveVotes.get(best.compact) || 0) + 1;
          state.liveVotes.set(best.compact, cnt);
          const lock = $('liveLockBanner');
          if (cnt >= 2 || (best.ocrConf >= 0.90 && best.minSlotP >= 0.78)) {
            if (lock) {
              lock.textContent = `${best.isForeign ? '🌍' : '🇹🇷'} ${best.plate} (%${Math.round(best.ocrConf * 100)})`;
              lock.classList.remove('hidden');
            }
            if (cnt === 2 || best.ocrConf >= 0.92) {
              pushLiveHistory(best);
              playChime();
            }
            $('liveStatusText').textContent = `Doğrulandı: ${best.plate} • ${best.countryLabel}`;
          } else {
            $('liveStatusText').textContent = `Okunuyor: ${best.plate} (${cnt}/2)`;
          }
        }
      } else {
        clearLiveOverlay();
        $('liveLockBanner').classList.add('hidden');
        $('liveStatusText').textContent = 'Plaka aranıyor — kamerayı araca doğrultun...';
      }
    } catch (e) {
      console.warn('liveTick error:', e);
    } finally {
      state.liveBusy = false;
    }

    const elapsed = performance.now() - t0;
    const nextDelay = Math.max(180, Math.min(900, Math.round(elapsed * 0.45)));
    if (state.liveSessionId === sessionId && state.activeTab === 'camera') {
      state.liveTimer = setTimeout(() => runLiveTick(sessionId), nextDelay);
    }
  }

  async function startLiveCamera() {
    stopLiveCamera();
    const sid = ++state.liveSessionId;
    state.liveVotes = new Map();
    $('liveStatusText').textContent = 'Yerel ONNX motoru hazırlanıyor...';

    const ok = await E.init((msg) => {
      if (state.liveSessionId === sid) $('liveStatusText').textContent = msg;
    });
    await refreshCacheUI();
    if (state.liveSessionId !== sid) return;
    if (!ok) {
      $('liveStatusText').textContent = 'Canlı tarama için ONNX modeli gerekiyor. Fotoğraf sekmesini kullanabilirsiniz.';
      return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      $('liveStatusText').textContent = 'Bu tarayıcıda canlı kamera desteklenmiyor. "Fotoğraf Çek" butonunu kullanın.';
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1080 } },
        audio: false
      });
      if (state.liveSessionId !== sid) {
        stream.getTracks().forEach(t => t.stop());
        return;
      }
      state.stream = stream;
      const video = $('liveVideo');
      video.srcObject = stream;
      await video.play();

      const track = stream.getVideoTracks()[0];
      const caps = track && track.getCapabilities ? track.getCapabilities() : null;
      if (caps) {
        if (caps.torch) $('btnLiveTorch').classList.remove('hidden');
        if (caps.zoom && caps.zoom.max > caps.zoom.min + 0.1) {
          const zr = $('liveZoomRange');
          zr.min = String(Math.max(1, caps.zoom.min));
          zr.max = String(Math.min(3, caps.zoom.max));
          zr.value = zr.min;
          $('liveZoomLabel').textContent = `${parseFloat(zr.value).toFixed(1)}x`;
          $('liveZoomWrap').classList.remove('hidden');
        }
        if (caps.exposureCompensation && typeof caps.exposureCompensation.min === 'number' && typeof caps.exposureCompensation.max === 'number') {
          const er = $('liveExpRange');
          er.min = String(Math.max(-2.5, caps.exposureCompensation.min));
          er.max = String(Math.min(1.5, caps.exposureCompensation.max));
          er.step = String(caps.exposureCompensation.step || 0.25);
          er.value = '0';
          $('liveExpLabel').textContent = '0.0 EV';
          $('liveExpWrap').classList.remove('hidden');
        }
      }

      $('liveStatusText').textContent = 'Plaka aranıyor — kamerayı araca doğrultun...';
      runLiveTick(sid);
    } catch (err) {
      $('liveStatusText').textContent = (err && err.message) ? err.message : 'Kamera izni alınamadı.';
    }
  }

  function stopLiveCamera() {
    state.liveSessionId++;
    state.liveBusy = false;
    state.torchOn = false;
    if (state.liveTimer) {
      clearTimeout(state.liveTimer);
      state.liveTimer = null;
    }
    if (state.stream) {
      state.stream.getTracks().forEach(t => t.stop());
      state.stream = null;
    }
    const video = $('liveVideo');
    if (video) {
      try { video.pause(); } catch (e) {}
      video.srcObject = null;
    }
    clearLiveOverlay();
    if ($('liveLockBanner')) $('liveLockBanner').classList.add('hidden');
    if ($('btnLiveTorch')) $('btnLiveTorch').classList.add('hidden');
    if ($('liveZoomWrap')) $('liveZoomWrap').classList.add('hidden');
    if ($('liveExpWrap')) $('liveExpWrap').classList.add('hidden');
  }

  async function freezeAndDeepAnalyze() {
    const video = $('liveVideo');
    if (!video || !video.videoWidth) return;
    const frame = captureVisibleVideo(video, 1920);
    const thumb = E.downscaleToCanvas(frame, 180).toDataURL('image/jpeg', 0.72);
    stopLiveCamera();
    const item = {
      id: `cam_${Date.now()}`,
      name: `Kamera Karesi ${new Date().toLocaleTimeString('tr-TR')}`,
      canvas: frame,
      thumbUrl: thumb,
      results: null,
      allDetections: [],
      timing: null,
      engine: ''
    };
    state.photoQueue = [item, ...state.photoQueue].slice(0, 12);
    state.activePhotoId = item.id;
    switchTab('photo');
    renderThumbQueue();
    renderActivePhoto();
    await scanPhotoItem(item);
  }

  /* ==========================================================================
     Bootstrap & Event Bindings
     ========================================================================== */
  function initApp() {
    updateNetworkPill();
    window.addEventListener('online', updateNetworkPill);
    window.addEventListener('offline', updateNetworkPill);

    if ('serviceWorker' in navigator) {
      const hadController = Boolean(navigator.serviceWorker.controller);
      let swReloading = false;
      navigator.serviceWorker.addEventListener('controllerchange', () => {
        if (hadController && !swReloading) {
          swReloading = true;
          window.location.reload();
        }
      });
      navigator.serviceWorker.register('./sw.js')
        .then((reg) => { if (reg && typeof reg.update === 'function') reg.update().catch(() => {}); })
        .catch(e => console.warn('SW register failed:', e));
    }

    $('btnPreloadModels').addEventListener('click', preloadModelsFlow);
    $('tabBtnPhoto').addEventListener('click', () => switchTab('photo'));
    $('tabBtnCamera').addEventListener('click', () => switchTab('camera'));

    $('btnTakePhoto').addEventListener('click', () => {
      $('inputCameraPhoto').value = '';
      $('inputCameraPhoto').click();
    });
    $('btnPickGallery').addEventListener('click', () => {
      $('inputGalleryPhoto').value = '';
      $('inputGalleryPhoto').click();
    });
    $('inputCameraPhoto').addEventListener('change', (e) => handleFiles(e.target.files));
    $('inputGalleryPhoto').addEventListener('change', (e) => handleFiles(e.target.files));

    document.querySelectorAll('.chip[data-sample]').forEach(btn => {
      btn.addEventListener('click', () => runSyntheticSample(btn.getAttribute('data-sample')));
    });

    $('btnToggleManualCrop').addEventListener('click', () => {
      state.manualCropMode = !state.manualCropMode;
      state.dragStart = null;
      state.dragCurrent = null;
      syncManualCropUI();
      drawPreviewCanvas();
    });

    $('btnRescanPhoto').addEventListener('click', () => {
      const item = getActivePhoto();
      if (item) scanPhotoItem(item);
    });

    $('btnScanAllPhotos').addEventListener('click', async () => {
      for (const item of state.photoQueue) {
        await scanPhotoItem(item);
      }
    });

    $('btnLiveCapture').addEventListener('click', freezeAndDeepAnalyze);
    $('btnLiveRestart').addEventListener('click', startLiveCamera);
    $('btnLiveTorch').addEventListener('click', async () => {
      if (!state.stream) return;
      const track = state.stream.getVideoTracks()[0];
      try {
        state.torchOn = !state.torchOn;
        await track.applyConstraints({ advanced: [{ torch: state.torchOn }] });
        $('btnLiveTorch').textContent = state.torchOn ? '🔦 Kapat' : '🔦 Fener';
        // Auto-reduce exposure compensation when torch is ON to prevent blown-out reflective plates
        const caps = track.getCapabilities ? track.getCapabilities() : null;
        if (caps && caps.exposureCompensation && typeof caps.exposureCompensation.min === 'number') {
          const targetEv = state.torchOn ? Math.max(caps.exposureCompensation.min, -1.5) : 0;
          try {
            await track.applyConstraints({ advanced: [{ exposureCompensation: targetEv }] });
            const er = $('liveExpRange');
            if (er) er.value = String(targetEv);
            if ($('liveExpLabel')) $('liveExpLabel').textContent = `${targetEv.toFixed(1)} EV`;
          } catch (evErr) {}
        }
      } catch (e) {}
    });
    $('liveExpRange').addEventListener('input', async (e) => {
      const ev = parseFloat(e.target.value);
      $('liveExpLabel').textContent = `${ev.toFixed(1)} EV`;
      if (!state.stream) return;
      const track = state.stream.getVideoTracks()[0];
      try { await track.applyConstraints({ advanced: [{ exposureCompensation: ev }] }); } catch (err) {}
    });
    $('liveZoomRange').addEventListener('input', async (e) => {
      const v = parseFloat(e.target.value);
      $('liveZoomLabel').textContent = `${v.toFixed(1)}x`;
      if (!state.stream) return;
      const track = state.stream.getVideoTracks()[0];
      try { await track.applyConstraints({ advanced: [{ zoom: v }] }); } catch (err) {}
    });
    $('liveVideo').addEventListener('click', async () => {
      if (!state.stream) return;
      const track = state.stream.getVideoTracks()[0];
      try {
        const caps = track.getCapabilities ? track.getCapabilities() : null;
        if (caps && Array.isArray(caps.focusMode) && caps.focusMode.includes('single-shot')) {
          await track.applyConstraints({ advanced: [{ focusMode: 'single-shot' }] });
        }
      } catch (e) {}
    });
    $('btnClearLiveHistory').addEventListener('click', () => {
      state.liveHistory = [];
      $('liveHistoryCard').classList.add('hidden');
      $('liveHistoryList').innerHTML = '';
    });

    $('btnClearCache').addEventListener('click', async () => {
      await E.clearModelCache();
      await refreshCacheUI();
      toast('Model önbelleği temizlendi.', 'ok');
    });

    document.addEventListener('visibilitychange', () => {
      if (document.hidden && state.activeTab === 'camera') stopLiveCamera();
    });

    bindManualCropEvents();
    refreshCacheUI();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initApp);
  } else {
    initApp();
  }
})();
