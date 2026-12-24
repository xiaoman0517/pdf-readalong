(() => {
  'use strict';

  const $ = (sel) => document.querySelector(sel);

  const els = {
    fileInput: $('#fileInput'),
    welcomeFileInput: $('#welcomeFileInput'),
    homeBtn: $('#homeBtn'),
    welcome: $('#welcome'),
    viewer: $('#viewer'),
    pages: $('#pages'),
    bookTitle: $('#bookTitle'),
    player: $('#player'),
    audio: $('#audio'),
    prevBtn: $('#prevBtn'),
    playBtn: $('#playBtn'),
    nextBtn: $('#nextBtn'),
    playIcon: $('#playIcon'),
    posText: $('#posText'),
    phaseText: $('#phaseText'),
    nowText: $('#nowText'),
    progressFill: $('#progressFill'),
    speedQuick: $('#speedQuick'),
    explainToggle: $('#explainToggle'),
    ttsStatus: $('#ttsStatus'),
    llmStatus: $('#llmStatus'),
    settingsBtn: $('#settingsBtn'),
    settingsPop: $('#settingsPop'),
    voiceSel: $('#voiceSel'),
    rateSel: $('#rateSel'),
    optExplain: $('#optExplain'),
    grammarRow: $('#grammarRow'),
    optGrammar: $('#optGrammar'),
    bulkExplainBox: $('#bulkExplainBox'),
    bulkExplainCount: $('#bulkExplainCount'),
    bulkExplainFill: $('#bulkExplainFill'),
    bulkExplainBtn: $('#bulkExplainBtn'),
    bulkExplainStop: $('#bulkExplainStop'),
    bulkExplainHint: $('#bulkExplainHint'),
    optPause: $('#optPause'),
    optDelay: $('#optDelay'),
    optDelayVal: $('#optDelayVal'),
    delayRow: $('#delayRow'),
    modeHint: $('#modeHint'),
    panel: $('#explainPanel'),
    panelBody: $('#panelBody'),
    panelClose: $('#panelClose'),
    panelFoot: $('#panelFoot'),
    panelCountdown: $('#panelCountdown'),
    panelNextBtn: $('#panelNextBtn'),
    recentSection: $('#recentSection'),
    recentList: $('#recentList'),
    dropOverlay: $('#dropOverlay'),
    toast: $('#toast'),
  };

  const LS_SETTINGS = 'ra_settings_v1';
  const LS_PROGRESS = 'ra_progress_';
  const PREFETCH_IDLE_BATCHES = 2;
  const PREFETCH_ACTIVE_BATCHES = 3;

  const state = {
    book: null,
    current: 0,
    phase: 'idle', // idle | loading | playing | paused | waiting
    token: 0,
    batchSize: 12,
    primeCount: 12,
    needPrime: true,
    loadingDetail: '',
    prefetchSeq: 0,
    settings: loadSettings(),
    status: null,
    voices: [],
    audioCache: new Map(), // `${voice}:${index}` -> { promise, url }
    explainCache: new Map(), // `${index}:${grammar}` -> Promise<data>
    explainAbort: null,
    explainPendingKey: null,
    explainPendingSeq: null,
    explainSeq: 0,
    panelIndex: -1,
    panelReq: 0,
    bulk: null, // server status for settings -> pre-download explanations
    bulkReq: 0,
    countdownRemain: 0,
    timers: { hide: null, countdown: null, advance: null },
    toastTimer: null,
    scrollScheduled: false,
  };

  // ------------------------------------------------------------------ utils
  function esc(s) {
    return String(s ?? '').replace(/[&<>"']/g, (c) => (
      { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
    ));
  }
  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
  function sentence(i) { return state.book ? state.book.sentences[i] : null; }
  function totalSentences() { return state.book ? state.book.sentences.length : 0; }
  function isActive() { return ['loading', 'playing', 'paused', 'waiting'].includes(state.phase); }
  function currentVoice() {
    return state.settings.voice || (state.status && state.status.default_voice) || undefined;
  }

  function loadSettings() {
    const def = {
      voice: null,
      rate: 1,
      showExplain: true,
      showGrammar: true,
      pauseOnExplain: false,
      panelDelay: 5,
    };
    try {
      return Object.assign(def, JSON.parse(localStorage.getItem(LS_SETTINGS) || '{}'));
    } catch (_) {
      return def;
    }
  }
  function grammarEnabled() {
    return state.settings.showGrammar !== false;
  }
  function isBulkActive() {
    return !!(state.bulk && state.bulk.active);
  }
  function saveSettings() {
    try { localStorage.setItem(LS_SETTINGS, JSON.stringify(state.settings)); } catch (_) {}
  }
  function persistProgress() {
    if (!state.book) return;
    try { localStorage.setItem(LS_PROGRESS + state.book.id, String(state.current)); } catch (_) {}
  }

  // ------------------------------------------------------------------ toast
  function showToast(msg, duration = 2600) {
    clearTimeout(state.toastTimer);
    els.toast.textContent = msg;
    els.toast.hidden = false;
    if (duration > 0) state.toastTimer = setTimeout(hideToast, duration);
  }
  function hideToast() {
    clearTimeout(state.toastTimer);
    els.toast.hidden = true;
  }

  // ------------------------------------------------------------------ status / voices
  async function refreshStatus() {
    try {
      const res = await fetch('/api/status');
      if (!res.ok) return;
      const s = await res.json();
      state.status = s;
      state.voices = s.voices || [];
      state.batchSize = s.batch_size || 12;
      state.primeCount = s.prime_sentences || state.batchSize;
      updateStatusPills(s);
      updateVoiceSelect();
    } catch (_) { /* server momentarily unavailable */ }
  }

  function updateStatusPills(s) {
    const tts = s.tts || {};
    const ttsState = tts.state === 'ready' ? 'ready' : tts.state === 'error' ? 'error' : 'loading';
    els.ttsStatus.dataset.state = ttsState;
    els.ttsStatus.querySelector('.pill-label').textContent =
      ttsState === 'ready' ? '语音就绪' : ttsState === 'error' ? '语音异常' : '语音加载中';
    els.ttsStatus.title = `语音合成：${tts.model || ''}` + (tts.error ? `\n错误：${tts.error}` : '');

    const ol = s.ollama || {};
    if (ol.ok) {
      els.llmStatus.dataset.state = 'ready';
      els.llmStatus.querySelector('.pill-label').textContent = '解释就绪';
      els.llmStatus.title = `本地解释模型：Ollama · ${ol.model}`;
    } else if (ol.models && ol.models.length) {
      els.llmStatus.dataset.state = 'error';
      els.llmStatus.querySelector('.pill-label').textContent = '缺少模型';
      els.llmStatus.title = `Ollama 已启动，但未找到模型 ${ol.model}。已有：${ol.models.join(', ')}`;
    } else {
      els.llmStatus.dataset.state = 'error';
      els.llmStatus.querySelector('.pill-label').textContent = '解释离线';
      els.llmStatus.title = `无法连接本地 Ollama（${ol.error || '未启动'}），请运行 ollama serve`;
    }
  }

  function updateVoiceSelect() {
    const sel = els.voiceSel;
    const voices = state.voices;
    if (!voices.length) return;
    const prevValue = sel.value;
    sel.innerHTML = '';
    for (const v of voices) {
      const opt = document.createElement('option');
      opt.value = v.id;
      opt.textContent = v.label || v.id;
      sel.appendChild(opt);
    }
    const wanted = [state.settings.voice, prevValue, state.status && state.status.default_voice]
      .find((id) => id && voices.some((v) => v.id === id));
    const finalVoice = wanted || voices[0].id;
    sel.value = finalVoice;
    if (state.settings.voice !== finalVoice) {
      state.settings.voice = finalVoice;
      saveSettings();
    }
  }

  // ------------------------------------------------------------------ settings UI
  function syncSettingsUI() {
    const s = state.settings;
    document.body.classList.toggle('explain-on', !!s.showExplain);
    if (els.voiceSel.options.length && s.voice) els.voiceSel.value = s.voice;
    els.rateSel.value = String(s.rate);
    els.speedQuick.value = String(s.rate);
    els.optExplain.checked = !!s.showExplain;
    els.grammarRow.hidden = !s.showExplain;
    els.optGrammar.checked = grammarEnabled();
    els.optPause.checked = !!s.pauseOnExplain;
    els.optDelay.value = String(s.panelDelay);
    els.optDelayVal.textContent = String(s.panelDelay);
    els.delayRow.hidden = !s.pauseOnExplain;
    els.modeHint.textContent = s.pauseOnExplain
      ? '句子读完后会停下来：解释面板停留设定的秒数后自动隐藏并继续下一句；按空格或点“继续下一句”可立即继续。'
      : '朗读不停顿：解释随当前句出现，句子读完后面板自动淡出并继续下一句。';
  }

  function applyRate() {
    const r = Number(state.settings.rate) || 1;
    els.audio.playbackRate = r;
    els.audio.defaultPlaybackRate = r;
  }

  function onVoiceChanged() {
    clearAudioCache();
    const wasActive = isActive();
    clearFlowTimers();
    state.token++;
    stopAudioElement();
    state.needPrime = true;
    state.loadingDetail = '';
    if (!state.book) return;
    if (wasActive) {
      // The new voice needs its own audio cache; wait once for the prime
      // window (explanations are shared across voices and stay cached).
      if (isBulkActive()) {
        state.phase = 'idle';
        updatePlayerUI();
        return;
      }
      playSentence(state.current, { prime: true });
    } else {
      state.phase = 'idle';
      updatePlayerUI();
      if (isBulkActive()) return;
      prefetchBatch(state.current, PREFETCH_IDLE_BATCHES);
    }
  }

  // ------------------------------------------------------------------ bulk explanation cache
  async function refreshBulkStatus() {
    if (!state.book) {
      renderBulkStatus();
      return;
    }
    const bookId = state.book.id;
    const reqId = ++state.bulkReq;
    try {
      const params = new URLSearchParams();
      params.set('grammar', grammarEnabled() ? '1' : '0');
      const res = await fetch(
        `/api/books/${bookId}/explanations/bulk?${params.toString()}`
      );
      if (!res.ok) return;
      const data = await res.json();
      if (reqId !== state.bulkReq || !state.book || state.book.id !== bookId) return;
      state.bulk = data;
      renderBulkStatus();
    } catch (_) { /* server momentarily busy */ }
  }

  function renderBulkStatus() {
    if (!els.bulkExplainBox) return;
    if (!state.book) {
      els.bulkExplainBox.hidden = true;
      return;
    }
    const b = state.bulk || {};
    const total = Number(b.total ?? totalSentences()) || 0;
    const cached = Number(b.cached) || 0;
    const missing = Math.max(0, total - cached);
    const grammar = grammarEnabled();
    const active = !!b.active;
    const activeOtherGrammar =
      active &&
      b.job_grammar !== null &&
      b.job_grammar !== undefined &&
      !!b.job_grammar !== grammar;
    els.bulkExplainBox.hidden = false;
    els.bulkExplainCount.textContent =
      `已缓存 ${cached} / ${total} 句（${grammar ? '含语法点' : '不含语法点'}）`;
    const pct = total ? Math.min(100, Math.round((cached * 1000) / total) / 10) : 0;
    els.bulkExplainFill.style.width = `${pct}%`;
    els.bulkExplainStop.hidden = !active;
    els.bulkExplainBtn.disabled = active || missing <= 0;
    const cancelling = !!(active && b.cancelling);
    els.bulkExplainStop.disabled = cancelling;
    els.bulkExplainStop.textContent = cancelling ? '正在停止…' : '停止';
    els.bulkExplainBtn.textContent = missing <= 0
      ? '全书解释已缓存'
      : active
        ? `后台生成中（剩余 ${missing} 句）`
        : `预下载剩余 ${missing} 句`;

    let hint;
    if (active) {
      if (activeOtherGrammar) {
        hint = `后台正在按「${b.job_grammar ? '含语法点' : '不含语法点'}」模式生成；切换语法开关后请先停止，再按新设置重新开始。`;
      } else if (cancelling) {
        hint = '正在停止提前缓存（等待当前这一句解释收尾）…';
      } else if (b.waiting === 'tts') {
        hint = '正在等待当前语音批次结束…之后只运行解释缓存，不再继续合成语音。';
      } else if (b.waiting === 'busy') {
        hint = '正在等待上一个解释任务收尾，随后继续预下载。';
      } else if (b.waiting === 'prefetch') {
        hint = '正在为当前朗读的预取让路，随后继续预下载。';
      } else if (typeof b.current === 'number') {
        hint = `正在后台生成解释… 当前第 ${b.current + 1} 句，本次已完成 ${b.processed || 0} 句（期间不合成语音）。`;
      } else {
        hint = '正在后台准备生成解释…（期间不合成语音）';
      }
    } else if (missing <= 0) {
      hint = b.unloaded
        ? '全书解释已写入本地缓存，并已释放本地大模型的显存。之后用相同设置阅读（切换音色也可以）会直接读取缓存，不再调用大模型占用 GPU。'
        : '全书解释已写入本地缓存。之后用相同设置阅读（切换音色也可以）会直接读取缓存，不再调用本地大模型占用 GPU。';
    } else if (b.error) {
      hint = `预下载中断：${b.error}。已生成的解释会保留，可再次点击继续。`;
    } else if (b.failed) {
      hint = `上次有 ${b.failed} 句生成失败，已保存其余结果；再次点击可重试剩余部分。`;
    } else {
      hint = '提前把全书的中文释义、重点词汇和语法点生成并保存到本地；开始后只运行解释缓存，不合成语音，朗读会暂时停用。完成后阅读时直接读取缓存，不再调用本地大模型占用 GPU。开启/关闭语法点使用不同缓存，需分别提前生成。';
    }
    els.bulkExplainHint.textContent = hint;
  }

  async function cancelBulkJob() {
    if (!state.book) return false;
    const b = state.bulk;
    if (!b || !b.active) return false;
    try {
      await fetch(`/api/books/${state.book.id}/explanations/bulk/cancel`, {
        method: 'POST',
      });
      return true;
    } catch (_) {
      return false;
    }
  }

  function stopPlaybackForBulk() {
    if (!state.book) return false;
    const wasBusy = isActive() || !els.audio.paused;
    if (!wasBusy) return false;
    clearFlowTimers();
    state.token++;
    stopAudioElement();
    state.phase = 'idle';
    state.loadingDetail = '';
    state.needPrime = true;
    hidePanel(false);
    updatePlayerUI();
    persistProgress();
    return true;
  }

  async function startBulkExplain() {
    if (!state.book) return;
    const bookId = state.book.id;
    els.bulkExplainBtn.disabled = true;
    const stoppedPlayback = stopPlaybackForBulk();
    try {
      const res = await fetch(`/api/books/${bookId}/explanations/bulk`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ grammar: grammarEnabled() }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      if (state.book && state.book.id === bookId) {
        state.bulk = data;
        renderBulkStatus();
      }
      showToast(
        stoppedPlayback
          ? '已暂停朗读并开始提前缓存解释；期间不会合成语音'
          : '已开始提前缓存解释；期间不会合成语音，可在设置里查看进度',
        3200
      );
    } catch (err) {
      showToast(`开始预下载失败：${err.message || err}`, 3600);
    }
    refreshBulkStatus();
  }

  async function stopBulkExplain(opts = {}) {
    const stopped = await cancelBulkJob();
    if (!opts.silent && stopped) {
      showToast('已停止提前生成，已完成部分会保留', 2400);
    }
    for (let i = 0; i < 24; i++) {
      await new Promise((r) => setTimeout(r, 250));
      await refreshBulkStatus();
      if (!isBulkActive()) break;
    }
    if (state.book && !isBulkActive() && opts.restorePrefetch !== false) {
      prefetchBatch(state.current, PREFETCH_IDLE_BATCHES);
    }
  }

  // ------------------------------------------------------------------ book list / upload
  async function refreshRecent() {
    try {
      const res = await fetch('/api/books');
      if (!res.ok) return;
      const data = await res.json();
      const books = data.books || [];
      els.recentSection.hidden = books.length === 0;
      els.recentList.innerHTML = '';
      for (const b of books) {
        const item = document.createElement('div');
        item.className = 'recent-item';
        item.dataset.id = b.id;
        const date = b.created_at ? new Date(b.created_at * 1000).toLocaleDateString() : '';
        const saved = Number(localStorage.getItem(LS_PROGRESS + b.id) || 0);
        const total = Number(b.sentence_count) || 0;
        const progressText =
          saved > 0 && (total === 0 || saved < total)
            ? ` · 读至第 ${saved + 1} 句`
            : total > 0 && saved >= total - 1
              ? ' · 已读完'
              : '';
        item.innerHTML =
          `<div class="recent-cover"></div>` +
          `<div class="recent-main">` +
          `<div class="recent-title">${esc(b.title || b.filename)}</div>` +
          `<div class="recent-meta">${b.page_count} 页 · ${b.sentence_count} 句${progressText}${date ? ' · ' + date : ''}</div>` +
          `</div>` +
          `<button class="recent-del" title="从列表移除（不会删除原始 PDF）">×</button>`;
        els.recentList.appendChild(item);
      }
    } catch (_) { /* ignore */ }
  }

  async function uploadFile(file) {
    if (!file) return;
    if (!/\.pdf$/i.test(file.name) && file.type !== 'application/pdf') {
      showToast('请选择 PDF 文件');
      return;
    }
    showToast('正在解析 PDF，请稍候…', 0);
    try {
      const fd = new FormData();
      fd.append('file', file);
      const res = await fetch('/api/books', { method: 'POST', body: fd });
      if (!res.ok) {
        let detail = `解析失败 (${res.status})`;
        try { const j = await res.json(); if (j.detail) detail = j.detail; } catch (_) {}
        throw new Error(detail);
      }
      const meta = await res.json();
      hideToast();
      await refreshRecent();
      await openBook(meta.id);
    } catch (err) {
      showToast(err.message || 'PDF 解析失败', 4500);
    }
  }

  // ------------------------------------------------------------------ viewer rendering
  function applyRect(el, rect, pageMeta) {
    const [, x0, y0, x1, y1] = rect;
    const padX = 2.5, padY = 2.5;
    const w = pageMeta.width || 612;
    const h = pageMeta.height || 792;
    el.style.left = `${((x0 - padX) / w) * 100}%`;
    el.style.top = `${((y0 - padY) / h) * 100}%`;
    el.style.width = `${((x1 - x0 + padX * 2) / w) * 100}%`;
    el.style.height = `${((y1 - y0 + padY * 2) / h) * 100}%`;
  }

  function renderPages(meta) {
    const frag = document.createDocumentFragment();
    const wraps = [];
    for (let p = 0; p < meta.page_count; p++) {
      const pm = meta.pages[p] || { width: 612, height: 792 };
      const wrap = document.createElement('div');
      wrap.className = 'page-wrap';
      wrap.dataset.page = String(p);
      wrap.style.aspectRatio = `${pm.width} / ${pm.height}`;
      const img = document.createElement('img');
      img.loading = p > 2 ? 'lazy' : 'eager';
      img.decoding = 'async';
      img.draggable = false;
      img.alt = `第 ${p + 1} 页`;
      img.src = `/api/books/${meta.id}/pages/${p}.png`;
      wrap.appendChild(img);
      wraps.push(wrap);
      frag.appendChild(wrap);
    }
    els.pages.innerHTML = '';
    els.pages.appendChild(frag);

    for (const s of meta.sentences) {
      for (const rect of s.rects) {
        const wrap = wraps[rect[0]];
        if (!wrap) continue;
        const hit = document.createElement('div');
        hit.className = 'sent-hit';
        hit.dataset.index = String(s.index);
        applyRect(hit, rect, meta.pages[rect[0]]);
        wrap.appendChild(hit);
      }
    }
  }

  function highlightAndScroll(index, smooth) {
    els.pages.querySelectorAll('.hl').forEach((el) => el.remove());
    const s = sentence(index);
    if (!s) return;
    for (const rect of s.rects) {
      const wrap = els.pages.querySelector(`.page-wrap[data-page="${rect[0]}"]`);
      if (!wrap) continue;
      const hl = document.createElement('div');
      hl.className = 'hl';
      applyRect(hl, rect, state.book.pages[rect[0]]);
      wrap.appendChild(hl);
    }
    scrollToCurrent(smooth);
  }

  function scrollToCurrent(smooth) {
    requestAnimationFrame(() => {
      const first = els.pages.querySelector('.hl');
      if (!first) return;
      const r = first.getBoundingClientRect();
      const target = window.scrollY + r.top - Math.max(90, window.innerHeight * 0.3);
      window.scrollTo({ top: Math.max(0, target), behavior: smooth ? 'smooth' : 'auto' });
    });
  }

  // ------------------------------------------------------------------ explanation panel
  function cancelExplanationRequest(seq) {
    if (!state.book || seq == null) return;
    try {
      fetch('/api/explain/cancel', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ book_id: state.book.id, seq }),
        keepalive: true,
      }).catch(() => {});
    } catch (_) {}
  }

  function abortPendingExplanation() {
    if (state.explainAbort) {
      try { state.explainAbort.abort(); } catch (_) {}
      state.explainAbort = null;
    }
    if (state.explainPendingSeq != null) {
      const seq = state.explainPendingSeq;
      state.explainPendingSeq = null;
      cancelExplanationRequest(seq);
    }
    if (state.explainPendingKey) {
      state.explainCache.delete(state.explainPendingKey);
      state.explainPendingKey = null;
    }
  }

  function getExplanation(index, opts = {}) {
    const grammar = grammarEnabled();
    const key = `${index}:${grammar ? 'g' : 'n'}`;
    if (!state.explainCache.has(key)) {
      // Date.now()-based ordering survives page reloads: any old request left
      // over from before a reload is automatically considered stale.
      const seq = Math.max((state.explainSeq || 0) + 1, Date.now());
      state.explainSeq = seq;
      const params = new URLSearchParams();
      params.set('grammar', grammar ? '1' : '0');
      params.set('seq', String(seq));
      const voice = currentVoice();
      if (voice) params.set('voice', voice);
      if (opts.defer) params.set('defer', '1');
      state.explainPendingKey = key;
      state.explainPendingSeq = seq;
      const p = fetch(`/api/books/${state.book.id}/explain/${index}?${params.toString()}`, {
        signal: opts.signal,
      })
        .then(async (res) => {
          if (!res.ok) {
            let msg = `解释生成失败 (${res.status})`;
            try { const j = await res.json(); if (j.detail) msg = j.detail; } catch (_) {}
            throw new Error(msg);
          }
          return res.json();
        })
        .catch((err) => {
          if (state.explainCache.get(key) === p) state.explainCache.delete(key);
          throw err;
        });
      state.explainCache.set(key, p);
    }
    return state.explainCache.get(key);
  }

  function setPanelLoading(index, opts = {}) {
    const s = sentence(index);
    const detail = opts.defer
      ? '正在等待语音与中文解释缓存…'
      : (grammarEnabled() ? '正在生成中文解释与语法点…' : '正在生成中文解释与重点词汇…');
    els.panelBody.innerHTML =
      `<div class="sentence-quote">${esc(s ? s.text : '')}</div>` +
      `<div class="panel-loading"><div class="spinner"></div><span>${detail}</span></div>`;
  }

  function renderPanelData(index, data) {
    const s = sentence(index);
    let html = `<div class="sentence-quote">${esc(s ? s.text : '')}</div>`;
    if (data.translation) {
      html += `<div class="block"><div class="block-label">中文释义</div>` +
        `<div class="translation">${esc(data.translation)}</div></div>`;
    }
    if (Array.isArray(data.vocab) && data.vocab.length) {
      html += `<div class="block"><div class="block-label">重点词汇</div><div class="vocab-list">` +
        data.vocab.map((v) => `<span class="vocab-chip"><b>${esc(v.word)}</b>${esc(v.meaning)}</span>`).join('') +
        `</div></div>`;
    }
    if (Array.isArray(data.grammar) && data.grammar.length) {
      html += `<div class="block"><div class="block-label">语法点</div>` +
        data.grammar.map((g) =>
          `<div class="grammar-item"><span class="g-point">${esc(g.point)}</span>` +
          `<p>${esc(g.explanation)}</p></div>`
        ).join('') + `</div>`;
    }
    els.panelBody.innerHTML = html;
  }

  function renderPanelError(index, err) {
    const s = sentence(index);
    els.panelBody.innerHTML =
      `<div class="sentence-quote">${esc(s ? s.text : '')}</div>` +
      `<div class="panel-error">${esc(err.message || '解释生成失败')}` +
      `<div><button class="btn small retry-explain" data-index="${index}">重试</button></div></div>`;
  }

  function showPanelFor(index, force = false, opts = {}) {
    if (!force && !state.settings.showExplain) return;
    clearTimeout(state.timers.hide);
    abortPendingExplanation();
    state.panelIndex = index;
    const reqId = ++state.panelReq;
    const defer = opts.defer !== undefined
      ? !!opts.defer
      : (state.phase === 'loading' || state.phase === 'playing');
    const panel = els.panel;
    panel.hidden = false;
    panel.classList.remove('shown');
    void panel.offsetWidth; // restart the fade-in transition
    panel.classList.add('shown');
    setPanelLoading(index, { defer });
    updatePanelFoot();
    updateExplainToggle();
    requestAnimationFrame(positionPanel);
    const controller = new AbortController();
    state.explainAbort = controller;
    getExplanation(index, { defer, signal: controller.signal }).then((data) => {
      if (state.panelReq !== reqId || state.panelIndex !== index) return;
      state.explainAbort = null;
      state.explainPendingKey = null;
      state.explainPendingSeq = null;
      renderPanelData(index, data);
      positionPanel();
      updateExplainToggle();
    }).catch((err) => {
      if (err && err.name === 'AbortError') return;
      if (state.panelReq !== reqId || state.panelIndex !== index) return;
      state.explainAbort = null;
      state.explainPendingKey = null;
      state.explainPendingSeq = null;
      renderPanelError(index, err);
      positionPanel();
    });
  }

  function hidePanel(immediate = false) {
    clearTimeout(state.timers.hide);
    abortPendingExplanation();
    const panel = els.panel;
    if (panel.hidden) {
      state.panelIndex = -1;
      updateExplainToggle();
      return;
    }
    const finish = () => {
      if (!panel.classList.contains('shown')) {
        panel.hidden = true;
        els.panelBody.innerHTML = '';
        state.panelIndex = -1;
        els.panelFoot.hidden = true;
        updateExplainToggle();
      }
    };
    panel.classList.remove('shown');
    updateExplainToggle();
    if (immediate) finish();
    else state.timers.hide = setTimeout(finish, 210);
  }

  function closePanelByUser() {
    if (!state.book) return;
    if (state.phase === 'waiting') {
      advanceFromWaiting(true);
      return;
    }
    hidePanel(false);
  }

  function togglePanel() {
    if (!state.book) return;
    const visible = !els.panel.hidden && els.panel.classList.contains('shown');
    if (visible) closePanelByUser();
    else showPanelFor(state.current, true);
  }

  function updateExplainToggle() {
    const visible = !els.panel.hidden && els.panel.classList.contains('shown');
    els.explainToggle.classList.toggle('active', visible);
  }

  function updatePanelFoot() {
    const waiting = state.phase === 'waiting' && state.panelIndex === state.current;
    els.panelFoot.hidden = !waiting;
    if (waiting) {
      els.panelCountdown.textContent =
        `面板将在 ${Math.max(1, state.countdownRemain)} 秒后自动隐藏，并继续下一句`;
    }
  }

  function positionPanel() {
    const panel = els.panel;
    if (panel.hidden || state.panelIndex < 0 || !state.book) return;
    const s = sentence(state.panelIndex);
    if (!s) return;
    const pageEl = els.pages.querySelector(`.page-wrap[data-page="${s.page}"]`);
    if (!pageEl) return;
    const hls = els.pages.querySelectorAll('.hl');
    let sentTop = null;
    if (hls.length) sentTop = hls[0].getBoundingClientRect().top;
    const pageRect = pageEl.getBoundingClientRect();
    const pw = panel.offsetWidth || 348;
    const ph = panel.offsetHeight || 300;
    const gap = 18, margin = 12, topbarH = 56, playerH = 92;
    const maxTop = Math.max(topbarH + 8, window.innerHeight - ph - playerH);
    const rightSpace = window.innerWidth - pageRect.right - gap;
    const leftSpace = pageRect.left - gap;
    let left, top;
    if (rightSpace >= pw + margin) {
      left = pageRect.right + gap;
      top = clamp((sentTop ?? pageRect.top) - 10, topbarH + 8, maxTop);
    } else if (leftSpace >= pw + margin) {
      left = pageRect.left - gap - pw;
      top = clamp((sentTop ?? pageRect.top) - 10, topbarH + 8, maxTop);
    } else {
      left = window.innerWidth - pw - margin;
      top = maxTop;
    }
    panel.style.left = `${Math.round(left)}px`;
    panel.style.top = `${Math.round(top)}px`;
  }

  function schedulePanelPosition() {
    if (state.scrollScheduled) return;
    state.scrollScheduled = true;
    requestAnimationFrame(() => {
      state.scrollScheduled = false;
      positionPanel();
    });
  }

  // ------------------------------------------------------------------ audio cache / prefetch
  function clearAudioCache() {
    for (const entry of state.audioCache.values()) {
      if (entry.controller) entry.controller.abort();
      if (entry.url) URL.revokeObjectURL(entry.url);
      else if (entry.promise) entry.promise.then((u) => URL.revokeObjectURL(u)).catch(() => {});
    }
    state.audioCache.clear();
  }

  function pruneAudioCache(keepFrom) {
    for (const [key, entry] of Array.from(state.audioCache.entries())) {
      const idx = Number(key.split(':').pop());
      if (idx < keepFrom) {
        state.audioCache.delete(key);
        if (entry.controller) entry.controller.abort();
        if (entry.url) URL.revokeObjectURL(entry.url);
        else if (entry.promise) entry.promise.then((u) => URL.revokeObjectURL(u)).catch(() => {});
      }
    }
  }

  function fetchAudio(index, voice, signal) {
    const q = voice ? `?voice=${encodeURIComponent(voice)}` : '';
    return fetch(`/api/books/${state.book.id}/audio/${index}${q}`, { signal }).then(async (res) => {
      if (!res.ok) {
        let msg = `音频请求失败 (${res.status})`;
        try { const j = await res.json(); if (j.detail) msg = j.detail; } catch (_) {}
        throw new Error(msg);
      }
      const blob = await res.blob();
      return URL.createObjectURL(blob);
    });
  }

  function getAudioEntry(index) {
    const voice = currentVoice() || 'default';
    const key = `${voice}:${index}`;
    let entry = state.audioCache.get(key);
    if (!entry) {
      const obj = { promise: null, url: null, controller: new AbortController() };
      obj.promise = fetchAudio(index, voice, obj.controller.signal).then((url) => {
        obj.url = url;
        return url;
      }).catch((err) => {
        state.audioCache.delete(key);
        throw err;
      });
      state.audioCache.set(key, obj);
      entry = obj;
    }
    return entry;
  }

  function warmNextAudio(index) {
    if (!state.book || index < 0 || index >= totalSentences()) return;
    getAudioEntry(index).promise.catch(() => {});
  }

  function postPrefetch(indices, opts = {}) {
    if (!state.book || !indices.length) return;
    // Date.now()-based sequence: survives page reloads so a fresh page's
    // lookahead window is never mistaken for a stale request from an old one.
    state.prefetchSeq = Math.max((state.prefetchSeq || 0) + 1, Date.now());
    const seq = state.prefetchSeq;
    const explain = opts.explain !== undefined ? !!opts.explain : !!state.settings.showExplain;
    fetch('/api/tts/prefetch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        book_id: state.book.id,
        voice: currentVoice() || null,
        indices,
        seq,
        grammar: grammarEnabled(),
        explain,
      }),
    }).catch(() => {});
  }

  function prefetchBatch(start, batches = PREFETCH_IDLE_BATCHES, opts = {}) {
    if (!state.book) return;
    const total = totalSentences();
    const from = Math.max(0, start);
    const count = state.batchSize * batches;
    const indices = [];
    for (let i = from; i < Math.min(total, from + count); i++) indices.push(i);
    postPrefetch(indices, opts);
  }

  // Wait once before a fresh region starts: both the upcoming audio and its
  // Chinese explanations are cached by the server's background workers.
  async function waitForPrime(index, token) {
    if (!state.book) return false;
    const total = totalSentences();
    const count = Math.min(Math.max(1, state.primeCount || state.batchSize || 12), total - index);
    if (count <= 0) return true;
    const voice = currentVoice();
    const grammar = grammarEnabled();
    let lastExplainReady = -1;
    let stallSince = 0;
    while (token === state.token) {
      const ollamaDown = !!(state.status && state.status.ollama && state.status.ollama.ok === false);
      const explain = !!state.settings.showExplain && !ollamaDown;
      try {
        const params = new URLSearchParams();
        params.set('index', String(index));
        params.set('count', String(count));
        params.set('voice', voice || '');
        params.set('grammar', grammar ? '1' : '0');
        params.set('explain', explain ? '1' : '0');
        params.set('adaptive', '1');
        const res = await fetch(`/api/books/${state.book.id}/prepare?${params.toString()}`);
        if (res.ok && token === state.token) {
          const p = await res.json();
          if (p.ready) {
            state.loadingDetail = '';
            return true;
          }
          if (p.audio_ready >= p.count) {
            // Explanations are generated right after audio; don't let a
            // failing LLM call block audio playback forever. While a TTS
            // batch is running, explanations legitimately wait for it.
            if (explain && p.explain_ready < p.count) {
              if (p.explain_ready !== lastExplainReady) {
                lastExplainReady = p.explain_ready;
                stallSince = Date.now();
              } else if (!p.tts_busy && stallSince && Date.now() - stallSince > 30000) {
                state.loadingDetail = '';
                return true;
              }
            } else {
              stallSince = 0;
            }
          } else {
            lastExplainReady = -1;
            stallSince = 0;
          }
          const parts = [`语音 ${p.audio_ready}/${p.count}`];
          if (explain) parts.push(`解释 ${p.explain_ready}/${p.count}`);
          if (token === state.token && state.phase === 'loading') {
            state.loadingDetail = `预缓存中 ${parts.join(' · ')}`;
            updatePlayerUI();
          }
        }
      } catch (_) { /* server momentarily busy */ }
      await new Promise((r) => setTimeout(r, 300));
    }
    return false;
  }

  // ------------------------------------------------------------------ playback engine
  function stopAudioElement() {
    try { els.audio.pause(); } catch (_) {}
    els.audio.removeAttribute('src');
    try { els.audio.load(); } catch (_) {}
  }

  function clearFlowTimers() {
    if (state.timers.countdown) {
      clearInterval(state.timers.countdown);
      state.timers.countdown = null;
    }
    if (state.timers.advance) {
      clearTimeout(state.timers.advance);
      state.timers.advance = null;
    }
  }

  function updatePlayerUI() {
    if (!state.book) return;
    const total = totalSentences();
    els.posText.textContent = `第 ${state.current + 1} / ${total} 句`;
    els.progressFill.style.width = `${((state.current + 1) / total) * 100}%`;
    const s = sentence(state.current);
    els.nowText.textContent = s ? s.text : '';

    let phaseText = '';
    let icon = '▶';
    switch (state.phase) {
      case 'loading': phaseText = state.loadingDetail || '正在合成语音…'; icon = '…'; break;
      case 'playing': phaseText = ''; icon = '⏸'; break;
      case 'paused': phaseText = '已暂停'; icon = '▶'; break;
      case 'waiting': phaseText = '解释显示中'; icon = '▶'; break;
      default: break;
    }
    els.phaseText.textContent = phaseText;
    els.playIcon.textContent = icon;
    els.playBtn.classList.toggle('busy', state.phase === 'loading');
    els.prevBtn.disabled = state.current <= 0;
    els.nextBtn.disabled = state.current >= total - 1;
    updateExplainToggle();
    updatePanelFoot();
  }

  async function sentenceAudioCached(index) {
    if (!state.book) return false;
    try {
      const params = new URLSearchParams();
      params.set('index', String(index));
      params.set('count', '1');
      params.set('voice', currentVoice() || '');
      params.set('explain', '0');
      const res = await fetch(`/api/books/${state.book.id}/prepare?${params.toString()}`);
      if (!res.ok) return false;
      const p = await res.json();
      return p.audio_ready >= 1;
    } catch (_) {
      return false;
    }
  }

  async function playSentence(index, opts = {}) {
    if (!state.book) return;
    if (isBulkActive()) {
      showToast(
        state.bulk && state.bulk.cancelling
          ? '正在停止提前缓存，请稍候再朗读'
          : '正在提前缓存解释，请等待完成或先停止后再朗读',
        3200
      );
      refreshBulkStatus();
      return;
    }
    const total = totalSentences();
    if (index < 0) index = 0;
    if (index >= total) { finishReading(); return; }
    const needPrime = opts.prime !== undefined ? !!opts.prime : state.needPrime;

    clearFlowTimers();
    const token = ++state.token;
    state.phase = 'loading';
    state.loadingDetail = '';
    stopAudioElement();
    state.current = index;
    highlightAndScroll(index, true);
    persistProgress();
    updatePlayerUI();

    // Post the lookahead window before requesting the current sentence: the
    // server worker keeps producing full contiguous batches ahead of playback
    // and prefetches upcoming explanations in parallel (TTS first).
    prefetchBatch(index, PREFETCH_ACTIVE_BATCHES);
    if (state.settings.showExplain) showPanelFor(index);
    else hidePanel(true);

    pruneAudioCache(index - 1);

    if (needPrime) {
      // Seeking to a sentence that already has its audio cached (for example
      // skipping around inside the primed window) should start immediately
      // instead of demanding a full fresh prime window from the new position.
      // Fresh regions still wait once for audio + explanations.
      let skipPrime = false;
      if (opts.seek && !state.needPrime) {
        skipPrime = await sentenceAudioCached(index);
        if (token !== state.token) return;
      }
      if (!skipPrime) {
        const ok = await waitForPrime(index, token);
        if (!ok || token !== state.token) return;
      }
      state.needPrime = false;
      state.loadingDetail = '';
    }

    let url;
    try {
      url = await getAudioEntry(index).promise;
    } catch (err) {
      if (token !== state.token) return;
      state.phase = 'idle';
      updatePlayerUI();
      showToast(`语音生成失败：${err.message || err}`, 4200);
      return;
    }
    if (token !== state.token) return;

    els.audio.src = url;
    applyRate();
    try {
      await els.audio.play();
    } catch (err) {
      if (token !== state.token) return;
      state.phase = 'idle';
      updatePlayerUI();
      showToast(`无法播放音频：${err.message || err}`, 4000);
      return;
    }
    if (token !== state.token) {
      try { els.audio.pause(); } catch (_) {}
      return;
    }
    state.phase = 'playing';
    updatePlayerUI();
    // Warm the next sentence's audio blob while this one plays so the
    // transition has no HTTP round-trip on top of generation time.
    warmNextAudio(index + 1);
  }

  function advanceToNext(delay = 0) {
    if (!state.book) return;
    const total = totalSentences();
    if (state.current + 1 >= total) { finishReading(); return; }
    clearFlowTimers();
    const token = state.token;
    state.phase = 'loading';
    updatePlayerUI();
    if (delay <= 0) {
      playSentence(state.current + 1, { prime: false });
      return;
    }
    state.timers.advance = setTimeout(() => {
      state.timers.advance = null;
      if (token === state.token) playSentence(state.current + 1, { prime: false });
    }, delay);
  }

  function advanceFromWaiting(user) {
    if (state.phase !== 'waiting') return;
    clearFlowTimers();
    hidePanel(false);
    advanceToNext(user ? 120 : 260);
  }

  function startCountdownTicker() {
    clearFlowTimers();
    state.countdownRemain = Math.max(1, Math.round(Number(state.settings.panelDelay) || 5));
    updatePanelFoot();
    state.timers.countdown = setInterval(() => {
      if (state.phase !== 'waiting') {
        clearFlowTimers();
        return;
      }
      state.countdownRemain -= 1;
      if (state.countdownRemain <= 0) {
        advanceFromWaiting(false);
        return;
      }
      updatePanelFoot();
    }, 1000);
  }

  function handleEnded() {
    if (!state.book || state.phase !== 'playing') return;
    if (
      state.settings.showExplain &&
      state.settings.pauseOnExplain &&
      state.panelIndex === state.current
    ) {
      state.phase = 'waiting';
      updatePlayerUI();
      startCountdownTicker();
      return;
    }
    if (state.settings.showExplain) hidePanel(false);
    advanceToNext(180);
  }

  function finishReading() {
    clearFlowTimers();
    state.token++;
    state.phase = 'idle';
    stopAudioElement();
    hidePanel(false);
    updatePlayerUI();
    showToast('已读完最后一句 🎉', 2600);
  }

  function togglePlay() {
    if (!state.book) return;
    if (isBulkActive()) {
      showToast(
        state.bulk && state.bulk.cancelling
          ? '正在停止提前缓存，请稍候再朗读'
          : '正在提前缓存解释，期间不合成语音；请等待完成或先在设置里停止',
        3400
      );
      refreshBulkStatus();
      return;
    }
    switch (state.phase) {
      case 'playing':
        els.audio.pause();
        state.phase = 'paused';
        updatePlayerUI();
        // Paused for reading: shrink the TTS lookahead window so the worker
        // stops queueing new batches, and ask for the current sentence's
        // explanation now (prefetch yields to it).
        postPrefetch([state.current]);
        if (
          state.settings.showExplain &&
          state.panelIndex === state.current &&
          els.panelBody.querySelector('.panel-loading')
        ) {
          showPanelFor(state.current, true, { defer: false });
        }
        break;
      case 'paused':
        applyRate();
        prefetchBatch(state.current, PREFETCH_ACTIVE_BATCHES);
        els.audio.play().then(() => {
          if (state.phase === 'paused') {
            state.phase = 'playing';
            updatePlayerUI();
          }
        }).catch((err) => showToast(`继续播放失败：${err.message || err}`, 3500));
        break;
      case 'waiting':
        advanceFromWaiting(true);
        break;
      case 'loading':
        clearFlowTimers();
        state.token++;
        stopAudioElement();
        state.phase = 'idle';
        state.loadingDetail = '';
        hidePanel(false);
        updatePlayerUI();
        break;
      case 'idle':
      default:
        playSentence(state.current);
        break;
    }
  }

  function selectIdle(index) {
    if (!state.book) return;
    const total = totalSentences();
    const target = clamp(index, 0, total - 1);
    clearFlowTimers();
    state.token++;
    stopAudioElement();
    state.phase = 'idle';
    state.current = target;
    state.needPrime = true;
    state.loadingDetail = '';
    highlightAndScroll(target, true);
    persistProgress();
    updatePlayerUI();
    prefetchBatch(target, PREFETCH_IDLE_BATCHES);
    if (state.settings.showExplain) showPanelFor(target, false, { defer: true });
    else hidePanel(true);
    pruneAudioCache(target - 1);
  }

  function goRelative(delta) {
    if (!state.book) return;
    if (isBulkActive()) {
      showToast('正在提前缓存解释，期间不合成语音；请先完成或停止预下载', 3200);
      return;
    }
    const total = totalSentences();
    const target = clamp(state.current + delta, 0, total - 1);
    if (isActive()) {
      if (target === state.current && state.phase === 'idle') return;
      playSentence(target, { prime: true, seek: true });
    } else {
      if (target === state.current) return;
      selectIdle(target);
    }
  }

  // ------------------------------------------------------------------ open book
  function resetReader() {
    clearFlowTimers();
    clearTimeout(state.timers.hide);
    abortPendingExplanation();
    state.token++;
    stopAudioElement();
    clearAudioCache();
    state.explainCache.clear();
    state.panelReq++;
    state.phase = 'idle';
    state.needPrime = true;
    state.loadingDetail = '';
    state.panelIndex = -1;
    els.panel.hidden = true;
    els.panel.classList.remove('shown');
    els.panelBody.innerHTML = '';
    els.panelFoot.hidden = true;
    els.pages.innerHTML = '';
    state.book = null;
    state.current = 0;
    state.bulk = null;
    state.bulkReq++;
    renderBulkStatus();
    els.bookTitle.textContent = '';
    if (els.homeBtn) els.homeBtn.hidden = true;
    updateExplainToggle();
  }

  async function openBook(id) {
    const prevBook = state.book;
    if (prevBook && prevBook.id) {
      persistProgress();
      try { await fetch(`/api/books/${prevBook.id}/stop`, { method: 'POST' }); } catch (_) {}
    }
    resetReader();
    let meta;
    try {
      const res = await fetch(`/api/books/${id}`);
      if (!res.ok) throw new Error(`无法打开书籍 (${res.status})`);
      meta = await res.json();
    } catch (err) {
      showToast(err.message || '打开书籍失败');
      return;
    }
    state.book = meta;
    state.current = 0;
    state.needPrime = true;
    state.loadingDetail = '';
    els.welcome.hidden = true;
    els.viewer.hidden = false;
    els.player.hidden = false;
    if (els.homeBtn) els.homeBtn.hidden = false;
    els.bookTitle.textContent = meta.title || meta.filename || '';
    document.title = `${meta.title || 'PDF'} · PDF 伴读`;
    renderPages(meta);

    const saved = Number(localStorage.getItem(LS_PROGRESS + meta.id) || 0);
    if (saved > 0 && saved < meta.sentences.length) state.current = saved;

    updatePlayerUI();
    highlightAndScroll(state.current, false);
    prefetchBatch(state.current, PREFETCH_IDLE_BATCHES);
    refreshBulkStatus();
    applyRate();
    if (saved > 0) {
      showToast(`已回到上次位置：第 ${saved + 1} 句（共 ${meta.sentences.length} 句）`, 3200);
    }
  }

  async function goHome() {
    if (!state.book) return;
    const bookId = state.book.id;
    persistProgress();
    els.settingsPop.hidden = true;
    try { await fetch(`/api/books/${bookId}/stop`, { method: 'POST' }); } catch (_) {}
    resetReader();
    els.welcome.hidden = false;
    els.viewer.hidden = true;
    els.player.hidden = true;
    if (els.homeBtn) els.homeBtn.hidden = true;
    document.title = 'PDF 伴读';
    refreshRecent();
    window.scrollTo(0, 0);
  }

  // ------------------------------------------------------------------ event binding
  function bindEvents() {
    // open / upload / back home
    if (els.homeBtn) {
      els.homeBtn.addEventListener('click', () => { goHome(); });
    }
    const onFilePicked = (e) => {
      const f = e.target.files && e.target.files[0];
      e.target.value = '';
      if (f) uploadFile(f);
    };
    els.fileInput.addEventListener('change', onFilePicked);
    els.welcomeFileInput.addEventListener('change', onFilePicked);

    let dragDepth = 0;
    const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files');
    window.addEventListener('dragenter', (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepth += 1;
      els.dropOverlay.hidden = false;
    });
    window.addEventListener('dragover', (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      e.dataTransfer.dropEffect = 'copy';
    });
    window.addEventListener('dragleave', (e) => {
      if (!hasFiles(e)) return;
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) els.dropOverlay.hidden = true;
    });
    window.addEventListener('drop', (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepth = 0;
      els.dropOverlay.hidden = true;
      const f = e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) uploadFile(f);
    });

    // recent list
    els.recentList.addEventListener('click', async (e) => {
      const item = e.target.closest('.recent-item');
      if (!item) return;
      if (e.target.closest('.recent-del')) {
        if (!confirm('从最近列表中移除这份 PDF？（不会删除原始文件）')) return;
        try { await fetch(`/api/books/${item.dataset.id}`, { method: 'DELETE' }); } catch (_) {}
        refreshRecent();
        return;
      }
      openBook(item.dataset.id);
    });

    // click sentence to read
    els.pages.addEventListener('click', (e) => {
      const hit = e.target.closest('.sent-hit');
      if (!hit) return;
      playSentence(Number(hit.dataset.index), { prime: true, seek: true });
    });

    // player controls
    const bindClick = (el, fn) => el.addEventListener('click', (e) => {
      if (e) e.currentTarget.blur();
      fn(e);
    });
    bindClick(els.playBtn, togglePlay);
    bindClick(els.prevBtn, () => goRelative(-1));
    bindClick(els.nextBtn, () => goRelative(1));
    bindClick(els.explainToggle, togglePanel);

    els.audio.addEventListener('ended', handleEnded);
    els.audio.addEventListener('error', () => {
      if (state.phase !== 'playing' && state.phase !== 'paused') return;
      state.phase = 'idle';
      updatePlayerUI();
      showToast('音频播放出错，请重试', 3200);
    });

    // explanation panel
    els.panelClose.addEventListener('click', closePanelByUser);
    els.panelNextBtn.addEventListener('click', () => {
      if (state.phase === 'waiting') advanceFromWaiting(true);
    });
    els.panelBody.addEventListener('click', (e) => {
      const btn = e.target.closest('.retry-explain');
      if (!btn) return;
      const idx = Number(btn.dataset.index);
      state.explainCache.delete(`${idx}:g`);
      state.explainCache.delete(`${idx}:n`);
      showPanelFor(idx, true);
    });

    // settings popover
    els.settingsBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      els.settingsPop.hidden = !els.settingsPop.hidden;
      if (!els.settingsPop.hidden) {
        renderBulkStatus();
        refreshBulkStatus();
      }
    });
    document.addEventListener('click', (e) => {
      if (els.settingsPop.hidden) return;
      if (els.settingsPop.contains(e.target) || els.settingsBtn.contains(e.target)) return;
      els.settingsPop.hidden = true;
    });

    els.voiceSel.addEventListener('change', () => {
      state.settings.voice = els.voiceSel.value;
      saveSettings();
      onVoiceChanged();
    });

    const onRateChange = (val) => {
      state.settings.rate = Number(val) || 1;
      saveSettings();
      syncSettingsUI();
      applyRate();
    };
    els.rateSel.addEventListener('change', () => onRateChange(els.rateSel.value));
    els.speedQuick.addEventListener('change', () => onRateChange(els.speedQuick.value));

    els.optExplain.addEventListener('change', () => {
      state.settings.showExplain = els.optExplain.checked;
      saveSettings();
      syncSettingsUI();
      if (!state.book) return;
      prefetchBatch(
        state.current,
        isActive() ? PREFETCH_ACTIVE_BATCHES : PREFETCH_IDLE_BATCHES,
        { explain: state.settings.showExplain }
      );
      if (!state.settings.showExplain) {
        hidePanel(true);
      } else if (isActive()) {
        showPanelFor(state.current);
      }
      scrollToCurrent(false);
    });

    els.optGrammar.addEventListener('change', async () => {
      state.settings.showGrammar = els.optGrammar.checked;
      saveSettings();
      syncSettingsUI();
      if (!state.book) return;
      if (isBulkActive()) {
        await cancelBulkJob();
        showToast('语法设置已切换，已停止原模式的提前生成', 2800);
        for (let i = 0; i < 24; i++) {
          await new Promise((r) => setTimeout(r, 250));
          await refreshBulkStatus();
          if (!isBulkActive()) break;
        }
      } else {
        refreshBulkStatus();
      }
      if (!state.settings.showExplain) return;
      prefetchBatch(
        state.current,
        isActive() ? PREFETCH_ACTIVE_BATCHES : PREFETCH_IDLE_BATCHES
      );
      const visible = !els.panel.hidden && els.panel.classList.contains('shown');
      if (visible) showPanelFor(state.current, true);
    });

    els.bulkExplainBtn.addEventListener('click', () => {
      startBulkExplain();
    });
    els.bulkExplainStop.addEventListener('click', () => {
      stopBulkExplain();
    });

    els.optPause.addEventListener('change', () => {
      state.settings.pauseOnExplain = els.optPause.checked;
      saveSettings();
      syncSettingsUI();
    });

    els.optDelay.addEventListener('input', () => {
      state.settings.panelDelay = Number(els.optDelay.value) || 5;
      els.optDelayVal.textContent = String(state.settings.panelDelay);
      saveSettings();
    });

    // keyboard shortcuts
    window.addEventListener('keydown', (e) => {
      const tag = (e.target && e.target.tagName) || '';
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(tag)) return;
      if (!state.book) return;
      if (e.code === 'Space') {
        e.preventDefault();
        togglePlay();
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        goRelative(1);
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        goRelative(-1);
      } else if (e.key === 'Escape') {
        if (!els.settingsPop.hidden) { els.settingsPop.hidden = true; return; }
        const visible = !els.panel.hidden && els.panel.classList.contains('shown');
        if (visible) closePanelByUser();
      } else if (e.key === 'e' || e.key === 'E') {
        e.preventDefault();
        togglePanel();
      }
    });

    window.addEventListener('scroll', schedulePanelPosition, { passive: true });
    window.addEventListener('resize', schedulePanelPosition);
  }

  async function init() {
    syncSettingsUI();
    bindEvents();
    if (window.ResizeObserver) {
      const ro = new ResizeObserver(() => positionPanel());
      ro.observe(els.panel);
    }
    await refreshStatus();
    syncSettingsUI();
    refreshRecent();
    setInterval(refreshStatus, 4000);
    setInterval(() => {
      if (state.book && (!els.settingsPop.hidden || isBulkActive())) refreshBulkStatus();
    }, 1000);
  }

  init();
})();
