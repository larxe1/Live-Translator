(function (root) {
  "use strict";

  const MAX_LOOKAHEAD = 1;
  const MAX_LOOKAHEAD_MANGA = 2;
  const DEFAULT_PRELOAD_WHOLE_CHAPTER = false;
  const DEFAULT_INCLUDE_FLOATING = false;
  const DEFAULT_JP_HONORIFICS = "keep";
  const MAX_PAGE_CACHE = 50;
  const VALID_TRANSLATION_MODES = new Set(["hybrid", "local", "gemini"]);

  function normalizeTranslationMode(val) {
    const mode = String(val || "").trim().toLowerCase();
    return VALID_TRANSLATION_MODES.has(mode) ? mode : "";
  }

  function normalizeJpHonorifics(val) {
    return String(val || "").trim().toLowerCase() === "adapt" ? "adapt" : "keep";
  }

  const STAGE_DEFAULT_PROGRESS = {
    initializing: 10,
    starting_llm: 25,
    restarting_llm: 25,
    loading_detector: 45,
    loading_ocr: 75,
    initializing_pipeline: 92,
  };

  function stageLabel(stage) {
    const raw = String(stage || "").trim();
    if (raw === "starting_llm" || raw === "restarting_llm") return "Loading LLM...";
    if (raw === "loading_detector") return "Loading detector...";
    if (raw === "loading_ocr") return "Loading OCR...";
    if (raw === "initializing_pipeline") return "Preparing pipeline...";
    return "Starting Engine...";
  }

  function formatStartingStatus(stage, progress) {
    const raw = String(stage || "").trim();
    const base = stageLabel(raw).replace(/\.\.\.$/, "");
    let pct;
    if (
      progress !== null &&
      progress !== undefined &&
      progress !== "" &&
      Number.isFinite(Number(progress))
    ) {
      pct = Math.max(0, Math.min(100, Math.round(Number(progress))));
    } else if (Object.prototype.hasOwnProperty.call(STAGE_DEFAULT_PROGRESS, raw)) {
      pct = STAGE_DEFAULT_PROGRESS[raw];
    } else {
      pct = 5;
    }
    return `${base} ${pct}%`;
  }

  function computePageProgressPct(phase, done = 0, total = 0) {
    const d = Math.max(0, Number(done) || 0);
    const t = Math.max(0, Number(total) || 0);
    switch (phase) {
      case "detect":
        return 5;
      case "ocr":
        return t > 0 ? Math.round(15 + (Math.min(d, t) / t) * 35) : 25;
      case "translate_init":
        return 50;
      case "bubble":
        return t > 0 ? Math.min(99, Math.round(50 + (Math.min(d, t) / t) * 49)) : 75;
      default:
        return 5;
    }
  }

  function formatTranslateProviderLabel(provider) {
    const raw = String(provider || "").trim().toLowerCase();
    if (!raw) return "Translating...";
    if (raw.startsWith("gemini")) return "Translating (Gemini)...";
    if (raw.startsWith("local")) return "Translating (Local)...";
    return "Translating...";
  }

  function isDomainEnabled(hostname, enabledDomains) {
    if (!hostname || !enabledDomains) return false;
    if (Array.isArray(enabledDomains)) {
      return enabledDomains.includes(hostname);
    }
    if (typeof enabledDomains === "object") {
      return Boolean(enabledDomains[hostname]);
    }
    return false;
  }

  function getElementDimensions(el) {
    if (!el) return { width: 0, height: 0 };
    const rect = typeof el.getBoundingClientRect === "function" ? el.getBoundingClientRect() : null;
    const width =
      rect && rect.width > 0
        ? rect.width
        : Number(el.naturalWidth || el.width || 0);
    const height =
      rect && rect.height > 0
        ? rect.height
        : Number(el.naturalHeight || el.height || 0);
    return { width, height };
  }

  function isCandidateMangaElement(el) {
    if (!el || !el.tagName) return false;
    const tag = String(el.tagName).toUpperCase();
    if (tag !== "IMG" && tag !== "CANVAS") return false;
    if (el.closest && (el.closest(".mlt-overlay") || el.closest(".mlt-pill"))) {
      return false;
    }
    if (el.style && el.style.display === "none") return false;

    if (tag === "IMG") {
      if (el.complete === false) return false;
      const src = getElementSourceKey(el);
      if (!src) return false;
    }

    const { width, height } = getElementDimensions(el);
    if (width <= 0 || height <= 0) return false;

    const isStandardPage = width >= 300 && height >= 350;
    const isTallStrip = width >= 250 && height / width >= 1.8;
    return isStandardPage || isTallStrip;
  }

  function getElementSourceKey(el) {
    if (!el) return "";
    const tag = String(el.tagName || "").toUpperCase();
    if (tag === "CANVAS") {
      return `canvas:${el.dataset?.mltCanvasId || el.id || `${el.width}x${el.height}`}`;
    }
    const attrDataSrc =
      typeof el.getAttribute === "function"
        ? el.getAttribute("data-src") ||
          el.getAttribute("data-original") ||
          el.getAttribute("data-lazy-src")
        : "";
    const attrSrc = typeof el.getAttribute === "function" ? el.getAttribute("src") : "";
    return String(el.currentSrc || el.src || attrSrc || attrDataSrc || "").trim();
  }

  /**
   * Computes priority 0 (currently visible) and priority 1 (next adjacent page
   * below in DOM order) targets, deferring distant pages until scrolled closer.
   */
  function computeLookaheadTargets(candidates, visibleSet, maxLookahead = MAX_LOOKAHEAD) {
    if (!Array.isArray(candidates) || candidates.length === 0) {
      return { immediate: [], lookahead: [] };
    }
    const immediate = [];
    let lastVisibleIdx = -1;

    for (let i = 0; i < candidates.length; i += 1) {
      const el = candidates[i];
      if (visibleSet && visibleSet.has(el)) {
        immediate.push(el);
        lastVisibleIdx = i;
      }
    }

    if (lastVisibleIdx === -1) {
      return { immediate: [], lookahead: [] };
    }

    const lookahead = [];
    for (let i = lastVisibleIdx + 1; i < candidates.length && lookahead.length < maxLookahead; i += 1) {
      const el = candidates[i];
      if (!visibleSet.has(el)) {
        lookahead.push(el);
      }
    }

    return { immediate, lookahead };
  }

  /**
   * Uses 2-page lookahead for standard manga pages (height/width < 1.8)
   * and 1-page lookahead for tall webtoon strips (height/width >= 1.8).
   */
  function computeAdaptiveLookahead(candidates, visibleSet) {
    if (!visibleSet || visibleSet.size === 0) return MAX_LOOKAHEAD;
    let hasMeasuredVisible = false;
    for (const el of visibleSet) {
      if (Array.isArray(candidates) && candidates.length > 0 && !candidates.includes(el)) {
        continue;
      }
      const { width, height } = getElementDimensions(el);
      if (width > 0 && height > 0) {
        hasMeasuredVisible = true;
        if (height / width >= 1.8) {
          return MAX_LOOKAHEAD;
        }
      }
    }
    return hasMeasuredVisible ? MAX_LOOKAHEAD_MANGA : MAX_LOOKAHEAD;
  }

  function isContextInvalidatedError(err) {
    if (typeof chrome !== "undefined" && !chrome?.runtime?.id) {
      return true;
    }
    const msg = String(err?.message || err || "");
    return /extension context invalidated/i.test(msg);
  }

  function stableGlossaryKey(glossary) {
    if (!glossary || typeof glossary !== "object") return "{}";
    const keys = Object.keys(glossary).sort();
    const out = {};
    for (const k of keys) out[k] = glossary[k];
    return JSON.stringify(out);
  }

  const SERIES_CONTAINER_SEGMENTS = new Set([
    "manga",
    "manhwa",
    "manhua",
    "comic",
    "comics",
    "webtoon",
    "webtoons",
    "series",
    "title",
    "titles",
    "read",
    "reader",
    "chapter",
    "chapters",
    "ch",
    "episode",
    "episodes",
    "ep",
    "book",
    "books",
    "novel",
    "novels",
    "en",
    "ja",
    "jp",
    "ko",
    "kr",
  ]);
  const CHAPTER_KEYWORD_SEGMENTS = new Set([
    "chapter",
    "chapters",
    "chap",
    "ch",
    "episode",
    "episodes",
    "ep",
    "page",
    "pages",
    "pg",
    "p",
    "vol",
    "volume",
    "part",
    "issue",
  ]);

  /**
   * Derives a stable series identifier by stripping trailing chapter/episode/page
   * path segments from a URL, falling back to `hostname + pathname`.
   */
  function deriveSeriesId(hostname, pathname) {
    const host = String(hostname || "").trim().toLowerCase();
    const rawPath = String(pathname || "/").split("?")[0].split("#")[0].trim();
    const normalizedPath = rawPath ? (rawPath.startsWith("/") ? rawPath : `/${rawPath}`) : "/";
    const fallback = host ? `${host}${normalizedPath}` : normalizedPath || "default";

    const parts = normalizedPath.split("/").filter(Boolean);
    if (parts.length === 0) return fallback;

    let end = parts.length;
    while (end > 0) {
      const seg = parts[end - 1].toLowerCase();
      if (/^(?:viewer|view|read|index\.html?)$/.test(seg)) {
        end -= 1;
        continue;
      }
      if (
        /^(?:chapter|chapters|chap|ch|episode|episodes|ep|page|pages|pg|vol|volume|part|issue)[-_.\s]*\d+(?:[-_.][a-z0-9]+)*$/.test(
          seg
        ) ||
        /^(?:c|e|p)[-_.]?\d+(?:[-_.]\d+)*$/.test(seg) ||
        /^(?:v|s)\d+[-_.]?(?:ch|ep|c|e)[-_.]?\d+(?:[-_.][a-z0-9]+)*$/.test(seg)
      ) {
        end -= 1;
        continue;
      }
      if (/^\d+(?:[-_.]\d+)*(?:[a-z])?$/.test(seg)) {
        const prev = end >= 2 ? parts[end - 2].toLowerCase() : "";
        if (CHAPTER_KEYWORD_SEGMENTS.has(prev)) {
          end -= 2;
          continue;
        }
        if (end >= 3 && !SERIES_CONTAINER_SEGMENTS.has(prev)) {
          end -= 1;
          continue;
        }
      }
      break;
    }

    if (end === 0 || end === parts.length) {
      return fallback;
    }
    const lastKept = parts[end - 1].toLowerCase();
    if (SERIES_CONTAINER_SEGMENTS.has(lastKept)) {
      return fallback;
    }

    const strippedPath = `/${parts.slice(0, end).join("/")}`;
    return host ? `${host}${strippedPath}` : strippedPath;
  }

  async function blobUrlToBase64(blobUrl, fetchImpl = fetch) {
    const res = await fetchImpl(blobUrl);
    if (!res.ok) throw new Error(`Blob fetch failed (${res.status})`);
    const buffer = await res.arrayBuffer();
    const bytes = new Uint8Array(buffer);
    const chunkSize = 0x4000;
    const chunks = [];
    for (let i = 0; i < bytes.length; i += chunkSize) {
      const sub = bytes.subarray(i, Math.min(i + chunkSize, bytes.length));
      chunks.push(String.fromCharCode.apply(null, sub));
    }
    return btoa(chunks.join(""));
  }

  function createPageController(deps) {
    const doc = deps.document || document;
    const win = deps.window || window;
    const hostname = deps.hostname ?? win.location?.hostname ?? "";
    const pathname = win.location?.pathname || "/";
    const chapterId = deps.chapterId ?? `${hostname}${pathname}`;
    const seriesId = deps.seriesId ?? deriveSeriesId(hostname, pathname);
    const storage = deps.storage;
    const sendMessage = deps.sendMessage;
    const connectPort = deps.connectPort;
    const hasExplicitPreloadDep = typeof deps.preloadWholeChapter === "boolean";
    let preloadWholeChapter = hasExplicitPreloadDep
      ? deps.preloadWholeChapter
      : DEFAULT_PRELOAD_WHOLE_CHAPTER;
    const overlayApi = deps.overlayApi || root.MangaOverlay;
    const MutationObserverCtor =
      deps.MutationObserver !== undefined ? deps.MutationObserver : win.MutationObserver;
    const IntersectionObserverCtor =
      deps.IntersectionObserver !== undefined
        ? deps.IntersectionObserver
        : win.IntersectionObserver;

    let enabled = false;
    let contextInvalidated = false;
    let langMode = "auto";
    let translationMode = "";
    let includeFloating = DEFAULT_INCLUDE_FLOATING;
    let jpHonorifics = DEFAULT_JP_HONORIFICS;
    let glossariesBySeries = null;
    let flatGlossary = {};
    let glossary = {};
    let reqCounter = 0;
    let mutationObserver = null;
    let intersectionObserver = null;
    let pillEl = null;
    let pillDot = null;
    let pillStatusWrap = null;
    let pillStatusText = null;
    let pillProgress = null;
    let pillProgressFill = null;
    let pillLangSelect = null;
    let pillPeekBtn = null;
    let isPeeking = false;
    let collapsed = false;

    // Server lifecycle as seen by this tab: "ok" | "offline" | "starting".
    let serverState = "ok";
    let offlineLabel = "Offline — Click to start";
    let startingLabel = formatStartingStatus("", 1);
    let startingProgress = 0;
    let startingDetail = "";
    let consecutivePollErrors = 0;
    let healthPollTimer = null;
    let healthPollTries = 0;
    let healthPollInFlight = false;
    let preloadTimer = null;
    let viewportSyncTimer = null;
    let startRequestInFlight = false;
    const healthPollIntervalMs = deps.healthPollIntervalMs ?? 2000;
    const healthPollMaxTries = deps.healthPollMaxTries ?? 90;
    const setTimeoutImpl =
      deps.setTimeout || (typeof win?.setTimeout === "function" ? win.setTimeout.bind(win) : setTimeout);
    const clearTimeoutImpl =
      deps.clearTimeout ||
      (typeof win?.clearTimeout === "function" ? win.clearTimeout.bind(win) : clearTimeout);
    const offlineFailedEls = new Set();
    let lastErrorLabel = "";

    const candidates = [];
    const candidateSet = new Set();
    const visibleSet = new Set();
    const generations = new WeakMap();
    const lastSourceByEl = new WeakMap();
    const inFlightByEl = new Map();
    const completedByEl = new WeakMap();
    const failedByEl = new Map();
    const pageLoadingBadges = new Map();
    const loadListeners = new WeakMap();
    const pageCache = new Map();

    function positionLoadingBadge(el, badgeEl) {
      if (!el || !badgeEl || !badgeEl.style) return;
      const rect = typeof el.getBoundingClientRect === "function" ? el.getBoundingClientRect() : null;
      const vh = Number(win?.innerHeight || 0);
      const vw = Number(win?.innerWidth || 0);
      if (!rect || rect.width <= 0 || rect.height <= 0 || vh <= 0 || vw <= 0) {
        badgeEl.style.top = "16px";
        badgeEl.style.right = "16px";
        badgeEl.style.left = "";
        return;
      }
      if (rect.bottom <= 0 || rect.top >= vh || rect.right <= 0 || rect.left >= vw) {
        badgeEl.style.display = "none";
        return;
      }
      badgeEl.style.display = "inline-flex";
      const top = Math.max(12, Math.min(vh - 44, rect.top + 12));
      const right = Math.max(12, Math.min(vw - 140, vw - rect.right + 12));
      badgeEl.style.top = `${Math.round(top)}px`;
      badgeEl.style.right = `${Math.round(right)}px`;
      badgeEl.style.left = "";
    }

    function showPageLoadingBadge(el, label = "Translating...") {
      if (!el || !doc || typeof doc.createElement !== "function") return;
      const host = doc.body || doc.documentElement;
      if (!host || typeof host.appendChild !== "function") return;
      let rec = pageLoadingBadges.get(el);
      if (!rec) {
        const badge = doc.createElement("div");
        badge.className = "mlt-page-loading";
        if (badge.dataset) badge.dataset.mltLoading = "true";
        const spinner = doc.createElement("span");
        spinner.className = "mlt-page-spinner";
        const textSpan = doc.createElement("span");
        textSpan.textContent = label;
        badge.appendChild(spinner);
        badge.appendChild(textSpan);
        host.appendChild(badge);
        rec = { badge, textSpan };
        pageLoadingBadges.set(el, rec);
      } else {
        rec.textSpan.textContent = label;
      }
      positionLoadingBadge(el, rec.badge);
    }

    function removePageLoadingBadge(el) {
      const rec = pageLoadingBadges.get(el);
      if (!rec) return;
      pageLoadingBadges.delete(el);
      if (rec.badge && rec.badge.parentNode) {
        rec.badge.parentNode.removeChild(rec.badge);
      }
    }

    function clearAllPageLoadingBadges() {
      for (const el of [...pageLoadingBadges.keys()]) {
        removePageLoadingBadge(el);
      }
    }

    function repositionAllLoadingBadges() {
      for (const [el, rec] of pageLoadingBadges.entries()) {
        positionLoadingBadge(el, rec.badge);
      }
    }

    function isElementFailed(el) {
      const fail = failedByEl.get(el);
      if (!fail) return false;
      const gen = generations.get(el) || 1;
      return fail.gen === gen && fail.srcKey === getElementSourceKey(el);
    }

    function isElementInViewport(el) {
      if (!el || typeof el.getBoundingClientRect !== "function") return false;
      const vh = Number(win?.innerHeight || 0);
      const vw = Number(win?.innerWidth || 0);
      if (vh <= 0 || vw <= 0) return false;
      const rect = el.getBoundingClientRect();
      if (!rect || rect.width <= 0 || rect.height <= 0) return false;
      const bottom = rect.bottom !== undefined ? rect.bottom : rect.top + rect.height;
      const right = rect.right !== undefined ? rect.right : rect.left + rect.width;
      return bottom > -250 && rect.top < vh + 250 && right > 0 && rect.left < vw;
    }

    function syncVisibleCandidatesFromViewport() {
      const vh = Number(win?.innerHeight || 0);
      const vw = Number(win?.innerWidth || 0);
      if (vh <= 0 || vw <= 0) return;
      for (const el of candidates) {
        if (!el || typeof el.getBoundingClientRect !== "function") continue;
        const rect = el.getBoundingClientRect();
        if (!rect || rect.width <= 0 || rect.height <= 0) continue;
        if (isElementInViewport(el)) {
          visibleSet.add(el);
        } else {
          visibleSet.delete(el);
        }
      }
    }

    function resolveActiveGlossary(bySeries, flat) {
      if (bySeries && typeof bySeries === "object") {
        return Object.prototype.hasOwnProperty.call(bySeries, seriesId)
          ? bySeries[seriesId] || {}
          : {};
      }
      return flat && typeof flat === "object" ? flat : {};
    }

    function getCacheKey(srcKey) {
      if (!srcKey || srcKey.startsWith("data:") || srcKey.startsWith("canvas:")) {
        return null;
      }
      return `${srcKey}::${langMode}::${translationMode || "default"}::${includeFloating ? "f1" : "f0"}::${jpHonorifics}::${stableGlossaryKey(glossary)}`;
    }

    function setCachedResponse(cacheKey, response) {
      if (!cacheKey) return;
      if (pageCache.has(cacheKey)) {
        pageCache.delete(cacheKey);
      }
      pageCache.set(cacheKey, response);
      while (pageCache.size > MAX_PAGE_CACHE) {
        const oldest = pageCache.keys().next().value;
        pageCache.delete(oldest);
      }
    }

    function updatePillStatus(state, label, progressPct = null) {
      if (!pillDot || !pillStatusText) return;
      if (pillDot.dataset) pillDot.dataset.state = state;
      pillStatusText.textContent = label;
      if (pillProgress) {
        const showProgress = state === "starting" || state === "busy";
        pillProgress.hidden = !showProgress;
        if (pillProgress.style) {
          pillProgress.style.display = showProgress ? "block" : "none";
        }
        if (pillProgress.dataset) {
          pillProgress.dataset.state = showProgress ? state : "";
        }
        if (pillProgressFill?.style) {
          const pct = showProgress
            ? Math.max(0, Math.min(100, Math.round(Number(progressPct) || 0)))
            : 0;
          pillProgressFill.style.width = `${pct}%`;
        }
      }
    }

    function applyUpdatedPillUI() {
      if (!pillEl) return;
      if (pillEl.dataset) pillEl.dataset.updated = "true";
      if (pillDot?.style) pillDot.style.background = "#6366f1";
      if (pillStatusWrap) {
        pillStatusWrap.title = "Extension updated — Click to refresh this page";
        if (pillStatusWrap.style) pillStatusWrap.style.cursor = "pointer";
      }
      if (pillStatusText?.style) {
        pillStatusText.style.textDecoration = "underline";
        pillStatusText.style.cursor = "pointer";
      }
      updatePillStatus("updated", "Updated — Click to refresh");
    }

    function handleContextInvalidated() {
      if (contextInvalidated) return;
      contextInvalidated = true;
      stopHealthPoll();
      stopViewportSyncTimer();
      stopObservers();
      inFlightByEl.clear();
      clearAllPageLoadingBadges();
      mountPill();
      setOfflineClickable(false);
      applyUpdatedPillUI();
    }

    function setOfflineClickable(on) {
      if (pillStatusWrap) {
        pillStatusWrap.title = on ? "Click to start the local translator engine" : "";
        if (pillStatusWrap.style) pillStatusWrap.style.cursor = on ? "pointer" : "";
      }
      if (pillStatusText?.style) {
        pillStatusText.style.textDecoration = on ? "underline" : "";
        pillStatusText.style.cursor = on ? "pointer" : "";
      }
    }

    function isElementCompleted(el) {
      const done = completedByEl.get(el);
      if (!done) return false;
      const gen = generations.get(el) || 1;
      return done.gen === gen && done.srcKey === getElementSourceKey(el);
    }

    function getActivePageProgressPct() {
      let activePct = 5;
      let hasP0 = false;
      for (const active of inFlightByEl.values()) {
        const p = Number.isFinite(Number(active.progressPct)) ? Number(active.progressPct) : 5;
        if (active.priority === 0) {
          activePct = hasP0 ? Math.max(activePct, p) : p;
          hasP0 = true;
        } else if (!hasP0) {
          activePct = Math.max(activePct, p);
        }
      }
      return Math.max(0, Math.min(99, Math.round(activePct)));
    }

    function refreshStatusIndicator() {
      if (!enabled || contextInvalidated) return;
      const total = candidates.length;
      const doneCount = total > 0 ? candidates.filter(isElementCompleted).length : 0;

      if (inFlightByEl.size > 0) {
        setOfflineClickable(false);
        const activePct = getActivePageProgressPct();
        const overallPct =
          total > 0
            ? Math.min(99, Math.round(((doneCount + activePct / 100) / total) * 100))
            : activePct;
        const label =
          total > 0
            ? `Translating ${Math.min(doneCount + 1, total)}/${total} (${overallPct}%)`
            : `Translating (${activePct}%)`;
        updatePillStatus("busy", label, overallPct);
      } else if (serverState === "starting") {
        setOfflineClickable(false);
        if (pillStatusWrap) {
          pillStatusWrap.title = startingDetail || "";
        }
        updatePillStatus("starting", startingLabel, startingProgress);
      } else if (serverState === "offline") {
        updatePillStatus("offline", offlineLabel);
        setOfflineClickable(true);
      } else if (lastErrorLabel && doneCount < total) {
        setOfflineClickable(false);
        updatePillStatus("error", lastErrorLabel);
      } else {
        setOfflineClickable(false);
        const label = total > 0 && doneCount >= total ? `Translated ${doneCount}/${total}` : "Ready";
        updatePillStatus("ready", label);
      }
    }

    function markServerOffline(label = "Offline — Click to start") {
      if (serverState === "starting") return;
      serverState = "offline";
      startingProgress = 0;
      startingDetail = "";
      consecutivePollErrors = 0;
      offlineLabel = label;
      refreshStatusIndicator();
    }

    function stopHealthPoll() {
      if (healthPollTimer !== null) {
        clearTimeoutImpl(healthPollTimer);
        healthPollTimer = null;
      }
      healthPollTries = 0;
      consecutivePollErrors = 0;
    }

    function scheduleHealthPoll(immediate = false) {
      if (immediate && healthPollTimer !== null) {
        clearTimeoutImpl(healthPollTimer);
        healthPollTimer = null;
      }
      if (healthPollTimer !== null) return;
      healthPollTimer = setTimeoutImpl(() => {
        healthPollTimer = null;
        void healthPollTick();
      }, immediate ? 0 : healthPollIntervalMs);
    }

    /**
     * Enters "starting" mode and runs a bounded GET_HEALTH poll that
     * re-triggers translation automatically once the engine is ready.
     */
    function beginStartingWatch(initialInfo = null) {
      if (contextInvalidated) return;
      const wasStarting = serverState === "starting";
      serverState = "starting";
      if (!wasStarting) {
        healthPollTries = 0;
        startingProgress = 0;
        startingDetail = "";
        consecutivePollErrors = 0;
      }

      const stage = String(initialInfo?.loadingStage || initialInfo?.loading_stage || "").trim();
      const rawProg = initialInfo?.loadingProgress ?? initialInfo?.loading_progress;
      const hasProg =
        rawProg !== null &&
        rawProg !== undefined &&
        rawProg !== "" &&
        Number.isFinite(Number(rawProg));
      const detail = String(initialInfo?.loadingDetail || initialInfo?.loading_detail || "").trim();
      if (detail) {
        startingDetail = detail;
      }

      if (stage || hasProg) {
        const target = hasProg
          ? Math.max(0, Math.min(100, Math.round(Number(rawProg))))
          : Object.prototype.hasOwnProperty.call(STAGE_DEFAULT_PROGRESS, stage)
            ? STAGE_DEFAULT_PROGRESS[stage]
            : Math.max(1, startingProgress || 1);
        startingProgress = Math.max(startingProgress, target);
        startingLabel = formatStartingStatus(stage, startingProgress);
      } else if (!wasStarting) {
        startingProgress = Math.max(startingProgress, 1);
        startingLabel = formatStartingStatus("", startingProgress);
      }

      refreshStatusIndicator();
      if (!wasStarting || (healthPollTimer === null && !healthPollInFlight)) {
        scheduleHealthPoll(true);
      }
    }

    function handleEngineReady() {
      stopHealthPoll();
      serverState = "ok";
      startingProgress = 0;
      startingDetail = "";
      lastErrorLabel = "";
      offlineFailedEls.clear();
      failedByEl.clear();
      if (enabled && !contextInvalidated) {
        scanDocumentCandidates();
        syncVisibleCandidatesFromViewport();
      }
      refreshStatusIndicator();
      if (enabled && !contextInvalidated) {
        void refreshVisibleAndLookahead();
      }
    }

    async function healthPollTick() {
      if (
        contextInvalidated ||
        serverState !== "starting" ||
        typeof sendMessage !== "function" ||
        healthPollInFlight
      ) {
        if (serverState !== "starting" || contextInvalidated || typeof sendMessage !== "function") {
          stopHealthPoll();
        }
        return;
      }
      healthPollInFlight = true;
      healthPollTries += 1;

      let res = null;
      let pollErr = null;
      try {
        res = await sendMessage({ type: "GET_HEALTH" });
      } catch (err) {
        pollErr = err;
      } finally {
        healthPollInFlight = false;
      }

      if (pollErr) {
        if (isContextInvalidatedError(pollErr)) {
          stopHealthPoll();
          handleContextInvalidated();
          return;
        }
        if (contextInvalidated || serverState !== "starting") return;
        consecutivePollErrors += 1;
        if (consecutivePollErrors > 3 || healthPollTries >= healthPollMaxTries) {
          stopHealthPoll();
          serverState = "ok";
          markServerOffline();
          return;
        }
        refreshStatusIndicator();
        scheduleHealthPoll();
        return;
      }

      if (contextInvalidated || serverState !== "starting") return;

      if (res?.ok && res.data?.ready === true) {
        consecutivePollErrors = 0;
        handleEngineReady();
        return;
      }

      if (res?.ok && res.data) {
        consecutivePollErrors = 0;
        const stage = String(res.data.loading_stage || "").trim();
        if (stage.startsWith("error")) {
          stopHealthPoll();
          serverState = "ok";
          markServerOffline("Engine error — Click to retry");
          return;
        }
        if (healthPollTries >= healthPollMaxTries) {
          stopHealthPoll();
          serverState = "ok";
          markServerOffline("Start timed out — Click to retry");
          return;
        }
        if (res.data.loading_detail !== undefined) {
          startingDetail = String(res.data.loading_detail || "").trim();
        }
        const rawProg = res.data.loading_progress;
        const hasProg =
          rawProg !== null &&
          rawProg !== undefined &&
          rawProg !== "" &&
          Number.isFinite(Number(rawProg));
        const target = hasProg
          ? Math.max(0, Math.min(100, Math.round(Number(rawProg))))
          : Object.prototype.hasOwnProperty.call(STAGE_DEFAULT_PROGRESS, stage)
            ? STAGE_DEFAULT_PROGRESS[stage]
            : Math.min(10, Math.max(1, healthPollTries + 1));
        startingProgress = Math.max(startingProgress, target);
        startingLabel = formatStartingStatus(stage, startingProgress);
        refreshStatusIndicator();
        scheduleHealthPoll();
        return;
      }

      if (res?.ok === false && res?.starting === true) {
        consecutivePollErrors = 0;
        if (healthPollTries >= healthPollMaxTries) {
          stopHealthPoll();
          serverState = "ok";
          markServerOffline("Start timed out — Click to retry");
          return;
        }
        const rampPct = Math.min(10, Math.max(1, healthPollTries + 1));
        startingProgress = Math.max(startingProgress, rampPct);
        startingLabel = formatStartingStatus("", startingProgress);
        refreshStatusIndicator();
        scheduleHealthPoll();
        return;
      }

      consecutivePollErrors += 1;
      if (consecutivePollErrors > 3 || healthPollTries >= healthPollMaxTries) {
        stopHealthPoll();
        serverState = "ok";
        markServerOffline();
        return;
      }
      refreshStatusIndicator();
      scheduleHealthPoll();
    }

    async function checkHealthNow() {
      if (!enabled || contextInvalidated || typeof sendMessage !== "function") return;
      if (serverState === "starting") {
        if (healthPollTimer !== null) {
          clearTimeoutImpl(healthPollTimer);
          healthPollTimer = null;
        }
        if (!healthPollInFlight) {
          void healthPollTick();
        }
        return;
      }
      if (serverState !== "offline") return;

      let res = null;
      try {
        res = await sendMessage({ type: "GET_HEALTH" });
      } catch (err) {
        if (isContextInvalidatedError(err)) {
          handleContextInvalidated();
        }
        return;
      }
      if (contextInvalidated || !enabled || serverState !== "offline") return;

      if (res?.ok && res.data?.ready === true) {
        handleEngineReady();
        return;
      }
      if (res?.ok && res.data) {
        const stage = String(res.data.loading_stage || "").trim();
        if (stage.startsWith("error")) {
          markServerOffline("Engine error — Click to retry");
        } else {
          beginStartingWatch(res.data);
        }
        return;
      }
      if (res?.starting) {
        beginStartingWatch();
      }
    }

    async function requestEngineStart() {
      if (contextInvalidated || startRequestInFlight || typeof sendMessage !== "function") {
        return false;
      }
      if (serverState === "starting") return false;
      startRequestInFlight = true;
      serverState = "starting";
      startingProgress = 1;
      startingDetail = "";
      startingLabel = formatStartingStatus("", 1);
      refreshStatusIndicator();

      let res = null;
      try {
        res = await sendMessage({ type: "START_SERVER" });
      } catch (err) {
        if (isContextInvalidatedError(err)) {
          handleContextInvalidated();
          return false;
        }
        res = { ok: false, error: err?.message || String(err) };
      } finally {
        startRequestInFlight = false;
      }
      if (contextInvalidated) return false;

      if (!res || !res.ok) {
        serverState = "ok";
        markServerOffline(
          res?.hostMissing ? "Launcher missing — run setup.ps1" : "Start failed — Click to retry"
        );
        return false;
      }
      healthPollTries = 0;
      beginStartingWatch();
      return true;
    }

    function mountPill() {
      if (pillEl || !doc || !doc.createElement) return;
      const host = doc.body || doc.documentElement;
      if (!host || typeof host.appendChild !== "function") return;

      const pill = doc.createElement("div");
      pill.className = "mlt-pill";
      if (pill.dataset) pill.dataset.mltPill = "true";

      const header = doc.createElement("div");
      header.className = "mlt-pill-header";

      const statusWrap = doc.createElement("div");
      statusWrap.className = "mlt-pill-status-wrap";
      const dot = doc.createElement("span");
      dot.className = "mlt-pill-dot";
      if (dot.dataset) dot.dataset.state = "ready";
      const statusSpan = doc.createElement("span");
      statusSpan.textContent = "Ready";
      statusWrap.appendChild(dot);
      statusWrap.appendChild(statusSpan);
      statusWrap.addEventListener("click", () => {
        if (contextInvalidated && typeof win?.location?.reload === "function") {
          win.location.reload();
        } else if (serverState === "offline") {
          void requestEngineStart();
        }
      });

      const rescanBtn = doc.createElement("button");
      rescanBtn.type = "button";
      rescanBtn.className = "mlt-pill-btn";
      rescanBtn.textContent = "↻";
      rescanBtn.title = "Scan & translate visible pages";
      if (rescanBtn.dataset) rescanBtn.dataset.mltRescan = "true";
      if (typeof rescanBtn.setAttribute === "function") {
        rescanBtn.setAttribute("data-mlt-rescan", "true");
      }
      rescanBtn.addEventListener("click", (evt) => {
        if (evt && typeof evt.stopPropagation === "function") {
          evt.stopPropagation();
        }
        if (contextInvalidated) return;
        void rescanAndTranslate();
      });

      const collapseBtn = doc.createElement("button");
      collapseBtn.type = "button";
      collapseBtn.className = "mlt-pill-btn";
      collapseBtn.textContent = "—";
      collapseBtn.title = "Collapse / Expand";
      collapseBtn.addEventListener("click", () => {
        collapsed = !collapsed;
        pill.classList.toggle("mlt-pill-collapsed", collapsed);
        collapseBtn.textContent = collapsed ? "+" : "—";
      });

      pill.addEventListener("click", (evt) => {
        if (
          contextInvalidated &&
          evt?.target !== collapseBtn &&
          evt?.target !== rescanBtn &&
          typeof win?.location?.reload === "function"
        ) {
          win.location.reload();
        }
      });

      header.appendChild(statusWrap);
      header.appendChild(rescanBtn);
      header.appendChild(collapseBtn);
      pill.appendChild(header);

      const progressTrack = doc.createElement("div");
      progressTrack.className = "mlt-pill-progress";
      progressTrack.hidden = true;
      if (progressTrack.style) progressTrack.style.display = "none";
      const progressFill = doc.createElement("div");
      progressFill.className = "mlt-pill-progress-fill";
      if (progressFill.style) progressFill.style.width = "0%";
      progressTrack.appendChild(progressFill);
      pill.appendChild(progressTrack);

      const controls = doc.createElement("div");
      controls.className = "mlt-pill-controls";

      const peekBtn = doc.createElement("button");
      peekBtn.type = "button";
      peekBtn.className = "mlt-pill-btn";
      peekBtn.textContent = "Peek (Alt)";
      peekBtn.addEventListener("click", () => {
        isPeeking = !isPeeking;
        if (peekBtn.dataset) peekBtn.dataset.active = isPeeking ? "true" : "false";
        overlayApi?.setPeekOriginal(isPeeking, doc);
      });

      const langSelect = doc.createElement("select");
      langSelect.className = "mlt-pill-select";
      for (const [val, text] of [
        ["auto", "Auto"],
        ["ja", "JP"],
        ["ko", "KO"],
      ]) {
        const opt = doc.createElement("option");
        opt.value = val;
        opt.textContent = text;
        langSelect.appendChild(opt);
      }
      langSelect.value = langMode;
      langSelect.addEventListener("change", async () => {
        if (contextInvalidated) return;
        langMode = langSelect.value;
        if (storage?.set) {
          try {
            await storage.set({ langMode });
          } catch (err) {
            if (isContextInvalidatedError(err)) {
              handleContextInvalidated();
              return;
            }
          }
        }
        retranslateAllActive();
      });

      const offBtn = doc.createElement("button");
      offBtn.type = "button";
      offBtn.className = "mlt-pill-btn mlt-pill-btn-off";
      offBtn.textContent = "Off";
      offBtn.addEventListener("click", async () => {
        if (contextInvalidated) return;
        if (storage?.get && storage?.set) {
          try {
            const cur = await storage.get(["enabledDomains"]);
            const next = { ...(cur?.enabledDomains || {}), [hostname]: false };
            await storage.set({ enabledDomains: next });
          } catch (err) {
            if (isContextInvalidatedError(err)) {
              handleContextInvalidated();
              return;
            }
          }
        }
        disable();
      });

      controls.appendChild(peekBtn);
      controls.appendChild(langSelect);
      controls.appendChild(offBtn);
      pill.appendChild(controls);

      host.appendChild(pill);
      pillEl = pill;
      pillDot = dot;
      pillStatusWrap = statusWrap;
      pillStatusText = statusSpan;
      pillProgress = progressTrack;
      pillProgressFill = progressFill;
      pillLangSelect = langSelect;
      pillPeekBtn = peekBtn;
      if (contextInvalidated) {
        applyUpdatedPillUI();
      }
    }

    function unmountPill() {
      if (pillEl && pillEl.parentNode) {
        pillEl.parentNode.removeChild(pillEl);
      }
      pillEl = null;
      pillDot = null;
      pillStatusWrap = null;
      pillStatusText = null;
      pillProgress = null;
      pillProgressFill = null;
      pillLangSelect = null;
      pillPeekBtn = null;
      isPeeking = false;
      overlayApi?.setPeekOriginal(false, doc);
    }

    function bumpGeneration(el) {
      const next = (generations.get(el) || 0) + 1;
      generations.set(el, next);
      return next;
    }

    async function sendCancelTranslate(requestId) {
      if (contextInvalidated || typeof sendMessage !== "function") return;
      try {
        await sendMessage({ type: "CANCEL_TRANSLATE", requestId });
      } catch (err) {
        if (isContextInvalidatedError(err)) {
          handleContextInvalidated();
        }
      }
    }

    function cancelElementInFlight(el) {
      const active = inFlightByEl.get(el);
      removePageLoadingBadge(el);
      if (!active) return;
      inFlightByEl.delete(el);
      if (typeof active.cancelPort === "function") {
        active.cancelPort();
      } else if (active.port) {
        try {
          active.port.disconnect();
        } catch (_err) {
          // Ignore already disconnected port.
        }
      }
      if (active.session && typeof active.session.destroy === "function") {
        active.session.destroy();
      }
      if (!contextInvalidated && typeof sendMessage === "function") {
        void sendCancelTranslate(active.requestId);
      }
    }

    function stopPreloadTimer() {
      if (preloadTimer !== null) {
        clearTimeoutImpl(preloadTimer);
        preloadTimer = null;
      }
    }

    function stopViewportSyncTimer() {
      if (viewportSyncTimer !== null) {
        clearTimeoutImpl(viewportSyncTimer);
        viewportSyncTimer = null;
      }
    }

    function cancelAllActive() {
      stopPreloadTimer();
      stopViewportSyncTimer();
      stopHealthPoll();
      for (const [el] of [...inFlightByEl.entries()]) {
        cancelElementInFlight(el);
      }
    }

    function handleImageLoaded(el) {
      if (!enabled || contextInvalidated || !el) return;
      const nextSrc = getElementSourceKey(el);
      const prevSrc = lastSourceByEl.get(el);
      if (prevSrc && nextSrc && nextSrc !== prevSrc) {
        lastSourceByEl.set(el, nextSrc);
        bumpGeneration(el);
        overlayApi?.clearOverlay(el);
        completedByEl.delete(el);
        failedByEl.delete(el);
        cancelElementInFlight(el);
      }
      registerElement(el);
      if (isCandidateMangaElement(el)) {
        addCandidate(el);
        refreshVisibleAndLookahead();
      }
    }

    function registerElement(el) {
      if (!el || !el.tagName) return;
      const tag = String(el.tagName).toUpperCase();
      if (tag !== "IMG" && tag !== "CANVAS") return;

      if (tag === "IMG" && !loadListeners.has(el) && typeof el.addEventListener === "function") {
        // Persistent load listener: handles both initial async loads AND lazy-loaders
        // that swap src onto an already-complete 1x1 placeholder <img>.
        const onLoad = () => {
          handleImageLoaded(el);
        };
        loadListeners.set(el, onLoad);
        el.addEventListener("load", onLoad);
      }

      if (isCandidateMangaElement(el)) {
        addCandidate(el);
      }
    }

    function addCandidate(el) {
      if (candidateSet.has(el)) {
        if (isElementInViewport(el)) {
          visibleSet.add(el);
        }
        return;
      }
      candidateSet.add(el);
      candidates.push(el);
      if (!generations.has(el)) {
        generations.set(el, 1);
      }
      lastSourceByEl.set(el, getElementSourceKey(el));
      if (isElementInViewport(el)) {
        visibleSet.add(el);
      }
      if (intersectionObserver && typeof intersectionObserver.observe === "function") {
        intersectionObserver.observe(el);
      }
    }

    function removeCandidate(el) {
      if (!el) return;
      cancelElementInFlight(el);
      overlayApi?.clearOverlay(el);
      visibleSet.delete(el);
      completedByEl.delete(el);
      failedByEl.delete(el);
      if (candidateSet.has(el)) {
        candidateSet.delete(el);
        const idx = candidates.indexOf(el);
        if (idx !== -1) candidates.splice(idx, 1);
      }
      if (intersectionObserver && typeof intersectionObserver.unobserve === "function") {
        intersectionObserver.unobserve(el);
      }
    }

    function scanDocumentCandidates() {
      if (!doc || typeof doc.querySelectorAll !== "function") return;
      const els = doc.querySelectorAll("img, canvas");
      for (const el of els) {
        registerElement(el);
      }
    }

    function handleSourceMutation(el) {
      if (!el) return;
      const nextSrc = getElementSourceKey(el);
      const prevSrc = lastSourceByEl.get(el);
      if (nextSrc === prevSrc) return;

      lastSourceByEl.set(el, nextSrc);
      bumpGeneration(el);
      overlayApi?.clearOverlay(el);
      completedByEl.delete(el);
      failedByEl.delete(el);
      cancelElementInFlight(el);

      registerElement(el);
      if (isCandidateMangaElement(el)) {
        addCandidate(el);
        refreshVisibleAndLookahead();
      }
    }

    function createRetranslateHandler(el, getSession, getResponseLang) {
      return async ({ bubble, mode = "auto" }) => {
        if (contextInvalidated || typeof sendMessage !== "function") {
          throw new Error("Extension unavailable");
        }
        const original = String(bubble?.original || "").trim();
        if (!original) {
          throw new Error("No original text available");
        }
        const srcKey = getElementSourceKey(el);
        const tag = String(el.tagName || "").toUpperCase();
        let imageUrl = "";
        let imageBase64 = "";
        if (tag === "CANVAS") {
          try {
            imageBase64 = el.toDataURL("image/png").split(",")[1] || "";
          } catch (_err) {
            imageBase64 = "";
          }
        } else if (srcKey.startsWith("data:")) {
          imageBase64 = srcKey.split(",")[1] || "";
        } else if (srcKey.startsWith("blob:")) {
          try {
            imageBase64 = await blobUrlToBase64(srcKey, deps.fetch || win.fetch);
          } catch (_err) {
            imageBase64 = "";
          }
        } else {
          imageUrl = srcKey;
        }

        const currentDone = completedByEl.get(el);
        const detectedLang =
          (typeof getResponseLang === "function" ? getResponseLang() : "") ||
          currentDone?.response?.lang ||
          "";
        const resolvedLang =
          langMode === "ja" || langMode === "ko"
            ? langMode
            : detectedLang === "ja" || detectedLang === "ko"
              ? detectedLang
              : /[\uac00-\ud7af]/.test(original)
                ? "ko"
                : "ja";

        let res;
        try {
          res = await sendMessage({
            type: "RETRANSLATE_BUBBLE",
            original,
            lang: resolvedLang,
            chapterId,
            seriesId,
            glossary,
            mode: mode || "auto",
            jpHonorifics,
            imageUrl,
            imageBase64,
            referer: win.location?.href || "",
            bbox: bubble?.bbox ?? bubble?.safe_box ?? null,
          });
        } catch (err) {
          if (isContextInvalidatedError(err)) {
            handleContextInvalidated();
          }
          throw err;
        }

        if (!res || !res.ok || !res.data) {
          throw new Error(res?.error || "Retranslate failed");
        }

        const nextTranslated = String(res.data.translated || "").trim();
        const provider = String(res.data.provider || "");
        if (!nextTranslated) {
          throw new Error("Empty retranslation");
        }

        const updatedBubble = { ...bubble, translated: nextTranslated };
        const activeSession = typeof getSession === "function" ? getSession() : null;
        if (activeSession && typeof activeSession.addBubble === "function") {
          activeSession.addBubble(updatedBubble);
        }

        const latestDone = completedByEl.get(el);
        if (latestDone?.response && Array.isArray(latestDone.response.bubbles)) {
          const updatedBubbles = latestDone.response.bubbles.map((b) =>
            b && b.id === bubble.id ? { ...b, translated: nextTranslated } : b
          );
          const updatedResponse = { ...latestDone.response, bubbles: updatedBubbles };
          completedByEl.set(el, { ...latestDone, response: updatedResponse });
          const ck = getCacheKey(srcKey);
          if (ck) {
            setCachedResponse(ck, updatedResponse);
          }
        }

        return { translated: nextTranslated, provider };
      };
    }

    async function translateElement(el, priority = 0, force = false) {
      if (!enabled && !force) return null;
      if (!el) return null;
      if (serverState === "starting" && !force) return null;

      const srcKey = getElementSourceKey(el);
      const gen = generations.get(el) || 1;
      const tag = String(el.tagName || "").toUpperCase();

      if (!force) {
        const done = completedByEl.get(el);
        if (done && done.gen === gen && done.srcKey === srcKey) {
          return done.response;
        }
        const active = inFlightByEl.get(el);
        if (active && active.gen === gen && active.srcKey === srcKey) {
          return null;
        }
      }

      const cacheKey = !force ? getCacheKey(srcKey) : null;
      if (cacheKey && pageCache.has(cacheKey)) {
        const cachedResp = pageCache.get(cacheKey);
        completedByEl.set(el, { gen, srcKey, response: cachedResp });
        let cachedHandle = null;
        cachedHandle = overlayApi?.renderOverlay(el, cachedResp, {
          document: doc,
          window: win,
          onRetranslateBubble: createRetranslateHandler(
            el,
            () => cachedHandle,
            () => cachedResp?.lang
          ),
        });
        return cachedResp;
      }

      let imageUrl = "";
      let imageBase64 = "";

      if (tag === "CANVAS") {
        try {
          const dataUrl = el.toDataURL("image/png");
          imageBase64 = dataUrl.split(",")[1] || "";
        } catch (_err) {
          return null; // Tainted DRM canvas; skip cleanly.
        }
      } else {
        if (srcKey.startsWith("data:")) {
          imageBase64 = srcKey.split(",")[1] || "";
        } else if (srcKey.startsWith("blob:")) {
          try {
            imageBase64 = await blobUrlToBase64(srcKey, deps.fetch || win.fetch);
          } catch (_err) {
            return null;
          }
          if ((!enabled && !force) || (generations.get(el) || 1) !== gen || getElementSourceKey(el) !== srcKey) {
            return null;
          }
        } else {
          imageUrl = srcKey;
        }
      }

      if (!imageUrl && !imageBase64) return null;

      if (contextInvalidated) return null;
      if (typeof chrome !== "undefined" && !chrome?.runtime?.id) {
        handleContextInvalidated();
        return null;
      }

      const requestId = `mlt-${++reqCounter}-${Date.now()}`;
      const initPct = computePageProgressPct("detect");
      const entry = {
        gen,
        srcKey,
        requestId,
        priority,
        progressPct: initPct,
        port: null,
        session: null,
        cancelPort: null,
      };
      inFlightByEl.set(el, entry);
      failedByEl.delete(el);
      showPageLoadingBadge(el, `Translating... ${initPct}%`);
      refreshStatusIndicator();

      const isStale = () =>
        contextInvalidated ||
        (!enabled && !force) ||
        (generations.get(el) || 1) !== gen ||
        getElementSourceKey(el) !== srcKey;

      const buildFallbackResponse = (meta, bubblesById) => {
        if (!meta) return null;
        const bubbles = (meta.bubbles || []).map((b) => {
          const streamed = bubblesById.get(b.id);
          return streamed ? { ...b, translated: streamed.translated ?? "" } : { ...b, translated: "" };
        });
        return {
          lang: meta.lang,
          width: meta.width,
          height: meta.height,
          bubbles,
        };
      };

      const finishSuccess = (data) => {
        if (serverState !== "ok") {
          stopHealthPoll();
          serverState = "ok";
        }
        lastErrorLabel = "";
        failedByEl.delete(el);
        completedByEl.set(el, { gen, srcKey, response: data });
        setCachedResponse(cacheKey, data);
      };

      const recordElementError = (detail) => {
        const msg = String(detail || "Translation failed").trim();
        failedByEl.set(el, { gen, srcKey, detail: msg });
        lastErrorLabel = msg.length > 34 ? `Error: ${msg.slice(0, 31)}...` : `Error: ${msg}`;
      };

      function isImageFetchError(detail) {
        return /failed to fetch image/i.test(String(detail || ""));
      }

      function captureImageElementToBase64(imgEl) {
        if (
          !imgEl ||
          String(imgEl.tagName || "").toUpperCase() !== "IMG" ||
          !imgEl.complete ||
          !(Number(imgEl.naturalWidth) > 0) ||
          !(Number(imgEl.naturalHeight) > 0) ||
          !doc ||
          typeof doc.createElement !== "function"
        ) {
          return "";
        }
        try {
          const canvas = doc.createElement("canvas");
          if (
            !canvas ||
            typeof canvas.getContext !== "function" ||
            typeof canvas.toDataURL !== "function"
          ) {
            return "";
          }
          canvas.width = Number(imgEl.naturalWidth);
          canvas.height = Number(imgEl.naturalHeight);
          const ctx = canvas.getContext("2d");
          if (!ctx || typeof ctx.drawImage !== "function") return "";
          ctx.drawImage(imgEl, 0, 0);
          const dataUrl = canvas.toDataURL("image/jpeg", 0.92);
          return String(dataUrl || "").split(",")[1] || "";
        } catch (_err) {
          return ""; // Cross-origin tainted canvas; fail gracefully.
        }
      }

      const translateViaPort = (attemptUrl, attemptBase64, attemptReqId, allowCanvasRetry) => {
        if (typeof connectPort !== "function") return null;
        let port;
        try {
          port = connectPort("mlt-translate-stream");
        } catch (err) {
          if (isContextInvalidatedError(err)) {
            handleContextInvalidated();
            return Promise.resolve({ handled: true, value: null });
          }
          return null;
        }
        if (!port || typeof port.postMessage !== "function") return null;
        entry.port = port;

        return new Promise((resolve) => {
          let settled = false;
          let meta = null;
          let session = null;
          const bubblesById = new Map();

          const settle = (value, fallbackToMessage = false, retryCanvasError = "") => {
            if (settled) return;
            settled = true;
            entry.cancelPort = null;
            try {
              port.disconnect();
            } catch (_err) {
              // Ignore already disconnected port.
            }
            resolve({ handled: !fallbackToMessage, value, retryCanvasError });
          };
          entry.cancelPort = () => {
            session?.destroy?.();
            settle(null, false);
          };

          port.onMessage?.addListener((evt) => {
            if (settled) return;
            if (isStale()) {
              session?.destroy?.();
              settle(null);
              return;
            }
            if (!evt || typeof evt !== "object") return;

            if (evt.type === "status") {
              if (evt.stage === "ocr") {
                const totalR = Number(evt.total) || 0;
                const doneR = Number(evt.done) || 0;
                const pct = computePageProgressPct("ocr", doneR, totalR);
                entry.progressPct = pct;
                if (totalR > 0) {
                  showPageLoadingBadge(
                    el,
                    doneR === 0
                      ? `Reading text (${totalR})... ${pct}%`
                      : `Reading text ${doneR}/${totalR} (${pct}%)`
                  );
                } else {
                  showPageLoadingBadge(el, `Reading text... ${pct}%`);
                }
                refreshStatusIndicator();
              } else if (evt.stage === "translate" && bubblesById.size === 0) {
                const pct = computePageProgressPct("translate_init");
                entry.progressPct = pct;
                showPageLoadingBadge(el, `${formatTranslateProviderLabel(evt.provider)} ${pct}%`);
                refreshStatusIndicator();
              }
              return;
            }

            if (evt.type === "meta") {
              meta = evt;
              const count = Array.isArray(evt.bubbles) ? evt.bubbles.length : 0;
              const pct = computePageProgressPct("translate_init");
              entry.progressPct = pct;
              showPageLoadingBadge(
                el,
                count > 0 ? `Translating 0/${count} (${pct}%)` : `Translating... ${pct}%`
              );
              refreshStatusIndicator();
              if (typeof overlayApi?.createOverlaySession === "function") {
                session = overlayApi.createOverlaySession(el, evt, {
                  document: doc,
                  window: win,
                  onRetranslateBubble: createRetranslateHandler(
                    el,
                    () => session,
                    () => meta?.lang
                  ),
                });
                entry.session = session;
              }
              return;
            }

            if (evt.type === "bubble") {
              bubblesById.set(evt.id, evt);
              const totalB = Array.isArray(meta?.bubbles) ? meta.bubbles.length : 0;
              if (totalB > 0) {
                const pct = computePageProgressPct("bubble", bubblesById.size, totalB);
                entry.progressPct = pct;
                showPageLoadingBadge(el, `Translating ${bubblesById.size}/${totalB} (${pct}%)`);
                refreshStatusIndicator();
              }
              if (session) {
                const base = (meta?.bubbles || []).find((b) => b.id === evt.id) || {};
                session.addBubble({ ...base, ...evt });
              }
              return;
            }

            if (evt.type === "done") {
              const finalResp = evt.response || buildFallbackResponse(meta, bubblesById);
              removePageLoadingBadge(el);
              if (session) {
                session.finish?.();
              } else if (finalResp) {
                let doneHandle = null;
                doneHandle = overlayApi?.renderOverlay(el, finalResp, {
                  document: doc,
                  window: win,
                  onRetranslateBubble: createRetranslateHandler(
                    el,
                    () => doneHandle,
                    () => finalResp?.lang
                  ),
                });
              }
              if (finalResp) {
                finishSuccess(finalResp);
              }
              settle(finalResp);
              return;
            }

            if (evt.type === "error") {
              removePageLoadingBadge(el);
              session?.destroy?.();
              const errMsg = evt.error || evt.detail || "";
              if (isContextInvalidatedError(errMsg)) {
                handleContextInvalidated();
              } else if (evt.starting) {
                beginStartingWatch(evt);
              } else if (evt.hostMissing) {
                markServerOffline("Launcher missing — run setup.ps1");
              } else if (evt.offline) {
                markServerOffline("Offline — Click to start");
              } else if (allowCanvasRetry && isImageFetchError(errMsg)) {
                settle(null, false, errMsg);
                return;
              } else {
                recordElementError(errMsg);
              }
              settle(null);
            }
          });

          port.onDisconnect?.addListener(() => {
            if (settled) return;
            const lastErr = typeof chrome !== "undefined" ? chrome?.runtime?.lastError : null;
            if (lastErr && isContextInvalidatedError(lastErr.message || lastErr)) {
              handleContextInvalidated();
              session?.destroy?.();
              settle(null);
              return;
            }
            session?.destroy?.();
            // If disconnected unexpectedly before any events arrived (and not cancelled/stale),
            // fall back once to TRANSLATE_IMAGE so the page does not silently vanish.
            const stillMine = inFlightByEl.get(el) === entry;
            const canFallback = stillMine && !isStale() && !meta && typeof sendMessage === "function";
            settle(null, canFallback);
          });

          try {
            const startMsg = {
              type: "START",
              imageUrl: attemptUrl,
              imageBase64: attemptBase64,
              refererUrl: win.location?.href || "",
              lang: langMode,
              chapterId,
              seriesId,
              includeFloating,
              jpHonorifics,
              priority,
              glossary,
              requestId: attemptReqId,
            };
            if (translationMode) {
              startMsg.translationMode = translationMode;
            }
            port.postMessage(startMsg);
          } catch (err) {
            if (isContextInvalidatedError(err)) {
              handleContextInvalidated();
              settle(null);
            } else {
              settle(null, typeof sendMessage === "function");
            }
          }
        });
      };

      try {
        let attemptUrl = imageUrl;
        let attemptBase64 = imageBase64;
        for (let attempt = 0; attempt < 2; attempt += 1) {
          const allowCanvasRetry = attempt === 0 && Boolean(attemptUrl) && !attemptBase64;
          if (attempt > 0) {
            entry.requestId = `mlt-${++reqCounter}-${Date.now()}`;
            const retryPct = computePageProgressPct("detect");
            entry.progressPct = retryPct;
            showPageLoadingBadge(el, `Translating... ${retryPct}%`);
            refreshStatusIndicator();
          }

          const portPromise = translateViaPort(
            attemptUrl,
            attemptBase64,
            entry.requestId,
            allowCanvasRetry
          );
          if (portPromise) {
            const portOutcome = await portPromise;
            if (portOutcome && portOutcome.retryCanvasError) {
              if (isStale()) return null;
              const captured = captureImageElementToBase64(el);
              if (captured) {
                attemptUrl = "";
                attemptBase64 = captured;
                continue;
              }
              recordElementError(portOutcome.retryCanvasError);
              return null;
            }
            if (portOutcome && portOutcome.handled) {
              return portOutcome.value;
            }
          }

          if (isStale() || typeof sendMessage !== "function") return null;

          const msgPayload = {
            type: "TRANSLATE_IMAGE",
            imageUrl: attemptUrl,
            imageBase64: attemptBase64,
            refererUrl: win.location?.href || "",
            lang: langMode,
            chapterId,
            seriesId,
            includeFloating,
            jpHonorifics,
            priority,
            glossary,
            requestId: entry.requestId,
          };
          if (translationMode) {
            msgPayload.translationMode = translationMode;
          }
          const result = await sendMessage(msgPayload);

          // Stale-response guard: discard if disabled, invalidated, generation changed, or src mutated.
          if (isStale()) return null;

          if (!result || result.ok === false || !result.data) {
            if (result && !result.aborted) {
              if (isContextInvalidatedError(result.error)) {
                handleContextInvalidated();
              } else if (result.starting) {
                beginStartingWatch(result);
              } else if (result.hostMissing) {
                markServerOffline("Launcher missing — run setup.ps1");
              } else if (result.offline) {
                markServerOffline("Offline — Click to start");
              } else if (allowCanvasRetry && isImageFetchError(result.error)) {
                const captured = captureImageElementToBase64(el);
                if (captured) {
                  attemptUrl = "";
                  attemptBase64 = captured;
                  continue;
                }
                recordElementError(result.error);
              } else {
                recordElementError(result.error);
              }
            }
            return null;
          }

          const data = result.data;
          finishSuccess(data);
          let fallbackHandle = null;
          fallbackHandle = overlayApi?.renderOverlay(el, data, {
            document: doc,
            window: win,
            onRetranslateBubble: createRetranslateHandler(
              el,
              () => fallbackHandle,
              () => data?.lang
            ),
          });
          return data;
        }
        return null;
      } catch (err) {
        if (isContextInvalidatedError(err)) {
          handleContextInvalidated();
          return null;
        }
        markServerOffline("Offline — Click to start");
        return null;
      } finally {
        removePageLoadingBadge(el);
        const cur = inFlightByEl.get(el);
        if (cur && cur === entry) {
          inFlightByEl.delete(el);
        }
        if (!contextInvalidated) {
          refreshStatusIndicator();
          if (preloadWholeChapter && enabled && serverState === "ok") {
            scheduleBackgroundPreload();
          }
        }
      }
    }

    function sortCandidatesInDomOrder() {
      if (candidates.length > 1 && typeof candidates[0]?.compareDocumentPosition === "function") {
        candidates.sort((a, b) => {
          if (a === b) return 0;
          const pos = a.compareDocumentPosition(b);
          return pos & 4 ? -1 : 1;
        });
      }
    }

    function hasPriorityZeroInFlight() {
      for (const active of inFlightByEl.values()) {
        if (active.priority === 0) return true;
      }
      return false;
    }

    function hasBackgroundInFlight() {
      for (const active of inFlightByEl.values()) {
        if (active.priority > 0) return true;
      }
      return false;
    }

    function runBackgroundPreloadStep() {
      if (!preloadWholeChapter || !enabled || contextInvalidated || serverState !== "ok") {
        return;
      }
      if (hasPriorityZeroInFlight() || hasBackgroundInFlight()) {
        return;
      }
      sortCandidatesInDomOrder();
      for (const el of candidates) {
        if (isElementCompleted(el) || isElementFailed(el) || inFlightByEl.has(el)) continue;
        void translateElement(el, 1);
        return;
      }
    }

    function scheduleBackgroundPreload() {
      if (!preloadWholeChapter || !enabled || contextInvalidated || serverState !== "ok") {
        return;
      }
      if (preloadTimer !== null) return;
      preloadTimer = setTimeoutImpl(() => {
        preloadTimer = null;
        runBackgroundPreloadStep();
      }, 0);
    }

    function refreshVisibleAndLookahead() {
      if (!enabled || contextInvalidated) return;

      if (candidates.length === 0) {
        scanDocumentCandidates();
      }
      if (visibleSet.size === 0 && candidates.length > 0) {
        syncVisibleCandidatesFromViewport();
      }

      sortCandidatesInDomOrder();

      const adaptiveLookahead = computeAdaptiveLookahead(candidates, visibleSet);
      const { immediate, lookahead } = computeLookaheadTargets(
        candidates,
        visibleSet,
        adaptiveLookahead
      );
      const activeTargets = new Set([...immediate, ...lookahead]);

      // Promote any background pre-translation that the user just scrolled into view.
      for (const el of immediate) {
        const active = inFlightByEl.get(el);
        if (active && active.priority > 0) {
          active.priority = 0;
        }
      }

      // Cancel off-screen lookahead requests scrolled far away, keeping active chapter preload (priority 1) if still a candidate.
      for (const [el, active] of [...inFlightByEl.entries()]) {
        if (!activeTargets.has(el) && !(preloadWholeChapter && active.priority === 1 && candidateSet.has(el))) {
          cancelElementInFlight(el);
        }
      }

      const promises = [];
      for (const el of immediate) {
        promises.push(translateElement(el, 0));
      }
      for (const el of lookahead) {
        promises.push(translateElement(el, 1));
      }
      if (preloadWholeChapter && immediate.length === 0 && lookahead.length === 0) {
        scheduleBackgroundPreload();
      }
      return Promise.all(promises);
    }

    function retranslateAllActive() {
      if (!enabled || contextInvalidated) return;
      lastErrorLabel = "";
      failedByEl.clear();
      for (const el of candidates) {
        bumpGeneration(el);
        completedByEl.delete(el);
        overlayApi?.clearOverlay(el);
        cancelElementInFlight(el);
      }
      refreshVisibleAndLookahead();
    }

    function rescanAndTranslate() {
      if (!enabled || contextInvalidated) return null;
      if (serverState === "starting") {
        void checkHealthNow();
        return null;
      }
      if (serverState === "offline") {
        void checkHealthNow();
      }
      scanDocumentCandidates();
      failedByEl.clear();
      offlineFailedEls.clear();
      lastErrorLabel = "";
      syncVisibleCandidatesFromViewport();
      for (const el of candidates) {
        if (!visibleSet.has(el)) continue;
        const done = completedByEl.get(el);
        const bubbleCount = Array.isArray(done?.response?.bubbles)
          ? done.response.bubbles.length
          : 0;
        if (done && bubbleCount === 0) {
          const cacheKey = getCacheKey(getElementSourceKey(el));
          if (cacheKey) pageCache.delete(cacheKey);
          bumpGeneration(el);
          completedByEl.delete(el);
          overlayApi?.clearOverlay(el);
        }
      }
      refreshStatusIndicator();
      return refreshVisibleAndLookahead();
    }

    function setVisibility(el, isVisible) {
      if (isVisible) {
        visibleSet.add(el);
      } else {
        visibleSet.delete(el);
      }
    }

    function startObservers() {
      if (typeof IntersectionObserverCtor === "function" && !intersectionObserver) {
        intersectionObserver = new IntersectionObserverCtor(
          (entries) => {
            if (!enabled) return;
            for (const entry of entries) {
              setVisibility(entry.target, Boolean(entry.isIntersecting));
            }
            refreshVisibleAndLookahead();
          },
          // threshold: 0 ensures very tall webtoon strips (>20x viewport) always trigger intersection.
          { threshold: 0, rootMargin: "250px 0px" }
        );
        for (const el of candidates) {
          intersectionObserver.observe(el);
        }
      }

      if (typeof MutationObserverCtor === "function" && !mutationObserver) {
        const rootNode = doc.body || doc.documentElement;
        if (rootNode) {
          mutationObserver = new MutationObserverCtor((mutations) => {
            if (!enabled) return;
            let added = false;
            for (const m of mutations) {
              if (m.type === "attributes" && m.target) {
                handleSourceMutation(m.target);
              } else if (m.type === "childList") {
                for (const node of m.removedNodes || []) {
                  if (candidateSet.has(node)) {
                    removeCandidate(node);
                  } else if (node?.querySelectorAll) {
                    for (const child of node.querySelectorAll("img, canvas")) {
                      removeCandidate(child);
                    }
                  }
                }
                for (const node of m.addedNodes || []) {
                  if (node?.tagName) {
                    const tag = String(node.tagName).toUpperCase();
                    if (tag === "IMG" || tag === "CANVAS") {
                      registerElement(node);
                      added = true;
                    } else if (node.querySelectorAll) {
                      for (const child of node.querySelectorAll("img, canvas")) {
                        registerElement(child);
                        added = true;
                      }
                    }
                  }
                }
              }
            }
            if (added) {
              refreshVisibleAndLookahead();
            }
          });
          mutationObserver.observe(rootNode, {
            childList: true,
            subtree: true,
            attributes: true,
            attributeFilter: ["src", "srcset", "data-src", "data-original", "data-lazy-src"],
          });
        }
      }
    }

    function stopObservers() {
      if (mutationObserver) {
        mutationObserver.disconnect();
        mutationObserver = null;
      }
      if (intersectionObserver) {
        intersectionObserver.disconnect();
        intersectionObserver = null;
      }
    }

    function enable() {
      if (enabled || contextInvalidated) return;
      enabled = true;
      mountPill();
      scanDocumentCandidates();
      startObservers();
      refreshVisibleAndLookahead();
    }

    function disable() {
      enabled = false;
      cancelAllActive();
      clearAllPageLoadingBadges();
      failedByEl.clear();
      lastErrorLabel = "";
      serverState = "ok";
      stopObservers();
      for (const el of [...candidates]) {
        removeCandidate(el);
      }
      visibleSet.clear();
      unmountPill();
    }

    async function init() {
      if (!storage || typeof storage.get !== "function") {
        return { enabled: false };
      }
      const data = await storage.get([
        "enabledDomains",
        "langMode",
        "translationMode",
        "glossary",
        "glossariesBySeries",
        "includeFloating",
        "jpHonorifics",
        "preloadWholeChapter",
      ]);
      langMode = data?.langMode || "auto";
      translationMode = normalizeTranslationMode(data?.translationMode);
      includeFloating = data?.includeFloating === true;
      jpHonorifics = normalizeJpHonorifics(data?.jpHonorifics);
      if (!hasExplicitPreloadDep) {
        preloadWholeChapter = data?.preloadWholeChapter === true;
      }
      glossariesBySeries = data?.glossariesBySeries ?? null;
      flatGlossary = data?.glossary || {};
      glossary = resolveActiveGlossary(glossariesBySeries, flatGlossary);
      if (isDomainEnabled(hostname, data?.enabledDomains)) {
        enable();
        return { enabled: true };
      }
      return { enabled: false };
    }

    function handleStorageChanges(changes) {
      if (!changes || contextInvalidated) return;
      let shouldRetranslate = false;
      if (changes.langMode) {
        langMode = changes.langMode.newValue || "auto";
        if (pillLangSelect) pillLangSelect.value = langMode;
        shouldRetranslate = true;
      }
      if (changes.translationMode) {
        const nextMode = normalizeTranslationMode(changes.translationMode.newValue);
        if (nextMode !== translationMode) {
          translationMode = nextMode;
          shouldRetranslate = true;
        }
      }
      if (changes.includeFloating) {
        const nextFloating = changes.includeFloating.newValue === true;
        if (nextFloating !== includeFloating) {
          includeFloating = nextFloating;
          shouldRetranslate = true;
        }
      }
      if (changes.jpHonorifics) {
        const nextHonorifics = normalizeJpHonorifics(changes.jpHonorifics.newValue);
        if (nextHonorifics !== jpHonorifics) {
          jpHonorifics = nextHonorifics;
          shouldRetranslate = true;
        }
      }
      if (changes.glossariesBySeries || changes.glossary) {
        if (changes.glossariesBySeries) {
          glossariesBySeries = changes.glossariesBySeries.newValue ?? null;
        }
        if (changes.glossary) {
          flatGlossary = changes.glossary.newValue || {};
        }
        const nextGlossary = resolveActiveGlossary(glossariesBySeries, flatGlossary);
        if (stableGlossaryKey(nextGlossary) !== stableGlossaryKey(glossary)) {
          glossary = nextGlossary;
          shouldRetranslate = true;
        } else {
          glossary = nextGlossary;
        }
      }
      if (shouldRetranslate && enabled) {
        retranslateAllActive();
      }
      if (!hasExplicitPreloadDep && changes.preloadWholeChapter) {
        const nextPreload = changes.preloadWholeChapter.newValue === true;
        if (nextPreload !== preloadWholeChapter) {
          preloadWholeChapter = nextPreload;
          if (!preloadWholeChapter) {
            stopPreloadTimer();
          }
          if (enabled) {
            refreshVisibleAndLookahead();
            if (preloadWholeChapter && serverState === "ok") {
              scheduleBackgroundPreload();
            }
          }
        }
      }
      if (changes.enabledDomains) {
        const shouldEnable = isDomainEnabled(hostname, changes.enabledDomains.newValue);
        if (shouldEnable && !enabled) {
          enable();
        } else if (!shouldEnable && enabled) {
          disable();
        }
      }
    }

    function handleManualTranslate(srcUrl) {
      if (contextInvalidated || !doc || typeof doc.querySelectorAll !== "function") return null;
      const imgs = doc.querySelectorAll("img");
      for (const img of imgs) {
        const key = getElementSourceKey(img);
        if (srcUrl && (key === srcUrl || img.src === srcUrl || img.currentSrc === srcUrl)) {
          return translateElement(img, 0, true);
        }
      }
      return null;
    }

    function notifyEngineReady() {
      if (!enabled || contextInvalidated) return;
      if (serverState !== "ok" || lastErrorLabel || inFlightByEl.size === 0) {
        handleEngineReady();
      }
    }

    function teardown() {
      disable();
      stopViewportSyncTimer();
      if (typeof doc?.removeEventListener === "function") {
        if (onCaptureImgLoad) doc.removeEventListener("load", onCaptureImgLoad, true);
        if (onVisibilityChange) doc.removeEventListener("visibilitychange", onVisibilityChange);
      }
      if (typeof win?.removeEventListener === "function") {
        win.removeEventListener("pagehide", onUnload);
        win.removeEventListener("beforeunload", onUnload);
        win.removeEventListener("scroll", onViewportMove);
        win.removeEventListener("resize", onViewportMove);
      }
    }

    let onCaptureImgLoad = null;
    let onVisibilityChange = null;
    if (typeof doc?.addEventListener === "function") {
      onCaptureImgLoad = (evt) => {
        if (!enabled || contextInvalidated) return;
        const target = evt?.target;
        if (!target || String(target.tagName || "").toUpperCase() !== "IMG") return;
        handleImageLoaded(target);
      };
      onVisibilityChange = () => {
        if (!enabled || contextInvalidated || doc.hidden) return;
        if (serverState === "starting" || serverState === "offline") {
          void checkHealthNow();
        }
      };
      doc.addEventListener("load", onCaptureImgLoad, true);
      doc.addEventListener("visibilitychange", onVisibilityChange);
    }

    let onUnload = null;
    let onViewportMove = null;
    if (typeof win?.addEventListener === "function") {
      onUnload = () => {
        cancelAllActive();
      };
      onViewportMove = () => {
        if (pageLoadingBadges.size > 0) {
          repositionAllLoadingBadges();
        }
        if (!enabled || contextInvalidated) return;
        stopViewportSyncTimer();
        viewportSyncTimer = setTimeoutImpl(() => {
          viewportSyncTimer = null;
          if (!enabled || contextInvalidated) return;
          scanDocumentCandidates();
          syncVisibleCandidatesFromViewport();
          void refreshVisibleAndLookahead();
        }, 180);
      };
      win.addEventListener("pagehide", onUnload);
      win.addEventListener("beforeunload", onUnload);
      win.addEventListener("scroll", onViewportMove, { passive: true });
      win.addEventListener("resize", onViewportMove, { passive: true });
    }

    return {
      init,
      enable,
      disable,
      teardown,
      notifyEngineReady,
      rescanAndTranslate,
      cancelAllActive,
      isEnabled: () => enabled,
      isContextInvalidated: () => contextInvalidated,
      handleContextInvalidated,
      registerElement,
      getCandidates: () => [...candidates],
      setVisibility,
      handleSourceMutation,
      translateElement,
      refreshVisibleAndLookahead,
      handleStorageChanges,
      handleManualTranslate,
      getCacheSize: () => pageCache.size,
    };
  }

  function cleanupOrphanedMltDom(doc) {
    if (!doc || typeof doc.querySelectorAll !== "function") return;
    const selectors = [
      "[data-mlt-pill]",
      "[data-mlt-overlay]",
      "[data-mlt-loading]",
      ".mlt-tooltip-portal",
    ];
    for (const sel of selectors) {
      try {
        for (const node of doc.querySelectorAll(sel)) {
          if (node && node.parentNode) {
            node.parentNode.removeChild(node);
          }
        }
      } catch (_err) {
        // Ignore DOM cleanup errors.
      }
    }
  }

  function bootstrapExtensionContent() {
    if (
      typeof window === "undefined" ||
      typeof document === "undefined" ||
      typeof chrome === "undefined" ||
      !chrome.runtime ||
      !chrome.storage?.local
    ) {
      return null;
    }

    if (typeof window.__mltCleanup === "function") {
      try {
        window.__mltCleanup();
      } catch (_err) {
        // Ignore cleanup errors from prior instance.
      }
    }
    cleanupOrphanedMltDom(document);

    const controller = createPageController({
      document,
      window,
      storage: chrome.storage.local,
      sendMessage: async (msg) => {
        if (!chrome?.runtime?.id) {
          throw new Error("Extension context invalidated");
        }
        return await chrome.runtime.sendMessage(msg);
      },
      connectPort: (name) => {
        if (!chrome?.runtime?.id) {
          throw new Error("Extension context invalidated");
        }
        if (typeof chrome.runtime.connect === "function") {
          return chrome.runtime.connect({ name });
        }
        return null;
      },
      overlayApi: root.MangaOverlay,
    });

    let tornDown = false;
    const storageListener = (changes, areaName) => {
      if (tornDown) return;
      if (!chrome?.runtime?.id) {
        controller.handleContextInvalidated();
        return;
      }
      if (areaName === "local") {
        controller.handleStorageChanges(changes);
      }
    };

    const messageListener = (msg, _sender, sendResponse) => {
      if (tornDown) return false;
      if (!chrome?.runtime?.id) {
        controller.handleContextInvalidated();
        return false;
      }
      if (msg?.type === "PING_CONTENT_SCRIPT") {
        if (typeof sendResponse === "function") {
          sendResponse({
            ok: true,
            enabled: controller.isEnabled(),
            contextInvalidated: controller.isContextInvalidated(),
          });
        }
        return false;
      }
      if (msg?.type === "ENGINE_READY") {
        controller.notifyEngineReady();
        return false;
      }
      if (msg?.type === "MANUAL_TRANSLATE_IMAGE") {
        void controller.handleManualTranslate(msg.srcUrl);
      }
      return false;
    };

    window.__mltCleanup = () => {
      if (tornDown) return;
      tornDown = true;
      try {
        chrome.storage.onChanged?.removeListener?.(storageListener);
        chrome.runtime.onMessage?.removeListener?.(messageListener);
      } catch (_err) {
        // Ignore listener removal errors on invalidated context.
      }
      controller.teardown();
      cleanupOrphanedMltDom(document);
    };

    void (async () => {
      try {
        await controller.init();
      } catch (err) {
        if (isContextInvalidatedError(err)) {
          controller.handleContextInvalidated();
        }
      }
    })();

    try {
      chrome.storage.onChanged.addListener(storageListener);
      chrome.runtime.onMessage.addListener(messageListener);
    } catch (err) {
      if (isContextInvalidatedError(err)) {
        controller.handleContextInvalidated();
      }
    }

    return controller;
  }

  if (typeof module === "undefined") {
    bootstrapExtensionContent();
  }

  const exportsApi = {
    MAX_LOOKAHEAD,
    MAX_LOOKAHEAD_MANGA,
    DEFAULT_PRELOAD_WHOLE_CHAPTER,
    DEFAULT_INCLUDE_FLOATING,
    DEFAULT_JP_HONORIFICS,
    MAX_PAGE_CACHE,
    isDomainEnabled,
    deriveSeriesId,
    isCandidateMangaElement,
    getElementSourceKey,
    computeLookaheadTargets,
    computeAdaptiveLookahead,
    isContextInvalidatedError,
    formatTranslateProviderLabel,
    formatStartingStatus,
    computePageProgressPct,
    createPageController,
  };

  if (root) {
    root.MangaContent = exportsApi;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = exportsApi;
  }
})(typeof window !== "undefined" ? window : globalThis);
