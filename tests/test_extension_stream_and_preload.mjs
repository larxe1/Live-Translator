import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, "..");
const EXT_DIR = path.join(ROOT_DIR, "extension");

const content = require("../extension/content.js");
const overlay = require("../extension/overlay.js");
const popup = require("../extension/popup.js");

function createMockStorage(initial = {}) {
  const data = { ...initial };
  return {
    _data: data,
    async get(keys) {
      if (keys == null) return { ...data };
      const list = Array.isArray(keys) ? keys : [keys];
      const out = {};
      for (const k of list) {
        if (k in data) out[k] = data[k];
      }
      return out;
    },
    async set(values) {
      Object.assign(data, values);
    },
    async remove(keys) {
      const list = Array.isArray(keys) ? keys : [keys];
      for (const k of list) delete data[k];
    },
  };
}

function createMockPortPair(name = "mlt-translate-stream") {
  const bgMessageListeners = [];
  const bgDisconnectListeners = [];
  const clientMessageListeners = [];
  const clientDisconnectListeners = [];
  let disconnected = false;

  const bgPort = {
    name,
    sender: { tab: { url: "https://mangadex.org/chapter/1" } },
    postMessage(msg) {
      if (disconnected) throw new Error("Attempting to use a disconnected port object");
      for (const fn of clientMessageListeners) fn(msg);
    },
    disconnect() {
      if (disconnected) return;
      disconnected = true;
      for (const fn of clientDisconnectListeners) fn();
    },
    onMessage: {
      addListener(fn) {
        bgMessageListeners.push(fn);
      },
    },
    onDisconnect: {
      addListener(fn) {
        bgDisconnectListeners.push(fn);
      },
    },
  };

  const clientPort = {
    name,
    postMessage(msg) {
      if (disconnected) throw new Error("Attempting to use a disconnected port object");
      for (const fn of bgMessageListeners) fn(msg);
    },
    disconnect() {
      if (disconnected) return;
      disconnected = true;
      for (const fn of bgDisconnectListeners) fn();
    },
    onMessage: {
      addListener(fn) {
        clientMessageListeners.push(fn);
      },
    },
    onDisconnect: {
      addListener(fn) {
        clientDisconnectListeners.push(fn);
      },
    },
  };

  return { bgPort, clientPort, isDisconnected: () => disconnected };
}

function loadBackgroundSandbox({ storageInitial = {}, fetchImpl, sendNativeImpl } = {}) {
  const storage = createMockStorage(storageInitial);
  const connectListeners = [];
  const messageListeners = [];
  const nativeCalls = [];

  const chromeMock = {
    storage: { local: storage },
    alarms: { async create() {}, onAlarm: { addListener() {} } },
    runtime: {
      id: "test-extension-id",
      lastError: null,
      getManifest() {
        return JSON.parse(fs.readFileSync(path.join(EXT_DIR, "manifest.json"), "utf8"));
      },
      sendNativeMessage(hostName, payload) {
        nativeCalls.push({ hostName, payload });
        if (typeof sendNativeImpl === "function") {
          return sendNativeImpl(hostName, payload);
        }
        return Promise.resolve({ ok: true, started: true, already_running: false, pid: 1234 });
      },
      onMessage: {
        addListener(fn) {
          messageListeners.push(fn);
        },
      },
      onConnect: {
        addListener(fn) {
          connectListeners.push(fn);
        },
      },
      onInstalled: { addListener() {} },
      onStartup: { addListener() {} },
    },
    contextMenus: {
      removeAll(cb) {
        if (typeof cb === "function") cb();
      },
      create() {},
      onClicked: { addListener() {} },
    },
    tabs: { async sendMessage() {} },
    declarativeNetRequest: { async updateSessionRules() {} },
  };

  const sandbox = {
    chrome: chromeMock,
    fetch: fetchImpl || (async () => ({ ok: true, status: 200, async text() { return "{}"; } })),
    setTimeout,
    clearTimeout,
    AbortController,
    TextDecoder,
    TextEncoder,
    URL,
    Date,
    Math,
    JSON,
    String,
    Number,
    Boolean,
    Array,
    Object,
    Map,
    Set,
    Promise,
    Error,
    Uint8Array,
    Buffer,
    console,
  };
  sandbox.globalThis = sandbox;

  const src = fs.readFileSync(path.join(EXT_DIR, "background.js"), "utf8");
  vm.runInNewContext(src, sandbox, { filename: "extension/background.js" });

  return {
    storage,
    nativeCalls,
    connectPort(name = "mlt-translate-stream") {
      const pair = createMockPortPair(name);
      for (const fn of connectListeners) fn(pair.bgPort);
      return pair;
    },
    sendMessage(msg, sender = {}) {
      return new Promise((resolve) => {
        for (const fn of messageListeners) {
          fn(msg, sender, resolve);
        }
      });
    },
  };
}

function createMinimalDom(href = "https://mangadex.org/chapter/10") {
  function makeEl(tagName) {
    const el = {
      tagName: String(tagName).toUpperCase(),
      children: [],
      parentNode: null,
      style: {},
      dataset: {},
      attributes: new Map(),
      listeners: new Map(),
      className: "",
      textContent: "",
      title: "",
      complete: true,
      naturalWidth: 800,
      naturalHeight: 1200,
      width: 800,
      height: 1200,
      src: "",
      classList: {
        toggle() {},
        contains() {
          return false;
        },
      },
      appendChild(child) {
        child.parentNode = el;
        el.children.push(child);
        return child;
      },
      removeChild(child) {
        el.children = el.children.filter((c) => c !== child);
        child.parentNode = null;
        return child;
      },
      addEventListener(type, fn) {
        if (!el.listeners.has(type)) el.listeners.set(type, []);
        el.listeners.get(type).push(fn);
      },
      dispatchEvent(evt) {
        for (const fn of el.listeners.get(evt.type) || []) {
          fn(evt);
        }
      },
      setAttribute(k, v) {
        el.attributes.set(k, String(v));
      },
      getAttribute(k) {
        return el.attributes.get(k) || "";
      },
      querySelectorAll(selector) {
        const out = [];
        for (const child of el.children) {
          if (selector.split(",").some((s) => s.trim().toUpperCase() === child.tagName)) {
            out.push(child);
          }
          out.push(...child.querySelectorAll(selector));
        }
        return out;
      },
      getBoundingClientRect() {
        return {
          left: 0,
          top: 0,
          width: el.width,
          height: el.height,
          right: el.width,
          bottom: el.height,
        };
      },
    };
    return el;
  }

  const doc = {
    documentElement: makeEl("html"),
    body: makeEl("body"),
    createElement: makeEl,
    querySelectorAll(sel) {
      return doc.body.querySelectorAll(sel);
    },
    addEventListener() {},
    removeEventListener() {},
  };
  doc.documentElement.appendChild(doc.body);

  const winListeners = new Map();
  const u = new URL(href);
  const win = {
    location: { href, hostname: u.hostname, pathname: u.pathname, reload() {} },
    addEventListener(type, fn) {
      if (!winListeners.has(type)) winListeners.set(type, []);
      winListeners.get(type).push(fn);
    },
    removeEventListener() {},
    dispatchEvent(evt) {
      for (const fn of winListeners.get(evt.type) || []) fn(evt);
    },
    getComputedStyle() {
      return { position: "static" };
    },
  };
  return { doc, win };
}

test("1. mlt-translate-stream Port forwards NDJSON meta -> bubble -> bubble -> done incrementally", async () => {
  const encoder = new TextEncoder();
  const chunks = [
    JSON.stringify({ type: "meta", lang: "ja", width: 800, height: 1200, bubbles: [{ id: 0 }, { id: 1 }] }) + "\n",
    JSON.stringify({ type: "bubble", id: 0, translated: "First", final: true }) + "\n{\"type\":\"bub",
    "ble\",\"id\":1,\"translated\":\"Second\",\"final\":true}\n",
    JSON.stringify({ type: "done", response: { lang: "ja", width: 800, height: 1200, bubbles: [{ id: 0, translated: "First" }, { id: 1, translated: "Second" }] } }) + "\n",
  ];

  const sb = loadBackgroundSandbox({
    fetchImpl: async (url) => {
      if (url.endsWith("/translate/stream")) {
        let idx = 0;
        return {
          ok: true,
          status: 200,
          body: {
            getReader() {
              return {
                async read() {
                  if (idx >= chunks.length) return { done: true, value: undefined };
                  const value = encoder.encode(chunks[idx++]);
                  await new Promise((r) => setTimeout(r, 5));
                  return { done: false, value };
                },
              };
            },
          },
        };
      }
      if (url.endsWith("/health")) {
        return { ok: true, status: 200, async text() { return JSON.stringify({ ready: true }); } };
      }
      return { ok: false, status: 404, async text() { return "{}"; } };
    },
  });

  const { clientPort } = sb.connectPort("mlt-translate-stream");
  const received = [];
  await new Promise((resolve) => {
    clientPort.onMessage.addListener((evt) => {
      received.push(evt);
      if (evt.type === "done") resolve();
    });
    clientPort.postMessage({
      type: "START",
      imageBase64: "AAAA",
      lang: "ja",
      chapterId: "ch1",
      priority: 0,
      glossary: {},
      requestId: "req-stream-1",
    });
  });

  assert.deepEqual(
    received.map((e) => e.type),
    ["meta", "bubble", "bubble", "done"]
  );
  assert.equal(received[1].translated, "First");
  assert.equal(received[2].translated, "Second");
});

test("2. port.onDisconnect aborts in-flight fetch and posts /translate/cancel", async () => {
  let aborted = false;
  let cancelledRequestId = null;

  const sb = loadBackgroundSandbox({
    fetchImpl: async (url, opts = {}) => {
      if (url.endsWith("/translate/stream")) {
        return new Promise((_resolve, reject) => {
          opts.signal.addEventListener("abort", () => {
            aborted = true;
            const err = new Error("Aborted");
            err.name = "AbortError";
            reject(err);
          });
        });
      }
      if (url.endsWith("/translate/cancel")) {
        cancelledRequestId = JSON.parse(opts.body).request_id;
        return { ok: true, status: 200, async text() { return "{}"; } };
      }
      return { ok: false, status: 404, async text() { return "{}"; } };
    },
  });

  const { clientPort } = sb.connectPort("mlt-translate-stream");
  clientPort.postMessage({
    type: "START",
    imageBase64: "AAAA",
    requestId: "req-abort-1",
  });

  await new Promise((r) => setTimeout(r, 15));
  clientPort.disconnect();
  await new Promise((r) => setTimeout(r, 20));

  assert.equal(aborted, true);
  assert.equal(cancelledRequestId, "req-abort-1");
});

test("3. Offline stream start triggers single-flight native auto-start and posts { type: 'error', starting: true }", async () => {
  let nativeCalls = 0;
  const sb = loadBackgroundSandbox({
    fetchImpl: async (url) => {
      if (url.endsWith("/translate/stream")) {
        throw new TypeError("Failed to fetch");
      }
      return { ok: false, status: 404, async text() { return "{}"; } };
    },
    sendNativeImpl: async () => {
      nativeCalls += 1;
      await new Promise((r) => setTimeout(r, 15));
      return { ok: true, started: true, already_running: false, pid: 5555 };
    },
  });

  const p1 = sb.connectPort("mlt-translate-stream");
  const p2 = sb.connectPort("mlt-translate-stream");

  const events1 = [];
  const events2 = [];

  await Promise.all([
    new Promise((resolve) => {
      p1.clientPort.onMessage.addListener((e) => {
        events1.push(e);
        resolve();
      });
      p1.clientPort.postMessage({ type: "START", imageBase64: "AAAA", requestId: "s1" });
    }),
    new Promise((resolve) => {
      p2.clientPort.onMessage.addListener((e) => {
        events2.push(e);
        resolve();
      });
      p2.clientPort.postMessage({ type: "START", imageBase64: "BBBB", requestId: "s2" });
    }),
  ]);

  assert.equal(nativeCalls, 1);
  assert.equal(events1[0].type, "error");
  assert.equal(events1[0].starting, true);
  assert.equal(events2[0].type, "error");
  assert.equal(events2[0].starting, true);
});

test("4. Whole-chapter pre-translation queues offscreen loaded images at priority 1 behind visible priority 0, skips small/unloaded, and cancels on pagehide", async () => {
  const { doc, win } = createMinimalDom();

  // Visible page 0
  const p0 = doc.createElement("img");
  p0.src = "https://cdn.example.org/p0.jpg";
  doc.body.appendChild(p0);

  // Small icon placeholder (should be skipped)
  const icon = doc.createElement("img");
  icon.src = "https://cdn.example.org/icon.png";
  icon.width = 48;
  icon.height = 48;
  icon.naturalWidth = 48;
  icon.naturalHeight = 48;
  doc.body.appendChild(icon);

  // Unloaded image (complete=false, should be skipped until loaded)
  const unloaded = doc.createElement("img");
  unloaded.src = "https://cdn.example.org/unloaded.jpg";
  unloaded.complete = false;
  doc.body.appendChild(unloaded);

  // Offscreen loaded pages 1..5
  const offscreen = [];
  for (let i = 1; i <= 5; i += 1) {
    const img = doc.createElement("img");
    img.src = `https://cdn.example.org/p${i}.jpg`;
    doc.body.appendChild(img);
    offscreen.push(img);
  }

  const started = [];
  const disconnectedIds = [];
  const cancelledIds = [];
  let holdP5Resolve = null;

  const controller = content.createPageController({
    document: doc,
    window: win,
    hostname: "mangadex.org",
    storage: {
      async get() {
        return {
          enabledDomains: { "mangadex.org": true },
          langMode: "ja",
          glossary: {},
          preloadWholeChapter: true,
        };
      },
    },
    sendMessage: async (msg) => {
      if (msg.type === "CANCEL_TRANSLATE") {
        cancelledIds.push(msg.requestId);
      }
      return { ok: true };
    },
    connectPort: () => {
      const listeners = [];
      let reqId = null;
      return {
        onMessage: { addListener(fn) { listeners.push(fn); } },
        onDisconnect: { addListener() {} },
        disconnect() {
          if (reqId) disconnectedIds.push(reqId);
        },
        postMessage(msg) {
          if (msg.type !== "START") return;
          reqId = msg.requestId;
          const file = msg.imageUrl.split("/").pop();
          started.push({ file, priority: msg.priority, requestId: reqId });
          if (file === "p5.jpg") {
            holdP5Resolve = () => {
              for (const fn of listeners) {
                fn({ type: "done", response: { lang: "ja", width: 800, height: 1200, bubbles: [] } });
              }
            };
            return;
          }
          setTimeout(() => {
            for (const fn of listeners) {
              fn({ type: "meta", lang: "ja", width: 800, height: 1200, bubbles: [] });
              fn({ type: "done", response: { lang: "ja", width: 800, height: 1200, bubbles: [] } });
            }
          }, 2);
        },
      };
    },
    overlayApi: overlay,
    MutationObserver: null,
    IntersectionObserver: null,
  });

  await controller.init();
  controller.setVisibility(p0, true);
  await controller.refreshVisibleAndLookahead();

  // Wait for background sequential preload to walk p2 -> p3 -> p4 -> p5 (where p5 stays in-flight)
  for (let i = 0; i < 50 && !started.some((s) => s.file === "p5.jpg"); i += 1) {
    await new Promise((r) => setTimeout(r, 10));
  }

  assert.equal(started[0].file, "p0.jpg");
  assert.equal(started[0].priority, 0);
  const files = started.map((s) => s.file);
  assert.ok(files.includes("p4.jpg"));
  assert.ok(files.includes("p5.jpg"));
  assert.equal(files.includes("icon.png"), false);
  assert.equal(files.includes("unloaded.jpg"), false);
  assert.ok(started.find((s) => s.file === "p4.jpg").priority === 1);
  assert.ok(started.find((s) => s.file === "p5.jpg").priority === 1);

  // Leaving page triggers pagehide -> disconnects active p5 port and sends CANCEL_TRANSLATE
  const p5ReqId = started.find((s) => s.file === "p5.jpg").requestId;
  win.dispatchEvent({ type: "pagehide" });
  assert.ok(disconnectedIds.includes(p5ReqId));
  assert.ok(cancelledIds.includes(p5ReqId));
  if (holdP5Resolve) holdP5Resolve();
});

test("5. HTTP 503 on /translate/stream emits starting:true and HTTP 404 falls back to POST /translate", async () => {
  // Part A: 503 while models are loading
  const sb503 = loadBackgroundSandbox({
    fetchImpl: async (url) => {
      if (url.endsWith("/translate/stream")) {
        return {
          ok: false,
          status: 503,
          async text() {
            return JSON.stringify({ detail: "Models are not ready yet (loading_detector)" });
          },
        };
      }
      return { ok: false, status: 404, async text() { return "{}"; } };
    },
  });
  const p503 = sb503.connectPort("mlt-translate-stream");
  const errEvt = await new Promise((resolve) => {
    p503.clientPort.onMessage.addListener((evt) => resolve(evt));
    p503.clientPort.postMessage({ type: "START", imageBase64: "AAAA", requestId: "req-503" });
  });
  assert.equal(errEvt.type, "error");
  assert.equal(errEvt.starting, true);
  assert.equal(errEvt.status, 503);

  // Part B: 404 falls back to POST /translate and emits meta -> bubble -> done
  const sb404 = loadBackgroundSandbox({
    fetchImpl: async (url) => {
      if (url.endsWith("/translate/stream")) {
        return { ok: false, status: 404, async text() { return "Not Found"; } };
      }
      if (url.endsWith("/translate")) {
        return {
          ok: true,
          status: 200,
          async text() {
            return JSON.stringify({
              lang: "ja",
              width: 800,
              height: 1200,
              bubbles: [{ id: 0, bbox: [0, 0, 100, 100], safe_box: [5, 5, 95, 95], translated: "Fallback OK", original: "テスト" }],
            });
          },
        };
      }
      if (url.endsWith("/health")) {
        return { ok: true, status: 200, async text() { return JSON.stringify({ ready: true }); } };
      }
      return { ok: false, status: 404, async text() { return "{}"; } };
    },
  });
  const p404 = sb404.connectPort("mlt-translate-stream");
  const fallbackEvents = [];
  await new Promise((resolve) => {
    p404.clientPort.onMessage.addListener((evt) => {
      fallbackEvents.push(evt);
      if (evt.type === "done") resolve();
    });
    p404.clientPort.postMessage({ type: "START", imageBase64: "AAAA", requestId: "req-404" });
  });
  assert.deepEqual(fallbackEvents.map((e) => e.type), ["meta", "bubble", "done"]);
  assert.equal(fallbackEvents[1].translated, "Fallback OK");
});

test("6. Lazy-loaded placeholder img swapping src + load event triggers translation and shows/clears on-page loading badge", async () => {
  const { doc, win } = createMinimalDom();
  win.innerWidth = 1280;
  win.innerHeight = 900;

  // Placeholder <img> starts complete=true with 1x1 dimensions (common lazy-load pattern)
  const lazyImg = doc.createElement("img");
  lazyImg.src = "https://cdn.example.org/placeholder.gif";
  lazyImg.width = 1;
  lazyImg.height = 1;
  lazyImg.naturalWidth = 1;
  lazyImg.naturalHeight = 1;
  lazyImg.complete = true;
  lazyImg.getBoundingClientRect = () => ({
    left: 100,
    top: 20,
    width: lazyImg.width,
    height: lazyImg.height,
    right: 100 + lazyImg.width,
    bottom: 20 + lazyImg.height,
  });
  const loadHandlers = [];
  lazyImg.addEventListener = (type, fn) => {
    if (type === "load") loadHandlers.push(fn);
  };
  doc.body.appendChild(lazyImg);

  let observedIoOpts = null;
  class FakeIO {
    constructor(_cb, opts) {
      observedIoOpts = opts;
    }
    observe() {}
    unobserve() {}
    disconnect() {}
  }

  let badgeSeenWhileTranslating = "";
  let badgeSeenAfterBubble = "";
  const startedUrls = [];
  let finishStream = null;

  const controller = content.createPageController({
    document: doc,
    window: win,
    hostname: "mangadex.org",
    storage: {
      async get() {
        return { enabledDomains: { "mangadex.org": true }, langMode: "ja", glossary: {} };
      },
    },
    sendMessage: async () => ({ ok: true }),
    connectPort: () => {
      const listeners = [];
      return {
        onMessage: { addListener(fn) { listeners.push(fn); } },
        onDisconnect: { addListener() {} },
        disconnect() {},
        postMessage(msg) {
          if (msg.type !== "START") return;
          startedUrls.push(msg.imageUrl);
          const findBadges = () =>
            doc.body.children.filter((c) => c.className === "mlt-page-loading");
          const badges = findBadges();
          badgeSeenWhileTranslating = badges.length > 0 ? badges[0].children[1].textContent : "";
          finishStream = () => {
            for (const fn of listeners) {
              fn({ type: "meta", lang: "ja", width: 800, height: 15000, bubbles: [{ id: 0, bbox: [0, 0, 100, 100] }] });
              fn({ type: "bubble", id: 0, translated: "Hello!", final: true });
            }
            const badgesMid = findBadges();
            badgeSeenAfterBubble = badgesMid.length > 0 ? badgesMid[0].children[1].textContent : "";
            for (const fn of listeners) {
              fn({
                type: "done",
                response: {
                  lang: "ja",
                  width: 800,
                  height: 15000,
                  bubbles: [{ id: 0, bbox: [0, 0, 100, 100], translated: "Hello!" }],
                },
              });
            }
          };
        },
      };
    },
    overlayApi: overlay,
    MutationObserver: null,
    IntersectionObserver: FakeIO,
  });

  await controller.init();
  assert.equal(observedIoOpts.threshold, 0);
  assert.equal(startedUrls.length, 0);

  // Lazy-loader swaps src onto placeholder -> complete becomes false while downloading
  lazyImg.src = "https://cdn.example.org/long-strip-page1.jpg";
  lazyImg.complete = false;
  controller.handleSourceMutation(lazyImg);
  assert.equal(startedUrls.length, 0);

  // Real tall webtoon image finishes loading -> fires load event
  lazyImg.complete = true;
  lazyImg.width = 800;
  lazyImg.height = 15000;
  lazyImg.naturalWidth = 800;
  lazyImg.naturalHeight = 15000;
  for (const fn of loadHandlers) fn();

  assert.equal(startedUrls.length, 1);
  assert.equal(startedUrls[0], "https://cdn.example.org/long-strip-page1.jpg");
  assert.equal(badgeSeenWhileTranslating, "Translating... 5%");

  finishStream();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(badgeSeenAfterBubble, "Translating 1/1 (99%)");
  assert.equal(doc.body.children.filter((c) => c.className === "mlt-page-loading").length, 0);
});

test("7. Failed image in preload records failure once and advances to next page instead of spinning", async () => {
  const { doc, win } = createMinimalDom();
  const badImg = doc.createElement("img");
  badImg.src = "https://cdn.example.org/bad.jpg";
  doc.body.appendChild(badImg);

  const goodImg = doc.createElement("img");
  goodImg.src = "https://cdn.example.org/good.jpg";
  doc.body.appendChild(goodImg);

  const calls = [];
  const controller = content.createPageController({
    document: doc,
    window: win,
    hostname: "mangadex.org",
    storage: {
      async get() {
        return {
          enabledDomains: { "mangadex.org": true },
          langMode: "ja",
          glossary: {},
          preloadWholeChapter: true,
        };
      },
    },
    sendMessage: async () => ({ ok: true }),
    connectPort: () => {
      const listeners = [];
      return {
        onMessage: { addListener(fn) { listeners.push(fn); } },
        onDisconnect: { addListener() {} },
        disconnect() {},
        postMessage(msg) {
          if (msg.type !== "START") return;
          const file = msg.imageUrl.split("/").pop();
          calls.push(file);
          setTimeout(() => {
            if (file === "bad.jpg") {
              for (const fn of listeners) fn({ type: "error", detail: "HTTP 413 Image too large" });
            } else {
              for (const fn of listeners) {
                fn({ type: "meta", lang: "ja", width: 800, height: 1200, bubbles: [] });
                fn({ type: "done", response: { lang: "ja", width: 800, height: 1200, bubbles: [] } });
              }
            }
          }, 2);
        },
      };
    },
    overlayApi: overlay,
    MutationObserver: null,
    IntersectionObserver: null,
  });

  await controller.init();
  await new Promise((r) => setTimeout(r, 50));

  assert.equal(calls.filter((c) => c === "bad.jpg").length, 1);
  assert.equal(calls.filter((c) => c === "good.jpg").length, 1);
});

test("8. deriveSeriesId normalizes common manga/webtoon chapter URLs and falls back safely", () => {
  assert.equal(
    content.deriveSeriesId("example.com", "/manga/blue-box/chapter-12/3"),
    "example.com/manga/blue-box"
  );
  assert.equal(
    content.deriveSeriesId("example.com", "/title/12345/ch-9"),
    "example.com/title/12345"
  );
  assert.equal(
    content.deriveSeriesId("www.webtoons.com", "/en/romance/blue-box/episode-12/viewer"),
    "www.webtoons.com/en/romance/blue-box"
  );
  assert.equal(
    content.deriveSeriesId("asura.gg", "/series/solo-leveling/chapter/108/page/4"),
    "asura.gg/series/solo-leveling"
  );
  assert.equal(
    content.deriveSeriesId("example.com", "/manga/blue-box/vol-2-ch-14"),
    "example.com/manga/blue-box"
  );
  assert.equal(
    content.deriveSeriesId("example.com", "/manga/blue-box"),
    "example.com/manga/blue-box"
  );
  assert.equal(
    content.deriveSeriesId("mangadex.org", "/chapter/abc-123"),
    "mangadex.org/chapter/abc-123"
  );
});

test("9. content controller forwards seriesId & includeFloating, resolves per-series glossary, and retranslates on includeFloating toggle", async () => {
  const { doc, win } = createMinimalDom("https://example.com/manga/blue-box/chapter-12/3");
  win.innerWidth = 1280;
  win.innerHeight = 900;
  const img = doc.createElement("img");
  img.src = "https://cdn.example.org/page1.jpg";
  doc.body.appendChild(img);

  const startPayloads = [];
  const fallbackPayloads = [];
  let usePort = true;

  const controller = content.createPageController({
    document: doc,
    window: win,
    hostname: "example.com",
    storage: {
      async get() {
        return {
          enabledDomains: { "example.com": true },
          langMode: "ja",
          glossary: { "Global": "Fallback" },
          glossariesBySeries: {
            "example.com/manga/blue-box": { "大喜": "Taiki" },
          },
        };
      },
    },
    sendMessage: async (msg) => {
      if (msg.type === "TRANSLATE_IMAGE") {
        fallbackPayloads.push(msg);
        return { ok: true, data: { lang: "ja", width: 800, height: 1200, bubbles: [] } };
      }
      return { ok: true };
    },
    connectPort: () => {
      if (!usePort) return null;
      const listeners = [];
      return {
        onMessage: { addListener(fn) { listeners.push(fn); } },
        onDisconnect: { addListener() {} },
        disconnect() {},
        postMessage(msg) {
          if (msg.type !== "START") return;
          startPayloads.push(msg);
          setTimeout(() => {
            for (const fn of listeners) {
              fn({ type: "meta", lang: "ja", width: 800, height: 1200, bubbles: [] });
              fn({ type: "done", response: { lang: "ja", width: 800, height: 1200, bubbles: [] } });
            }
          }, 2);
        },
      };
    },
    overlayApi: overlay,
    MutationObserver: null,
    IntersectionObserver: null,
  });

  await controller.init();
  await new Promise((r) => setTimeout(r, 25));

  assert.equal(startPayloads.length, 1);
  assert.equal(startPayloads[0].seriesId, "example.com/manga/blue-box");
  assert.equal(startPayloads[0].includeFloating, false);
  assert.deepEqual(startPayloads[0].glossary, { "大喜": "Taiki" });

  // Toggle includeFloating to true -> cache key misses and triggers fresh retranslation
  usePort = false;
  controller.handleStorageChanges({
    includeFloating: { oldValue: false, newValue: true },
  });
  await new Promise((r) => setTimeout(r, 25));

  assert.equal(fallbackPayloads.length, 1);
  assert.equal(fallbackPayloads[0].seriesId, "example.com/manga/blue-box");
  assert.equal(fallbackPayloads[0].includeFloating, true);
  assert.deepEqual(fallbackPayloads[0].glossary, { "大喜": "Taiki" });
});

test("10. background forwards include_floating & series_id, preserves region_type in 404 fallback, and routes LOOKUP_GLOSSARY", async () => {
  const seenRequests = [];
  const sb = loadBackgroundSandbox({
    fetchImpl: async (url, opts = {}) => {
      const body = opts.body ? JSON.parse(opts.body) : null;
      seenRequests.push({ url, method: opts.method || "GET", body });

      if (url.endsWith("/translate/stream")) {
        if (body?.request_id === "req-404-floating") {
          return { ok: false, status: 404, async text() { return "Not Found"; } };
        }
        return {
          ok: true,
          status: 200,
          async text() {
            return JSON.stringify({ type: "done", response: { lang: "ja", width: 800, height: 1200, bubbles: [] } }) + "\n";
          },
        };
      }
      if (url.endsWith("/translate")) {
        return {
          ok: true,
          status: 200,
          async text() {
            return JSON.stringify({
              lang: "ja",
              width: 800,
              height: 1200,
              bubbles: [
                {
                  id: 0,
                  bbox: [10, 10, 90, 60],
                  safe_box: [12, 12, 88, 58],
                  translated: "*THUMP*",
                  original: "ドン",
                  region_type: "floating",
                },
              ],
            });
          },
        };
      }
      if (url.endsWith("/glossary/lookup")) {
        if (body?.query === "bad") {
          return { ok: false, status: 400, async text() { return JSON.stringify({ detail: "Unsupported host" }); } };
        }
        return {
          ok: true,
          status: 200,
          async text() {
            return JSON.stringify({
              title: "Blue Box",
              source: "anilist",
              url: "https://anilist.co/manga/132182",
              entries: { "猪股大喜": "Taiki Inomata" },
              count: 1,
              warnings: [],
            });
          },
        };
      }
      if (url.includes("/glossary") || url.endsWith("/memory/clear")) {
        return { ok: true, status: 200, async text() { return JSON.stringify({ ok: true }); } };
      }
      if (url.endsWith("/health")) {
        return { ok: true, status: 200, async text() { return JSON.stringify({ ready: true }); } };
      }
      return { ok: false, status: 404, async text() { return "{}"; } };
    },
  });

  // 1) /translate/stream receives include_floating=false and series_id
  const streamPair = sb.connectPort("mlt-translate-stream");
  await new Promise((resolve) => {
    streamPair.clientPort.onMessage.addListener((evt) => {
      if (evt.type === "done") resolve();
    });
    streamPair.clientPort.postMessage({
      type: "START",
      imageBase64: "AAAA",
      lang: "ja",
      chapterId: "example.com/manga/blue-box/chapter-12",
      seriesId: "example.com/manga/blue-box",
      includeFloating: false,
      requestId: "req-stream-ctx",
    });
  });
  const streamCall = seenRequests.find((r) => r.url.endsWith("/translate/stream") && r.body?.request_id === "req-stream-ctx");
  assert.equal(streamCall.body.include_floating, false);
  assert.equal(streamCall.body.series_id, "example.com/manga/blue-box");

  // 2) HTTP 404 fallback forwards include_floating & series_id and preserves region_type on meta & bubble
  const fallbackPair = sb.connectPort("mlt-translate-stream");
  const fallbackEvents = [];
  await new Promise((resolve) => {
    fallbackPair.clientPort.onMessage.addListener((evt) => {
      fallbackEvents.push(evt);
      if (evt.type === "done") resolve();
    });
    fallbackPair.clientPort.postMessage({
      type: "START",
      imageBase64: "AAAA",
      chapterId: "example.com/manga/blue-box/chapter-12",
      seriesId: "example.com/manga/blue-box",
      includeFloating: true,
      requestId: "req-404-floating",
    });
  });
  const fallbackPost = seenRequests.find((r) => r.url.endsWith("/translate") && r.body?.request_id === "req-404-floating");
  assert.equal(fallbackPost.body.include_floating, true);
  assert.equal(fallbackPost.body.series_id, "example.com/manga/blue-box");
  assert.equal(fallbackEvents[0].type, "meta");
  assert.equal(fallbackEvents[0].bubbles[0].region_type, "floating");
  assert.equal(fallbackEvents[1].type, "bubble");
  assert.equal(fallbackEvents[1].region_type, "floating");

  // 3) LOOKUP_GLOSSARY, GET_GLOSSARY, SET_GLOSSARY, CLEAR_MEMORY
  const lookupOk = await sb.sendMessage({ type: "LOOKUP_GLOSSARY", query: "Blue Box" });
  assert.equal(lookupOk.ok, true);
  assert.equal(lookupOk.data.title, "Blue Box");
  assert.deepEqual(lookupOk.data.entries, { "猪股大喜": "Taiki Inomata" });
  const lookupReq = seenRequests.find((r) => r.url.endsWith("/glossary/lookup"));
  assert.deepEqual(lookupReq.body, { query: "Blue Box", source: "auto" });

  const lookupErr = await sb.sendMessage({ type: "LOOKUP_GLOSSARY", query: "bad", source: "fandom" });
  assert.equal(lookupErr.ok, false);
  assert.match(lookupErr.error, /Unsupported host/);

  await sb.sendMessage({
    type: "SET_GLOSSARY",
    chapterId: "example.com/manga/blue-box/chapter-12",
    seriesId: "example.com/manga/blue-box",
    entries: { "猪股大喜": "Taiki Inomata" },
  });
  const setReq = seenRequests.find((r) => r.url.endsWith("/glossary") && r.method === "POST");
  assert.equal(setReq.body.series_id, "example.com/manga/blue-box");

  await sb.sendMessage({
    type: "GET_GLOSSARY",
    chapterId: "example.com/manga/blue-box/chapter-12",
    seriesId: "example.com/manga/blue-box",
  });
  const getReq = seenRequests.find((r) => r.url.includes("/glossary?") && r.method === "GET");
  assert.match(getReq.url, /series_id=example\.com%2Fmanga%2Fblue-box/);

  await sb.sendMessage({
    type: "CLEAR_MEMORY",
    chapterId: "example.com/manga/blue-box/chapter-12",
    seriesId: "example.com/manga/blue-box",
  });
  const clearReq = seenRequests.find((r) => r.url.endsWith("/memory/clear"));
  assert.equal(clearReq.body.series_id, "example.com/manga/blue-box");
});

test("11. content controller isolates per-series glossaries without leaking Series A flat glossary or retranslating Series B", async () => {
  const { doc, win } = createMinimalDom("https://example.com/manga/series-b/chapter-1");
  win.innerWidth = 1280;
  win.innerHeight = 900;
  const img = doc.createElement("img");
  img.src = "https://cdn.example.org/series-b-p1.jpg";
  doc.body.appendChild(img);

  const startPayloads = [];
  const controller = content.createPageController({
    document: doc,
    window: win,
    hostname: "example.com",
    storage: {
      async get() {
        return {
          enabledDomains: { "example.com": true },
          langMode: "ja",
          includeFloating: true,
          // popup.js writes both glossariesBySeries[seriesA] and legacy flat glossary
          glossary: { "SeriesA": "Alpha" },
          glossariesBySeries: {
            "example.com/manga/series-a": { "SeriesA": "Alpha" },
          },
        };
      },
    },
    sendMessage: async () => ({ ok: true }),
    connectPort: () => {
      const listeners = [];
      return {
        onMessage: { addListener(fn) { listeners.push(fn); } },
        onDisconnect: { addListener() {} },
        disconnect() {},
        postMessage(msg) {
          if (msg.type !== "START") return;
          startPayloads.push(msg);
          setTimeout(() => {
            for (const fn of listeners) {
              fn({ type: "meta", lang: "ja", width: 800, height: 1200, bubbles: [] });
              fn({ type: "done", response: { lang: "ja", width: 800, height: 1200, bubbles: [] } });
            }
          }, 2);
        },
      };
    },
    overlayApi: overlay,
    MutationObserver: null,
    IntersectionObserver: null,
  });

  await controller.init();
  await new Promise((r) => setTimeout(r, 25));

  assert.equal(startPayloads.length, 1);
  assert.equal(startPayloads[0].seriesId, "example.com/manga/series-b");
  assert.deepEqual(startPayloads[0].glossary, {});

  // Editing Series A in another tab updates glossariesBySeries + flat glossary -> Series B must NOT retranslate
  controller.handleStorageChanges({
    glossariesBySeries: {
      oldValue: { "example.com/manga/series-a": { "SeriesA": "Alpha" } },
      newValue: { "example.com/manga/series-a": { "SeriesA": "Alpha", "Extra": "Beta" } },
    },
    glossary: {
      oldValue: { "SeriesA": "Alpha" },
      newValue: { "SeriesA": "Alpha", "Extra": "Beta" },
    },
  });
  await new Promise((r) => setTimeout(r, 25));
  assert.equal(startPayloads.length, 1);

  // Updating Series B itself DOES trigger retranslation with Series B's glossary
  controller.handleStorageChanges({
    glossariesBySeries: {
      oldValue: { "example.com/manga/series-a": { "SeriesA": "Alpha", "Extra": "Beta" } },
      newValue: {
        "example.com/manga/series-a": { "SeriesA": "Alpha", "Extra": "Beta" },
        "example.com/manga/series-b": { "SeriesB": "Gamma" },
      },
    },
    glossary: {
      oldValue: { "SeriesA": "Alpha", "Extra": "Beta" },
      newValue: { "SeriesB": "Gamma" },
    },
  });
  await new Promise((r) => setTimeout(r, 25));
  assert.equal(startPayloads.length, 2);
  assert.deepEqual(startPayloads[1].glossary, { "SeriesB": "Gamma" });
});

test("12. MAX_LOOKAHEAD is 1, preloadWholeChapter defaults to false, and offscreen/stop cancels requests", async () => {
  assert.equal(content.MAX_LOOKAHEAD, 1);
  assert.equal(content.DEFAULT_PRELOAD_WHOLE_CHAPTER, false);

  const { doc, win } = createMinimalDom();
  const pages = [];
  for (let i = 0; i <= 4; i += 1) {
    const img = doc.createElement("img");
    img.src = `https://cdn.example.org/page-${i}.jpg`;
    img.width = 800;
    img.height = 1800;
    img.naturalWidth = 800;
    img.naturalHeight = 1800;
    doc.body.appendChild(img);
    pages.push(img);
  }

  const started = [];
  const disconnectedIds = [];
  const cancelledIds = [];
  let holdP1 = null;

  const controller = content.createPageController({
    document: doc,
    window: win,
    hostname: "mangadex.org",
    storage: {
      async get() {
        return { enabledDomains: { "mangadex.org": true }, langMode: "ja", glossary: {} };
      },
    },
    sendMessage: async (msg) => {
      if (msg.type === "CANCEL_TRANSLATE") {
        cancelledIds.push(msg.requestId);
      }
      return { ok: true };
    },
    connectPort: () => {
      const listeners = [];
      let reqId = null;
      return {
        onMessage: { addListener(fn) { listeners.push(fn); } },
        onDisconnect: { addListener() {} },
        disconnect() {
          if (reqId) disconnectedIds.push(reqId);
        },
        postMessage(msg) {
          if (msg.type !== "START") return;
          reqId = msg.requestId;
          const file = msg.imageUrl.split("/").pop();
          started.push({ file, priority: msg.priority, requestId: reqId });
          if (file === "page-1.jpg") {
            holdP1 = () => {
              for (const fn of listeners) {
                fn({ type: "done", response: { lang: "ja", width: 800, height: 1200, bubbles: [] } });
              }
            };
            return;
          }
          setTimeout(() => {
            for (const fn of listeners) {
              fn({ type: "meta", lang: "ja", width: 800, height: 1200, bubbles: [] });
              fn({ type: "done", response: { lang: "ja", width: 800, height: 1200, bubbles: [] } });
            }
          }, 2);
        },
      };
    },
    overlayApi: overlay,
    MutationObserver: null,
    IntersectionObserver: null,
  });

  await controller.init();
  controller.setVisibility(pages[0], true);
  void controller.refreshVisibleAndLookahead();
  await new Promise((r) => setTimeout(r, 40));

  // Only visible page-0 (priority 0) and 1 adjacent lookahead page-1 (priority 1) are translated
  assert.deepEqual(
    started.map((s) => ({ file: s.file, priority: s.priority })),
    [
      { file: "page-0.jpg", priority: 0 },
      { file: "page-1.jpg", priority: 1 },
    ]
  );

  // Scrolling far ahead to page-3 cancels in-flight lookahead page-1
  const p1ReqId = started[1].requestId;
  controller.setVisibility(pages[0], false);
  controller.setVisibility(pages[3], true);
  const refreshPromise = controller.refreshVisibleAndLookahead();
  await new Promise((r) => setTimeout(r, 20));
  await refreshPromise;

  assert.ok(disconnectedIds.includes(p1ReqId));
  assert.ok(cancelledIds.includes(p1ReqId));
  assert.deepEqual(
    started.map((s) => s.file),
    ["page-0.jpg", "page-1.jpg", "page-3.jpg", "page-4.jpg"]
  );
  if (holdP1) holdP1();

  // Disabling (Stop) cancels all remaining active requests
  controller.disable();
  assert.equal(controller.isEnabled(), false);
});

test("13. Storage toggle of preloadWholeChapter from true to false cancels offscreen preload", async () => {
  const { doc, win } = createMinimalDom();
  const pages = [];
  for (let i = 0; i <= 3; i += 1) {
    const img = doc.createElement("img");
    img.src = `https://cdn.example.org/p-${i}.jpg`;
    doc.body.appendChild(img);
    pages.push(img);
  }

  const started = [];
  const cancelledIds = [];

  const controller = content.createPageController({
    document: doc,
    window: win,
    hostname: "mangadex.org",
    storage: {
      async get() {
        return {
          enabledDomains: { "mangadex.org": true },
          langMode: "ja",
          glossary: {},
          preloadWholeChapter: true,
        };
      },
    },
    sendMessage: async (msg) => {
      if (msg.type === "CANCEL_TRANSLATE") cancelledIds.push(msg.requestId);
      return { ok: true };
    },
    connectPort: () => {
      const listeners = [];
      let reqId = null;
      return {
        onMessage: { addListener(fn) { listeners.push(fn); } },
        onDisconnect: { addListener() {} },
        disconnect() {},
        postMessage(msg) {
          if (msg.type !== "START") return;
          reqId = msg.requestId;
          const file = msg.imageUrl.split("/").pop();
          started.push({ file, requestId: reqId });
          if (file === "p-3.jpg") {
            return; // hold p-3 in flight
          }
          setTimeout(() => {
            for (const fn of listeners) {
              fn({ type: "done", response: { lang: "ja", width: 800, height: 1200, bubbles: [] } });
            }
          }, 2);
        },
      };
    },
    overlayApi: overlay,
    MutationObserver: null,
    IntersectionObserver: null,
  });

  await controller.init();
  controller.setVisibility(pages[0], true);
  void controller.refreshVisibleAndLookahead();
  for (let i = 0; i < 50 && !started.some((s) => s.file === "p-3.jpg"); i += 1) {
    await new Promise((r) => setTimeout(r, 10));
  }

  assert.ok(started.some((s) => s.file === "p-3.jpg"));
  const p3ReqId = started.find((s) => s.file === "p-3.jpg").requestId;

  // Turn off preloadWholeChapter via storage change -> offscreen p-3 is cancelled
  controller.handleStorageChanges({
    preloadWholeChapter: { oldValue: true, newValue: false },
  });
  assert.ok(cancelledIds.includes(p3ReqId));
  controller.disable();
});

test("14. popup GPU guard & temperature rendering handles absent, ok, throttled, and paused states", () => {
  assert.equal(popup.DEFAULT_PRELOAD_WHOLE_CHAPTER, false);
  assert.equal(popup.DEFAULT_INCLUDE_FLOATING, false);

  const popupHtml = fs.readFileSync(path.join(EXT_DIR, "popup.html"), "utf8");
  assert.match(popupHtml, /id="gpuGuardNotice"/);
  assert.match(popupHtml, /id="preloadToggle"/);
  assert.equal(/id="preloadToggle"[^>]*checked/.test(popupHtml), false);
  assert.match(popupHtml, /id="floatingToggle"/);
  assert.equal(/id="floatingToggle"[^>]*checked/.test(popupHtml), false);

  const makeDom = () => ({
    statusDot: { className: "" },
    statusText: { textContent: "" },
    statusVram: { textContent: "" },
    gpuGuardNotice: { hidden: true, textContent: "", title: "", className: "gpu-guard-notice" },
  });

  // 1) Backward-compatible when gpu_guard is absent
  const domAbsent = makeDom();
  popup.applyHealthUI(
    { ready: true, gpu_name: "RTX 3070", vram_used_mb: 3200, vram_total_mb: 8192 },
    domAbsent
  );
  assert.equal(domAbsent.statusDot.className, "status-dot ready");
  assert.equal(domAbsent.statusText.textContent, "Ready — RTX 3070");
  assert.equal(domAbsent.statusVram.textContent, "3200/8192 MB");
  assert.equal(domAbsent.gpuGuardNotice.hidden, true);

  // 2) gpu_guard ok with temperature
  const domOk = makeDom();
  popup.applyHealthUI(
    {
      ready: true,
      gpu_name: "RTX 3070",
      vram_used_mb: 4800,
      vram_total_mb: 8192,
      gpu_guard: { state: "ok", temp_c: 64, vram_used_mb: 4800, vram_total_mb: 8192, vram_free_mb: 3392, message: "" },
    },
    domOk
  );
  assert.equal(domOk.statusDot.className, "status-dot ready");
  assert.equal(domOk.statusVram.textContent, "4800/8192 MB · 64°C");
  assert.equal(domOk.gpuGuardNotice.hidden, true);

  // 3) gpu_guard throttled
  const domThrottled = makeDom();
  popup.applyHealthUI(
    {
      ready: true,
      gpu_name: "RTX 3070",
      vram_used_mb: 6100,
      vram_total_mb: 8192,
      gpu_guard: { state: "throttled", temp_c: 79, message: "Cooling between chunks" },
    },
    domThrottled
  );
  assert.equal(domThrottled.statusDot.className, "status-dot ready");
  assert.equal(domThrottled.statusVram.textContent, "6100/8192 MB · 79°C");
  assert.equal(domThrottled.gpuGuardNotice.hidden, false);
  assert.equal(domThrottled.gpuGuardNotice.textContent, "Cooling GPU (79°C)...");
  assert.equal(domThrottled.gpuGuardNotice.className, "gpu-guard-notice");

  // 4) gpu_guard paused
  const domPaused = makeDom();
  popup.applyHealthUI(
    {
      ready: true,
      gpu_name: "RTX 3070",
      vram_used_mb: 6200,
      vram_total_mb: 8192,
      gpu_guard: { state: "paused", temp_c: 85, message: "GPU thermal pause" },
    },
    domPaused
  );
  assert.equal(domPaused.statusDot.className, "status-dot loading");
  assert.equal(domPaused.statusVram.textContent, "6200/8192 MB · 85°C");
  assert.equal(domPaused.gpuGuardNotice.hidden, false);
  assert.equal(domPaused.gpuGuardNotice.textContent, "Paused: GPU hot (85°C)");
  assert.equal(domPaused.gpuGuardNotice.className, "gpu-guard-notice paused");

  // 5) Loading state without gpu_guard does not throw
  const domLoading = makeDom();
  domLoading.loadingProgressBar = { hidden: true };
  domLoading.loadingProgressFill = { style: { width: "0%" } };
  popup.applyHealthUI(
    {
      ready: false,
      loading_stage: "starting_llm",
      loading_detail: "Starting local Shisa LLM...",
    },
    domLoading
  );
  assert.equal(domLoading.statusDot.className, "status-dot loading");
  assert.equal(domLoading.statusText.textContent, "Loading LLM... 25%");
  assert.equal(domLoading.statusText.title, "Starting local Shisa LLM...");
  assert.equal(domLoading.loadingProgressBar.hidden, false);
  assert.equal(domLoading.loadingProgressFill.style.width, "25%");
  assert.equal(domLoading.statusVram.textContent, "");
  assert.equal(domLoading.gpuGuardNotice.hidden, true);
});

test("15. stream OCR status events update per-image loading badge before meta arrives", async () => {
  assert.equal(content.DEFAULT_INCLUDE_FLOATING, false);

  const { doc, win } = createMinimalDom("https://mangadex.org/chapter/99");
  win.innerWidth = 1280;
  win.innerHeight = 900;
  const img = doc.createElement("img");
  img.src = "https://cdn.example.org/ocr-progress.jpg";
  doc.body.appendChild(img);

  const badgeLabels = [];
  const getBadgeText = () => {
    const badges = doc.body.children.filter((c) => c.className === "mlt-page-loading");
    return badges.length > 0 ? badges[0].children[1].textContent : "";
  };

  let emitEvents = null;
  const controller = content.createPageController({
    document: doc,
    window: win,
    hostname: "mangadex.org",
    storage: {
      async get() {
        return { enabledDomains: { "mangadex.org": true }, langMode: "ja", glossary: {} };
      },
    },
    sendMessage: async () => ({ ok: true }),
    connectPort: () => {
      const listeners = [];
      return {
        onMessage: { addListener(fn) { listeners.push(fn); } },
        onDisconnect: { addListener() {} },
        disconnect() {},
        postMessage(msg) {
          if (msg.type !== "START") return;
          badgeLabels.push(getBadgeText());
          emitEvents = () => {
            for (const fn of listeners) fn({ type: "status", stage: "ocr", done: 0, total: 40 });
            badgeLabels.push(getBadgeText());
            for (const fn of listeners) fn({ type: "status", stage: "ocr", done: 8, total: 40 });
            badgeLabels.push(getBadgeText());
            for (const fn of listeners) {
              fn({ type: "meta", lang: "ja", width: 800, height: 1200, bubbles: [{ id: 0, bbox: [0, 0, 100, 100] }] });
            }
            badgeLabels.push(getBadgeText());
            for (const fn of listeners) fn({ type: "bubble", id: 0, translated: "Hello!", final: true });
            badgeLabels.push(getBadgeText());
            for (const fn of listeners) {
              fn({
                type: "done",
                response: {
                  lang: "ja",
                  width: 800,
                  height: 1200,
                  bubbles: [{ id: 0, bbox: [0, 0, 100, 100], translated: "Hello!" }],
                },
              });
            }
          };
        },
      };
    },
    overlayApi: overlay,
    MutationObserver: null,
    IntersectionObserver: null,
  });

  await controller.init();
  assert.equal(typeof emitEvents, "function");
  emitEvents();
  await new Promise((r) => setTimeout(r, 10));

  assert.deepEqual(badgeLabels, [
    "Translating... 5%",
    "Reading text (40)... 15%",
    "Reading text 8/40 (22%)",
    "Translating 0/1 (50%)",
    "Translating 1/1 (99%)",
  ]);
  assert.equal(getBadgeText(), "");
});

test("16. popup hybrid engineModeSelect & geminiKeyStatus render from /health while preserving GPU telemetry", () => {
  const popupHtml = fs.readFileSync(path.join(EXT_DIR, "popup.html"), "utf8");
  assert.match(popupHtml, /id="engineModeSelect"/);
  assert.match(popupHtml, /<option value="hybrid">Hybrid \(Gemini Vision \+ Local\)<\/option>/);
  assert.match(popupHtml, /<option value="local">Local Only \(Shisa JP \/ EXAONE KR\)<\/option>/);
  assert.match(popupHtml, /<option value="gemini">Gemini Vision Only<\/option>/);
  assert.match(popupHtml, /id="geminiKeyInput"[^>]*type="password"/);
  assert.match(popupHtml, /id="geminiKeyInput"[^>]*autocomplete="off"/);
  assert.match(popupHtml, /id="saveGeminiKeyBtn"/);
  assert.match(popupHtml, /id="clearGeminiKeyBtn"/);
  assert.match(popupHtml, /id="geminiKeyStatus"/);

  const popupJs = fs.readFileSync(path.join(EXT_DIR, "popup.js"), "utf8");
  assert.equal(/storage\.local\.set\([^)]*gemini/i.test(popupJs), false);

  const makeDom = () => ({
    statusDot: { className: "" },
    statusText: { textContent: "" },
    statusVram: { textContent: "" },
    gpuGuardNotice: { hidden: true, textContent: "", title: "", className: "gpu-guard-notice" },
    engineModeSelect: { value: "hybrid" },
    geminiKeyStatus: { textContent: "", className: "key-status" },
  });

  // 1) Hybrid mode with Gemini configured and lazy local LLM
  const domHybrid = makeDom();
  popup.applyHealthUI(
    {
      ready: true,
      gpu_name: "RTX 3070",
      vram_used_mb: 1200,
      vram_total_mb: 8192,
      translation_mode: "hybrid",
      gemini_configured: true,
      gemini_key_hint: "TEST...1234",
      llm_ready: false,
      active_local_model: "",
      gpu_guard: { state: "ok", temp_c: 52 },
    },
    domHybrid
  );
  assert.equal(domHybrid.statusDot.className, "status-dot ready");
  assert.equal(domHybrid.statusText.textContent, "Hybrid · Gemini + Shisa/EXAONE");
  assert.equal(domHybrid.statusVram.textContent, "1200/8192 MB · 52°C");
  assert.equal(domHybrid.engineModeSelect.value, "hybrid");
  assert.equal(domHybrid.geminiKeyStatus.textContent, "Saved (TEST...1234)");
  assert.equal(domHybrid.geminiKeyStatus.className, "key-status configured");

  // 2) Local mode with EXAONE KR active and thermal throttle preserved
  const domLocalKo = makeDom();
  popup.applyHealthUI(
    {
      ready: true,
      gpu_name: "RTX 3070",
      vram_used_mb: 5800,
      vram_total_mb: 8192,
      translation_mode: "local",
      gemini_configured: false,
      gemini_key_hint: "",
      llm_ready: true,
      active_local_model: "EXAONE-3.5-7.8B-Instruct-abliterated.i1-IQ4_XS.gguf",
      gpu_guard: { state: "throttled", temp_c: 79, message: "Cooling" },
    },
    domLocalKo
  );
  assert.equal(domLocalKo.statusText.textContent, "Local · EXAONE KR");
  assert.equal(domLocalKo.statusVram.textContent, "5800/8192 MB · 79°C");
  assert.equal(domLocalKo.gpuGuardNotice.hidden, false);
  assert.equal(domLocalKo.gpuGuardNotice.textContent, "Cooling GPU (79°C)...");
  assert.equal(domLocalKo.engineModeSelect.value, "local");
  assert.equal(domLocalKo.geminiKeyStatus.textContent, "Not configured");
  assert.equal(domLocalKo.geminiKeyStatus.className, "key-status");

  // 3) Gemini-only mode
  const domGemini = makeDom();
  popup.applyHealthUI(
    {
      ready: true,
      gpu_name: "RTX 3070",
      vram_used_mb: 900,
      vram_total_mb: 8192,
      translation_mode: "gemini",
      gemini_configured: true,
      gemini_key_hint: "TEST...9999",
    },
    domGemini
  );
  assert.equal(domGemini.statusText.textContent, "Gemini Vision Only");
  assert.equal(domGemini.engineModeSelect.value, "gemini");
  assert.equal(domGemini.geminiKeyStatus.textContent, "Saved (TEST...9999)");
});

test("17. background SAVE_SETTINGS proxies POST /settings without storing key and handles errors", async () => {
  const requests = [];
  const sb = loadBackgroundSandbox({
    fetchImpl: async (url, opts = {}) => {
      const body = opts.body ? JSON.parse(opts.body) : null;
      requests.push({ url, method: opts.method || "GET", body });
      if (url.endsWith("/settings")) {
        if (body?.translation_mode === "invalid") {
          return {
            ok: false,
            status: 400,
            async text() {
              return JSON.stringify({ detail: "Unsupported translation_mode" });
            },
          };
        }
        if (body?.clear_gemini_api_key) {
          return {
            ok: true,
            status: 200,
            async text() {
              return JSON.stringify({
                ok: true,
                translation_mode: body.translation_mode || "hybrid",
                gemini_configured: false,
                gemini_key_hint: "",
              });
            },
          };
        }
        return {
          ok: true,
          status: 200,
          async text() {
            return JSON.stringify({
              ok: true,
              translation_mode: body.translation_mode || "hybrid",
              gemini_configured: Boolean(body.gemini_api_key),
              gemini_key_hint: body.gemini_api_key ? "TEST...5678" : "",
            });
          },
        };
      }
      return { ok: false, status: 404, async text() { return "{}"; } };
    },
  });

  const saveRes = await sb.sendMessage({
    type: "SAVE_SETTINGS",
    translation_mode: "gemini",
    gemini_api_key: "TEST-DUMMY-API-KEY-5678",
  });
  assert.equal(saveRes.ok, true);
  assert.equal(saveRes.translation_mode, "gemini");
  assert.equal(saveRes.gemini_configured, true);
  assert.equal(saveRes.gemini_key_hint, "TEST...5678");
  assert.deepEqual(requests[0], {
    url: "http://127.0.0.1:8765/settings",
    method: "POST",
    body: {
      translation_mode: "gemini",
      gemini_api_key: "TEST-DUMMY-API-KEY-5678",
    },
  });
  assert.equal(sb.storage._data.gemini_api_key, undefined);
  assert.equal(sb.storage._data.geminiApiKey, undefined);

  const clearRes = await sb.sendMessage({
    type: "SAVE_SETTINGS",
    clear_gemini_api_key: true,
  });
  assert.equal(clearRes.ok, true);
  assert.equal(clearRes.gemini_configured, false);
  assert.equal(clearRes.gemini_key_hint, "");

  const errRes = await sb.sendMessage({
    type: "SAVE_SETTINGS",
    translation_mode: "invalid",
  });
  assert.equal(errRes.ok, false);
  assert.match(errRes.error, /Unsupported translation_mode/);
});

test("18. stream translate status updates badge for Gemini/Local and forwards translationMode to /translate/stream", async () => {
  const { doc, win } = createMinimalDom("https://mangadex.org/chapter/101");
  win.innerWidth = 1280;
  win.innerHeight = 900;
  const img = doc.createElement("img");
  img.src = "https://cdn.example.org/hybrid-page.jpg";
  doc.body.appendChild(img);

  const badgeLabels = [];
  const getBadgeText = () => {
    const badges = doc.body.children.filter((c) => c.className === "mlt-page-loading");
    return badges.length > 0 ? badges[0].children[1].textContent : "";
  };

  const seenStreamBodies = [];
  const sb = loadBackgroundSandbox({
    fetchImpl: async (url, opts = {}) => {
      if (url.includes("cdn.example.org/hybrid-page.jpg")) {
        return {
          ok: true,
          status: 200,
          async arrayBuffer() {
            return Uint8Array.from([137, 80, 78, 71]).buffer;
          },
        };
      }
      if (url.endsWith("/translate/stream")) {
        seenStreamBodies.push(JSON.parse(opts.body));
        return {
          ok: true,
          status: 200,
          async text() {
            return (
              JSON.stringify({ type: "status", stage: "translate", provider: "gemini:gemini-3.5-flash-lite" }) + "\n" +
              JSON.stringify({ type: "done", response: { lang: "ja", width: 800, height: 1200, bubbles: [] } }) + "\n"
            );
          },
        };
      }
      if (url.endsWith("/health")) {
        return { ok: true, status: 200, async text() { return JSON.stringify({ ready: true }); } };
      }
      return { ok: false, status: 404, async text() { return "{}"; } };
    },
  });

  let emitCustomEvents = null;
  let useBackgroundPort = false;
  const controller = content.createPageController({
    document: doc,
    window: win,
    hostname: "mangadex.org",
    storage: {
      async get() {
        return {
          enabledDomains: { "mangadex.org": true },
          langMode: "ja",
          translationMode: "hybrid",
          glossary: {},
        };
      },
    },
    sendMessage: async () => ({ ok: true }),
    connectPort: (name) => {
      if (useBackgroundPort) {
        return sb.connectPort(name).clientPort;
      }
      const listeners = [];
      return {
        onMessage: { addListener(fn) { listeners.push(fn); } },
        onDisconnect: { addListener() {} },
        disconnect() {},
        postMessage(msg) {
          if (msg.type !== "START") return;
          assert.equal(msg.translationMode, "hybrid");
          emitCustomEvents = () => {
            for (const fn of listeners) fn({ type: "status", stage: "translate", provider: "gemini:gemini-3.5-flash-lite" });
            badgeLabels.push(getBadgeText());
            for (const fn of listeners) fn({ type: "status", stage: "translate", provider: "local:ja" });
            badgeLabels.push(getBadgeText());
            for (const fn of listeners) {
              fn({ type: "meta", lang: "ja", width: 800, height: 1200, bubbles: [{ id: 0, bbox: [0, 0, 100, 100] }] });
            }
            badgeLabels.push(getBadgeText());
            for (const fn of listeners) fn({ type: "bubble", id: 0, translated: "Hello!", final: true });
            badgeLabels.push(getBadgeText());
            for (const fn of listeners) {
              fn({
                type: "done",
                response: {
                  lang: "ja",
                  width: 800,
                  height: 1200,
                  bubbles: [{ id: 0, bbox: [0, 0, 100, 100], translated: "Hello!" }],
                },
              });
            }
          };
        },
      };
    },
    overlayApi: overlay,
    MutationObserver: null,
    IntersectionObserver: null,
  });

  await controller.init();
  assert.equal(typeof emitCustomEvents, "function");
  emitCustomEvents();
  await new Promise((r) => setTimeout(r, 10));

  assert.deepEqual(badgeLabels, [
    "Translating (Gemini)... 50%",
    "Translating (Local)... 50%",
    "Translating 0/1 (50%)",
    "Translating 1/1 (99%)",
  ]);
  assert.equal(getBadgeText(), "");

  // Switching translationMode via storage change triggers retranslation and sends translation_mode to /translate/stream
  useBackgroundPort = true;
  controller.handleStorageChanges({
    translationMode: { oldValue: "hybrid", newValue: "local" },
  });
  await new Promise((r) => setTimeout(r, 30));

  assert.equal(seenStreamBodies.length, 1);
  assert.equal(seenStreamBodies[0].translation_mode, "local");
});

test("19. capture-phase load, handleEngineReady, and debounced scroll recover lazy-loaded / src-swapped pages", async () => {
  const { doc, win } = createMinimalDom("https://klmanga.black/chapter-1");
  win.innerWidth = 1280;
  win.innerHeight = 900;

  const docCaptureListeners = new Map();
  doc.addEventListener = (type, fn, capture) => {
    const key = `${type}:${Boolean(capture)}`;
    if (!docCaptureListeners.has(key)) docCaptureListeners.set(key, []);
    docCaptureListeners.get(key).push(fn);
  };
  doc.removeEventListener = (type, fn, capture) => {
    const key = `${type}:${Boolean(capture)}`;
    const arr = docCaptureListeners.get(key) || [];
    docCaptureListeners.set(
      key,
      arr.filter((f) => f !== fn)
    );
  };

  const startedUrls = [];
  let failOnceUrl = "https://cdn.klmanga.black/ch1-p2.jpg";

  const controller = content.createPageController({
    document: doc,
    window: win,
    hostname: "klmanga.black",
    storage: {
      async get() {
        return { enabledDomains: { "klmanga.black": true }, langMode: "ja", glossary: {} };
      },
    },
    sendMessage: async () => ({ ok: true }),
    connectPort: () => {
      const listeners = [];
      return {
        onMessage: { addListener(fn) { listeners.push(fn); } },
        onDisconnect: { addListener() {} },
        disconnect() {},
        postMessage(msg) {
          if (msg.type !== "START") return;
          startedUrls.push(msg.imageUrl);
          setTimeout(() => {
            if (msg.imageUrl === failOnceUrl) {
              failOnceUrl = "";
              for (const fn of listeners) fn({ type: "error", detail: "Temporary error" });
              return;
            }
            for (const fn of listeners) {
              fn({ type: "meta", lang: "ja", width: 800, height: 1200, bubbles: [] });
              fn({ type: "done", response: { lang: "ja", width: 800, height: 1200, bubbles: [] } });
            }
          }, 2);
        },
      };
    },
    overlayApi: overlay,
    MutationObserver: null,
    IntersectionObserver: null,
  });

  await controller.init();
  assert.equal(startedUrls.length, 0);
  assert.equal((docCaptureListeners.get("load:true") || []).length, 1);

  // (a) Dynamically injected lazy <img> finishes loading -> capture-phase load catches and translates it.
  const img1 = doc.createElement("img");
  img1.src = "https://cdn.klmanga.black/ch1-p1.jpg";
  doc.body.appendChild(img1);
  for (const fn of docCaptureListeners.get("load:true") || []) {
    fn({ target: img1 });
  }
  await new Promise((r) => setTimeout(r, 20));
  assert.deepEqual(startedUrls, ["https://cdn.klmanga.black/ch1-p1.jpg"]);

  // (b) Existing candidate swaps src while outside visibleSet -> addCandidate re-adds to visibleSet.
  controller.setVisibility(img1, false);
  img1.src = "https://cdn.klmanga.black/ch1-p1-hd.jpg";
  controller.handleSourceMutation(img1);
  await new Promise((r) => setTimeout(r, 20));
  assert.deepEqual(startedUrls, [
    "https://cdn.klmanga.black/ch1-p1.jpg",
    "https://cdn.klmanga.black/ch1-p1-hd.jpg",
  ]);

  // (c) Newly inserted page 2 initially fails, then notifyEngineReady() re-scans, clears failures, and translates.
  const img2 = doc.createElement("img");
  img2.src = "https://cdn.klmanga.black/ch1-p2.jpg";
  doc.body.appendChild(img2);
  controller.notifyEngineReady();
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(startedUrls.filter((u) => u.endsWith("ch1-p2.jpg")).length, 1);

  controller.notifyEngineReady();
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(startedUrls.filter((u) => u.endsWith("ch1-p2.jpg")).length, 2);

  // (d) Page 3 added off-observer -> debounced scroll (180ms) scans, syncs viewport, and translates.
  const img3 = doc.createElement("img");
  img3.src = "https://cdn.klmanga.black/ch1-p3.jpg";
  doc.body.appendChild(img3);
  win.dispatchEvent({ type: "scroll" });
  await new Promise((r) => setTimeout(r, 230));
  assert.ok(startedUrls.includes("https://cdn.klmanga.black/ch1-p3.jpg"));

  controller.teardown();
  assert.equal((docCaptureListeners.get("load:true") || []).length, 0);
});

test("20. same-tab canvas pixel fallback retries once with imageBase64 when imageUrl fetch fails", async () => {
  const { doc, win } = createMinimalDom("https://klmanga.black/chapter-2");
  win.innerWidth = 1280;
  win.innerHeight = 900;

  let drawCalls = 0;
  let throwTainted = false;
  const origCreateElement = doc.createElement;
  doc.createElement = (tag) => {
    const el = origCreateElement(tag);
    if (String(tag).toLowerCase() === "canvas") {
      el.getContext = (kind) => {
        if (kind !== "2d") return null;
        return {
          drawImage() {
            drawCalls += 1;
          },
        };
      };
      el.toDataURL = (mime, quality) => {
        if (throwTainted) throw new Error("SecurityError: tainted canvas");
        assert.equal(mime, "image/jpeg");
        assert.equal(quality, 0.92);
        return "data:image/jpeg;base64,RkFMTEJBQ0tfQllURVM=";
      };
    }
    return el;
  };

  const img = doc.createElement("img");
  img.src = "https://hotlink-blocked.example/page-1.jpg";
  doc.body.appendChild(img);

  const sentStarts = [];
  const controller = content.createPageController({
    document: doc,
    window: win,
    hostname: "klmanga.black",
    storage: {
      async get() {
        return { enabledDomains: { "klmanga.black": true }, langMode: "ja", glossary: {} };
      },
    },
    sendMessage: async () => ({ ok: true }),
    connectPort: () => {
      const listeners = [];
      return {
        onMessage: { addListener(fn) { listeners.push(fn); } },
        onDisconnect: { addListener() {} },
        disconnect() {},
        postMessage(msg) {
          if (msg.type !== "START") return;
          sentStarts.push({ imageUrl: msg.imageUrl, imageBase64: msg.imageBase64 });
          setTimeout(() => {
            if (msg.imageUrl) {
              for (const fn of listeners) {
                fn({ type: "error", detail: "Failed to fetch image (403)" });
              }
            } else {
              for (const fn of listeners) {
                fn({ type: "meta", lang: "ja", width: 800, height: 1200, bubbles: [] });
                fn({
                  type: "done",
                  response: {
                    lang: "ja",
                    width: 800,
                    height: 1200,
                    bubbles: [
                      {
                        id: 0,
                        bbox: [10, 10, 120, 90],
                        safe_box: [14, 14, 116, 86],
                        original: "テスト",
                        translated: "Canvas Fallback Worked!",
                      },
                    ],
                  },
                });
              }
            }
          }, 2);
        },
      };
    },
    overlayApi: overlay,
    MutationObserver: null,
    IntersectionObserver: null,
  });

  await controller.init();
  await new Promise((r) => setTimeout(r, 35));

  assert.equal(drawCalls, 1);
  assert.equal(sentStarts.length, 2);
  assert.equal(sentStarts[0].imageUrl, "https://hotlink-blocked.example/page-1.jpg");
  assert.equal(sentStarts[0].imageBase64, "");
  assert.equal(sentStarts[1].imageUrl, "");
  assert.equal(sentStarts[1].imageBase64, "RkFMTEJBQ0tfQllURVM=");

  // Tainted canvas fails cleanly without infinite retry
  throwTainted = true;
  const taintedImg = doc.createElement("img");
  taintedImg.src = "https://hotlink-blocked.example/tainted.jpg";
  doc.body.appendChild(taintedImg);
  await controller.translateElement(taintedImg, 0, true);
  assert.equal(sentStarts.length, 3);
  controller.teardown();
});

test("21. popup pre-renders cached lastHealthSnapshot with zero flicker before GET_HEALTH resolves and updates cache", async () => {
  // Unit-level verification of applyCachedHealthSnapshot
  const makeDom = () => ({
    statusDot: { className: "status-dot" },
    statusText: { textContent: "Checking local engine..." },
    statusVram: { textContent: "" },
    gpuGuardNotice: { hidden: true, textContent: "", title: "", className: "gpu-guard-notice" },
    engineModeSelect: { value: "hybrid" },
    geminiKeyStatus: { textContent: "", className: "key-status" },
  });

  const now = 1_700_000_000_000;
  const domFresh = makeDom();
  const appliedFresh = popup.applyCachedHealthSnapshot(
    {
      savedAt: now - 5000,
      data: {
        ready: true,
        translation_mode: "hybrid",
        gemini_configured: true,
        gemini_key_hint: "TEST...1234",
        vram_used_mb: 1400,
        vram_total_mb: 8192,
        gpu_guard: { state: "ok", temp_c: 50 },
      },
    },
    now,
    domFresh
  );
  assert.equal(appliedFresh, true);
  assert.equal(domFresh.statusDot.className, "status-dot ready");
  assert.equal(domFresh.statusText.textContent, "Hybrid · Gemini + Shisa/EXAONE");
  assert.equal(domFresh.statusVram.textContent, "1400/8192 MB · 50°C");

  // Stale (>= 60s) snapshot is ignored
  const domStale = makeDom();
  const appliedStale = popup.applyCachedHealthSnapshot(
    { savedAt: now - 65000, data: { ready: true, translation_mode: "hybrid" } },
    now,
    domStale
  );
  assert.equal(appliedStale, false);
  assert.equal(domStale.statusText.textContent, "Checking local engine...");

  // Full initPopup() VM sandbox test: pre-renders green Hybrid BEFORE GET_HEALTH resolves
  const elements = new Map();
  const makePopupEl = (id, init = {}) => {
    const el = {
      id,
      className: "",
      textContent: "",
      value: "",
      title: "",
      hidden: false,
      checked: false,
      disabled: false,
      dataset: {},
      children: [],
      classList: {
        toggle() {},
        add() {},
        remove() {},
      },
      addEventListener() {},
      appendChild(c) {
        el.children.push(c);
        return c;
      },
      ...init,
    };
    elements.set(id, el);
    return el;
  };

  makePopupEl("statusDot", { className: "status-dot" });
  makePopupEl("statusText", { textContent: "Checking local engine..." });
  makePopupEl("statusVram");
  makePopupEl("loadingProgressBar", { hidden: true });
  makePopupEl("loadingProgressFill", { style: { width: "0%" } });
  makePopupEl("gpuGuardNotice", { hidden: true });
  makePopupEl("versionBadge", { textContent: "v1.5.0" });
  makePopupEl("siteHost");
  makePopupEl("siteToggle");
  makePopupEl("floatingToggle");
  makePopupEl("preloadToggle");
  makePopupEl("jpHonorificsSelect", { value: "keep" });
  makePopupEl("idleUnloadSelect", { value: "12" });
  makePopupEl("engineModeSelect", { value: "hybrid" });
  makePopupEl("geminiKeyInput");
  makePopupEl("saveGeminiKeyBtn");
  makePopupEl("clearGeminiKeyBtn");
  makePopupEl("geminiKeyStatus");
  makePopupEl("glossaryLookupForm");
  makePopupEl("glossaryLookupInput");
  makePopupEl("glossaryLookupBtn");
  makePopupEl("glossaryClearBtn");
  makePopupEl("glossaryForm");
  makePopupEl("glossaryOrig");
  makePopupEl("glossaryEng");
  makePopupEl("glossaryList");
  makePopupEl("clearMemoryBtn");
  makePopupEl("openTestBtn");
  makePopupEl("shutdownBtn", { hidden: true });
  makePopupEl("startEngineBtn", { hidden: false });
  makePopupEl("autoUpdateToggle");
  makePopupEl("updateStatusText");
  makePopupEl("checkUpdatesBtn");
  makePopupEl("installUpdateBtn", { hidden: true });
  makePopupEl("serverUrlInput");
  makePopupEl("saveServerUrlBtn");
  makePopupEl("feedback");

  const storage = createMockStorage({
    enabledDomains: { "klmanga.black": true },
    langMode: "ja",
    lastHealthSnapshot: {
      savedAt: Date.now() - 2000,
      data: {
        ready: true,
        translation_mode: "hybrid",
        gemini_configured: true,
        gemini_key_hint: "TEST...4321",
        vram_used_mb: 1100,
        vram_total_mb: 8192,
        gpu_guard: { state: "ok", temp_c: 48 },
      },
    },
  });

  let resolveHealth = null;
  const sandbox = {
    document: {
      activeElement: null,
      getElementById: (id) => elements.get(id) || null,
      querySelectorAll: () => [],
      createElement: (tag) => makePopupEl(`dyn-${tag}-${Math.random()}`),
    },
    window: { addEventListener() {} },
    chrome: {
      storage: { local: storage },
      tabs: {
        async query() {
          return [{ id: 7, url: "https://klmanga.black/chapter-1" }];
        },
        async sendMessage() {},
      },
      runtime: {
        getManifest: () => ({ version: "1.5.0" }),
        sendMessage(msg) {
          if (msg.type === "GET_HEALTH") {
            return new Promise((r) => {
              resolveHealth = r;
            });
          }
          if (msg.type === "GET_UPDATE_STATUS") {
            return Promise.resolve({ ok: true, localVersion: "1.5.0", autoUpdateEnabled: true, data: { has_remote: false } });
          }
          return Promise.resolve({ ok: true });
        },
      },
    },
    URL,
    Date,
    Math,
    JSON,
    String,
    Number,
    Boolean,
    Array,
    Object,
    Set,
    Map,
    Promise,
    Error,
    setTimeout,
    clearTimeout,
    console,
  };
  sandbox.globalThis = sandbox;

  const popupSrc = fs.readFileSync(path.join(EXT_DIR, "popup.js"), "utf8");
  assert.match(popupSrc, /return chrome\.runtime\?\.getManifest\?\.\(\)\?\.version \|\| "1\.5\.0"/);
  vm.runInNewContext(popupSrc, sandbox, { filename: "extension/popup.js" });

  // Wait for storage.get() microtasks to run, while GET_HEALTH is STILL unresolved
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(typeof resolveHealth, "function");
  assert.equal(elements.get("statusDot").className, "status-dot ready");
  assert.equal(elements.get("statusText").textContent, "Hybrid · Gemini + Shisa/EXAONE");
  assert.equal(elements.get("statusVram").textContent, "1100/8192 MB · 48°C");
  assert.equal(elements.get("startEngineBtn").hidden, true);
  assert.equal(elements.get("shutdownBtn").hidden, false);
  assert.equal(elements.get("versionBadge").textContent, "v1.5.0");

  // Resolve live GET_HEALTH and verify lastHealthSnapshot is refreshed in storage
  resolveHealth({
    ok: true,
    data: {
      ready: true,
      translation_mode: "hybrid",
      gemini_configured: true,
      gemini_key_hint: "TEST...4321",
      vram_used_mb: 1250,
      vram_total_mb: 8192,
      gpu_guard: { state: "ok", temp_c: 51 },
    },
  });
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(elements.get("statusVram").textContent, "1250/8192 MB · 51°C");
  assert.equal(storage._data.lastHealthSnapshot?.data?.vram_used_mb, 1250);
});

test("22. startup & page progress helpers, 503 header forwarding, pill progress bar, and popup loading bar", async () => {
  // 1) computePageProgressPct
  assert.equal(content.computePageProgressPct("detect"), 5);
  assert.equal(content.computePageProgressPct("ocr", 0, 10), 15);
  assert.equal(content.computePageProgressPct("ocr", 5, 10), 33);
  assert.equal(content.computePageProgressPct("ocr", 10, 10), 50);
  assert.equal(content.computePageProgressPct("ocr", 0, 0), 25);
  assert.equal(content.computePageProgressPct("translate_init"), 50);
  assert.equal(content.computePageProgressPct("bubble", 0, 4), 50);
  assert.equal(content.computePageProgressPct("bubble", 2, 4), 75);
  assert.equal(content.computePageProgressPct("bubble", 4, 4), 99);
  assert.equal(content.computePageProgressPct("bubble", 9, 4), 99);

  // 2) formatStartingStatus + popup formatLoadingStage + renderStarting
  assert.equal(content.formatStartingStatus("starting_llm", 25), "Loading LLM 25%");
  assert.equal(content.formatStartingStatus("loading_detector", 42), "Loading detector 42%");
  assert.equal(content.formatStartingStatus("loading_ocr", 78), "Loading OCR 78%");
  assert.equal(content.formatStartingStatus("initializing_pipeline", 95), "Preparing pipeline 95%");
  assert.equal(content.formatStartingStatus("", 5), "Starting Engine 5%");

  assert.equal(popup.formatLoadingStage("starting_llm"), "Loading LLM... 25%");
  assert.equal(popup.formatLoadingStage("loading_detector", 42), "Loading detector... 42%");
  assert.equal(popup.formatLoadingStage("loading_ocr", 78), "Loading OCR... 78%");
  assert.equal(popup.formatLoadingStage("initializing_pipeline"), "Preparing pipeline... 92%");

  const startDom = {
    statusDot: { className: "" },
    statusText: { textContent: "", title: "old" },
    statusVram: { textContent: "100 MB" },
    loadingProgressBar: { hidden: true },
    loadingProgressFill: { style: { width: "0%" } },
  };
  popup.renderStarting("Starting local engine...", 5, startDom);
  assert.equal(startDom.statusText.textContent, "Starting local engine... 5%");
  assert.equal(startDom.loadingProgressBar.hidden, false);
  assert.equal(startDom.loadingProgressFill.style.width, "5%");

  // 3) 503 headers forwarded on both /translate/stream and TRANSLATE_IMAGE
  const make503Headers = () => ({
    get(name) {
      const k = String(name || "").toLowerCase();
      if (k === "x-mlt-loading-stage") return "loading_ocr";
      if (k === "x-mlt-loading-progress") return "78";
      if (k === "x-mlt-loading-detail") return "Loading MangaOCR onto CUDA...";
      return null;
    },
  });
  const sb503 = loadBackgroundSandbox({
    fetchImpl: async () => ({
      ok: false,
      status: 503,
      headers: make503Headers(),
      async text() {
        return JSON.stringify({ detail: "Models are not ready yet (loading_ocr)" });
      },
    }),
  });

  const streamPair = sb503.connectPort("mlt-translate-stream");
  const streamErr = await new Promise((resolve) => {
    streamPair.clientPort.onMessage.addListener((evt) => resolve(evt));
    streamPair.clientPort.postMessage({ type: "START", imageBase64: "AAAA", requestId: "s-503" });
  });
  assert.equal(streamErr.starting, true);
  assert.equal(streamErr.status, 503);
  assert.equal(streamErr.loadingStage, "loading_ocr");
  assert.equal(streamErr.loadingProgress, 78);
  assert.equal(streamErr.loadingDetail, "Loading MangaOCR onto CUDA...");

  const msgErr = await sb503.sendMessage({
    type: "TRANSLATE_IMAGE",
    imageBase64: "AAAA",
    requestId: "m-503",
  });
  assert.equal(msgErr.ok, false);
  assert.equal(msgErr.starting, true);
  assert.equal(msgErr.status, 503);
  assert.equal(msgErr.loadingStage, "loading_ocr");
  assert.equal(msgErr.loadingProgress, 78);
  assert.equal(msgErr.loadingDetail, "Loading MangaOCR onto CUDA...");

  // 4) Pill progress bar & overall percentage across 2 pages while translating
  const { doc, win } = createMinimalDom("https://mangadex.org/chapter/200");
  win.innerWidth = 1280;
  win.innerHeight = 900;
  const p1 = doc.createElement("img");
  p1.src = "https://cdn.example.org/p1.jpg";
  doc.body.appendChild(p1);
  const p2 = doc.createElement("img");
  p2.src = "https://cdn.example.org/p2.jpg";
  doc.body.appendChild(p2);

  let finishP1 = null;
  const controller = content.createPageController({
    document: doc,
    window: win,
    hostname: "mangadex.org",
    storage: {
      async get() {
        return { enabledDomains: { "mangadex.org": true }, langMode: "ja", glossary: {} };
      },
    },
    sendMessage: async () => ({ ok: true }),
    connectPort: () => {
      const listeners = [];
      return {
        onMessage: { addListener(fn) { listeners.push(fn); } },
        onDisconnect: { addListener() {} },
        disconnect() {},
        postMessage(msg) {
          if (msg.type !== "START") return;
          if (msg.imageUrl.endsWith("p1.jpg")) {
            finishP1 = () => {
              for (const fn of listeners) {
                fn({ type: "meta", lang: "ja", width: 800, height: 1200, bubbles: [{ id: 0 }, { id: 1 }] });
                fn({ type: "bubble", id: 0, translated: "One", final: true });
              }
            };
          }
        },
      };
    },
    overlayApi: overlay,
    MutationObserver: null,
    IntersectionObserver: null,
  });

  await controller.init();
  const pill = doc.body.children.find((c) => c.className === "mlt-pill");
  const statusText = pill.children[0].children[0].children[1];
  const progressBar = pill.children[1];
  const progressFill = progressBar.children[0];

  assert.equal(statusText.textContent, "Translating 1/2 (3%)");
  assert.equal(progressBar.hidden, false);
  assert.equal(progressFill.style.width, "3%");

  finishP1();
  // p1 is at 1/2 bubbles -> 75% (bubble phase), p2 still at 5%, max p0 activePct = 75% -> overall = round((0 + 0.75)/2 * 100) = 38%
  assert.equal(statusText.textContent, "Translating 1/2 (38%)");
  assert.equal(progressFill.style.width, "38%");

  controller.teardown();
});

test("23. popup treats ready:true + loading_stage:'restarting_llm' as loading, shows progress bar & tooltip, and keeps polling", async () => {
  const domRestart = {
    statusDot: { className: "" },
    statusText: { textContent: "", title: "" },
    statusVram: { textContent: "" },
    loadingProgressBar: { hidden: true },
    loadingProgressFill: { style: { width: "0%" } },
    gpuGuardNotice: { hidden: true, textContent: "", title: "", className: "gpu-guard-notice" },
    engineModeSelect: { value: "hybrid" },
    geminiKeyStatus: { textContent: "", className: "key-status" },
  };

  const res = popup.applyHealthUI(
    {
      ready: true,
      loading_stage: "restarting_llm",
      loading_progress: 35,
      loading_detail: "Restarting local LLM",
      translation_mode: "local",
      vram_used_mb: 2400,
      vram_total_mb: 8192,
    },
    domRestart
  );
  assert.equal(res.ready, false);
  assert.equal(domRestart.statusDot.className, "status-dot loading");
  assert.equal(domRestart.statusText.textContent, "Reloading LLM... 35%");
  assert.equal(domRestart.statusText.title, "Restarting local LLM");
  assert.equal(domRestart.loadingProgressBar.hidden, false);
  assert.equal(domRestart.loadingProgressFill.style.width, "35%");

  // Full refreshHealth() + poll regression test in VM sandbox: keeps polling until stage !== restarting_llm
  const elements = new Map();
  const makePopupEl = (id, init = {}) => {
    const el = {
      id,
      className: "",
      textContent: "",
      value: "",
      title: "",
      hidden: false,
      checked: false,
      disabled: false,
      style: {},
      dataset: {},
      children: [],
      classList: { toggle() {}, add() {}, remove() {} },
      addEventListener() {},
      appendChild(c) {
        el.children.push(c);
        return c;
      },
      ...init,
    };
    elements.set(id, el);
    return el;
  };
  for (const id of [
    "statusDot",
    "statusText",
    "statusVram",
    "loadingProgressBar",
    "loadingProgressFill",
    "gpuGuardNotice",
    "versionBadge",
    "siteHost",
    "siteToggle",
    "floatingToggle",
    "preloadToggle",
    "jpHonorificsSelect",
    "idleUnloadSelect",
    "engineModeSelect",
    "geminiKeyInput",
    "saveGeminiKeyBtn",
    "clearGeminiKeyBtn",
    "geminiKeyStatus",
    "glossaryLookupForm",
    "glossaryLookupInput",
    "glossaryLookupBtn",
    "glossaryClearBtn",
    "glossaryForm",
    "glossaryOrig",
    "glossaryEng",
    "glossaryList",
    "clearMemoryBtn",
    "openTestBtn",
    "shutdownBtn",
    "startEngineBtn",
    "autoUpdateToggle",
    "updateStatusText",
    "checkUpdatesBtn",
    "installUpdateBtn",
    "serverUrlInput",
    "saveServerUrlBtn",
    "feedback",
  ]) {
    makePopupEl(id);
  }
  elements.get("loadingProgressBar").hidden = true;
  elements.get("gpuGuardNotice").hidden = true;

  let healthCalls = 0;
  const storage = createMockStorage({ enabledDomains: {}, langMode: "auto" });
  const sandbox = {
    document: {
      activeElement: null,
      getElementById: (id) => elements.get(id) || null,
      querySelectorAll: () => [],
      createElement: (tag) => makePopupEl(`dyn-${tag}-${Math.random()}`),
    },
    window: { addEventListener() {} },
    chrome: {
      storage: { local: storage },
      tabs: {
        async query() {
          return [{ id: 1, url: "https://mangadex.org/chapter/1" }];
        },
        async sendMessage() {},
      },
      runtime: {
        getManifest: () => ({ version: "1.5.0" }),
        async sendMessage(msg) {
          if (msg.type === "GET_HEALTH") {
            healthCalls += 1;
            if (healthCalls === 1) {
              return {
                ok: true,
                data: {
                  ready: true,
                  loading_stage: "restarting_llm",
                  loading_progress: 35,
                  loading_detail: "Restarting local LLM",
                  translation_mode: "local",
                },
              };
            }
            return {
              ok: true,
              data: {
                ready: true,
                loading_stage: "ready",
                loading_progress: 100,
                loading_detail: "",
                translation_mode: "local",
                active_local_model: "shisa-v2-llama3.1-8b.gguf",
                llm_ready: true,
              },
            };
          }
          if (msg.type === "GET_UPDATE_STATUS") {
            return { ok: true, localVersion: "1.5.0", autoUpdateEnabled: true, data: { has_remote: false } };
          }
          return { ok: true };
        },
      },
    },
    URL,
    Date,
    Math,
    JSON,
    String,
    Number,
    Boolean,
    Array,
    Object,
    Set,
    Map,
    Promise,
    Error,
    setTimeout: (fn, ms) => setTimeout(fn, Math.min(Number(ms) || 0, 15)),
    clearTimeout,
    console,
  };
  sandbox.globalThis = sandbox;

  const popupSrc = fs.readFileSync(path.join(EXT_DIR, "popup.js"), "utf8");
  vm.runInNewContext(popupSrc, sandbox, { filename: "extension/popup.js" });

  await new Promise((r) => setTimeout(r, 10));
  assert.equal(healthCalls, 1);
  assert.equal(elements.get("statusDot").className, "status-dot loading");
  assert.equal(elements.get("statusText").textContent, "Reloading LLM... 35%");
  assert.equal(elements.get("statusText").title, "Restarting local LLM");
  assert.equal(elements.get("loadingProgressBar").hidden, false);
  assert.equal(elements.get("loadingProgressFill").style.width, "35%");

  // Scheduled poll runs and transitions to ready
  await new Promise((r) => setTimeout(r, 35));
  assert.ok(healthCalls >= 2);
  assert.equal(elements.get("statusDot").className, "status-dot ready");
  assert.equal(elements.get("statusText").textContent, "Local · Shisa JP");
  assert.equal(elements.get("loadingProgressBar").hidden, true);
});

test("24. background RETRANSLATE_BUBBLE proxies /translate/bubble and content tooltip retranslate updates bubble + pageCache", async () => {
  const seenBubbleReqs = [];
  const fetchedImages = [];
  const sb = loadBackgroundSandbox({
    fetchImpl: async (url, opts = {}) => {
      if (url.includes("cdn.example.org/retrans.jpg")) {
        fetchedImages.push(url);
        return {
          ok: true,
          status: 200,
          async arrayBuffer() {
            return Uint8Array.from([1, 2, 3, 4]).buffer;
          },
        };
      }
      if (url.endsWith("/translate/bubble")) {
        const body = JSON.parse(opts.body);
        seenBubbleReqs.push(body);
        if (body.mode === "local_uncensored") {
          return {
            ok: true,
            status: 200,
            async text() {
              return JSON.stringify({
                translated: "Damn you, stop it!",
                provider: "local:uncensored",
              });
            },
          };
        }
        return {
          ok: true,
          status: 200,
          async text() {
            return JSON.stringify({
              translated: "Hey, stop that!",
              provider: "gemini",
            });
          },
        };
      }
      if (url.endsWith("/health")) {
        return { ok: true, status: 200, async text() { return JSON.stringify({ ready: true }); } };
      }
      return { ok: false, status: 404, async text() { return "{}"; } };
    },
  });

  // 1) Empty original returns ok:false cleanly
  const emptyRes = await sb.sendMessage({ type: "RETRANSLATE_BUBBLE", original: "  " });
  assert.equal(emptyRes.ok, false);
  assert.match(emptyRes.error, /Missing original/);

  // 2) Background fetches imageUrl -> image_base64 and normalizes array bbox -> object
  const bgRes = await sb.sendMessage({
    type: "RETRANSLATE_BUBBLE",
    original: "やめろ！",
    lang: "ja",
    chapterId: "ch1",
    seriesId: "series-1",
    glossary: { "太郎": "Taro" },
    mode: "local_uncensored",
    jpHonorifics: "adapt",
    imageUrl: "https://cdn.example.org/retrans.jpg",
    referer: "https://mangadex.org/chapter/1",
    bbox: [10, 20, 110, 180],
  });
  assert.equal(bgRes.ok, true);
  assert.deepEqual(bgRes.data, {
    translated: "Damn you, stop it!",
    provider: "local:uncensored",
  });
  assert.deepEqual(fetchedImages, ["https://cdn.example.org/retrans.jpg"]);
  assert.equal(seenBubbleReqs.length, 1);
  assert.equal(seenBubbleReqs[0].jp_honorifics, "adapt");
  assert.equal(seenBubbleReqs[0].mode, "local_uncensored");
  assert.equal(seenBubbleReqs[0].image_base64, Buffer.from([1, 2, 3, 4]).toString("base64"));
  assert.deepEqual(seenBubbleReqs[0].bbox, { x1: 10, y1: 20, x2: 110, y2: 180 });

  // 3) Full content.js -> overlay.js tooltip click -> RETRANSLATE_BUBBLE -> updates bubble + pageCache
  const { doc, win } = createMinimalDom("https://mangadex.org/manga/demo/chapter-5");
  win.innerWidth = 1280;
  win.innerHeight = 900;
  // Enhance mock document querySelectorAll/querySelector with class selector support for overlay.js
  const origCreateElement = doc.createElement;
  doc.createElement = (tag) => {
    const el = origCreateElement(tag);
    const set = new Set();
    el.classList = {
      add(...names) { for (const n of names) set.add(n); el.className = [...set].join(" "); },
      remove(...names) { for (const n of names) set.delete(n); el.className = [...set].join(" "); },
      toggle(n, f) { const next = f !== undefined ? Boolean(f) : !set.has(n); if (next) set.add(n); else set.delete(n); el.className = [...set].join(" "); return next; },
      contains(n) { return set.has(n); },
    };
    let cls = "";
    Object.defineProperty(el, "className", {
      get() { return cls; },
      set(v) {
        cls = String(v || "");
        set.clear();
        for (const p of cls.split(/\s+/).filter(Boolean)) set.add(p);
      },
    });
    el.querySelectorAll = (sel) => {
      const sels = sel.split(",").map((s) => s.trim());
      const out = [];
      const walk = (n) => {
        for (const c of n.children || []) {
          if (sels.some((s) => (s.startsWith(".") ? c.classList?.contains(s.slice(1)) : c.tagName === s.toUpperCase()))) {
            out.push(c);
          }
          walk(c);
        }
      };
      walk(el);
      return out;
    };
    el.querySelector = (sel) => el.querySelectorAll(sel)[0] || null;
    return el;
  };
  doc.body = doc.createElement("body");
  doc.documentElement = doc.createElement("html");
  doc.documentElement.appendChild(doc.body);
  doc.querySelectorAll = (sel) => doc.body.querySelectorAll(sel);
  doc.querySelector = (sel) => doc.body.querySelector(sel);

  const img = doc.createElement("img");
  img.src = "https://cdn.example.org/retrans.jpg";
  doc.body.appendChild(img);

  const controller = content.createPageController({
    document: doc,
    window: win,
    hostname: "mangadex.org",
    storage: {
      async get() {
        return {
          enabledDomains: { "mangadex.org": true },
          langMode: "ja",
          jpHonorifics: "keep",
          glossary: {},
        };
      },
    },
    sendMessage: (msg) => sb.sendMessage(msg, { tab: { url: win.location.href } }),
    connectPort: () => {
      const listeners = [];
      return {
        onMessage: { addListener(fn) { listeners.push(fn); } },
        onDisconnect: { addListener() {} },
        disconnect() {},
        postMessage(msg) {
          if (msg.type !== "START") return;
          setTimeout(() => {
            for (const fn of listeners) {
              fn({
                type: "meta",
                lang: "ja",
                width: 800,
                height: 1200,
                bubbles: [{ id: 0, bbox: [50, 50, 220, 220], safe_box: [60, 60, 210, 210], original: "やめろ！" }],
              });
              fn({ type: "bubble", id: 0, translated: "Initial line", final: true });
              fn({
                type: "done",
                response: {
                  lang: "ja",
                  width: 800,
                  height: 1200,
                  bubbles: [{ id: 0, bbox: [50, 50, 220, 220], safe_box: [60, 60, 210, 210], original: "やめろ！", translated: "Initial line" }],
                },
              });
            }
          }, 2);
        },
      };
    },
    overlayApi: overlay,
    MutationObserver: null,
    IntersectionObserver: null,
  });

  await controller.init();
  await new Promise((r) => setTimeout(r, 25));

  const hitEl = doc.querySelector(".mlt-bubble-hit");
  assert.ok(hitEl);
  hitEl.getBoundingClientRect = () => ({ left: 200, top: 200, width: 100, height: 100 });
  hitEl.dispatchEvent({ type: "mouseenter" });

  const portal = doc.querySelector(".mlt-tooltip-portal");
  const localBtn = portal.querySelectorAll("button").find((b) => b.dataset.action === "retranslate-local");
  localBtn.dispatchEvent({ type: "click", stopPropagation() {} });
  await new Promise((r) => setTimeout(r, 25));

  assert.equal(doc.querySelector(".mlt-bubble-text").textContent, "Damn you, stop it!");

  // Verify in-memory pageCache was updated too (re-translating from cache renders updated text without calling stream)
  await controller.translateElement(img, 0, false);
  assert.equal(doc.querySelector(".mlt-bubble-text").textContent, "Damn you, stop it!");
  controller.teardown();
});

test("25. jpHonorifics is forwarded from storage -> content.js -> background /translate & /translate/stream and retranslates on change", async () => {
  const seenBodies = [];
  const sb = loadBackgroundSandbox({
    fetchImpl: async (url, opts = {}) => {
      if (url.endsWith("/translate/stream") || url.endsWith("/translate")) {
        seenBodies.push({ url, body: JSON.parse(opts.body) });
        if (url.endsWith("/translate/stream")) {
          return {
            ok: true,
            status: 200,
            async text() {
              return JSON.stringify({ type: "done", response: { lang: "ja", width: 800, height: 1200, bubbles: [] } }) + "\n";
            },
          };
        }
        return { ok: true, status: 200, async text() { return JSON.stringify({ lang: "ja", width: 800, height: 1200, bubbles: [] }); } };
      }
      if (url.endsWith("/health")) {
        return { ok: true, status: 200, async text() { return JSON.stringify({ ready: true }); } };
      }
      return { ok: false, status: 404, async text() { return "{}"; } };
    },
  });

  const { doc, win } = createMinimalDom("https://mangadex.org/manga/test/ch-1");
  win.innerWidth = 1280;
  win.innerHeight = 900;
  const img = doc.createElement("img");
  img.src = "data:image/png;base64,AAAA";
  doc.body.appendChild(img);

  let usePort = true;
  const controller = content.createPageController({
    document: doc,
    window: win,
    hostname: "mangadex.org",
    storage: {
      async get() {
        return {
          enabledDomains: { "mangadex.org": true },
          langMode: "ja",
          jpHonorifics: "keep",
          glossary: {},
        };
      },
    },
    sendMessage: (msg) => sb.sendMessage(msg),
    connectPort: (name) => (usePort ? sb.connectPort(name).clientPort : null),
    overlayApi: overlay,
    MutationObserver: null,
    IntersectionObserver: null,
  });

  await controller.init();
  await new Promise((r) => setTimeout(r, 25));
  assert.equal(seenBodies.length, 1);
  assert.equal(seenBodies[0].body.jp_honorifics, "keep");

  // Switching jpHonorifics to "adapt" invalidates cache and forwards "adapt" on TRANSLATE_IMAGE fallback
  usePort = false;
  controller.handleStorageChanges({
    jpHonorifics: { oldValue: "keep", newValue: "adapt" },
  });
  await new Promise((r) => setTimeout(r, 25));
  assert.equal(seenBodies.length, 2);
  assert.equal(seenBodies[1].body.jp_honorifics, "adapt");
  controller.teardown();
});

test("26. smart manga lookahead queues MAX_LOOKAHEAD_MANGA=2 for standard pages (<1.8 aspect) and 1 for tall webtoon strips", async () => {
  assert.equal(content.MAX_LOOKAHEAD, 1);
  assert.equal(content.MAX_LOOKAHEAD_MANGA, 2);

  const runLookaheadCase = async (w, h) => {
    const { doc, win } = createMinimalDom("https://mangadex.org/chapter/10");
    const pages = [];
    for (let i = 0; i < 5; i += 1) {
      const img = doc.createElement("img");
      img.src = `https://cdn.example.org/m-${i}.jpg`;
      img.width = w;
      img.height = h;
      img.naturalWidth = w;
      img.naturalHeight = h;
      doc.body.appendChild(img);
      pages.push(img);
    }
    const calls = [];
    const controller = content.createPageController({
      document: doc,
      window: win,
      hostname: "mangadex.org",
      storage: {
        async get() {
          return { enabledDomains: { "mangadex.org": true }, langMode: "ja", glossary: {} };
        },
      },
      sendMessage: async (msg) => {
        if (msg.type === "TRANSLATE_IMAGE") {
          calls.push({ file: msg.imageUrl.split("/").pop(), priority: msg.priority });
          return { ok: true, data: { lang: "ja", width: w, height: h, bubbles: [] } };
        }
        return { ok: true };
      },
      overlayApi: overlay,
      MutationObserver: null,
      IntersectionObserver: null,
    });
    await controller.init();
    controller.setVisibility(pages[0], true);
    await controller.refreshVisibleAndLookahead();
    controller.teardown();
    return calls;
  };

  // Standard manga page (800 x 1150, ratio 1.4375 < 1.8) -> 1 visible + 2 lookahead
  const mangaCalls = await runLookaheadCase(800, 1150);
  assert.deepEqual(mangaCalls, [
    { file: "m-0.jpg", priority: 0 },
    { file: "m-1.jpg", priority: 1 },
    { file: "m-2.jpg", priority: 1 },
  ]);

  // Tall webtoon strip (800 x 2000, ratio 2.5 >= 1.8) -> 1 visible + 1 lookahead
  const webtoonCalls = await runLookaheadCase(800, 2000);
  assert.deepEqual(webtoonCalls, [
    { file: "m-0.jpg", priority: 0 },
    { file: "m-1.jpg", priority: 1 },
  ]);
});

test("27. popup controls #jpHonorificsSelect and #idleUnloadSelect hydrate from /health and persist via SAVE_SETTINGS", async () => {
  const popupHtml = fs.readFileSync(path.join(EXT_DIR, "popup.html"), "utf8");
  assert.match(popupHtml, /id="jpHonorificsSelect"/);
  assert.match(popupHtml, /<option value="keep"/);
  assert.match(popupHtml, /<option value="adapt"/);
  assert.match(popupHtml, /id="idleUnloadSelect"/);
  for (const val of ["3", "12", "30", "0"]) {
    assert.match(popupHtml, new RegExp(`id="idleUnloadSelect"[\\s\\S]*<option value="${val}"`));
  }

  // applyHealthUI hydrates both controls from /health
  const dom = {
    statusDot: { className: "" },
    statusText: { textContent: "" },
    statusVram: { textContent: "" },
    gpuGuardNotice: { hidden: true, textContent: "", title: "", className: "gpu-guard-notice" },
    engineModeSelect: { value: "hybrid" },
    geminiKeyStatus: { textContent: "", className: "key-status" },
    jpHonorificsSelect: { value: "keep" },
    idleUnloadSelect: { value: "12" },
  };
  popup.applyHealthUI(
    {
      ready: true,
      translation_mode: "hybrid",
      jp_honorifics: "adapt",
      idle_unload_minutes: 30,
    },
    dom
  );
  assert.equal(dom.jpHonorificsSelect.value, "adapt");
  assert.equal(dom.idleUnloadSelect.value, "30");

  // Full popup.js VM test: changing #jpHonorificsSelect and #idleUnloadSelect updates storage + posts SAVE_SETTINGS -> /settings
  const savedSettingsBodies = [];
  const sb = loadBackgroundSandbox({
    fetchImpl: async (url, opts = {}) => {
      if (url.endsWith("/settings")) {
        const body = JSON.parse(opts.body);
        savedSettingsBodies.push(body);
        return {
          ok: true,
          status: 200,
          async text() {
            return JSON.stringify({
              ok: true,
              translation_mode: "hybrid",
              jp_honorifics: body.jp_honorifics || "keep",
              idle_unload_minutes: body.idle_unload_minutes ?? 12,
            });
          },
        };
      }
      if (url.endsWith("/health")) {
        return {
          ok: true,
          status: 200,
          async text() {
            return JSON.stringify({
              ready: true,
              translation_mode: "hybrid",
              jp_honorifics: "keep",
              idle_unload_minutes: 12,
            });
          },
        };
      }
      return { ok: false, status: 404, async text() { return "{}"; } };
    },
  });

  const elements = new Map();
  const makePopupEl = (id, init = {}) => {
    const listeners = new Map();
    const el = {
      id,
      className: "",
      textContent: "",
      value: "",
      title: "",
      hidden: false,
      checked: false,
      disabled: false,
      style: {},
      dataset: {},
      children: [],
      classList: { toggle() {}, add() {}, remove() {} },
      addEventListener(t, fn) {
        if (!listeners.has(t)) listeners.set(t, []);
        listeners.get(t).push(fn);
      },
      async dispatchAsync(t) {
        for (const fn of listeners.get(t) || []) await fn({ type: t });
      },
      appendChild(c) {
        el.children.push(c);
        return c;
      },
      ...init,
    };
    elements.set(id, el);
    return el;
  };

  for (const id of [
    "statusDot", "statusText", "statusVram", "loadingProgressBar", "loadingProgressFill",
    "gpuGuardNotice", "versionBadge", "siteHost", "siteToggle", "floatingToggle",
    "preloadToggle", "jpHonorificsSelect", "idleUnloadSelect", "engineModeSelect",
    "geminiKeyInput", "saveGeminiKeyBtn", "clearGeminiKeyBtn", "geminiKeyStatus",
    "glossaryLookupForm", "glossaryLookupInput", "glossaryLookupBtn", "glossaryClearBtn",
    "glossaryForm", "glossaryOrig", "glossaryEng", "glossaryList", "clearMemoryBtn",
    "openTestBtn", "shutdownBtn", "startEngineBtn", "autoUpdateToggle", "updateStatusText",
    "checkUpdatesBtn", "installUpdateBtn", "serverUrlInput", "saveServerUrlBtn", "feedback",
  ]) {
    makePopupEl(id);
  }
  elements.get("jpHonorificsSelect").value = "keep";
  elements.get("idleUnloadSelect").value = "12";

  const popupStorage = createMockStorage({ enabledDomains: {}, langMode: "auto" });
  const popupSandbox = {
    document: {
      activeElement: null,
      getElementById: (id) => elements.get(id) || null,
      querySelectorAll: () => [],
      createElement: (tag) => makePopupEl(`dyn-${tag}-${Math.random()}`),
    },
    window: { addEventListener() {} },
    chrome: {
      storage: { local: popupStorage },
      tabs: { async query() { return [{ id: 1, url: "https://mangadex.org/chapter/1" }]; }, async sendMessage() {} },
      runtime: {
        getManifest: () => ({ version: "1.5.0" }),
        sendMessage: (msg) => sb.sendMessage(msg),
      },
    },
    URL, Date, Math, JSON, String, Number, Boolean, Array, Object, Set, Map, Promise, Error,
    setTimeout, clearTimeout, console,
  };
  popupSandbox.globalThis = popupSandbox;
  vm.runInNewContext(fs.readFileSync(path.join(EXT_DIR, "popup.js"), "utf8"), popupSandbox);
  await new Promise((r) => setTimeout(r, 20));

  elements.get("jpHonorificsSelect").value = "adapt";
  await elements.get("jpHonorificsSelect").dispatchAsync("change");
  assert.equal(popupStorage._data.jpHonorifics, "adapt");

  elements.get("idleUnloadSelect").value = "0";
  await elements.get("idleUnloadSelect").dispatchAsync("change");
  assert.equal(popupStorage._data.idleUnloadMinutes, 0);

  assert.deepEqual(savedSettingsBodies, [
    { jp_honorifics: "adapt" },
    { idle_unload_minutes: 0 },
  ]);
});
