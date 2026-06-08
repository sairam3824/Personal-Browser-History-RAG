const SETTINGS_KEY = "bhrag.settings";
let cachedDefaults = null;
const recentVisits = new Map();

async function loadDefaults() {
  if (cachedDefaults) {
    return cachedDefaults;
  }
  const response = await fetch(chrome.runtime.getURL("defaults.json"));
  cachedDefaults = await response.json();
  return cachedDefaults;
}

async function getSettings() {
  const defaults = await loadDefaults();
  const stored = await chrome.storage.local.get(SETTINGS_KEY);
  return { ...defaults, ...(stored[SETTINGS_KEY] || {}) };
}

async function saveSettings(nextSettings) {
  const current = await getSettings();
  const merged = { ...current, ...nextSettings };
  await chrome.storage.local.set({ [SETTINGS_KEY]: merged });
  return merged;
}

function patternToRegex(pattern) {
  const escaped = pattern.replace(/[.+^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*");
  return new RegExp(`^${escaped}$`, "i");
}

function isBlocklisted(url, patterns) {
  return patterns.some((pattern) => pattern && patternToRegex(pattern.trim()).test(url));
}

async function postToServer(path, options = {}) {
  const settings = await getSettings();
  const headers = {
    "Content-Type": "application/json",
    ...(settings.passphrase ? { "X-BHRAG-Passphrase": settings.passphrase } : {}),
    ...(options.headers || {}),
  };
  const response = await fetch(`${settings.serverUrl}${path}`, {
    method: options.method || "GET",
    headers,
    body: options.body ? JSON.stringify(options.body) : undefined,
  });
  const text = await response.text();
  let payload = {};
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch (_error) {
      payload = { detail: text };
    }
  }
  if (!response.ok) {
    throw new Error(payload.detail || `Server error (${response.status})`);
  }
  return payload;
}

async function handleCapture(payload, sender) {
  const settings = await getSettings();
  if (settings.pauseIndexing) {
    return { skipped: true, reason: "paused" };
  }
  if (!payload?.url || !payload?.content) {
    return { skipped: true, reason: "missing-data" };
  }
  if (settings.excludeIncognito && sender?.tab?.incognito) {
    return { skipped: true, reason: "incognito" };
  }
  if (isBlocklisted(payload.url, settings.blocklist || [])) {
    return { skipped: true, reason: "blocklisted" };
  }
  if (!settings.passphrase) {
    return { skipped: true, reason: "missing-passphrase" };
  }
  await postToServer("/ingest", {
    method: "POST",
    body: payload,
  });
  return { indexed: true };
}

chrome.runtime.onInstalled.addListener(async () => {
  await getSettings();
});

chrome.history.onVisited.addListener((item) => {
  recentVisits.set(item.url, item.lastVisitTime || Date.now());
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  (async () => {
    try {
      switch (message?.type) {
        case "BHRAG_GET_SETTINGS":
          sendResponse(await getSettings());
          return;
        case "BHRAG_SAVE_SETTINGS":
          sendResponse(await saveSettings(message.payload || {}));
          return;
        case "BHRAG_GET_STATUS":
          sendResponse(await postToServer("/health"));
          return;
        case "BHRAG_SETUP_PASSPHRASE":
          sendResponse(await postToServer("/setup", { method: "POST", body: { passphrase: message.passphrase } }));
          return;
        case "BHRAG_QUERY":
          sendResponse(await postToServer("/query", { method: "POST", body: message.payload }));
          return;
        case "BHRAG_TIMELINE":
          {
            const params = new URLSearchParams({ weeks: String(message.weeks || 12) });
            if (message.anthropicApiKey) {
              params.set("anthropic_api_key", message.anthropicApiKey);
            }
            sendResponse(await postToServer(`/timeline?${params.toString()}`));
          }
          return;
        case "BHRAG_WIPE":
          sendResponse(await postToServer("/wipe", { method: "POST" }));
          return;
        case "BHRAG_CAPTURE_PAGE":
          sendResponse(await handleCapture(message.payload, sender));
          return;
        case "BHRAG_LAST_VISIT":
          sendResponse({ timestamp: recentVisits.get(message.url) || null });
          return;
        default:
          sendResponse({ ok: false, error: "Unknown message type" });
      }
    } catch (error) {
      sendResponse({ ok: false, error: error instanceof Error ? error.message : "Unexpected error" });
    }
  })();
  return true;
});
