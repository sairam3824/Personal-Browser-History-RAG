(function bootstrapCapture() {
  if (window.top !== window.self) {
    return;
  }
  if (!document.body || document.contentType !== "text/html") {
    return;
  }

  const MAX_CHARS = 50000;
  let fired = false;

  function extractReadableText() {
    const clone = document.body.cloneNode(true);
    clone.querySelectorAll("script, style, noscript, svg, canvas").forEach((node) => node.remove());
    return (clone.innerText || document.body.innerText || "")
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, MAX_CHARS);
  }

  async function captureIfStillReading() {
    if (fired || document.visibilityState !== "visible") {
      return;
    }
    const text = extractReadableText();
    if (text.length < 400) {
      return;
    }
    fired = true;
    chrome.runtime.sendMessage({
      type: "BHRAG_CAPTURE_PAGE",
      payload: {
        url: location.href,
        title: document.title || location.hostname,
        content: text,
        timestamp: new Date().toISOString()
      }
    });
  }

  function scheduleCapture() {
    window.setTimeout(captureIfStillReading, 10000);
  }

  if (document.readyState === "complete") {
    scheduleCapture();
  } else {
    window.addEventListener("load", scheduleCapture, { once: true });
  }
})();
