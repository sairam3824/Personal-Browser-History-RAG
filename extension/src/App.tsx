import { startTransition, useEffect, useMemo, useState } from "react";
import { getSettings, getStatus, getTimeline, queryServer, saveSettings, setupPassphrase, wipeServer } from "./lib/api";
import type { ExtensionSettings, QueryResponse, ServerStatus, TimelineResponse } from "./types";

const tabs = ["search", "timeline", "settings"] as const;
type Tab = (typeof tabs)[number];

function App() {
  const [activeTab, setActiveTab] = useState<Tab>("search");
  const [settings, setSettings] = useState<ExtensionSettings | null>(null);
  const [status, setStatus] = useState<ServerStatus | null>(null);
  const [question, setQuestion] = useState("");
  const [queryResponse, setQueryResponse] = useState<QueryResponse | null>(null);
  const [timeline, setTimeline] = useState<TimelineResponse | null>(null);
  const [message, setMessage] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [timelineLoading, setTimelineLoading] = useState(false);
  const [blocklistDraft, setBlocklistDraft] = useState("");

  useEffect(() => {
    void bootstrap();
  }, []);

  async function bootstrap() {
    try {
      const currentSettings = await getSettings();
      setSettings(currentSettings);
      setBlocklistDraft(currentSettings.blocklist.join("\n"));
      const currentStatus = await getStatus();
      setStatus(currentStatus);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Unable to reach the local server.");
    }
  }

  async function handleSaveSettings() {
    if (!settings) {
      return;
    }
    setLoading(true);
    setMessage("");
    try {
      const saved = await saveSettings({
        ...settings,
        blocklist: blocklistDraft
          .split("\n")
          .map((entry) => entry.trim())
          .filter(Boolean),
      });
      setSettings(saved);
      setMessage("Settings saved locally in the extension.");
      const currentStatus = await getStatus();
      setStatus(currentStatus);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Unable to save settings.");
    } finally {
      setLoading(false);
    }
  }

  async function handleSetupPassphrase() {
    if (!settings?.passphrase) {
      setMessage("Enter a passphrase first.");
      return;
    }
    setLoading(true);
    setMessage("");
    try {
      const saved = await saveSettings(settings);
      setSettings(saved);
      const currentStatus = await setupPassphrase(settings.passphrase);
      setStatus(currentStatus);
      setMessage("Passphrase saved and encrypted local store initialized.");
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Passphrase setup failed.");
    } finally {
      setLoading(false);
    }
  }

  async function handleQuery() {
    if (!settings) {
      return;
    }
    setLoading(true);
    setMessage("");
    try {
      const response = await queryServer({
        question,
        engine: settings.answerEngine,
        anthropic_api_key: settings.answerEngine === "anthropic" ? settings.anthropicApiKey : undefined,
        top_k: 8,
      });
      setQueryResponse(response);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Search failed.");
    } finally {
      setLoading(false);
    }
  }

  async function handleLoadTimeline() {
    if (!settings) {
      return;
    }
    setTimelineLoading(true);
    setMessage("");
    try {
      const response = await getTimeline(
        12,
        settings.answerEngine === "anthropic" ? settings.anthropicApiKey : undefined,
      );
      startTransition(() => {
        setTimeline(response);
      });
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Timeline unavailable.");
    } finally {
      setTimelineLoading(false);
    }
  }

  async function handleWipe() {
    setLoading(true);
    setMessage("");
    try {
      await wipeServer();
      setQueryResponse(null);
      setTimeline(null);
      setStatus(await getStatus());
      setMessage("Local server data deleted.");
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Delete failed.");
    } finally {
      setLoading(false);
    }
  }

  const blocklistCount = useMemo(
    () =>
      blocklistDraft
        .split("\n")
        .map((entry) => entry.trim())
        .filter(Boolean).length,
    [blocklistDraft],
  );

  return (
    <div className="shell">
      <header className="hero">
        <div>
          <p className="eyebrow">Private Local Memory</p>
          <h1>Browser History RAG</h1>
        </div>
        <div className="status-pill">
          {status?.configured ? `${status.pages} pages indexed` : "Setup required"}
        </div>
      </header>

      <nav className="tabs" aria-label="Sections">
        {tabs.map((tab) => (
          <button
            key={tab}
            className={tab === activeTab ? "tab active" : "tab"}
            onClick={() => {
              setActiveTab(tab);
              if (tab === "timeline" && !timeline) {
                void handleLoadTimeline();
              }
            }}
          >
            {tab}
          </button>
        ))}
      </nav>

      {message ? <div className="notice">{message}</div> : null}

      {activeTab === "search" && (
        <section className="panel">
          <label className="field">
            <span>Ask about something you read</span>
            <textarea
              rows={3}
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder='What was that article about LoRA quantization I read in March?'
            />
          </label>
          <button className="primary" disabled={loading || !question.trim()} onClick={() => void handleQuery()}>
            {loading ? "Searching..." : "Search history"}
          </button>

          {queryResponse ? (
            <div className="results">
              <article className="answer-card">
                <h2>Answer</h2>
                <p>{queryResponse.answer}</p>
              </article>
              <div className="results-list">
                {queryResponse.citations.map((citation) => (
                  <article key={`${citation.url}-${citation.retrieved_at}`} className="result-item">
                    <a href={citation.url} target="_blank" rel="noreferrer">
                      {citation.title}
                    </a>
                    <p>{citation.snippet}</p>
                    <span>{new Date(citation.retrieved_at).toLocaleString()}</span>
                  </article>
                ))}
              </div>
            </div>
          ) : (
            <p className="muted">Relevant pages, snippets, and source links will appear here.</p>
          )}
        </section>
      )}

      {activeTab === "timeline" && (
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2>Topic Timeline</h2>
              <p className="muted">Weekly clusters of what you’ve been reading and learning.</p>
            </div>
            <button className="secondary" disabled={timelineLoading} onClick={() => void handleLoadTimeline()}>
              {timelineLoading ? "Loading..." : "Refresh"}
            </button>
          </div>
          <div className="timeline">
            {timeline?.weeks.length ? (
              timeline.weeks.map((week) => (
                <section key={week.week_start} className="timeline-week">
                  <h3>{week.week_start}</h3>
                  {week.topics.map((topic) => (
                    <article key={`${week.week_start}-${topic.label}`} className="topic-card">
                      <strong>{topic.label}</strong>
                      <span>{topic.count} pages</span>
                      <p>{topic.titles.join(" • ")}</p>
                    </article>
                  ))}
                </section>
              ))
            ) : (
              <p className="muted">Once pages are indexed, clustered topics will show up here.</p>
            )}
          </div>
        </section>
      )}

      {activeTab === "settings" && settings && (
        <section className="panel settings">
          <label className="field">
            <span>Server URL</span>
            <input
              value={settings.serverUrl}
              onChange={(event) => setSettings({ ...settings, serverUrl: event.target.value })}
            />
          </label>

          <label className="field">
            <span>Passphrase</span>
            <input
              type="password"
              value={settings.passphrase}
              onChange={(event) => setSettings({ ...settings, passphrase: event.target.value })}
              placeholder="Set once on first run, then reuse for every request"
            />
          </label>

          <label className="field">
            <span>Answering engine</span>
            <select
              value={settings.answerEngine}
              onChange={(event) =>
                setSettings({ ...settings, answerEngine: event.target.value as ExtensionSettings["answerEngine"] })
              }
            >
              <option value="local">Local Phi-3</option>
              <option value="anthropic">Anthropic API</option>
            </select>
          </label>

          {settings.answerEngine === "anthropic" ? (
            <label className="field">
              <span>Anthropic API key</span>
              <input
                type="password"
                value={settings.anthropicApiKey}
                onChange={(event) => setSettings({ ...settings, anthropicApiKey: event.target.value })}
                placeholder="Optional and off by default"
              />
            </label>
          ) : null}

          <label className="toggle">
            <input
              type="checkbox"
              checked={settings.pauseIndexing}
              onChange={(event) => setSettings({ ...settings, pauseIndexing: event.target.checked })}
            />
            <span>Pause indexing</span>
          </label>

          <label className="toggle">
            <input
              type="checkbox"
              checked={settings.excludeIncognito}
              onChange={(event) => setSettings({ ...settings, excludeIncognito: event.target.checked })}
            />
            <span>Exclude incognito tabs</span>
          </label>

          <label className="field">
            <span>Blocklist patterns ({blocklistCount})</span>
            <textarea
              rows={8}
              value={blocklistDraft}
              onChange={(event) => setBlocklistDraft(event.target.value)}
              placeholder="One wildcard pattern per line"
            />
          </label>

          <div className="actions">
            <button className="primary" disabled={loading} onClick={() => void handleSaveSettings()}>
              Save settings
            </button>
            <button className="secondary" disabled={loading || !settings.passphrase} onClick={() => void handleSetupPassphrase()}>
              {status?.configured ? "Verify passphrase" : "Initialize encrypted store"}
            </button>
            <button className="danger" disabled={loading} onClick={() => void handleWipe()}>
              Delete everything
            </button>
          </div>
          <p className="muted">
            SQLCipher: {status?.sqlcipher_enabled ? "enabled" : "not detected"} · Stored pages: {status?.pages ?? 0} ·
            Chunks: {status?.chunks ?? 0}
          </p>
        </section>
      )}
    </div>
  );
}

export default App;
