import type { ExtensionSettings, QueryResponse, ServerStatus, TimelineResponse } from "../types";

async function sendMessage<T>(message: Record<string, unknown>): Promise<T> {
  const response = await chrome.runtime.sendMessage(message);
  if (response?.ok === false) {
    throw new Error(response.error || "Unknown extension error");
  }
  return response as T;
}

export function getSettings() {
  return sendMessage<ExtensionSettings>({ type: "BHRAG_GET_SETTINGS" });
}

export function saveSettings(payload: Partial<ExtensionSettings>) {
  return sendMessage<ExtensionSettings>({ type: "BHRAG_SAVE_SETTINGS", payload });
}

export function getStatus() {
  return sendMessage<ServerStatus>({ type: "BHRAG_GET_STATUS" });
}

export function setupPassphrase(passphrase: string) {
  return sendMessage<ServerStatus>({ type: "BHRAG_SETUP_PASSPHRASE", passphrase });
}

export function queryServer(payload: {
  question: string;
  engine: "local" | "anthropic";
  anthropic_api_key?: string;
  top_k?: number;
}) {
  return sendMessage<QueryResponse>({ type: "BHRAG_QUERY", payload });
}

export function getTimeline(weeks = 12, anthropicApiKey?: string) {
  return sendMessage<TimelineResponse>({ type: "BHRAG_TIMELINE", weeks, anthropicApiKey });
}

export function wipeServer() {
  return sendMessage<{ deleted: boolean }>({ type: "BHRAG_WIPE" });
}
