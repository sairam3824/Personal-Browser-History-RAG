export type AnswerEngine = "local" | "anthropic";

export type ExtensionSettings = {
  serverUrl: string;
  pauseIndexing: boolean;
  excludeIncognito: boolean;
  answerEngine: AnswerEngine;
  anthropicApiKey: string;
  passphrase: string;
  blocklist: string[];
};

export type Citation = {
  url: string;
  title: string;
  snippet: string;
  retrieved_at: string;
};

export type QueryResponse = {
  answer: string;
  citations: Citation[];
};

export type TimelineTopic = {
  label: string;
  count: number;
  urls: string[];
  titles: string[];
};

export type TimelineWeek = {
  week_start: string;
  topics: TimelineTopic[];
};

export type TimelineResponse = {
  weeks: TimelineWeek[];
};

export type ServerStatus = {
  configured: boolean;
  sqlcipher_enabled: boolean;
  data_root: string;
  pages: number;
  chunks: number;
};
