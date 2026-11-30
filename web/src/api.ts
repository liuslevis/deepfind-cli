import type {
  ChatListResponse,
  ChatMode,
  ModelTarget,
  ProgressEvent,
  ResearchMode,
  WebChatDetail,
} from "./types";

const LEGACY_TOKEN_KEY = "deepfind_auth_token";
const CHAT_ID_PATTERN = /^chat_[a-zA-Z0-9_-]{1,64}$/;
const POLL_BASE_DELAY_MS = 3000;
const POLL_MAX_DELAY_MS = 30000;
const MALWARE_BLOCK_PAGE_MARKER =
  "The URL you are attempting to access has been flagged for malware and blocked";
const SERVICE_UNAVAILABLE_MESSAGE =
  "The selected model service is currently unavailable. Try again later or switch to another model.";

export class HttpError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "HttpError";
  }
}

function normalizeErrorMessage(message: string, contentType = ""): string {
  const trimmed = message.trim();
  if (
    trimmed.includes(MALWARE_BLOCK_PAGE_MARKER) ||
    contentType.toLowerCase().includes("text/html") ||
    /^<!doctype html\b/i.test(trimmed) ||
    /^<html\b/i.test(trimmed) ||
    /<(?:head|body|script)\b/i.test(trimmed)
  ) {
    return SERVICE_UNAVAILABLE_MESSAGE;
  }
  return trimmed;
}

function readLegacyToken(): string | null {
  try {
    return localStorage.getItem(LEGACY_TOKEN_KEY);
  } catch {
    return null;
  }
}

function removeLegacyToken(): void {
  try {
    localStorage.removeItem(LEGACY_TOKEN_KEY);
  } catch {
    /* ignore */
  }
}

async function readErrorMessage(response: Response): Promise<string> {
  const text = await response.text();
  if (!text) {
    return response.statusText || `Request failed (${response.status})`;
  }
  const contentType = response.headers.get("Content-Type") ?? "";
  if (contentType.toLowerCase().includes("text/html")) {
    return SERVICE_UNAVAILABLE_MESSAGE;
  }
  try {
    const parsed = JSON.parse(text) as {
      detail?: unknown;
      message?: unknown;
    };
    if (typeof parsed.detail === "string" && parsed.detail.trim()) {
      return normalizeErrorMessage(parsed.detail);
    }
    if (
      parsed.detail &&
      typeof parsed.detail === "object" &&
      "message" in parsed.detail &&
      typeof parsed.detail.message === "string"
    ) {
      return normalizeErrorMessage(parsed.detail.message);
    }
    if (typeof parsed.message === "string" && parsed.message.trim()) {
      return normalizeErrorMessage(parsed.message);
    }
  } catch {
    // Non-JSON error bodies should fall back to the raw response text.
  }
  return normalizeErrorMessage(text, contentType);
}

async function readJson<T>(response: Response): Promise<T> {
  if (!response.ok) {
    throw new HttpError(await readErrorMessage(response), response.status);
  }
  return (await response.json()) as T;
}

function parseEventBlock(block: string): ProgressEvent | null {
  const lines = block
    .split("\n")
    .map((line) => line.trimEnd())
    .filter(Boolean);
  if (lines.length === 0) {
    return null;
  }

  let type = "message";
  const dataLines: string[] = [];
  for (const line of lines) {
    if (line.startsWith("event:")) {
      type = line.slice("event:".length).trim();
      continue;
    }
    if (line.startsWith("data:")) {
      dataLines.push(line.slice("data:".length).trim());
    }
  }

  const payload = dataLines.join("\n");
  if (!payload) {
    return null;
  }
  const parsed = JSON.parse(payload) as { timestamp?: string; data?: Record<string, unknown> };
  const data = parsed.data ?? {};
  if (type === "error" && typeof data.message === "string") {
    data.message = normalizeErrorMessage(data.message);
  }
  return {
    type,
    timestamp: parsed.timestamp ?? new Date().toISOString(),
    data,
  };
}

export interface HealthResponse {
  status: string;
  requires_token: boolean;
}

export async function checkHealth(): Promise<HealthResponse> {
  const response = await fetch("/api/health");
  return readJson<HealthResponse>(response);
}

/** Exchange the access token for an HttpOnly session cookie; the token is never stored. */
export async function createSession(token: string): Promise<void> {
  const response = await fetch("/api/session", {
    method: "POST",
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!response.ok) {
    throw new HttpError(await readErrorMessage(response), response.status);
  }
}

export async function deleteSession(): Promise<void> {
  const response = await fetch("/api/session", { method: "DELETE" });
  if (!response.ok) {
    throw new HttpError(await readErrorMessage(response), response.status);
  }
}

export type LegacyTokenMigration = "none" | "migrated" | "rejected" | "deferred";

/** Older builds kept the token in localStorage; trade it for a cookie and delete it. */
export async function migrateLegacyToken(): Promise<LegacyTokenMigration> {
  const token = readLegacyToken();
  if (!token) {
    return "none";
  }
  try {
    await createSession(token);
  } catch (error) {
    if (error instanceof HttpError && error.status === 401) {
      removeLegacyToken();
      return "rejected";
    }
    return "deferred";
  }
  removeLegacyToken();
  return "migrated";
}

export function parseChatDeepLink(search: string): string | null {
  const chatId = new URLSearchParams(search).get("chat");
  return chatId && CHAT_ID_PATTERN.test(chatId) ? chatId : null;
}

export function nextPollDelayMs(attempt: number): number {
  return Math.min(POLL_BASE_DELAY_MS * 2 ** Math.max(0, attempt), POLL_MAX_DELAY_MS);
}

export async function listChats(): Promise<ChatListResponse> {
  const response = await fetch("/api/chats");
  return readJson<ChatListResponse>(response);
}

export async function createChat(title?: string): Promise<WebChatDetail> {
  const response = await fetch("/api/chats", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(title ? { title } : {}),
  });
  const payload = await readJson<{ chat: WebChatDetail }>(response);
  return payload.chat;
}

export async function getChatDetail(chatId: string): Promise<{ chat: WebChatDetail; running: boolean }> {
  const response = await fetch(`/api/chats/${encodeURIComponent(chatId)}`);
  const payload = await readJson<{ chat: WebChatDetail; running?: boolean }>(response);
  return { chat: payload.chat, running: Boolean(payload.running) };
}

export async function getChat(chatId: string): Promise<WebChatDetail> {
  return (await getChatDetail(chatId)).chat;
}

export async function deleteChat(chatId: string): Promise<void> {
  const response = await fetch(`/api/chats/${chatId}`, {
    method: "DELETE",
  });
  if (!response.ok) {
    throw new HttpError(await readErrorMessage(response), response.status);
  }
}

export async function streamChatMessage(
  chatId: string,
  payload: {
    content: string;
    mode: ChatMode;
    model_target: ModelTarget;
    deep_mode?: boolean;
    research_mode?: ResearchMode;
    selected_tools?: string[];
  },
  onEvent: (event: ProgressEvent) => void,
  options?: { signal?: AbortSignal },
): Promise<void> {
  const response = await fetch(`/api/chats/${chatId}/messages/stream`, {
    method: "POST",
    headers: {
      Accept: "text/event-stream",
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
    signal: options?.signal,
  });
  if (!response.ok || !response.body) {
    throw new HttpError(await readErrorMessage(response), response.status);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

    while (buffer.includes("\n\n")) {
      const separatorIndex = buffer.indexOf("\n\n");
      const block = buffer.slice(0, separatorIndex);
      buffer = buffer.slice(separatorIndex + 2);
      const event = parseEventBlock(block);
      if (event) {
        onEvent(event);
      }
    }
  }

  const leftover = buffer.trim();
  if (leftover) {
    const event = parseEventBlock(leftover);
    if (event) {
      onEvent(event);
    }
  }
}
