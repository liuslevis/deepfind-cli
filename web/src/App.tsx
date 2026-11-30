import type { FormEvent, KeyboardEvent as ReactKeyboardEvent, ReactNode } from "react";
import { Children, isValidElement, memo, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import {
  checkHealth,
  createChat,
  createSession,
  deleteChat,
  getChatDetail,
  HttpError,
  listChats,
  migrateLegacyToken,
  nextPollDelayMs,
  parseChatDeepLink,
  streamChatMessage,
} from "./api";
import type {
  ActivityPhase,
  ActivitySummary,
  ArtifactLink,
  CitationLink,
  ChatMode,
  LocalModelInfo,
  ModelTarget,
  ProgressEvent,
  ResearchMode,
  ToolOption,
  TurnResult,
  WebChatDetail,
  WebChatSummary,
  WebMessage,
} from "./types";

const STORAGE_KEY = "deepfind.web.selected-chat";
const MERMAID_BLOCK_START =
  /^(flowchart|graph|sequenceDiagram|classDiagram|stateDiagram(?:-v2)?|erDiagram|journey|gantt|pie|mindmap|timeline|quadrantChart|requirementDiagram|gitGraph|C4Context|C4Container|C4Component|C4Dynamic|C4Deployment|xychart-beta|sankey-beta|block-beta)\b/;
const MERMAID_STRUCTURAL_LINE =
  /^(subgraph|end|style|classDef|class|linkStyle|click|section|accTitle|accDescr|title|todayMarker)\b/;
let mermaidPromise: Promise<typeof import("mermaid").default> | null = null;

interface ClientMessage extends Omit<WebMessage, "model_target"> {
  model_target?: ModelTarget;
  pending?: boolean;
  error?: string | null;
  activity?: ProgressEvent[];
}

interface ChatRuntime {
  messages: ClientMessage[];
  pending: boolean;
  error: string | null;
  abortController?: AbortController;
}

interface SourceGroup {
  label: string;
  links: Array<{
    key: string;
    href: string;
    ordinal: string;
    download: boolean;
  }>;
}

type TranscriptScrollTarget = "bottom" | "last-assistant-head";

const RESEARCH_EVENT_TYPES = ["worker_started", "iteration", "tool_call", "tool_result"] as const;

interface SlashCommandOption {
  command: string;
  description: string;
}

const SLASH_COMMANDS: SlashCommandOption[] = [
  {
    command: "/list-tool",
    description: "List all available tools and their descriptions.",
  },
];
const DEFAULT_MODEL_TARGET: ModelTarget = "deepseek";
const REMOTE_MODEL_TARGETS = ["deepseek", "qwen", "mimo", "minimax", "glm"] as const;
const FALLBACK_TOOL_OPTIONS: ToolOption[] = [
  {
    name: "rag_search",
    description: "Search the local investment-research knowledge base.",
    parameters: ["query"],
  },
  {
    name: "web_search",
    description: "Search the web for relevant sources.",
    parameters: ["engine", "query", "limit"],
  },
  {
    name: "web_fetch",
    description: "Fetch a web page and return a targeted Markdown summary.",
    parameters: ["url", "prompt"],
  },
  {
    name: "browser_fetch",
    description: "Render and fetch a web page that requires JavaScript, cookies, or manual verification.",
    parameters: ["url", "prompt", "headless"],
  },
  { name: "arxiv_search", description: "Search arXiv papers.", parameters: ["query", "limit"] },
  {
    name: "paper_search",
    description: "Search arXiv and return detailed paper metadata and links.",
    parameters: ["query", "limit"],
  },
  {
    name: "read_paper",
    description: "Fetch and analyze an arXiv paper for a specific question.",
    parameters: ["paper_html_url", "query"],
  },
  {
    name: "twitter_search",
    description: "Search posts on X.",
    parameters: ["query", "max_results", "tab"],
  },
  {
    name: "x_search",
    description: "Search posts on X. Alias of twitter_search.",
    parameters: ["query", "max_results", "tab"],
  },
  { name: "twitter_read", description: "Read one X post by URL or ID.", parameters: ["ref"] },
  {
    name: "search_x_user_posts",
    description: "Get recent posts from an X user.",
    parameters: ["username", "max_results", "exclude"],
  },
  { name: "zhihu_search", description: "Search Zhihu.", parameters: ["query", "limit"] },
  {
    name: "boss_search",
    description: "Search BOSS Zhipin job postings.",
    parameters: ["query", "city", "experience", "degree", "salary", "industry", "page", "limit"],
  },
  {
    name: "boss_detail",
    description: "Read one BOSS Zhipin job posting.",
    parameters: ["security_id"],
  },
  {
    name: "boss_chatlist",
    description: "List BOSS Zhipin chat threads.",
    parameters: ["page", "limit", "job_id"],
  },
  {
    name: "boss_send",
    description: "Send a message in a BOSS Zhipin chat.",
    parameters: ["uid", "text"],
  },
  {
    name: "xhs_search",
    description: "Search Xiaohongshu notes.",
    parameters: ["query", "page", "sort", "note_type"],
  },
  {
    name: "xhs_read",
    description: "Read one Xiaohongshu note.",
    parameters: ["ref", "xsec_token"],
  },
  {
    name: "xhs_read_cmt",
    description: "Read comments from one Xiaohongshu note.",
    parameters: ["ref", "xsec_token", "cursor", "fetch_all"],
  },
  {
    name: "xhs_transcribe_full",
    description: "Read a Xiaohongshu note and fully transcribe video audio when present.",
    parameters: ["ref", "xsec_token"],
  },
  {
    name: "xhs_user_posts",
    description: "List posts from a Xiaohongshu user.",
    parameters: ["user_id", "cursor"],
  },
  {
    name: "bili_search",
    description: "Search Bilibili videos.",
    parameters: ["query", "page", "limit"],
  },
  {
    name: "bili_get_user_videos",
    description: "List videos uploaded by a Bilibili user.",
    parameters: ["uid", "order", "page", "limit"],
  },
  {
    name: "bili_transcribe",
    description: "Transcribe Bilibili video audio and summarize it for a query.",
    parameters: ["bili_id", "query"],
  },
  {
    name: "bili_transcribe_full",
    description: "Return the full transcript of a Bilibili video.",
    parameters: ["bili_id"],
  },
  {
    name: "bili_summary",
    description: "Summarize a Bilibili video into assets/video/bili/<BVID>/text/summary.md.",
    parameters: ["bili_id", "title", "focus", "refresh"],
  },
  {
    name: "gen_img",
    description: "Generate an image and save it locally.",
    parameters: ["prompt", "aspect_ratio", "image_size"],
  },
  {
    name: "gen_slides",
    description: "Generate or edit an HTML slide deck.",
    parameters: ["prompt", "slide_count", "template_name", "html_path"],
  },
  {
    name: "send_kindle",
    description: "Email local files to the configured Kindle address over SMTP.",
    parameters: ["file_paths", "title", "subject", "body", "to"],
  },
];
function legacyDefaultEnabled(name: string): boolean {
  if (name === "gen_img" || name === "gen_slides" || name === "zhihu_search" || name === "x_search") {
    return false;
  }
  return !name.startsWith("xhs_") && !name.startsWith("boss_");
}

// The server decides via `default_enabled`; the name rule only covers the
// offline fallback list and servers that predate the field.
function defaultSelectedTools(tools: ToolOption[]): string[] {
  return tools
    .filter((tool) => tool.default_enabled ?? legacyDefaultEnabled(tool.name))
    .map((tool) => tool.name);
}

const DEFAULT_SELECTED_TOOLS = defaultSelectedTools(FALLBACK_TOOL_OPTIONS);

function toolLabel(name: string): string {
  const labels: Record<string, string> = {
    rag_search: "RAG Search",
    web_search: "Web Search",
    web_fetch: "Web Fetch",
    browser_fetch: "Browser Fetch",
    x_search: "X Search",
    twitter_search: "Twitter Search",
    twitter_read: "Twitter Read",
    search_x_user_posts: "X User Posts",
    xhs_search: "Xiaohongshu Search",
    xhs_read: "Xiaohongshu Read",
    xhs_read_cmt: "Xiaohongshu Comments",
    xhs_transcribe_full: "Xiaohongshu Transcribe",
    xhs_user_posts: "Xiaohongshu User Posts",
    bili_search: "Bilibili Search",
    bili_get_user_videos: "Bilibili User Videos",
    bili_transcribe: "Bilibili Transcribe",
    bili_transcribe_full: "Bilibili Full Transcript",
    bili_summary: "Bilibili Summary Doc",
    gen_img: "Generate Image",
    gen_slides: "Generate Slides",
    send_kindle: "Send to Kindle",
  };
  return labels[name] ?? name.split("_").map((part) => `${part[0]?.toUpperCase() ?? ""}${part.slice(1)}`).join(" ");
}

function toolTitle(tool: ToolOption): string {
  const signature = `${tool.name}(${tool.parameters.join(", ")})`;
  return tool.description ? `${tool.description}\n\n${signature}` : signature;
}

function normalizeModelTarget(target: ModelTarget | "cloud" | null | undefined): ModelTarget {
  if (
    target === "gpu" ||
    target === "mimo" ||
    target === "minimax" ||
    target === "glm" ||
    target === "deepseek" ||
    target === "qwen"
  ) {
    return target;
  }
  return DEFAULT_MODEL_TARGET;
}

function availableModelTargets(gpuAvailable: boolean): ModelTarget[] {
  return gpuAvailable ? [...REMOTE_MODEL_TARGETS, "gpu"] : [...REMOTE_MODEL_TARGETS];
}

function nextModelTarget(current: ModelTarget, gpuAvailable: boolean): ModelTarget {
  const options = availableModelTargets(gpuAvailable);
  const currentIndex = options.indexOf(normalizeModelTarget(current));
  if (currentIndex === -1) {
    return options[0] ?? DEFAULT_MODEL_TARGET;
  }
  return options[(currentIndex + 1) % options.length] ?? DEFAULT_MODEL_TARGET;
}

function normalizeSlashValue(value: string): string {
  return value.trimStart().toLowerCase();
}

function matchSlashCommands(value: string): SlashCommandOption[] {
  const normalized = normalizeSlashValue(value);
  if (!normalized.startsWith("/")) {
    return [];
  }
  return SLASH_COMMANDS.filter((item) => item.command.startsWith(normalized));
}

function resolveSlashCommand(value: string, matches: SlashCommandOption[], selectedIndex: number): string {
  const trimmed = value.trim();
  const normalized = trimmed.toLowerCase();
  const exactMatch = matches.find((item) => item.command === normalized);
  if (exactMatch) {
    return exactMatch.command;
  }
  return matches[Math.min(selectedIndex, matches.length - 1)]?.command ?? trimmed;
}

function storageGetItem(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function storageSetItem(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // Ignore storage failures so the chat UI still works in constrained browsers/tests.
  }
}

function storageRemoveItem(key: string): void {
  try {
    window.localStorage.removeItem(key);
  } catch {
    // Ignore storage failures so the chat UI still works in constrained browsers/tests.
  }
}

function isStandalonePwa(): boolean {
  if (typeof window === "undefined") {
    return false;
  }

  const navigatorWithStandalone = window.navigator as Navigator & { standalone?: boolean };
  if (navigatorWithStandalone.standalone === true) {
    return true;
  }

  return typeof window.matchMedia === "function" && window.matchMedia("(display-mode: standalone)").matches;
}

function modeLabel(mode: ChatMode | null): string {
  if (mode === "expert") {
    return "4 Agents";
  }
  return "1 Agent";
}

function researchModeLabel(mode: ResearchMode): string {
  if (mode === "deep_research") {
    return "Deep Research";
  }
  if (mode === "chat") {
    return "Chat";
  }
  return "Research";
}

function modelTargetButtonLabel(target: ModelTarget): string {
  if (target === "gpu") {
    return "GPU";
  }
  if (target === "mimo") {
    return "Mimo";
  }
  if (target === "minimax") {
    return "Minimax";
  }
  if (target === "glm") {
    return "GLM";
  }
  if (target === "deepseek") {
    return "DeepSeek";
  }
  return "Qwen";
}

function modelTargetButtonTitle(target: ModelTarget, localModel: LocalModelInfo | null): string {
  if (target === "gpu") {
    return localModel?.model ? `${localModel.model} via Ollama` : "Local GPU model";
  }
  if (target === "mimo") {
    return "Xiaomi Mimo API";
  }
  if (target === "minimax") {
    return "MiniMax API";
  }
  if (target === "glm") {
    return "GLM (Zhipu AI) API";
  }
  if (target === "deepseek") {
    return "DeepSeek Responses API";
  }
  return "Qwen API";
}

function messageModelLabel(modelTarget: ModelTarget | undefined, modelLabel: string | undefined): string | null {
  if (modelTarget === "gpu") {
    return modelLabel ? `GPU: ${modelLabel}` : "GPU";
  }
  if (modelTarget === "mimo") {
    return modelLabel ? `Mimo: ${modelLabel}` : "Mimo";
  }
  if (modelTarget === "minimax") {
    return modelLabel ? `Minimax: ${modelLabel}` : "Minimax";
  }
  if (modelTarget === "glm") {
    return modelLabel ? `GLM: ${modelLabel}` : "GLM";
  }
  if (modelTarget === "deepseek") {
    return modelLabel ? `DeepSeek: ${modelLabel}` : "DeepSeek";
  }
  if (modelTarget === "qwen") {
    return modelLabel ? `Qwen: ${modelLabel}` : "Qwen";
  }
  return null;
}

function summarize(text: string, width = 56): string {
  const clean = text.trim().replace(/\s+/g, " ");
  if (clean.length <= width) {
    return clean;
  }
  return `${clean.slice(0, width - 1).trimEnd()}...`;
}

function readString(value: unknown): string | null {
  if (typeof value !== "string") {
    return null;
  }
  const trimmed = value.trim();
  return trimmed ? trimmed : null;
}

function describeToolCall(data: Record<string, unknown>): string {
  const agentName = String(data.name ?? "agent");
  const toolName = String(data.tool_name ?? "tool");
  const argumentsValue =
    typeof data.arguments === "object" && data.arguments !== null
      ? (data.arguments as Record<string, unknown>)
      : null;

  if (toolName === "web_search") {
    const query = readString(argumentsValue?.query);
    if (query) {
      return `${agentName} called web_search for "${summarize(query, 72)}"`;
    }
  }

  return `${agentName} called ${toolName}`;
}

function displayAgentName(value: unknown): string {
  const name = String(value ?? "agent");
  switch (name) {
    case "lead-plan":
      return "Lead planner";
    case "lead-synthesis":
      return "Lead synthesis";
    case "lead-final":
      return "Lead agent";
    default:
      return name;
  }
}

function shouldHideActivityEvent(event: ProgressEvent): boolean {
  if (event.type !== "tool_result") {
    return false;
  }

  const toolName = String(event.data.tool_name ?? "");
  const status = String(event.data.status ?? "");
  return toolName === "web_search" && status === "ok";
}

function pluralize(count: number, singular: string, plural = `${singular}s`): string {
  return `${count} ${count === 1 ? singular : plural}`;
}

interface AnsiStyleState {
  color: string | null;
  bold: boolean;
  dim: boolean;
}

const ANSI_COLOR_STYLES: Record<number, string> = {
  31: "#ff7b7b",
  32: "#8ad86c",
  33: "#ffd479",
  34: "#7fb7ff",
  35: "#d7a6ff",
  36: "#7ce8ff",
};

function escapeHtml(text: string): string {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function styleToCss(state: AnsiStyleState): string {
  const parts: string[] = [];
  if (state.color) {
    parts.push(`color: ${state.color}`);
  }
  if (state.bold) {
    parts.push("font-weight: 700");
  }
  if (state.dim) {
    parts.push("opacity: 0.72");
  }
  return parts.join("; ");
}

function updateAnsiStyle(state: AnsiStyleState, code: number): AnsiStyleState {
  if (code === 0) {
    return { color: null, bold: false, dim: false };
  }
  if (code === 1) {
    return { ...state, bold: true };
  }
  if (code === 2) {
    return { ...state, dim: true };
  }
  if (code === 22) {
    return { ...state, bold: false, dim: false };
  }
  if (code === 39) {
    return { ...state, color: null };
  }
  if (code in ANSI_COLOR_STYLES) {
    return { ...state, color: ANSI_COLOR_STYLES[code] };
  }
  return state;
}

function ansiToHtml(text: string): string {
  const pattern = /\x1b\[([0-9;]*)m/g;
  let cursor = 0;
  let html = "";
  let state: AnsiStyleState = { color: null, bold: false, dim: false };

  function appendChunk(chunk: string): void {
    if (!chunk) {
      return;
    }
    const escaped = escapeHtml(chunk);
    const css = styleToCss(state);
    html += css ? `<span style="${css}">${escaped}</span>` : escaped;
  }

  for (const match of text.matchAll(pattern)) {
    const index = match.index ?? 0;
    appendChunk(text.slice(cursor, index));
    const codes = (match[1] || "0")
      .split(";")
      .map((value) => Number.parseInt(value || "0", 10))
      .filter((value) => Number.isFinite(value));
    for (const code of codes) {
      state = updateAnsiStyle(state, code);
    }
    cursor = index + match[0].length;
  }

  appendChunk(text.slice(cursor));
  return html;
}

function messageFromServer(message: WebMessage): ClientMessage {
  return {
    ...message,
    key_points: message.key_points ?? [],
    citations: message.citations ?? [],
    model_target: normalizeModelTarget(message.model_target),
    model_label: message.model_label ?? "",
    activity: [],
    error: null,
    pending: false,
  };
}

function createClientMessageId(): string {
  const cryptoApi = globalThis.crypto;
  if (cryptoApi && typeof cryptoApi.randomUUID === "function") {
    return cryptoApi.randomUUID();
  }
  return `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
}

function getMermaid() {
  if (!mermaidPromise) {
    mermaidPromise = import("mermaid")
      .then(({ default: loadedMermaid }) => {
        loadedMermaid.initialize({
          startOnLoad: false,
          theme: "dark",
          securityLevel: "strict",
          fontFamily: '"IBM Plex Mono", monospace',
        });
        return loadedMermaid;
      })
      .catch((error) => {
        mermaidPromise = null;
        throw error;
      });
  }
  return mermaidPromise;
}

function flattenNodeText(node: ReactNode): string {
  return Children.toArray(node)
    .map((child) => {
      if (typeof child === "string" || typeof child === "number") {
        return String(child);
      }
      if (isValidElement<{ children?: ReactNode }>(child)) {
        return flattenNodeText(child.props.children ?? "");
      }
      return "";
    })
    .join("");
}

function extractMermaidChart(children: ReactNode): string | null {
  const child = Array.isArray(children) ? children[0] : children;
  if (!isValidElement<{ className?: string; children?: ReactNode }>(child)) {
    return null;
  }

  const className = typeof child.props.className === "string" ? child.props.className : "";
  const chart = flattenNodeText(child.props.children ?? "").replace(/\n$/, "");
  if (!chart.trim()) {
    return null;
  }

  if (/\blanguage-mermaid\b/.test(className) || MERMAID_BLOCK_START.test(chart.trimStart())) {
    return chart;
  }
  return null;
}

function looksLikeMermaidContinuation(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed) {
    return false;
  }
  return (
    MERMAID_BLOCK_START.test(trimmed) ||
    MERMAID_STRUCTURAL_LINE.test(trimmed) ||
    /^\d{4}-\d{2}-\d{2}\s*:/.test(trimmed) ||
    /-->|---|==>|-.->|:::/.test(trimmed)
  );
}

function normalizeMermaidMarkdown(body: string): string {
  if (!body.trim()) {
    return body;
  }

  const lines = body.split("\n");
  const normalized: string[] = [];
  let insideFence = false;

  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index];
    const trimmed = line.trim();

    if (/^```/.test(trimmed)) {
      insideFence = !insideFence;
      normalized.push(line);
      continue;
    }

    if (!insideFence && MERMAID_BLOCK_START.test(trimmed)) {
      const block = [line];
      while (index + 1 < lines.length && looksLikeMermaidContinuation(lines[index + 1])) {
        index += 1;
        block.push(lines[index]);
      }
      normalized.push("```mermaid", ...block, "```");
      continue;
    }

    normalized.push(line);
  }

  return normalized.join("\n");
}

function MermaidBlock({ chart }: { chart: string }) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const renderIdRef = useRef(`mermaid_${createClientMessageId().replace(/[^a-zA-Z0-9_-]/g, "_")}`);
  const [svg, setSvg] = useState("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function renderChart() {
      try {
        const mermaid = await getMermaid();
        const { svg: nextSvg, bindFunctions } = await mermaid.render(renderIdRef.current, chart);
        if (cancelled) {
          return;
        }
        setSvg(nextSvg);
        setError(null);
        requestAnimationFrame(() => {
          if (cancelled) {
            return;
          }
          const container = containerRef.current;
          if (container) {
            bindFunctions?.(container);
          }
        });
      } catch (cause) {
        if (cancelled) {
          return;
        }
        setSvg("");
        setError(cause instanceof Error ? cause.message : "Unable to render Mermaid diagram");
      }
    }

    void renderChart();
    return () => {
      cancelled = true;
    };
  }, [chart]);

  return (
    <figure className="mermaid-block" aria-label="Mermaid diagram">
      {svg ? (
        <div
          ref={containerRef}
          className="mermaid-block__diagram"
          dangerouslySetInnerHTML={{ __html: svg }}
        />
      ) : null}
      {!svg && !error ? (
        <div className="mermaid-block__status" aria-busy="true">
          Rendering diagram...
        </div>
      ) : null}
      {error ? (
        <div className="mermaid-block__fallback">
          <p>Mermaid render failed: {error}</p>
          <pre>
            <code>{chart}</code>
          </pre>
        </div>
      ) : null}
    </figure>
  );
}

function newClientMessage(
  role: "user" | "assistant",
  content: string,
  mode: ChatMode,
  researchMode: ResearchMode,
  modelTarget: ModelTarget,
  modelLabel: string,
): ClientMessage {
  return {
    id: `local_${createClientMessageId()}`,
    role,
    content,
    created_at: new Date().toISOString(),
    mode,
    research_mode: researchMode,
    model_target: modelTarget,
    model_label: modelLabel,
    sources: [],
    artifacts: [],
    key_points: [],
    citations: [],
    pending: role === "assistant",
    error: null,
    activity: [],
  };
}

function describeEvent(event: ProgressEvent): string {
  const { data } = event;
  switch (event.type) {
    case "run_started":
      return `Run started with ${String(data.num_agent ?? "?")} agents`;
    case "plan_ready":
      return `Planner split the work into ${Array.isArray(data.tasks) ? data.tasks.length : 0} tasks`;
    case "worker_started":
      return `${displayAgentName(data.name ?? "worker")} started ${String(data.task ?? "research")}`;
    case "iteration":
      if (data.status === "done") {
        return `${displayAgentName(data.name ?? "agent")} finished round ${String(data.iteration ?? "?")}`;
      }
      return `${displayAgentName(data.name ?? "agent")} entered round ${String(data.iteration ?? "?")}`;
    case "tool_call":
      return describeToolCall(data);
    case "tool_result":
      return `${String(data.tool_name ?? "tool")} ${String(data.status ?? "done")}${data.summary ? `: ${String(data.summary)}` : ""}`;
    case "synthesize_started":
      return `Lead agent is merging ${String(data.report_count ?? "?")} reports`;
    case "answer_delta":
      return "Answer is streaming in";
    case "answer_final":
      return "Answer complete";
    case "error":
      return String(data.message ?? "Something went wrong");
    case "done":
      return "Run finished";
    default:
      return event.type;
  }
}

function phaseLabel(phase: ActivityPhase): string {
  switch (phase) {
    case "planning":
      return "Planning";
    case "researching":
      return "Researching";
    case "synthesizing":
      return "Synthesizing";
    case "complete":
      return "Complete";
    case "error":
      return "Error";
    default:
      return phase;
  }
}

function toCount(value: unknown): number | null {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value;
  }
  if (typeof value === "string" && value.trim()) {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) {
      return parsed;
    }
  }
  return null;
}

function latestEventOfTypes(activity: ProgressEvent[], types: readonly string[]): ProgressEvent | null {
  for (let index = activity.length - 1; index >= 0; index -= 1) {
    if (types.includes(activity[index].type)) {
      return activity[index];
    }
  }
  return null;
}

function hiddenCountLabel(count: number): string {
  return `${pluralize(count, "update")} hidden`;
}

function buildActivitySummary(activity: ProgressEvent[]): ActivitySummary | null {
  if (activity.length === 0) {
    return null;
  }

  let numAgent = 0;
  let taskCount = 0;
  let workerCount = 0;
  let iterationCount = 0;
  let toolCallCount = 0;
  let toolResultCount = 0;
  let reportCount = 0;

  for (const event of activity) {
    if (event.type === "run_started") {
      numAgent = toCount(event.data.num_agent) ?? numAgent;
      continue;
    }
    if (event.type === "plan_ready") {
      taskCount = Array.isArray(event.data.tasks) ? event.data.tasks.length : taskCount;
      continue;
    }
    if (event.type === "worker_started") {
      workerCount += 1;
      continue;
    }
    if (event.type === "iteration") {
      iterationCount += 1;
      continue;
    }
    if (event.type === "tool_call") {
      toolCallCount += 1;
      continue;
    }
    if (event.type === "tool_result") {
      toolResultCount += 1;
      continue;
    }
    if (event.type === "synthesize_started") {
      reportCount = toCount(event.data.report_count) ?? reportCount;
    }
  }

  const errorEvent = latestEventOfTypes(activity, ["error"]);
  if (errorEvent) {
    return {
      phase: "error",
      label: phaseLabel("error"),
      text: summarize(String(errorEvent.data.message ?? describeEvent(errorEvent)), 96),
      hiddenCount: activity.length,
    };
  }

  const answerFinalEvent = latestEventOfTypes(activity, ["answer_final"]);
  const doneEvent = latestEventOfTypes(activity, ["done"]);
  if (answerFinalEvent || doneEvent) {
    const usage: string[] = [];
    if (workerCount > 0) {
      usage.push(pluralize(workerCount, "worker"));
    }
    if (toolCallCount > 0) {
      usage.push(pluralize(toolCallCount, "tool call"));
    }
    const latest = summarize(describeEvent(answerFinalEvent ?? doneEvent ?? activity[activity.length - 1]), 84);
    return {
      phase: "complete",
      label: phaseLabel("complete"),
      text: usage.length > 0 ? `${usage.join(" / ")} used. Latest: ${latest}` : latest,
      hiddenCount: activity.length,
    };
  }

  const synthesizeEvent = latestEventOfTypes(activity, ["synthesize_started"]);
  if (synthesizeEvent) {
    const text =
      reportCount > 0
        ? `Merging ${pluralize(reportCount, "report")} into the final answer`
        : summarize(describeEvent(synthesizeEvent), 96);
    return {
      phase: "synthesizing",
      label: phaseLabel("synthesizing"),
      text,
      hiddenCount: activity.length,
    };
  }

  const researchEvent = latestEventOfTypes(activity, RESEARCH_EVENT_TYPES);
  if (researchEvent) {
    const counters: string[] = [];
    if (workerCount > 0) {
      counters.push(pluralize(workerCount, "worker"));
    }
    if (toolCallCount > 0) {
      counters.push(pluralize(toolCallCount, "tool call"));
    } else if (toolResultCount > 0) {
      counters.push(pluralize(toolResultCount, "tool result"));
    } else if (iterationCount > 0) {
      counters.push(pluralize(iterationCount, "research update"));
    }
    const lead = counters.length > 0 ? `${counters.join(" / ")} in flight.` : "Collecting evidence.";
    return {
      phase: "researching",
      label: phaseLabel("researching"),
      text: `${lead} Latest: ${summarize(describeEvent(researchEvent), 84)}`,
      hiddenCount: activity.length,
    };
  }

  const planningEvent = latestEventOfTypes(activity, ["plan_ready", "run_started"]) ?? activity[activity.length - 1];
  const planningLead =
    taskCount > 0
      ? `${pluralize(taskCount, "task")} outlined${numAgent > 0 ? ` for ${pluralize(numAgent, "agent")}` : ""}`
      : numAgent > 0
        ? `${pluralize(numAgent, "agent")} online`
        : "Preparing the run";
  return {
    phase: "planning",
    label: phaseLabel("planning"),
    text: planningEvent.type === "plan_ready" && taskCount > 0 ? planningLead : `${planningLead}. Latest: ${summarize(describeEvent(planningEvent), 84)}`,
    hiddenCount: activity.length,
  };
}

function sourceLabel(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./, "");
  } catch {
    return url;
  }
}

function groupSources(sources: string[]): SourceGroup[] {
  const grouped = new Map<string, SourceGroup["links"]>();
  for (const [index, source] of sources.entries()) {
    const label = sourceLabel(source);
    const existing = grouped.get(label);
    if (existing) {
      existing.push({
        key: source,
        href: source,
        ordinal: String(index + 1),
        download: false,
      });
      continue;
    }
    grouped.set(label, [
      {
        key: source,
        href: source,
        ordinal: String(index + 1),
        download: false,
      },
    ]);
  }
  return Array.from(grouped, ([label, links]) => ({ label, links }));
}

function groupCitations(citations: CitationLink[]): SourceGroup[] {
  const grouped = new Map<string, SourceGroup["links"]>();
  for (const [index, citation] of citations.entries()) {
    const isRag = citation.url.startsWith("rag://");
    const label = isRag ? citation.publisher || "RAG knowledge base" : sourceLabel(citation.canonical_url || citation.url);
    const ordinal = citationOrdinal(citation.id, index + 1);
    const existing = grouped.get(label);
    const link = {
      key: citation.id,
      href: citationHref(citation),
      ordinal,
      download: isRag,
    };
    if (existing) {
      existing.push(link);
      continue;
    }
    grouped.set(label, [link]);
  }
  return Array.from(grouped, ([label, links]) => ({ label, links }));
}

function hasReferenceSection(markdown: string): boolean {
  return /^\s{0,3}#{1,6}\s*Reference(?:s)?\s*$/im.test(markdown);
}

function buildCitationLookup(citations: CitationLink[]): Map<string, CitationLink> {
  return new Map(citations.map((citation) => [citation.id, citation]));
}

function citationOrdinal(citationId: string, fallbackIndex: number): string {
  const match = citationId.match(/\d+/);
  if (!match) {
    return String(fallbackIndex);
  }
  const parsed = Number.parseInt(match[0], 10);
  return Number.isFinite(parsed) ? String(parsed) : String(fallbackIndex);
}

function citationDisplayText(citation: CitationLink): string {
  if (citation.url.startsWith("rag://")) {
    const title = decodedRagTitle(citation);
    return title
      ? `${citation.publisher || "RAG knowledge base"}: ${title}`
      : citation.publisher || "RAG knowledge base";
  }
  const hostname = sourceLabel(citation.canonical_url || citation.url);
  if (citation.title) {
    return `${hostname}: ${citation.title}`;
  }
  return hostname;
}

function decodedRagTitle(citation: CitationLink): string {
  if (citation.title) {
    try {
      return decodeURIComponent(citation.title);
    } catch {
      return citation.title;
    }
  }
  try {
    const pathname = new URL(citation.url).pathname;
    const filename = pathname.split("/").filter(Boolean).at(-1) ?? pathname;
    return decodeURIComponent(filename);
  } catch {
    return citation.url;
  }
}

function citationHref(citation: CitationLink): string {
  if (!citation.url.startsWith("rag://")) {
    return citation.url;
  }
  return `/api/rag/files?citation=${encodeURIComponent(citation.url)}`;
}

function pointConfidenceLabel(confidence: string): string {
  const normalized = confidence.trim().toLowerCase();
  if (normalized === "high") {
    return "High confidence";
  }
  if (normalized === "low") {
    return "Low confidence";
  }
  return "Medium confidence";
}

type ChatLike = Pick<WebChatDetail, "id" | "title" | "created_at" | "updated_at"> & {
  messages: Array<{ content: string }>;
};

function summaryFromChat(chat: ChatLike): WebChatSummary {
  const preview = chat.messages.length > 0 ? summarize(chat.messages[chat.messages.length - 1].content, 72) : "";
  return {
    id: chat.id,
    title: chat.title,
    created_at: chat.created_at,
    updated_at: chat.updated_at,
    preview,
  };
}

function upsertSummary(list: WebChatSummary[], next: WebChatSummary): WebChatSummary[] {
  const merged = [next, ...list.filter((item) => item.id !== next.id)];
  return merged.sort((left, right) => right.updated_at.localeCompare(left.updated_at));
}

function sidebarTitle(title: string): string {
  return summarize(title, 32);
}

const ActivityPanel = memo(function ActivityPanel({
  activity,
  pending,
}: {
  activity: ProgressEvent[];
  pending: boolean;
}) {
  const summaryActivity = activity.filter(
    (event) => event.type !== "console_line" && !shouldHideActivityEvent(event),
  );
  const consoleLines = activity.flatMap((event) => {
    if (event.type !== "console_line" || typeof event.data.text !== "string") {
      return [];
    }
    return [event.data.text];
  });
  const summary = buildActivitySummary(summaryActivity);
  if (!summary) {
    return null;
  }
  const hiddenCount = consoleLines.length > 0 ? consoleLines.length : summary.hiddenCount;
  const consoleHtml = ansiToHtml(consoleLines.join("\n"));

  return (
    <div className={`activity-panel activity-panel--${summary.phase}`}>
      <div className="activity-summary" aria-live={pending ? "polite" : "off"}>
        <span className={`activity-summary__phase activity-summary__phase--${summary.phase}`}>{summary.label}</span>
        <span className="activity-summary__text">{summary.text}</span>
        <span className="activity-summary__count">{hiddenCountLabel(hiddenCount)}</span>
      </div>

      {consoleLines.length > 0 ? (
        <details className="activity-trace">
          <summary>View detailed trace</summary>
          <pre className="activity-terminal" data-testid="activity-terminal">
            <code
              className="activity-terminal__content"
              dangerouslySetInnerHTML={{ __html: consoleHtml }}
            />
          </pre>
        </details>
      ) : null}
    </div>
  );
});

ActivityPanel.displayName = "ActivityPanel";

function CollapsibleSection({
  title,
  count,
  children,
}: {
  title: string;
  count: number;
  children: ReactNode;
}) {
  return (
    <details className="message__structured message__structured--collapsible">
      <summary className="message__section-summary">
        <span className="message__section-title" role="heading" aria-level={3}>
          {title}
        </span>
        <span className="message__section-count">{count}</span>
      </summary>
      <div className="message__section-content">{children}</div>
    </details>
  );
}

function SlidesArtifact({ artifact }: { artifact: ArtifactLink }) {
  const wrapperRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = wrapperRef.current;
    if (!el) return;

    const handleWheel = (e: WheelEvent) => {
      const isMainlyVertical = Math.abs(e.deltaY) >= Math.abs(e.deltaX);
      if (!isMainlyVertical) return;

      // Prevent the parent page from scrolling vertically
      e.preventDefault();

      // Translate vertical wheel to left/right arrow keys inside the sandboxed iframe.
      // The iframe has an opaque origin, so we can only reach it with postMessage.
      const iframe = el.querySelector("iframe");
      const key = e.deltaY > 0 ? "ArrowRight" : "ArrowLeft";
      iframe?.contentWindow?.postMessage({ type: "deepfind:slides-nav", key }, "*");
    };

    el.addEventListener("wheel", handleWheel, { passive: false });
    return () => el.removeEventListener("wheel", handleWheel);
  }, []);

  return (
    <div ref={wrapperRef} className="artifact-slides-bubble">
      <iframe
        className="artifact-slides-iframe"
        src={artifact.url}
        title={artifact.label}
        sandbox="allow-scripts"
      />
      <div className="artifact-slides-bar">
        <strong>{artifact.label}</strong>
        <span className="artifact-card__path">{artifact.path}</span>
        <div className="artifact-slides-actions">
          <a href={artifact.url} target="_blank" rel="noreferrer" className="artifact-slides-btn">
            Open
          </a>
          <a href={artifact.url} download={artifact.label} className="artifact-slides-btn artifact-slides-btn--download">
            ↓ Download
          </a>
        </div>
      </div>
    </div>
  );
}

async function writeTextToClipboard(text: string): Promise<void> {
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }

  if (typeof document === "undefined" || typeof document.execCommand !== "function") {
    throw new Error("Clipboard API unavailable");
  }

  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.setAttribute("readonly", "true");
  textarea.style.position = "fixed";
  textarea.style.opacity = "0";
  textarea.style.pointerEvents = "none";
  document.body.append(textarea);
  textarea.select();
  textarea.setSelectionRange(0, text.length);

  const copied = document.execCommand("copy");
  textarea.remove();

  if (!copied) {
    throw new Error("Clipboard copy failed");
  }
}

function DownloadMarkdownButton({ text, filename }: { text: string; filename: string }) {
  function handleDownload() {
    if (!text.trim()) return;
    const blob = new Blob([text], { type: "text/markdown" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <button
      type="button"
      className="message__copy-button"
      onClick={handleDownload}
      aria-label="Download markdown"
      title="Download markdown"
    >
      Download
    </button>
  );
}

function CopyMarkdownButton({ text }: { text: string }) {
  const [status, setStatus] = useState<"idle" | "copied" | "error">("idle");
  const resetTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (resetTimerRef.current !== null) {
        window.clearTimeout(resetTimerRef.current);
      }
    };
  }, []);

  async function handleCopy() {
    if (!text.trim()) {
      return;
    }

    if (resetTimerRef.current !== null) {
      window.clearTimeout(resetTimerRef.current);
    }

    try {
      await writeTextToClipboard(text);
      setStatus("copied");
    } catch {
      setStatus("error");
    }

    resetTimerRef.current = window.setTimeout(() => {
      setStatus("idle");
      resetTimerRef.current = null;
    }, 2000);
  }

  const label = status === "copied" ? "Copied" : status === "error" ? "Copy failed" : "Copy";

  return (
    <button
      type="button"
      className={`message__copy-button${status === "copied" ? " message__copy-button--success" : ""}`}
      onClick={() => void handleCopy()}
      aria-label="Copy markdown"
      title="Copy markdown"
    >
      {label}
    </button>
  );
}

const MessageCard = memo(function MessageCard({
  message,
  firstUserQuery,
}: {
  message: ClientMessage;
  firstUserQuery?: string;
}) {
  const body = message.content || (message.pending ? "Thinking through the web..." : "");
  const markdownBody = normalizeMermaidMarkdown(body);
  const citations = message.citations ?? [];
  const citationLookup = buildCitationLookup(citations);
  const citationOrdinals = new Map(citations.map((citation, index) => [citation.id, citationOrdinal(citation.id, index + 1)]));
  const hasInlineReferences = hasReferenceSection(markdownBody);
  const referenceGroups = citations.length > 0 ? groupCitations(citations) : groupSources(message.sources);
  const referenceCount = referenceGroups.reduce((total, group) => total + group.links.length, 0);
  const keyPoints = message.key_points ?? [];
  const copyableMarkdown = message.role === "assistant" ? message.content.trim() : "";
  const downloadFilename = firstUserQuery
    ? `${firstUserQuery.trim().replace(/[^\w\s-]/g, "").replace(/\s+/g, "-").slice(0, 80)}.md`
    : "response.md";
  return (
    <article
      className={`message message--${message.role}${message.pending ? " message--pending" : ""}`}
      data-message-id={message.id}
      data-message-role={message.role}
    >
      <div className="message__meta">
        <span className="message__author">{message.role === "assistant" ? "DeepFind" : "You"}</span>
        {message.role === "assistant" && message.research_mode ? (
          <span className="message__mode">{researchModeLabel(message.research_mode)}</span>
        ) : null}
        {message.role === "assistant" && message.mode && message.research_mode !== "chat" ? (
          <span className="message__mode">{modeLabel(message.mode)}</span>
        ) : null}
        {message.role === "assistant" && messageModelLabel(message.model_target, message.model_label) ? (
          <span className="message__mode">{messageModelLabel(message.model_target, message.model_label)}</span>
        ) : null}
        {message.role === "assistant" && copyableMarkdown ? (
          <>
            <span className="message__meta-spacer" />
            <DownloadMarkdownButton text={copyableMarkdown} filename={downloadFilename} />
            <CopyMarkdownButton text={copyableMarkdown} />
          </>
        ) : null}
      </div>

      {message.role === "assistant" ? (
        <div className="message__body markdown">
          <ReactMarkdown
            remarkPlugins={[remarkGfm]}
            components={{
              a: ({ ...props }) => <a {...props} target="_blank" rel="noreferrer" />,
              table: ({ children, ...props }) => (
                <div className="markdown-table-scroll">
                  <table {...props}>{children}</table>
                </div>
              ),
              pre: ({ children, ...props }) => {
                const chart = extractMermaidChart(children);
                if (chart) {
                  return <MermaidBlock chart={chart} />;
                }
                return <pre {...props}>{children}</pre>;
              },
            }}
          >
            {markdownBody}
          </ReactMarkdown>
        </div>
      ) : (
        <p className="message__body message__body--plain">{body}</p>
      )}

      {message.role === "assistant" && keyPoints.length > 0 ? (
        <CollapsibleSection title="Key Points" count={keyPoints.length}>
          <ol className="key-point-list">
            {keyPoints.map((point, index) => (
              <li key={`${point.text}_${index}`} className="key-point-card">
                <p className="key-point-card__text">{point.text}</p>
                <div className="key-point-card__meta">
                  <span className="key-point-card__confidence">{pointConfidenceLabel(point.confidence)}</span>
                  {point.citation_ids.map((citationId, citationIndex) => {
                    const citation = citationLookup.get(citationId);
                    if (!citation) {
                      return null;
                    }
                    const ordinal = citationOrdinals.get(citationId) ?? citationOrdinal(citationId, citationIndex + 1);
                    return citation.url.startsWith("rag://") ? (
                      <a
                        key={citationId}
                        className="citation-chip"
                        href={citationHref(citation)}
                        download
                        title={decodedRagTitle(citation)}
                      >
                        [{ordinal}] {citationDisplayText(citation)}
                      </a>
                    ) : (
                      <a
                        key={citationId}
                        className="citation-chip"
                        href={citation.url}
                        target="_blank"
                        rel="noreferrer"
                        title={citation.url}
                      >
                        [{ordinal}] {citationDisplayText(citation)}
                      </a>
                    );
                  })}
                </div>
              </li>
            ))}
          </ol>
        </CollapsibleSection>
      ) : null}

      {message.error ? <p className="message__error">{message.error}</p> : null}

      {message.role === "assistant" && referenceGroups.length > 0 && !hasInlineReferences ? (
        <CollapsibleSection title="References" count={referenceCount}>
          <div className="message__sources">
            {referenceGroups.map((group) => (
              <div key={group.label} className="source-group">
                <span className="source-group__label">{group.label}</span>
                <div className="source-group__links">
                  {group.links.map((link) => (
                    <a
                      key={link.key}
                      className="source-group__link"
                      href={link.href}
                      target={link.download ? undefined : "_blank"}
                      rel={link.download ? undefined : "noreferrer"}
                      download={link.download || undefined}
                      aria-label={`${group.label} source ${link.ordinal}`}
                      title={link.href}
                    >
                      {link.ordinal}
                    </a>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </CollapsibleSection>
      ) : null}

      {message.artifacts.length > 0 ? (
        <div className="artifact-grid">
          {message.artifacts.map((artifact) => (
            <div key={artifact.url} className={artifact.kind === "slides" ? "artifact-slides-wrapper" : ""}>
              {artifact.kind === "slides" ? (
                <SlidesArtifact artifact={artifact} />
              ) : (
                <div className="artifact-card">
                  {artifact.kind === "image" ? (
                    <img className="artifact-card__image" src={artifact.url} alt={artifact.label} />
                  ) : null}
                  <span className="artifact-card__kind">{artifact.kind}</span>
                  <strong>{artifact.label}</strong>
                  <span className="artifact-card__path">{artifact.path}</span>
                  <a href={artifact.url} target="_blank" rel="noreferrer">Open</a>
                </div>
              )}
            </div>
          ))}
        </div>
      ) : null}

      {message.activity && message.activity.length > 0 ? (
        <ActivityPanel activity={message.activity} pending={Boolean(message.pending)} />
      ) : null}
    </article>
  );
});

MessageCard.displayName = "MessageCard";

export default function App() {
  const [mode, setMode] = useState<ChatMode>("fast");
  const [modelTarget, setModelTarget] = useState<ModelTarget>(DEFAULT_MODEL_TARGET);
  const [researchMode, setResearchMode] = useState<ResearchMode>("chat");
  const [toolOptions, setToolOptions] = useState<ToolOption[]>(FALLBACK_TOOL_OPTIONS);
  const [selectedToolsByChatId, setSelectedToolsByChatId] = useState<Record<string, string[]>>({});
  const [draftSelectedTools, setDraftSelectedTools] = useState<string[]>([...DEFAULT_SELECTED_TOOLS]);
  const [toolMenuOpen, setToolMenuOpen] = useState(false);
  const [composerValue, setComposerValue] = useState("");
  const [localModel, setLocalModel] = useState<LocalModelInfo | null>(null);
  const [chats, setChats] = useState<WebChatSummary[]>([]);
  const [currentChat, setCurrentChat] = useState<WebChatDetail | null>(null);
  const [chatRuntimeById, setChatRuntimeById] = useState<Record<string, ChatRuntime>>({});
  const [selectedChatId, setSelectedChatId] = useState<string | null>(() => storageGetItem(STORAGE_KEY));
  const [loading, setLoading] = useState(true);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [pageError, setPageError] = useState<string | null>(null);
  const [requiresToken, setRequiresToken] = useState(false);
  const [tokenInput, setTokenInput] = useState("");
  const transcriptRef = useRef<HTMLElement | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const composerInputRef = useRef<HTMLInputElement | null>(null);
  const composingRef = useRef(false);
  const toolSelectRef = useRef<HTMLDivElement | null>(null);
  const pendingScrollTargetRef = useRef<TranscriptScrollTarget | null>(null);
  const selectedChatIdRef = useRef<string | null>(selectedChatId);
  const [serverRunningById, setServerRunningById] = useState<Record<string, boolean>>({});
  const [pageVisible, setPageVisible] = useState(() => document.visibilityState !== "hidden");
  const [pollTick, setPollTick] = useState(0);
  const pollAttemptRef = useRef(0);
  const [slashCommandIndex, setSlashCommandIndex] = useState(0);
  const activeRuntime = selectedChatId ? chatRuntimeById[selectedChatId] : null;
  const activeMessages = activeRuntime?.messages ?? [];
  const sending = activeRuntime?.pending ?? false;
  const selectedRunning = selectedChatId ? serverRunningById[selectedChatId] ?? false : false;
  const lastActiveMessage = activeMessages[activeMessages.length - 1];
  const showInterruptedNotice =
    Boolean(activeRuntime) &&
    !sending &&
    !selectedRunning &&
    !activeRuntime?.error &&
    lastActiveMessage?.role === "user";
  const selectedTools = selectedChatId
    ? selectedToolsByChatId[selectedChatId] ?? defaultSelectedTools(toolOptions)
    : draftSelectedTools;
  const enabledTools = selectedTools;
  const orderedToolOptions = [
    ...toolOptions.filter((tool) => tool.name === "rag_search"),
    ...toolOptions.filter((tool) => tool.name !== "rag_search"),
  ];
  const gpuToggleAvailable = Boolean(localModel?.available);
  const effectiveModelTarget =
    !gpuToggleAvailable && modelTarget === "gpu" ? DEFAULT_MODEL_TARGET : normalizeModelTarget(modelTarget);
  const slashMatches = matchSlashCommands(composerValue);
  const showSlashAutocomplete = slashMatches.length > 0;

  function queueTranscriptScroll(target: TranscriptScrollTarget) {
    pendingScrollTargetRef.current = target;
  }

  function createRuntime(messages: ClientMessage[] = []): ChatRuntime {
    return {
      messages,
      pending: false,
      error: null,
    };
  }

  function ensureChatRuntime(chatId: string, messages: ClientMessage[] = []) {
    setChatRuntimeById((current) => {
      if (current[chatId]) {
        return current;
      }
      return {
        ...current,
        [chatId]: createRuntime(messages),
      };
    });
  }

  function updateChatRuntime(chatId: string, updater: (runtime: ChatRuntime) => ChatRuntime) {
    setChatRuntimeById((current) => {
      const existing = current[chatId] ?? createRuntime();
      return {
        ...current,
        [chatId]: updater(existing),
      };
    });
  }

  function updateExistingChatRuntime(chatId: string, updater: (runtime: ChatRuntime) => ChatRuntime) {
    setChatRuntimeById((current) => {
      const existing = current[chatId];
      if (!existing) {
        return current;
      }
      return {
        ...current,
        [chatId]: updater(existing),
      };
    });
  }

  function applyLocalModel(nextLocalModel: LocalModelInfo | null | undefined) {
    const normalized = nextLocalModel ?? null;
    setLocalModel(normalized);
    if (!normalized?.available) {
      setModelTarget((current) => (current === "gpu" ? DEFAULT_MODEL_TARGET : current));
    }
  }

  function applyToolOptions(nextToolOptions: ToolOption[] | null | undefined) {
    if (nextToolOptions && nextToolOptions.length > 0) {
      const fallbacks = new Map(FALLBACK_TOOL_OPTIONS.map((tool) => [tool.name, tool]));
      const normalizedTools = nextToolOptions.map((tool) => {
        const fallback = fallbacks.get(tool.name);
        return {
          name: tool.name,
          description: tool.description?.trim() || fallback?.description || "",
          parameters: tool.parameters?.length ? tool.parameters : fallback?.parameters || [],
          ...(typeof tool.default_enabled === "boolean" ? { default_enabled: tool.default_enabled } : {}),
        };
      });
      setToolOptions(normalizedTools);
      setDraftSelectedTools((current) =>
        current.length === DEFAULT_SELECTED_TOOLS.length &&
        DEFAULT_SELECTED_TOOLS.every((name) => current.includes(name))
          ? defaultSelectedTools(normalizedTools)
          : current,
      );
    }
  }

  function pruneChatRuntimes(validIds: Set<string>) {
    setChatRuntimeById((current) => {
      let changed = false;
      const next: Record<string, ChatRuntime> = {};
      for (const [chatId, runtime] of Object.entries(current)) {
        if (validIds.has(chatId)) {
          next[chatId] = runtime;
          continue;
        }
        changed = true;
      }
      return changed ? next : current;
    });
  }

  function summaryForChat(chatId: string): WebChatSummary | null {
    return chats.find((chat) => chat.id === chatId) ?? null;
  }

  function setCurrentChatFromSummary(chatId: string) {
    const summary = summaryForChat(chatId);
    if (!summary) {
      return;
    }
    setCurrentChat({
      id: summary.id,
      title: summary.title,
      created_at: summary.created_at,
      updated_at: summary.updated_at,
      messages: [],
    });
  }

  function updateCurrentChatIfActive(chatId: string, updater: (chat: WebChatDetail) => WebChatDetail) {
    setCurrentChat((current) => {
      if (!current || current.id !== chatId) {
        return current;
      }
      return updater(current);
    });
  }

  async function hydrateChats(preferredChatId?: string | null): Promise<void> {
    const payload = await listChats();
    const nextChats = payload.chats;
    applyLocalModel(payload.local_model);
    applyToolOptions(payload.tools);
    setChats(nextChats);
    pruneChatRuntimes(new Set(nextChats.map((chat) => chat.id)));
    const targetId =
      preferredChatId && nextChats.some((chat) => chat.id === preferredChatId)
        ? preferredChatId
        : selectedChatId && nextChats.some((chat) => chat.id === selectedChatId)
          ? selectedChatId
          : nextChats[0]?.id ?? null;

    if (!targetId) {
      setSelectedChatId(null);
      setCurrentChat(null);
      storageRemoveItem(STORAGE_KEY);
      return;
    }

    const chat = await fetchChat(targetId);
    setCurrentChat(chat);
    ensureChatRuntime(chat.id, chat.messages.map(messageFromServer));
    setSelectedChatId(targetId);
    storageSetItem(STORAGE_KEY, targetId);
  }

  async function fetchChat(chatId: string): Promise<WebChatDetail> {
    const { chat, running } = await getChatDetail(chatId);
    setServerRunningById((current) =>
      current[chatId] === running ? current : { ...current, [chatId]: running },
    );
    return chat;
  }

  async function loadInitialChats(isCancelled: () => boolean): Promise<void> {
    const payload = await listChats();
    if (isCancelled()) {
      return;
    }
    const nextChats = payload.chats;
    applyLocalModel(payload.local_model);
    applyToolOptions(payload.tools);
    setChats(nextChats);
    pruneChatRuntimes(new Set(nextChats.map((chat) => chat.id)));

    const deepLinkId = parseChatDeepLink(window.location.search);
    if (deepLinkId) {
      clearChatDeepLink();
      try {
        const chat = await fetchChat(deepLinkId);
        if (isCancelled()) {
          return;
        }
        setChats((current) => upsertSummary(current, summaryFromChat(chat)));
        showLoadedChat(chat);
        return;
      } catch (error) {
        if (!(error instanceof HttpError && error.status === 404)) {
          throw error;
        }
        setPageError("Chat not found or has been deleted.");
      }
    }

    const storedId = storageGetItem(STORAGE_KEY);
    const targetId =
      storedId && nextChats.some((chat) => chat.id === storedId) ? storedId : nextChats[0]?.id ?? null;
    if (targetId) {
      const chat = await fetchChat(targetId);
      if (isCancelled()) {
        return;
      }
      showLoadedChat(chat);
    }
  }

  function showLoadedChat(chat: WebChatDetail) {
    setCurrentChat(chat);
    ensureChatRuntime(chat.id, chat.messages.map(messageFromServer));
    setSelectedChatId(chat.id);
    storageSetItem(STORAGE_KEY, chat.id);
  }

  function clearChatDeepLink() {
    const url = new URL(window.location.href);
    url.searchParams.delete("chat");
    window.history.replaceState(window.history.state, "", `${url.pathname}${url.search}${url.hash}`);
  }

  // Pull the server copy of a chat that may still be running elsewhere (another
  // tab, the share extension, or a stream that was cut off by backgrounding).
  async function refreshChatFromServer(chatId: string): Promise<void> {
    try {
      const { chat, running } = await getChatDetail(chatId);
      setServerRunningById((current) =>
        current[chatId] === running ? current : { ...current, [chatId]: running },
      );
      setChatRuntimeById((current) => {
        const runtime = current[chatId];
        if (!runtime) {
          return { ...current, [chatId]: createRuntime(chat.messages.map(messageFromServer)) };
        }
        if (runtime.pending || runtime.messages.length === chat.messages.length) {
          return current;
        }
        return { ...current, [chatId]: { ...runtime, messages: chat.messages.map(messageFromServer) } };
      });
      setCurrentChat((current) => (current && current.id === chatId ? chat : current));
      setChats((current) =>
        current.some((item) => item.id === chatId) ? upsertSummary(current, summaryFromChat(chat)) : current,
      );
    } catch {
      // Background refresh is best-effort; the next poll or focus event retries.
    } finally {
      setPollTick((tick) => tick + 1);
    }
  }

  async function handleResendInterrupted() {
    const lastMessage = activeMessages[activeMessages.length - 1];
    if (!lastMessage || lastMessage.role !== "user") {
      return;
    }
    await sendContent(lastMessage.content);
  }

  useEffect(() => {
    let cancelled = false;

    async function boot() {
      setLoading(true);
      setPageError(null);
      try {
        const health = await checkHealth();
        if (health.requires_token) {
          await migrateLegacyToken();
        }
        if (cancelled) {
          return;
        }
        setRequiresToken(false);
        await loadInitialChats(() => cancelled);
      } catch (error) {
        if (!cancelled) {
          if (error instanceof HttpError && error.status === 401) {
            setRequiresToken(true);
          } else {
            setPageError(error instanceof Error ? error.message : "Failed to load chats");
          }
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    void boot();

    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    function refreshVisibleChat() {
      const visible = document.visibilityState !== "hidden";
      setPageVisible(visible);
      if (!visible) {
        return;
      }
      pollAttemptRef.current = 0;
      const chatId = selectedChatIdRef.current;
      if (chatId) {
        void refreshChatFromServer(chatId);
      }
    }

    document.addEventListener("visibilitychange", refreshVisibleChat);
    window.addEventListener("focus", refreshVisibleChat);
    return () => {
      document.removeEventListener("visibilitychange", refreshVisibleChat);
      window.removeEventListener("focus", refreshVisibleChat);
    };
  }, []);

  useEffect(() => {
    pollAttemptRef.current = 0;
  }, [selectedChatId]);

  useEffect(() => {
    if (!selectedChatId || !selectedRunning || sending || !pageVisible) {
      return;
    }
    const chatId = selectedChatId;
    const timer = window.setTimeout(() => {
      if (document.visibilityState === "hidden") {
        setPageVisible(false);
        return;
      }
      pollAttemptRef.current += 1;
      void refreshChatFromServer(chatId);
    }, nextPollDelayMs(pollAttemptRef.current));
    return () => window.clearTimeout(timer);
  }, [selectedChatId, selectedRunning, sending, pageVisible, pollTick]);

  useEffect(() => {
    const pendingTarget = pendingScrollTargetRef.current;
    if (pendingTarget === "last-assistant-head") {
      pendingScrollTargetRef.current = null;
      const transcript = transcriptRef.current;
      if (!transcript) {
        return;
      }
      const assistantCards = transcript.querySelectorAll<HTMLElement>('[data-message-role="assistant"]');
      const lastAssistant = assistantCards.item(assistantCards.length - 1);
      if (lastAssistant) {
        lastAssistant.scrollIntoView({ behavior: "auto", block: "start" });
        return;
      }
      transcript.scrollTop = 0;
      return;
    }

    if (pendingTarget === "bottom" || sending) {
      bottomRef.current?.scrollIntoView({ behavior: sending ? "auto" : "smooth", block: "end" });
      if (!sending) {
        pendingScrollTargetRef.current = null;
      }
    }
  }, [activeMessages, sending]);

  useEffect(() => {
    const className = "deepfind-drawer-open";
    document.body.classList.toggle(className, sidebarOpen);
    return () => {
      document.body.classList.remove(className);
    };
  }, [sidebarOpen]);

  useEffect(() => {
    if (!toolMenuOpen) {
      return;
    }

    function handlePointerDown(event: MouseEvent) {
      if (!toolSelectRef.current?.contains(event.target as Node)) {
        setToolMenuOpen(false);
      }
    }

    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setToolMenuOpen(false);
      }
    }

    window.addEventListener("mousedown", handlePointerDown);
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("mousedown", handlePointerDown);
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [toolMenuOpen]);

  useEffect(() => {
    const className = "deepfind-standalone";
    document.body.classList.toggle(className, isStandalonePwa());
    return () => {
      document.body.classList.remove(className);
    };
  }, []);

  useEffect(() => {
    selectedChatIdRef.current = selectedChatId;
  }, [selectedChatId]);

  useEffect(() => {
    if (!showSlashAutocomplete) {
      setSlashCommandIndex(0);
      return;
    }
    setSlashCommandIndex((current) => Math.min(current, slashMatches.length - 1));
  }, [showSlashAutocomplete, slashMatches.length]);

  useEffect(() => {
    if (!sidebarOpen) {
      return;
    }

    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setSidebarOpen(false);
      }
    }

    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [sidebarOpen]);

  async function handleOpenChat(chatId: string) {
    setLoading(true);
    setPageError(null);
    try {
      queueTranscriptScroll("last-assistant-head");
      if (!chatRuntimeById[chatId]) {
        const chat = await fetchChat(chatId);
        setCurrentChat(chat);
        ensureChatRuntime(chat.id, chat.messages.map(messageFromServer));
      } else {
        setCurrentChatFromSummary(chatId);
      }
      setSelectedChatId(chatId);
      storageSetItem(STORAGE_KEY, chatId);
      setSidebarOpen(false);
      focusComposer();
    } catch (error) {
      setPageError(error instanceof Error ? error.message : "Failed to open chat");
    } finally {
      setLoading(false);
    }
  }

  async function handleCreateChat() {
    setPageError(null);
    try {
      const chat = await createChat();
      queueTranscriptScroll("bottom");
      setCurrentChat(chat);
      ensureChatRuntime(chat.id, []);
      setSelectedChatId(chat.id);
      setDraftSelectedTools(defaultSelectedTools(toolOptions));
      setChats((current) => upsertSummary(current, summaryFromChat(chat)));
      storageSetItem(STORAGE_KEY, chat.id);
      setSidebarOpen(false);
      focusComposer();
    } catch (error) {
      setPageError(error instanceof Error ? error.message : "Failed to create chat");
    }
  }

  async function handleDeleteChat(chat: WebChatSummary) {
    setPageError(null);
    try {
      await deleteChat(chat.id);
      setChatRuntimeById((current) => {
        const runtime = current[chat.id];
        if (!runtime) {
          return current;
        }
        runtime.abortController?.abort();
        const next = { ...current };
        delete next[chat.id];
        return next;
      });
      setSelectedToolsByChatId((current) => {
        if (!(chat.id in current)) {
          return current;
        }
        const next = { ...current };
        delete next[chat.id];
        return next;
      });
      if (chat.id === currentChat?.id || chat.id === selectedChatId) {
        await hydrateChats(null);
        return;
      }
      setChats((current) => current.filter((item) => item.id !== chat.id));
    } catch (error) {
      setPageError(error instanceof Error ? error.message : "Failed to delete chat");
    }
  }

  async function ensureActiveChat(content: string): Promise<WebChatDetail> {
    if (currentChat) {
      if (!chatRuntimeById[currentChat.id]) {
        ensureChatRuntime(currentChat.id, []);
      }
      return currentChat;
    }
    const chat = await createChat();
    const titledChat = {
      ...chat,
      title: summarize(content, 48) || chat.title,
    };
    setCurrentChat(titledChat);
    setSelectedChatId(chat.id);
    setSelectedToolsByChatId((current) => ({ ...current, [chat.id]: draftSelectedTools }));
    setDraftSelectedTools(defaultSelectedTools(toolOptions));
    setChats((current) => upsertSummary(current, summaryFromChat(titledChat)));
    storageSetItem(STORAGE_KEY, chat.id);
    ensureChatRuntime(chat.id, []);
    return titledChat;
  }

  function updateSelectedTools(updater: (current: string[]) => string[]) {
    if (!selectedChatId) {
      setDraftSelectedTools(updater);
      return;
    }
    setSelectedToolsByChatId((current) => ({
      ...current,
      [selectedChatId]: updater(current[selectedChatId] ?? defaultSelectedTools(toolOptions)),
    }));
  }

  function toggleTool(name: string) {
    updateSelectedTools((current) =>
      current.includes(name)
        ? current.filter((toolName) => toolName !== name)
        : [...current, name],
    );
  }

  function appendActivity(chatId: string, messageId: string, event: ProgressEvent) {
    if (event.type === "answer_delta") {
      return;
    }
    updateExistingChatRuntime(chatId, (runtime) => ({
      ...runtime,
      messages: runtime.messages.map((message) =>
        message.id === messageId
          ? {
              ...message,
              activity: [...(message.activity ?? []), event],
            }
          : message,
      ),
    }));
  }

  function applyFinalTurn(chatId: string, messageId: string, turnResult: TurnResult) {
    updateExistingChatRuntime(chatId, (runtime) => ({
      ...runtime,
      messages: runtime.messages.map((message) =>
        message.id === messageId
          ? {
              ...message,
              content: turnResult.answer_markdown,
              mode: turnResult.mode,
              research_mode: turnResult.research_mode ?? message.research_mode,
              sources: turnResult.sources,
              artifacts: turnResult.artifacts,
              key_points: turnResult.key_points ?? [],
              citations: turnResult.citations ?? [],
              model_target: normalizeModelTarget(turnResult.model_target ?? message.model_target),
              model_label: turnResult.model_label ?? message.model_label ?? "",
              pending: false,
              error: null,
            }
          : message,
      ),
    }));
  }

  function selectSlashCommand(command: string) {
    setComposerValue(command);
    setSlashCommandIndex(0);
    composerInputRef.current?.focus();
  }

  function focusComposer() {
    composerInputRef.current?.focus({ preventScroll: true });
  }

  function handleComposerKeyDown(keyEvent: ReactKeyboardEvent<HTMLInputElement>) {
    if (showSlashAutocomplete) {
      if (keyEvent.key === "ArrowDown") {
        keyEvent.preventDefault();
        setSlashCommandIndex((current) => (current + 1) % slashMatches.length);
        return;
      }
      if (keyEvent.key === "ArrowUp") {
        keyEvent.preventDefault();
        setSlashCommandIndex((current) => (current - 1 + slashMatches.length) % slashMatches.length);
        return;
      }
      if (keyEvent.key === "Tab") {
        const selected = slashMatches[slashCommandIndex];
        if (selected) {
          keyEvent.preventDefault();
          selectSlashCommand(selected.command);
        }
        return;
      }
    }

    if (keyEvent.key === "Enter" && !keyEvent.shiftKey) {
      // IME confirm Enter must not submit; Safari fires it right after compositionend with isComposing=false.
      if (keyEvent.nativeEvent.isComposing || keyEvent.keyCode === 229 || composingRef.current) {
        return;
      }
      keyEvent.preventDefault();
      keyEvent.currentTarget.form?.requestSubmit();
    }
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    let content = composerValue.trim();
    if (slashMatches.length > 0) {
      content = resolveSlashCommand(content, slashMatches, slashCommandIndex);
    }

    if (sending || !content) {
      return;
    }

    setComposerValue("");
    await sendContent(content);
  }

  async function sendContent(content: string) {
    if (sending || !content) {
      return;
    }
    setPageError(null);

    const controller = new AbortController();
    let activeChat: WebChatDetail | null = null;
    let pendingAssistantMessageId: string | null = null;
    const currentModelTarget = effectiveModelTarget;
    const currentModelLabel = currentModelTarget === "gpu" ? localModel?.model ?? "GPU" : "";

    try {
      const chat = await ensureActiveChat(content);
      activeChat = chat;
      const userMessage = newClientMessage("user", content, mode, researchMode, currentModelTarget, currentModelLabel);
      const assistantMessage = newClientMessage(
        "assistant",
        "",
        mode,
        researchMode,
        currentModelTarget,
        currentModelLabel,
      );
      pendingAssistantMessageId = assistantMessage.id;
      const nextTitle = currentChat?.title && currentChat.title !== "New chat" ? currentChat.title : summarize(content, 48);
      const chatSnapshot = {
        ...chat,
        title: nextTitle || chat.title,
        updated_at: assistantMessage.created_at,
      };
      const priorMessages = chatRuntimeById[chat.id]?.messages ?? [];

      queueTranscriptScroll("bottom");
      setCurrentChat(chatSnapshot);
      updateChatRuntime(chat.id, (runtime) => ({
        ...runtime,
        messages: [...runtime.messages, userMessage, assistantMessage],
        pending: true,
        error: null,
        abortController: controller,
      }));
      setChats((current) =>
        upsertSummary(current, summaryFromChat({ ...chatSnapshot, messages: [...priorMessages, userMessage] })),
      );

      await streamChatMessage(
        chat.id,
        {
          content,
          mode,
          model_target: currentModelTarget,
          research_mode: researchMode,
          selected_tools: enabledTools,
        },
        (progressEvent) => {
          appendActivity(chat.id, assistantMessage.id, progressEvent);
          if (progressEvent.type === "answer_delta") {
            const delta = String(progressEvent.data.delta ?? "");
            updateExistingChatRuntime(chat.id, (runtime) => ({
              ...runtime,
              messages: runtime.messages.map((message) =>
                message.id === assistantMessage.id
                  ? {
                      ...message,
                      content: `${message.content}${delta}`,
                    }
                  : message,
              ),
            }));
          }
          if (progressEvent.type === "answer_final") {
            applyFinalTurn(chat.id, assistantMessage.id, progressEvent.data as unknown as TurnResult);
          }
          if (progressEvent.type === "error") {
            const text = String(progressEvent.data.message ?? "Something went wrong");
            updateExistingChatRuntime(chat.id, (runtime) => ({
              ...runtime,
              pending: false,
              error: text,
              abortController: undefined,
              messages: runtime.messages.map((message) =>
                message.id === assistantMessage.id
                  ? {
                      ...message,
                      pending: false,
                      error: text,
                      content: message.content || "The run ended before a final answer was produced.",
                    }
                  : message,
              ),
            }));
            if (selectedChatIdRef.current === chat.id) {
              setPageError(text);
            }
          }
        },
        { signal: controller.signal },
      );

      const payload = await listChats();
      const nextChats = payload.chats;
      applyLocalModel(payload.local_model);
      setChats(nextChats);
      pruneChatRuntimes(new Set(nextChats.map((chat) => chat.id)));
      const refreshedSummary = nextChats.find((item) => item.id === chat.id);
      if (refreshedSummary) {
        updateCurrentChatIfActive(chat.id, (current) => ({
          ...current,
          title: refreshedSummary.title,
          updated_at: refreshedSummary.updated_at,
        }));
      }
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") {
        return;
      }
      const message = error instanceof Error ? error.message : "Failed to send message";
      setPageError(message);
      if (activeChat) {
        updateChatRuntime(activeChat.id, (runtime) => ({
          ...runtime,
          pending: false,
          error: message,
          abortController: undefined,
          messages: runtime.messages.map((runtimeMessage) =>
            runtimeMessage.id === pendingAssistantMessageId
              ? {
                  ...runtimeMessage,
                  pending: false,
                  error: message,
                  content: runtimeMessage.content || "The run ended before a final answer was produced.",
                }
              : runtimeMessage,
          ),
        }));
      }
    } finally {
      if (activeChat) {
        updateChatRuntime(activeChat.id, (runtime) => ({
          ...runtime,
          pending: false,
          abortController: undefined,
        }));
      }
    }
  }

  const selectedSummary = selectedChatId ? summaryForChat(selectedChatId) : null;
  const selectedTitle =
    currentChat?.id === selectedChatId ? currentChat.title : selectedSummary?.title ?? "New chat";

  if (requiresToken) {
    const handleTokenSubmit = (e: FormEvent) => {
      e.preventDefault();
      const trimmed = tokenInput.trim();
      if (!trimmed) return;
      setLoading(true);
      setPageError(null);
      void (async () => {
        try {
          await createSession(trimmed);
          setTokenInput("");
          setRequiresToken(false);
          await loadInitialChats(() => false);
        } catch (err) {
          setRequiresToken(true);
          if (err instanceof HttpError && err.status === 401) {
            setPageError("Invalid access token.");
          } else {
            setPageError(err instanceof Error ? err.message : "Authentication failed");
          }
        } finally {
          setLoading(false);
        }
      })();
    };
    return (
      <div className="app-shell" style={{ display: "flex", alignItems: "center", justifyContent: "center" }}>
        <form onSubmit={handleTokenSubmit} style={{ maxWidth: 360, width: "100%", textAlign: "center" }}>
          <h2>DeepFind-CLI</h2>
          <p style={{ marginBottom: 16, opacity: 0.7 }}>This instance requires an access token.</p>
          {pageError && <p className="composer__error">{pageError}</p>}
          <input
            type="password"
            value={tokenInput}
            onChange={(e) => setTokenInput(e.target.value)}
            placeholder="Paste your token"
            autoFocus
            style={{ width: "100%", padding: "8px 12px", fontSize: 14, marginBottom: 12, boxSizing: "border-box" }}
          />
          <button type="submit" style={{ width: "100%", padding: "8px 12px" }}>
            Authenticate
          </button>
        </form>
      </div>
    );
  }

  return (
    <div className={`app-shell${sidebarOpen ? " app-shell--sidebar-open" : ""}`}>
      <button
        className="sidebar-backdrop"
        type="button"
        aria-label="Close chats"
        aria-hidden={!sidebarOpen}
        onClick={() => setSidebarOpen(false)}
      />

      <aside id="chat-sidebar" className="sidebar">
        <div className="sidebar__header">
          <div>
            <h1>DeepFind-CLI</h1>
          </div>
          <div className="sidebar__actions">
            <button className="ghost-button" type="button" onClick={handleCreateChat}>
              New chat
            </button>
          </div>
        </div>

        <div className="sidebar__list">
          {chats.length === 0 ? <p className="sidebar__empty">No saved chats yet.</p> : null}
          {chats.map((chat) => {
            const isRunning = Boolean(chatRuntimeById[chat.id]?.pending);
            return (
              <div
                key={chat.id}
                className={`chat-tile${chat.id === selectedChatId ? " chat-tile--active" : ""}`}
              >
                {isRunning ? (
                  <span className="chat-tile__badge" aria-hidden="true">
                    Running
                  </span>
                ) : null}
                <button
                  className="chat-tile__open"
                  type="button"
                  aria-label={chat.title}
                  onClick={() => void handleOpenChat(chat.id)}
                  title={chat.title}
                >
                  <strong className="chat-tile__title">{sidebarTitle(chat.title)}</strong>
                </button>
                <button
                  className="chat-tile__delete"
                  type="button"
                  aria-label={`Delete ${chat.title}`}
                  title={`Delete ${chat.title}`}
                  onClick={() => void handleDeleteChat(chat)}
                >
                  x
                </button>
              </div>
            );
          })}
        </div>
      </aside>

      <div className="content-shell">
      <main className="chat-main">
        <header className="chat-main__header">
          <div className="chat-main__title">
            <h2>{selectedTitle}</h2>
          </div>
          <div className="chat-main__actions">
            <button
              className="ghost-button chat-main__menu-button mobile-only"
              type="button"
              aria-controls="chat-sidebar"
              aria-expanded={sidebarOpen}
              aria-label="Open chats"
              onClick={() => setSidebarOpen((current) => !current)}
            >
              <span aria-hidden="true">☰</span>
            </button>
            <span className="chat-main__mobile-title mobile-only">{selectedTitle}</span>
          </div>
        </header>

        <section ref={transcriptRef} className="transcript">
          {loading ? <p className="state-text">Loading chats...</p> : null}
          {!loading && activeMessages.length === 0 ? (
            <div className="hero-empty">
              <p className="eyebrow">Research or direct chat</p>
              <h3>Choose the right depth for each question.</h3>
              <p>
                Deep Research produces comprehensive reports, Research handles standard evidence gathering, and Chat
                answers directly with your selected tools and no agent fan-out.
              </p>
            </div>
          ) : null}

          {activeMessages.map((message) => (
            <MessageCard
              key={message.id}
              message={message}
              firstUserQuery={activeMessages.find((m) => m.role === "user")?.content}
            />
          ))}

          {selectedRunning && !sending ? (
            <div className="run-notice" role="status">
              正在后台运行，完成后会自动显示结果…
            </div>
          ) : null}

          {showInterruptedNotice ? (
            <div className="run-notice run-notice--interrupted" role="alert">
              <span>查询已中断（服务可能已重启）</span>
              <button type="button" onClick={() => void handleResendInterrupted()}>
                重新发送
              </button>
            </div>
          ) : null}

          <div ref={bottomRef} />
        </section>

        <footer className="composer-wrap">
          {showSlashAutocomplete ? (
            <div id="slash-command-menu" className="composer-autocomplete" role="listbox" aria-label="Slash commands">
              <div className="composer-autocomplete__label">Slash commands</div>
              <div className="composer-autocomplete__list">
                {slashMatches.map((command, index) => (
                  <button
                    key={command.command}
                    type="button"
                    role="option"
                    className={`composer-autocomplete__option${
                      index === slashCommandIndex ? " composer-autocomplete__option--active" : ""
                    }`}
                    aria-selected={index === slashCommandIndex}
                    onMouseEnter={() => setSlashCommandIndex(index)}
                    onMouseDown={(mouseEvent) => {
                      mouseEvent.preventDefault();
                      selectSlashCommand(command.command);
                    }}
                  >
                    <span className="composer-autocomplete__command">{command.command}</span>
                    <span className="composer-autocomplete__description">{command.description}</span>
                  </button>
                ))}
              </div>
            </div>
          ) : null}

          <form className="composer" onSubmit={handleSubmit}>
            <label className="sr-only" htmlFor="chat-input">
              Ask DeepFind
            </label>
            <input
              ref={composerInputRef}
              id="chat-input"
              className="composer__input"
              type="text"
              placeholder="Ask DeepFind to search, summarize, compare, or generate artifacts..."
              aria-autocomplete="list"
              aria-controls={showSlashAutocomplete ? "slash-command-menu" : undefined}
              aria-expanded={showSlashAutocomplete}
              value={composerValue}
              onChange={(changeEvent) => setComposerValue(changeEvent.target.value)}
              onKeyDown={handleComposerKeyDown}
              onCompositionStart={() => {
                composingRef.current = true;
              }}
              onCompositionEnd={() => {
                window.setTimeout(() => {
                  composingRef.current = false;
                }, 0);
              }}
            />
            <button
              type="button"
              className={`mode-toggle__button mode-toggle__button--${mode}`}
              aria-label="Mode"
              aria-pressed={mode === "expert"}
              title={
                researchMode === "chat"
                  ? "Agent selection is unavailable in Chat mode"
                  : mode === "expert"
                    ? "Expert mode: 4 agents"
                    : "Fast mode: 1 agent"
              }
              disabled={researchMode === "chat"}
              onClick={() => setMode((current) => current === "fast" ? "expert" : "fast")}
            >
              {modeLabel(mode)}
            </button>
            <select
              className={`deep-toggle__button deep-toggle__button--${researchMode}`}
              aria-label="Research mode"
              value={researchMode}
              title={
                researchMode === "deep_research"
                  ? "Deep Research: longer, more comprehensive multi-agent research"
                  : researchMode === "research"
                    ? "Research: standard multi-agent research"
                    : "Chat: direct response with selected tools and no agent fan-out"
              }
              onChange={(event) => setResearchMode(event.target.value as ResearchMode)}
            >
              <option value="deep_research">Deep Research</option>
              <option value="research">Research</option>
              <option value="chat">Chat</option>
            </select>
            <div className="tool-select" ref={toolSelectRef}>
              <button
                type="button"
                className={`tool-select__button${toolMenuOpen ? " tool-select__button--active" : ""}`}
                aria-label="Tools"
                aria-expanded={toolMenuOpen}
                aria-haspopup="dialog"
                title={`${enabledTools.length} tools enabled`}
                onClick={() => setToolMenuOpen((current) => !current)}
              >
                Tools {enabledTools.length}
              </button>
              {toolMenuOpen ? (
                <div className="tool-select__menu" role="dialog" aria-label="Select tools">
                  <div className="tool-select__header">
                    <strong>Tools</strong>
                    <span>{enabledTools.length} selected</span>
                  </div>
                  <div className="tool-select__actions">
                    <button
                      type="button"
                      onClick={() => updateSelectedTools(() => orderedToolOptions.map((tool) => tool.name))}
                    >
                      Select all
                    </button>
                    <button type="button" onClick={() => updateSelectedTools(() => [])}>
                      Clear
                    </button>
                  </div>
                  <div className="tool-select__list">
                    {orderedToolOptions.map((tool) => (
                      <label
                        className="tool-select__option"
                        key={tool.name}
                        title={toolTitle(tool)}
                      >
                        <input
                          type="checkbox"
                          checked={selectedTools.includes(tool.name)}
                          onChange={() => toggleTool(tool.name)}
                        />
                        <span>
                          <strong>{toolLabel(tool.name)}</strong>
                        </span>
                      </label>
                    ))}
                  </div>
                </div>
              ) : null}
            </div>
            <button
              type="button"
              className={`model-toggle__button model-toggle__button--${effectiveModelTarget}`}
              aria-label="Model"
              title={modelTargetButtonTitle(effectiveModelTarget, localModel)}
              onClick={() => setModelTarget((current) => nextModelTarget(current, gpuToggleAvailable))}
            >
              {modelTargetButtonLabel(effectiveModelTarget)}
            </button>
            <button className="send-button" type="submit" disabled={sending}>
              {sending ? "Running..." : "Send"}
            </button>
          </form>

          {pageError ? <p className="composer__error">{pageError}</p> : null}
        </footer>
      </main>
      </div>
    </div>
  );
}
