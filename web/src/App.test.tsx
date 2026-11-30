import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const mermaidMock = vi.hoisted(() => ({
  initialize: vi.fn(),
  render: vi.fn(async () => ({
    svg: '<svg data-testid="mermaid-svg" viewBox="0 0 10 10"><text x="1" y="9">diagram</text></svg>',
    bindFunctions: vi.fn(),
  })),
}));

vi.mock("mermaid", () => ({
  default: mermaidMock,
}));

import App from "./App";

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "Content-Type": "application/json",
    },
  });
}

function streamResponse(events: Array<{ type: string; data: Record<string, unknown> }>): Response {
  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    start(controller) {
      for (const event of events) {
        controller.enqueue(
          encoder.encode(
            `event: ${event.type}\ndata: ${JSON.stringify({
              timestamp: "2026-03-22T12:00:00Z",
              data: event.data,
            })}\n\n`,
          ),
        );
      }
      controller.close();
    },
  });

  return new Response(stream, {
    status: 200,
    headers: {
      "Content-Type": "text/event-stream",
    },
  });
}

function createControlledStreamResponse() {
  const encoder = new TextEncoder();
  let controllerRef: ReadableStreamDefaultController<Uint8Array> | null = null;

  const response = new Response(
    new ReadableStream({
      start(controller) {
        controllerRef = controller;
      },
    }),
    {
      status: 200,
      headers: {
        "Content-Type": "text/event-stream",
      },
    },
  );

  return {
    response,
    push(event: { type: string; data: Record<string, unknown> }) {
      if (!controllerRef) {
        throw new Error("Stream controller is not ready");
      }
      controllerRef.enqueue(
        encoder.encode(
          `event: ${event.type}\ndata: ${JSON.stringify({
            timestamp: "2026-03-22T12:00:00Z",
            data: event.data,
          })}\n\n`,
        ),
      );
    },
    close() {
      controllerRef?.close();
    },
  };
}

describe("App", () => {
  beforeEach(() => {
    localStorage.clear();
    mermaidMock.initialize.mockClear();
    mermaidMock.render.mockClear();
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("requires authentication on first open when the server has a token", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/health") {
        return jsonResponse({ status: "ok", requires_token: true });
      }
      if (url === "/api/chats") {
        return jsonResponse({ detail: "unauthorized" }, 401);
      }
      throw new Error(`Unexpected request: ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    expect(await screen.findByRole("button", { name: "Authenticate" })).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("skips authentication when the server token is empty", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/health") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      if (url === "/api/chats") {
        return jsonResponse({ chats: [] });
      }
      throw new Error(`Unexpected request: ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    expect(await screen.findByRole("heading", { name: "New chat" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Authenticate" })).not.toBeInTheDocument();
  });

  it("returns to authentication when the saved token is rejected", async () => {
    localStorage.setItem("deepfind_auth_token", "expired-token");
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/health") {
        return jsonResponse({ status: "ok", requires_token: true });
      }
      if (url === "/api/session") {
        return jsonResponse({ detail: "unauthorized" }, 401);
      }
      if (url === "/api/chats") {
        return jsonResponse({ detail: "unauthorized" }, 401);
      }
      throw new Error(`Unexpected request: ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    expect(await screen.findByRole("button", { name: "Authenticate" })).toBeInTheDocument();
    expect(localStorage.getItem("deepfind_auth_token")).toBeNull();
  });

  it("shows slash command autocomplete and resolves / to /list-tool on submit", async () => {
    let capturedBody = "";
    let chatsRequestCount = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        chatsRequestCount += 1;
        if (chatsRequestCount === 1) {
          return jsonResponse({ chats: [] });
        }
        return jsonResponse({
          chats: [
            {
              id: "chat_cmd",
              title: "/list-tool",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:02:00Z",
              preview: "Available tools",
            },
          ],
        });
      }
      if (url === "/api/chats" && method === "POST") {
        return jsonResponse({
          chat: {
            id: "chat_cmd",
            title: "New chat",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:00:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_cmd/messages/stream") {
        capturedBody = String(init?.body ?? "");
        return streamResponse([
          {
            type: "answer_final",
            data: {
              answer_markdown: "Available tools:\n\n- `web_search`: Search the web.",
              sources: [],
              artifacts: [],
              mode: "fast",
            },
          },
          { type: "done", data: { chat_id: "chat_cmd" } },
        ]);
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await userEvent.type(screen.getByLabelText("Ask DeepFind"), "/");
    expect(screen.getByText("/list-tool")).toBeInTheDocument();
    expect(screen.getByText("List all available tools and their descriptions.")).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    await screen.findByText("Available tools:");
    expect(JSON.parse(capturedBody)).toMatchObject({ content: "/list-tool", mode: "fast" });
  });

  it("does not submit when Enter confirms an IME composition", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();
      if (url === "/api/chats" && method === "GET") {
        return jsonResponse({ chats: [] });
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      if (url === "/api/chats" && method === "POST") {
        return jsonResponse({
          chat: {
            id: "chat_ime",
            title: "New chat",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:00:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_ime/messages/stream") {
        return streamResponse([{ type: "done", data: { chat_id: "chat_ime" } }]);
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    const postCount = () =>
      fetchMock.mock.calls.filter(([, init]) => (init?.method ?? "GET").toUpperCase() === "POST").length;

    render(<App />);
    const input = screen.getByLabelText("Ask DeepFind");
    await userEvent.type(input, "ni hao");

    fireEvent.compositionStart(input);
    fireEvent.keyDown(input, { key: "Enter", isComposing: true });
    fireEvent.keyDown(input, { key: "Process", keyCode: 229 });
    fireEvent.keyDown(input, { key: "Enter", keyCode: 229 });
    // Safari: Enter keydown arrives right after compositionend with isComposing=false.
    fireEvent.compositionEnd(input);
    fireEvent.keyDown(input, { key: "Enter" });
    expect(postCount()).toBe(0);

    await new Promise((resolve) => setTimeout(resolve, 0));
    fireEvent.keyDown(input, { key: "Enter" });
    await waitFor(() => expect(postCount()).toBeGreaterThan(0));
  });

  it("sends the selected mode in the stream request", async () => {
    let capturedBody = "";
    let chatsRequestCount = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        chatsRequestCount += 1;
        if (chatsRequestCount === 1) {
          return jsonResponse({ chats: [] });
        }
        return jsonResponse({
          chats: [
            {
              id: "chat_1",
              title: "Expert mode answer",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:05:00Z",
              preview: "Expert mode answer",
            },
          ],
        });
      }
      if (url === "/api/chats" && method === "POST") {
        return jsonResponse({
          chat: {
            id: "chat_1",
            title: "New chat",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:00:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_1/messages/stream") {
        capturedBody = String(init?.body ?? "");
        return streamResponse([
          { type: "run_started", data: { num_agent: 4 } },
          {
            type: "answer_final",
            data: {
              answer_markdown: "Expert mode answer",
              sources: [],
              artifacts: [],
              mode: "expert",
            },
          },
          { type: "done", data: { chat_id: "chat_1" } },
        ]);
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Research mode" }), "research");
    await userEvent.click(screen.getByRole("button", { name: "Mode" }));
    await userEvent.type(screen.getByLabelText("Ask DeepFind"), "Explain the latest AI launches");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    await screen.findAllByText("Expert mode answer");
    expect(JSON.parse(capturedBody)).toMatchObject({ mode: "expert" });
  });

  it("uses direct Chat mode with the selected tools", async () => {
    let capturedBody = "";
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();
      if (url === "/api/chats" && method === "GET") {
        return jsonResponse({
          chats: [],
          tools: [
            {
              name: "web_search",
              description: "Search the web.",
              parameters: ["engine", "query", "limit"],
            },
            {
              name: "rag_search",
              description: "Search the local knowledge base.",
              parameters: ["query"],
            },
          ],
        });
      }
      if (url === "/api/chats" && method === "POST") {
        return jsonResponse({
          chat: {
            id: "chat_1",
            title: "New chat",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:00:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_1/messages/stream") {
        capturedBody = String(init?.body ?? "");
        return streamResponse([
          {
            type: "answer_final",
            data: {
              answer_markdown: "Direct answer",
              sources: [],
              artifacts: [],
              mode: "fast",
            },
          },
          { type: "done", data: { chat_id: "chat_1" } },
        ]);
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    const agentButton = await screen.findByRole("button", { name: "Mode" });
    const toolsButton = screen.getByRole("button", { name: "Tools" });
    const researchSelect = screen.getByRole("combobox", { name: "Research mode" });
    expect(researchSelect).toHaveValue("chat");
    expect(within(researchSelect).getAllByRole("option").map((option) => option.textContent)).toEqual([
      "Deep Research",
      "Research",
      "Chat",
    ]);
    await userEvent.selectOptions(researchSelect, "chat");
    expect(researchSelect).toHaveValue("chat");
    expect(agentButton).toBeDisabled();
    expect(toolsButton).toBeEnabled();
    await waitFor(() => expect(toolsButton).toHaveTextContent("Tools 2"));

    await userEvent.type(screen.getByLabelText("Ask DeepFind"), "Say hello");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    await waitFor(() => expect(capturedBody).not.toBe(""));
    expect(JSON.parse(capturedBody)).toMatchObject({
      mode: "fast",
      research_mode: "chat",
      selected_tools: ["web_search", "rag_search"],
    });
  });

  it("does not select image or social/job tools by default", async () => {
    let capturedBody = "";
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();
      if (url === "/api/chats" && method === "GET") {
        return jsonResponse({
          chats: [],
          tools: [
            {
              name: "web_search",
              description: "Search the web.",
              parameters: ["engine", "query", "limit"],
            },
            {
              name: "gen_img",
              description: "Generate an image.",
              parameters: ["prompt"],
            },
            {
              name: "gen_slides",
              description: "Generate an HTML slide deck.",
              parameters: ["prompt", "slide_count", "template_name", "html_path"],
            },
            {
              name: "zhihu_search",
              description: "Search Zhihu.",
              parameters: ["query", "limit"],
            },
            {
              name: "x_search",
              description: "Search X.",
              parameters: ["query", "max_results", "tab"],
            },
            {
              name: "xhs_search",
              description: "Search Xiaohongshu notes.",
              parameters: ["query", "page", "sort", "note_type"],
            },
            {
              name: "boss_search",
              description: "Search BOSS Zhipin job postings.",
              parameters: ["query"],
            },
          ],
        });
      }
      if (url === "/api/chats" && method === "POST") {
        return jsonResponse({
          chat: {
            id: "chat_1",
            title: "New chat",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:00:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_1/messages/stream") {
        capturedBody = String(init?.body ?? "");
        return streamResponse([
          {
            type: "answer_final",
            data: {
              answer_markdown: "Direct answer",
              sources: [],
              artifacts: [],
              mode: "fast",
            },
          },
          { type: "done", data: { chat_id: "chat_1" } },
        ]);
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    const toolsButton = await screen.findByRole("button", { name: "Tools" });
    await waitFor(() => expect(toolsButton).toHaveTextContent("Tools 1"));

    await userEvent.type(screen.getByLabelText("Ask DeepFind"), "Say hello");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    await waitFor(() => expect(capturedBody).not.toBe(""));
    expect(JSON.parse(capturedBody)).toMatchObject({
      selected_tools: ["web_search"],
    });
  });

  it("selects multiple tools and sends the per-turn tool allowlist", async () => {
    let capturedBody = "";
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();
      if (url === "/api/chats" && method === "GET") {
        return jsonResponse({
          chats: [],
          tools: [
            {
              name: "web_search",
              description: "Search the web.",
              parameters: ["engine", "query", "limit"],
            },
            {
              name: "rag_search",
              description: "Search the local knowledge base.",
              parameters: ["query"],
            },
          ],
        });
      }
      if (url === "/api/chats" && method === "POST") {
        return jsonResponse({
          chat: {
            id: "chat_1",
            title: "New chat",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:00:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_1/messages/stream") {
        capturedBody = String(init?.body ?? "");
        return streamResponse([
          {
            type: "answer_final",
            data: {
              answer_markdown: "RAG answer",
              sources: [],
              artifacts: [],
              mode: "fast",
            },
          },
          { type: "done", data: { chat_id: "chat_1" } },
        ]);
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    const toolsButton = await screen.findByRole("button", { name: "Tools" });
    await waitFor(() => expect(toolsButton).toHaveTextContent("Tools 2"));
    await userEvent.click(toolsButton);
    const toolDialog = screen.getByRole("dialog", { name: "Select tools" });
    const ragCheckbox = within(toolDialog).getByRole("checkbox", { name: /RAG Search/ });
    const webCheckbox = within(toolDialog).getByRole("checkbox", { name: /Web Search/ });
    expect(within(toolDialog).getAllByRole("checkbox")[0]).toBe(ragCheckbox);
    expect(webCheckbox).toBeChecked();
    expect(ragCheckbox).toBeChecked();
    expect(ragCheckbox.closest("label")).toHaveAttribute(
      "title",
      "Search the local knowledge base.\n\nrag_search(query)",
    );
    await userEvent.type(screen.getByLabelText("Ask DeepFind"), "Search my research");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    await waitFor(() => expect(capturedBody).not.toBe(""));
    expect(JSON.parse(capturedBody)).toMatchObject({
      selected_tools: expect.arrayContaining(["web_search", "rag_search"]),
    });
  });

  it("defaults to DeepSeek while keeping GPU available in the model cycle", async () => {
    let capturedBody = "";
    let chatsRequestCount = 0;
    const localModel = {
      available: true,
      backend: "ollama",
      model: "qwen3.5:9B",
      base_url: "http://127.0.0.1:11434/v1",
      reason: "",
      gpu: {
        available: true,
        name: "RTX",
        memory_total_mb: 16384,
      },
    };
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        chatsRequestCount += 1;
        if (chatsRequestCount === 1) {
          return jsonResponse({ chats: [], local_model: localModel });
        }
        return jsonResponse({
          chats: [
            {
              id: "chat_models",
              title: "Minimax answer",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:02:00Z",
              preview: "Minimax answer",
            },
          ],
          local_model: localModel,
        });
      }
      if (url === "/api/chats" && method === "POST") {
        return jsonResponse({
          chat: {
            id: "chat_models",
            title: "New chat",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:00:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_models/messages/stream") {
        capturedBody = String(init?.body ?? "");
        return streamResponse([
          {
            type: "answer_final",
            data: {
              answer_markdown: "DeepSeek answer",
              sources: [],
              artifacts: [],
              mode: "fast",
              model_target: "deepseek",
              model_label: "deepseek-v4-flash",
            },
          },
          { type: "done", data: { chat_id: "chat_models" } },
        ]);
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    const modelButton = await screen.findByRole("button", { name: "Model" });
    await waitFor(() => expect(modelButton).toHaveTextContent("DeepSeek"));

    await userEvent.click(modelButton);
    expect(modelButton).toHaveTextContent("Qwen");

    await userEvent.click(modelButton);
    expect(modelButton).toHaveTextContent("Mimo");

    await userEvent.click(modelButton);
    expect(modelButton).toHaveTextContent("Minimax");

    await userEvent.click(modelButton);
    expect(modelButton).toHaveTextContent("GLM");

    await userEvent.click(modelButton);
    expect(modelButton).toHaveTextContent("GPU");

    await userEvent.click(modelButton);
    expect(modelButton).toHaveTextContent("DeepSeek");

    await userEvent.type(screen.getByLabelText("Ask DeepFind"), "Use DeepSeek V4 Flash");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    await screen.findAllByText("DeepSeek answer");
    expect(JSON.parse(capturedBody)).toMatchObject({ model_target: "deepseek" });
  });

  it("shows a clear error when the selected model is not configured", async () => {
    let chatsRequestCount = 0;
    const localModel = {
      available: false,
      backend: "ollama",
      model: "qwen3.5:9B",
      base_url: "http://127.0.0.1:11434/v1",
      reason: "",
      gpu: {
        available: false,
        name: "",
        memory_total_mb: null,
      },
    };
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        chatsRequestCount += 1;
        return jsonResponse({ chats: [], local_model: localModel });
      }
      if (url === "/api/chats" && method === "POST") {
        return jsonResponse({
          chat: {
            id: "chat_error",
            title: "New chat",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:00:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_error/messages/stream") {
        return new Response("Set MIMO_API_KEY or XIAOMI_API_KEY, or switch to another model.", {
          status: 400,
          headers: {
            "Content-Type": "text/plain",
          },
        });
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    const modelButton = await screen.findByRole("button", { name: "Model" });
    await userEvent.click(modelButton);
    expect(modelButton).toHaveTextContent("Qwen");
    await userEvent.click(modelButton);
    expect(modelButton).toHaveTextContent("Mimo");

    await userEvent.type(screen.getByLabelText("Ask DeepFind"), "你是什么模型");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    const errorElements = await screen.findAllByText(
      "Set MIMO_API_KEY or XIAOMI_API_KEY, or switch to another model.",
    );
    expect(errorElements.length).toBeGreaterThanOrEqual(1);
  });

  it("replaces an upstream HTML error page with a clear service error", async () => {
    let chatsRequestCount = 0;
    const blockMarker =
      "The URL you are attempting to access has been flagged for malware and blocked";
    const internalEmail = "employee@corp.invalid";
    const rawHtml = `<html><head><title>Blocked</title></head><body>${blockMarker} Contact ${internalEmail}</body></html>`;
    const friendlyError =
      "The selected model service is currently unavailable. Try again later or switch to another model.";
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        chatsRequestCount += 1;
        return jsonResponse({
          chats:
            chatsRequestCount === 1
              ? []
              : [
                  {
                    id: "chat_html_error",
                    title: "Unavailable model",
                    created_at: "2026-03-22T00:00:00Z",
                    updated_at: "2026-03-22T00:01:00Z",
                    preview: "",
                  },
                ],
        });
      }
      if (url === "/api/chats" && method === "POST") {
        return jsonResponse({
          chat: {
            id: "chat_html_error",
            title: "New chat",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:00:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_html_error/messages/stream") {
        return streamResponse([
          { type: "error", data: { message: rawHtml } },
          { type: "done", data: { chat_id: "chat_html_error" } },
        ]);
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await userEvent.type(screen.getByLabelText("Ask DeepFind"), "Are you available?");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    const errorElements = await screen.findAllByText(friendlyError);
    expect(errorElements.length).toBeGreaterThanOrEqual(1);
    expect(screen.queryByText(rawHtml)).not.toBeInTheDocument();
    expect(screen.queryByText(new RegExp(blockMarker))).not.toBeInTheDocument();
    expect(screen.queryByText(new RegExp(internalEmail))).not.toBeInTheDocument();
  });

  it("restores the selected chat from local storage", async () => {
    localStorage.setItem("deepfind.web.selected-chat", "chat_b");

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        return jsonResponse({
          chats: [
            {
              id: "chat_a",
              title: "Alpha",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:01:00Z",
              preview: "Alpha preview",
            },
            {
              id: "chat_b",
              title: "Bravo",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:02:00Z",
              preview: "Bravo preview",
            },
          ],
        });
      }
      if (url === "/api/chats/chat_b" && method === "GET") {
        return jsonResponse({
          chat: {
            id: "chat_b",
            title: "Bravo",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:02:00Z",
            messages: [
              {
                id: "msg_1",
                role: "assistant",
                content: "Loaded from the selected chat",
                created_at: "2026-03-22T00:02:00Z",
                mode: "fast",
                sources: [],
                artifacts: [],
              },
            ],
          },
        });
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await screen.findByText("Loaded from the selected chat");
    expect(screen.getByRole("heading", { name: "Bravo" })).toBeInTheDocument();
    expect(screen.queryByText("View detailed trace")).not.toBeInTheDocument();
  });

  it("renders mermaid markdown blocks as diagrams", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        return jsonResponse({
          chats: [
            {
              id: "chat_mermaid",
              title: "Mermaid",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:02:00Z",
              preview: "Diagram answer",
            },
          ],
        });
      }
      if (url === "/api/chats/chat_mermaid" && method === "GET") {
        return jsonResponse({
          chat: {
            id: "chat_mermaid",
            title: "Mermaid",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:02:00Z",
            messages: [
              {
                id: "msg_1",
                role: "assistant",
                content: "Here is the graph:\n\nflowchart TD\nA --> B\nstyle A fill:#e6f3ff,stroke:#333\n\nAfter the graph.",
                created_at: "2026-03-22T00:02:00Z",
                mode: "fast",
                sources: [],
                artifacts: [],
              },
            ],
          },
        });
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await screen.findByLabelText("Mermaid diagram");
    await waitFor(() => expect(mermaidMock.render).toHaveBeenCalled());
    expect(mermaidMock.initialize).toHaveBeenCalled();
    expect(mermaidMock.render).toHaveBeenCalledWith(
      expect.stringMatching(/^mermaid_/),
      "flowchart TD\nA --> B\nstyle A fill:#e6f3ff,stroke:#333",
    );
  });

  it("wraps markdown tables in a horizontal scroll container", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        return jsonResponse({
          chats: [
            {
              id: "chat_table",
              title: "Table",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:02:00Z",
              preview: "Table answer",
            },
          ],
        });
      }
      if (url === "/api/chats/chat_table" && method === "GET") {
        return jsonResponse({
          chat: {
            id: "chat_table",
            title: "Table",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:02:00Z",
            messages: [
              {
                id: "msg_1",
                role: "assistant",
                content:
                  "| A | B | C | D | E |\n| --- | --- | --- | --- | --- |\n| 1 | 2 | 3 | 4 | 5 |",
                created_at: "2026-03-22T00:02:00Z",
                mode: "fast",
                sources: [],
                artifacts: [],
              },
            ],
          },
        });
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    const table = await screen.findByRole("table");
    expect(table.closest(".markdown-table-scroll")).toBeInTheDocument();
  });

  it("renders structured key points and citations when provided by the API", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        return jsonResponse({
          chats: [
            {
              id: "chat_structured",
              title: "Structured",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:02:00Z",
              preview: "Structured answer",
            },
          ],
        });
      }
      if (url === "/api/chats/chat_structured" && method === "GET") {
        return jsonResponse({
          chat: {
            id: "chat_structured",
            title: "Structured",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:02:00Z",
            messages: [
              {
                id: "msg_1",
                role: "assistant",
                content: "Overview paragraph.",
                created_at: "2026-03-22T00:02:00Z",
                mode: "fast",
                sources: ["https://example.com/report"],
                artifacts: [],
                key_points: [
                  {
                    text: "A structured key point",
                    citation_ids: ["c1"],
                    confidence: "high",
                  },
                ],
                citations: [
                  {
                    id: "c1",
                    canonical_url: "https://example.com/report",
                    url: "https://example.com/report",
                    title: "Example Report",
                    publisher: "Example Publisher",
                  },
                ],
              },
            ],
          },
        });
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await screen.findByText("Overview paragraph.");
    const keyPointsHeading = screen.getByRole("heading", { name: "Key Points" });
    const keyPointsDetails = keyPointsHeading.closest("details");
    expect(keyPointsDetails).not.toBeNull();
    expect(keyPointsDetails).not.toHaveAttribute("open");
    const referencesHeading = screen.getByRole("heading", { name: "References" });
    const referencesDetails = referencesHeading.closest("details");
    expect(referencesDetails).not.toBeNull();
    expect(referencesDetails).not.toHaveAttribute("open");

    await userEvent.click(keyPointsHeading.closest("summary")!);
    await userEvent.click(referencesHeading.closest("summary")!);

    expect(keyPointsDetails).toHaveAttribute("open");
    expect(referencesDetails).toHaveAttribute("open");
    expect(screen.getByText("A structured key point")).toBeInTheDocument();
    expect(screen.getByText("High confidence")).toBeInTheDocument();
    const keyPointsSection = screen.getByRole("heading", { name: "Key Points" }).closest("details");
    expect(keyPointsSection).not.toBeNull();
    if (keyPointsSection) {
      expect(within(keyPointsSection).getByRole("link", { name: /\[1\] example\.com: Example Report/i })).toHaveAttribute(
        "href",
        "https://example.com/report",
      );
    }
    const referencesSection = screen.getByRole("heading", { name: "References" }).closest("details");
    expect(referencesSection).not.toBeNull();
    if (referencesSection) {
      expect(within(referencesSection).getByRole("link", { name: "example.com source 1" })).toHaveAttribute(
        "href",
        "https://example.com/report",
      );
    }
  });

  it("renders RAG citations as decoded knowledge-base download links", async () => {
    const ragUrl =
      "rag://knowledge-base/doc/pdf/%E4%BB%8E%E8%85%BE%E8%AE%AF%E8%B4%A2%E6%8A%A5%E7%9C%8B%E4%BA%A7%E4%B8%9A%E8%B6%8B%E5%8A%BF.pdf?page_start=2&page_end=3";
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        return jsonResponse({
          chats: [
            {
              id: "chat_rag_citation",
              title: "RAG citation",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:02:00Z",
              preview: "RAG answer",
            },
          ],
        });
      }
      if (url === "/api/chats/chat_rag_citation" && method === "GET") {
        return jsonResponse({
          chat: {
            id: "chat_rag_citation",
            title: "RAG citation",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:02:00Z",
            messages: [
              {
                id: "msg_rag",
                role: "assistant",
                content: "Tencent result [1].",
                created_at: "2026-03-22T00:02:00Z",
                mode: "fast",
                sources: [],
                artifacts: [],
                key_points: [
                  {
                    text: "Tencent result",
                    citation_ids: ["c1"],
                    confidence: "high",
                  },
                ],
                citations: [
                  {
                    id: "c1",
                    canonical_url: ragUrl,
                    url: ragUrl,
                    title:
                      "%E4%BB%8E%E8%85%BE%E8%AE%AF%E8%B4%A2%E6%8A%A5%E7%9C%8B%E4%BA%A7%E4%B8%9A%E8%B6%8B%E5%8A%BF.pdf%20(p.%202-3)",
                    publisher: "RAG knowledge base",
                  },
                ],
              },
            ],
          },
        });
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);
    render(<App />);

    await screen.findByText("Tencent result [1].");
    await userEvent.click(screen.getByRole("heading", { name: "Key Points" }).closest("summary")!);
    await userEvent.click(screen.getByRole("heading", { name: "References" }).closest("summary")!);

    const keyPointLink = screen.getByRole("link", {
      name: "[1] RAG knowledge base: 从腾讯财报看产业趋势.pdf (p. 2-3)",
    });
    expect(keyPointLink).toHaveAttribute("href", `/api/rag/files?citation=${encodeURIComponent(ragUrl)}`);
    expect(keyPointLink).toHaveAttribute("download");
    const referenceLink = screen.getByRole("link", { name: "RAG knowledge base source 1" });
    expect(referenceLink).toHaveAttribute("href", `/api/rag/files?citation=${encodeURIComponent(ragUrl)}`);
    expect(referenceLink).toHaveAttribute("download");
  });

  it("copies assistant markdown from the response card", async () => {
    const clipboard = {
      writeText: vi.fn(async () => undefined),
    };
    Object.defineProperty(window.navigator, "clipboard", {
      configurable: true,
      value: clipboard,
    });

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        return jsonResponse({
          chats: [
            {
              id: "chat_copy",
              title: "Copy",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:02:00Z",
              preview: "Markdown answer",
            },
          ],
        });
      }
      if (url === "/api/chats/chat_copy" && method === "GET") {
        return jsonResponse({
          chat: {
            id: "chat_copy",
            title: "Copy",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:02:00Z",
            messages: [
              {
                id: "msg_1",
                role: "assistant",
                content: "**Bold**\n\n- item",
                created_at: "2026-03-22T00:02:00Z",
                mode: "fast",
                sources: [],
                artifacts: [],
              },
            ],
          },
        });
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await screen.findByText("Bold");
    await userEvent.click(screen.getByRole("button", { name: "Copy markdown" }));

    expect(clipboard.writeText).toHaveBeenCalledWith("**Bold**\n\n- item");
    expect(screen.getByRole("button", { name: "Copy markdown" })).toHaveTextContent("Copied");
  });

  it("toggles the mobile chat drawer and closes it after selecting a chat", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        return jsonResponse({
          chats: [
            {
              id: "chat_a",
              title: "Alpha",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:01:00Z",
              preview: "Alpha preview",
            },
            {
              id: "chat_b",
              title: "Bravo",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:02:00Z",
              preview: "Bravo preview",
            },
          ],
        });
      }
      if (url === "/api/chats/chat_a" && method === "GET") {
        return jsonResponse({
          chat: {
            id: "chat_a",
            title: "Alpha",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:01:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_b" && method === "GET") {
        return jsonResponse({
          chat: {
            id: "chat_b",
            title: "Bravo",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:02:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await screen.findByRole("heading", { name: "Alpha" });

    const openChatsButton = screen.getByRole("button", { name: "Open chats" });
    expect(openChatsButton).toHaveAttribute("aria-expanded", "false");

    await userEvent.click(openChatsButton);
    expect(openChatsButton).toHaveAttribute("aria-expanded", "true");

    await userEvent.click(screen.getByRole("button", { name: "Bravo" }));

    await screen.findByRole("heading", { name: "Bravo" });
    expect(openChatsButton).toHaveAttribute("aria-expanded", "false");
  });

  it("focuses the composer after creating a new chat", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        return jsonResponse({ chats: [] });
      }
      if (url === "/api/chats" && method === "POST") {
        return jsonResponse({
          chat: {
            id: "chat_new",
            title: "Fresh chat",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:00:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    const composer = screen.getByLabelText("Ask DeepFind");
    const newChatButton = screen.getByRole("button", { name: "New chat" });
    newChatButton.focus();
    expect(newChatButton).toHaveFocus();

    await userEvent.click(newChatButton);

    await waitFor(() => expect(screen.getByRole("button", { name: "Fresh chat" })).toBeInTheDocument());
    await waitFor(() => expect(composer).toHaveFocus());
  });

  it("focuses the composer after switching chats", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        return jsonResponse({
          chats: [
            {
              id: "chat_a",
              title: "Alpha",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:01:00Z",
              preview: "Alpha preview",
            },
            {
              id: "chat_b",
              title: "Bravo",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:02:00Z",
              preview: "Bravo preview",
            },
          ],
        });
      }
      if (url === "/api/chats/chat_a" && method === "GET") {
        return jsonResponse({
          chat: {
            id: "chat_a",
            title: "Alpha",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:01:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_b" && method === "GET") {
        return jsonResponse({
          chat: {
            id: "chat_b",
            title: "Bravo",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:02:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    const composer = screen.getByLabelText("Ask DeepFind");
    await screen.findByRole("heading", { name: "Alpha" });

    await userEvent.click(screen.getByRole("button", { name: "Bravo" }));

    await screen.findByRole("heading", { name: "Bravo" });
    await waitFor(() => expect(composer).toHaveFocus());
  });

  it("deletes a chat from the sidebar without opening it or asking for confirmation", async () => {
    let bravoOpened = false;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        return jsonResponse({
          chats: [
            {
              id: "chat_a",
              title: "Alpha",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:01:00Z",
              preview: "Alpha preview",
            },
            {
              id: "chat_b",
              title: "Bravo",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:02:00Z",
              preview: "Bravo preview",
            },
          ],
        });
      }
      if (url === "/api/chats/chat_a" && method === "GET") {
        return jsonResponse({
          chat: {
            id: "chat_a",
            title: "Alpha",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:01:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_b" && method === "GET") {
        bravoOpened = true;
        return jsonResponse({
          chat: {
            id: "chat_b",
            title: "Bravo",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:02:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_b" && method === "DELETE") {
        return new Response(null, { status: 204 });
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);
    render(<App />);

    await screen.findByRole("heading", { name: "Alpha" });

    await userEvent.click(screen.getByRole("button", { name: "Delete Bravo" }));

    await waitFor(() => expect(screen.queryByRole("button", { name: "Bravo" })).not.toBeInTheDocument());
    expect(screen.getByRole("heading", { name: "Alpha" })).toBeInTheDocument();
    expect(bravoOpened).toBe(false);
  });

  it("scrolls to the latest assistant answer when opening chat history", async () => {
    const scrollTargets: Element[] = [];
    vi.spyOn(window.HTMLElement.prototype, "scrollIntoView").mockImplementation(function (this: Element) {
      scrollTargets.push(this);
    });

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        return jsonResponse({
          chats: [
            {
              id: "chat_a",
              title: "Alpha",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:01:00Z",
              preview: "Alpha preview",
            },
            {
              id: "chat_b",
              title: "Bravo",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:02:00Z",
              preview: "Bravo preview",
            },
          ],
        });
      }
      if (url === "/api/chats/chat_a" && method === "GET") {
        return jsonResponse({
          chat: {
            id: "chat_a",
            title: "Alpha",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:01:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_b" && method === "GET") {
        return jsonResponse({
          chat: {
            id: "chat_b",
            title: "Bravo",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:02:00Z",
            messages: [
              {
                id: "msg_1",
                role: "user",
                content: "Question one",
                created_at: "2026-03-22T00:00:00Z",
                mode: "fast",
                sources: [],
                artifacts: [],
              },
              {
                id: "msg_2",
                role: "assistant",
                content: "Earlier answer",
                created_at: "2026-03-22T00:01:00Z",
                mode: "fast",
                sources: [],
                artifacts: [],
              },
              {
                id: "msg_3",
                role: "user",
                content: "Question two",
                created_at: "2026-03-22T00:02:00Z",
                mode: "fast",
                sources: [],
                artifacts: [],
              },
              {
                id: "msg_4",
                role: "assistant",
                content: "Latest answer starts here",
                created_at: "2026-03-22T00:03:00Z",
                mode: "fast",
                sources: [],
                artifacts: [],
              },
            ],
          },
        });
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await screen.findByRole("heading", { name: "Alpha" });
    scrollTargets.length = 0;

    await userEvent.click(screen.getByRole("button", { name: "Bravo" }));

    await screen.findByText("Latest answer starts here");

    const assistantMessages = document.querySelectorAll('article[data-message-role="assistant"]');
    expect(assistantMessages).toHaveLength(2);
    expect(scrollTargets.at(-1)).toBe(assistantMessages[assistantMessages.length - 1]);
  });

  it("shows compact milestones, grouped sources, and a collapsed detailed trace by default", async () => {
    let chatsRequestCount = 0;
    const stream = createControlledStreamResponse();
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        chatsRequestCount += 1;
        if (chatsRequestCount === 1) {
          return jsonResponse({ chats: [] });
        }
        return jsonResponse({
          chats: [
            {
              id: "chat_2",
              title: "Final streamed answer",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:05:00Z",
              preview: "Final streamed answer",
            },
          ],
        });
      }
      if (url === "/api/chats" && method === "POST") {
        return jsonResponse({
          chat: {
            id: "chat_2",
            title: "New chat",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:00:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_2/messages/stream") {
        return stream.response;
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await userEvent.type(screen.getByLabelText("Ask DeepFind"), "Give me a quick brief");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    stream.push({ type: "run_started", data: { num_agent: 1 } });
    stream.push({
      type: "console_line",
      data: { text: "\u001b[2m+------------------------------------------------------------------------------+\u001b[0m" },
    });
    await screen.findByText("Planning");

    stream.push({ type: "plan_ready", data: { tasks: ["core facts", "sources"] } });
    stream.push({
      type: "console_line",
      data: { text: "\u001b[1;36m| PLAN                                                                         |\u001b[0m" },
    });
    await screen.findByText("2 tasks outlined for 1 agent");
    expect(screen.queryByText("Planner split the work into 2 tasks")).not.toBeInTheDocument();

    stream.push({ type: "worker_started", data: { name: "researcher", task: "core facts" } });
    stream.push({
      type: "console_line",
      data: { text: "\u001b[35m[12:00:00] RESEARCHER start      core facts\u001b[0m" },
    });
    stream.push({
      type: "tool_call",
      data: {
        name: "researcher",
        tool_name: "web_search",
        arguments: { engine: "google", query: "atlas ai funding" },
      },
    });
    stream.push({
      type: "console_line",
      data: {
        text: "\u001b[33m[12:00:00] RESEARCHER tool 1     web_search {'engine': 'google', 'query': 'atlas ai funding'}\u001b[0m",
      },
    });
    stream.push({
      type: "tool_result",
      data: { name: "researcher", tool_name: "web_search", status: "ok", summary: "web_search" },
    });
    stream.push({
      type: "console_line",
      data: { text: "\u001b[32m[12:00:00] RESEARCHER ok         web_search items=1\u001b[0m" },
    });
    await screen.findByText("Researching");

    stream.push({ type: "synthesize_started", data: { report_count: 2 } });
    stream.push({
      type: "console_line",
      data: { text: "\u001b[36m[12:00:00] LEAD       merge      2 worker reports\u001b[0m" },
    });
    await screen.findByText("Synthesizing");
    expect(screen.getByText("Merging 2 reports into the final answer")).toBeInTheDocument();
    stream.push({ type: "iteration", data: { name: "lead-synthesis", iteration: 2, status: "done" } });
    stream.push({
      type: "console_line",
      data: { text: '\u001b[32m[12:00:00] LEAD-SYNTHESIS done       2 rounds | {"summary":"merged"}\u001b[0m' },
    });
    stream.push({ type: "iteration", data: { name: "lead-final", iteration: 3, status: "done" } });
    stream.push({
      type: "console_line",
      data: { text: "\u001b[32m[12:00:00] LEAD-FINAL done       3 rounds | Final streamed answer\u001b[0m" },
    });

    stream.push({ type: "answer_delta", data: { delta: "Final streamed " } });
    stream.push({
      type: "answer_final",
      data: {
        answer_markdown: "Final streamed answer",
        sources: [
          "https://zhihu.com/question/1",
          "https://zhihu.com/question/2",
          "https://baidu.com/s?wd=atlas",
        ],
        artifacts: [
          {
            kind: "slides",
            label: "deck.html",
            path: "C:/tmp/deck.html",
            url: "/api/files?path=deck",
          },
        ],
        mode: "fast",
      },
    });
    stream.push({ type: "done", data: { chat_id: "chat_2" } });
    stream.close();

    await screen.findAllByText("Final streamed answer");
    expect(screen.getByText("Complete")).toBeInTheDocument();
    expect(screen.getByText("8 updates hidden")).toBeInTheDocument();
    expect(screen.queryByText('researcher called web_search for "atlas ai funding"')).not.toBeInTheDocument();
    expect(screen.getAllByText("zhihu.com")).toHaveLength(1);
    expect(screen.getByText("baidu.com")).toBeInTheDocument();

    await userEvent.click(screen.getByText("View detailed trace"));

    const terminal = screen.getByTestId("activity-terminal");
    expect(terminal.textContent).toContain("PLAN");
    expect(terminal.textContent).toContain("RESEARCHER tool 1     web_search {'engine': 'google', 'query': 'atlas ai funding'}");
    expect(terminal.textContent).toContain("RESEARCHER ok         web_search items=1");
    expect(terminal.textContent).toContain('LEAD-SYNTHESIS done       2 rounds | {"summary":"merged"}');
    expect(terminal.textContent).toContain("LEAD-FINAL done       3 rounds | Final streamed answer");
    expect(terminal.innerHTML).toContain("color: #ffd479");
    const referencesHeading = screen.getByRole("heading", { name: "References" });
    const referencesDetails = referencesHeading.closest("details");
    expect(referencesDetails).not.toBeNull();
    expect(referencesDetails).not.toHaveAttribute("open");
    await userEvent.click(referencesHeading.closest("summary")!);
    expect(referencesDetails).toHaveAttribute("open");
    expect(screen.getByRole("link", { name: "zhihu.com source 1" })).toHaveAttribute("href", "https://zhihu.com/question/1");
    expect(screen.getByRole("link", { name: "zhihu.com source 2" })).toHaveAttribute("href", "https://zhihu.com/question/2");
    expect(screen.getByRole("link", { name: "baidu.com source 3" })).toHaveAttribute("href", "https://baidu.com/s?wd=atlas");
    expect(screen.getByRole("link", { name: /Open/i })).toHaveAttribute("href", "/api/files?path=deck");
    expect(screen.getByRole("link", { name: /Download/i })).toHaveAttribute("href", "/api/files?path=deck");
  });

  it("uses instant bottom scrolling while a response is streaming", async () => {
    const scrollCalls: Array<ScrollIntoViewOptions | boolean | undefined> = [];
    vi.spyOn(window.HTMLElement.prototype, "scrollIntoView").mockImplementation(function (
      this: Element,
      arg?: ScrollIntoViewOptions | boolean,
    ) {
      if (this instanceof HTMLDivElement) {
        scrollCalls.push(arg);
      }
    });

    const stream = createControlledStreamResponse();
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        return jsonResponse({ chats: [] });
      }
      if (url === "/api/chats" && method === "POST") {
        return jsonResponse({
          chat: {
            id: "chat_scroll",
            title: "New chat",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:00:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_scroll/messages/stream") {
        return stream.response;
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await userEvent.type(screen.getByLabelText("Ask DeepFind"), "Stream me something");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    await waitFor(() =>
      expect(
        scrollCalls.some(
          (call) => typeof call === "object" && call !== null && call.behavior === "auto" && call.block === "end",
        ),
      ).toBe(true),
    );

    stream.close();
  });

  it("shows raw cli error lines in the detailed trace", async () => {
    let chatsRequestCount = 0;
    const stream = createControlledStreamResponse();
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        chatsRequestCount += 1;
        if (chatsRequestCount === 1) {
          return jsonResponse({ chats: [] });
        }
        return jsonResponse({
          chats: [
            {
              id: "chat_err",
              title: "Search error",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:05:00Z",
              preview: "Search error",
            },
          ],
        });
      }
      if (url === "/api/chats" && method === "POST") {
        return jsonResponse({
          chat: {
            id: "chat_err",
            title: "New chat",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:00:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_err/messages/stream") {
        return stream.response;
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await userEvent.type(screen.getByLabelText("Ask DeepFind"), "Show me search failures");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    stream.push({ type: "run_started", data: { num_agent: 1 } });
    stream.push({
      type: "tool_result",
      data: { name: "researcher", tool_name: "web_search", status: "error", summary: "timeout" },
    });
    stream.push({
      type: "console_line",
      data: { text: "\u001b[31m[12:00:00] RESEARCHER err        web_search timeout\u001b[0m" },
    });
    stream.push({
      type: "answer_final",
      data: {
        answer_markdown: "Done",
        sources: [],
        artifacts: [],
        mode: "fast",
      },
    });
    stream.push({ type: "done", data: { chat_id: "chat_err" } });
    stream.close();

    await screen.findByText("Done");
    await userEvent.click(screen.getByText("View detailed trace"));
    expect(screen.getByTestId("activity-terminal").textContent).toContain("RESEARCHER err        web_search timeout");
  });

  it("recovers after a streamed error and allows the next turn", async () => {
    let streamCount = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        return jsonResponse(
          streamCount === 0
            ? { chats: [] }
            : {
                chats: [
                  {
                    id: "chat_3",
                    title: "Recovery chat",
                    created_at: "2026-03-22T00:00:00Z",
                    updated_at: "2026-03-22T00:05:00Z",
                    preview: "Recovered answer",
                  },
                ],
              },
        );
      }
      if (url === "/api/chats" && method === "POST") {
        return jsonResponse({
          chat: {
            id: "chat_3",
            title: "New chat",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:00:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_3/messages/stream") {
        streamCount += 1;
        if (streamCount === 1) {
          return streamResponse([
            { type: "run_started", data: { num_agent: 1 } },
            { type: "error", data: { message: "Network hiccup" } },
            { type: "done", data: { chat_id: "chat_3" } },
          ]);
        }
        return streamResponse([
          { type: "run_started", data: { num_agent: 1 } },
          {
            type: "answer_final",
            data: {
              answer_markdown: "Recovered answer",
              sources: [],
              artifacts: [],
              mode: "fast",
            },
          },
          { type: "done", data: { chat_id: "chat_3" } },
        ]);
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await userEvent.type(screen.getByLabelText("Ask DeepFind"), "First attempt");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    await screen.findAllByText("Network hiccup");
    expect(screen.getByText("Error")).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("button", { name: "Send" })).toBeEnabled());

    await userEvent.type(screen.getByLabelText("Ask DeepFind"), "Second attempt");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    await screen.findAllByText("Recovered answer");
  });

  it("streams in parallel across chats and preserves results when switching", async () => {
    const streamA = createControlledStreamResponse();
    const streamB = createControlledStreamResponse();
    let alphaStreamAborted = false;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        return jsonResponse({
          chats: [
            {
              id: "chat_a",
              title: "Alpha",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:01:00Z",
              preview: "Alpha preview",
            },
            {
              id: "chat_b",
              title: "Bravo",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:02:00Z",
              preview: "Bravo preview",
            },
          ],
        });
      }
      if (url === "/api/chats/chat_a" && method === "GET") {
        return jsonResponse({
          chat: {
            id: "chat_a",
            title: "Alpha",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:01:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_b" && method === "GET") {
        return jsonResponse({
          chat: {
            id: "chat_b",
            title: "Bravo",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:02:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_a/messages/stream") {
        init?.signal?.addEventListener("abort", () => {
          alphaStreamAborted = true;
        });
        return streamA.response;
      }
      if (url === "/api/chats/chat_b/messages/stream") {
        return streamB.response;
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await screen.findByRole("heading", { name: "Alpha" });

    await userEvent.type(screen.getByLabelText("Ask DeepFind"), "Question A");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    await userEvent.click(screen.getByRole("button", { name: "Bravo" }));
    await screen.findByRole("heading", { name: "Bravo" });
    expect(alphaStreamAborted).toBe(false);
    await waitFor(() => expect(screen.getByRole("button", { name: "Send" })).toBeEnabled());

    await userEvent.type(screen.getByLabelText("Ask DeepFind"), "Question B");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    streamA.push({
      type: "answer_final",
      data: {
        answer_markdown: "Answer A",
        sources: [],
        artifacts: [],
        mode: "fast",
      },
    });
    streamA.push({ type: "done", data: { chat_id: "chat_a" } });
    streamA.close();

    streamB.push({
      type: "answer_final",
      data: {
        answer_markdown: "Answer B",
        sources: [],
        artifacts: [],
        mode: "fast",
      },
    });
    streamB.push({ type: "done", data: { chat_id: "chat_b" } });
    streamB.close();

    await waitFor(() => expect(screen.getByRole("heading", { name: "Bravo" })).toBeInTheDocument());

    await userEvent.click(screen.getByRole("button", { name: "Alpha" }));
    await screen.findByText("Answer A");

    await userEvent.click(screen.getByRole("button", { name: "Bravo" }));
    await screen.findByText("Answer B");
  });

  it("shows a running badge for background chats with in-flight requests", async () => {
    const streamA = createControlledStreamResponse();
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === "string" ? input : input.toString();
      const method = (init?.method ?? "GET").toUpperCase();

      if (url === "/api/chats" && method === "GET") {
        return jsonResponse({
          chats: [
            {
              id: "chat_a",
              title: "Alpha",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:01:00Z",
              preview: "Alpha preview",
            },
            {
              id: "chat_b",
              title: "Bravo",
              created_at: "2026-03-22T00:00:00Z",
              updated_at: "2026-03-22T00:02:00Z",
              preview: "Bravo preview",
            },
          ],
        });
      }
      if (url === "/api/chats/chat_a" && method === "GET") {
        return jsonResponse({
          chat: {
            id: "chat_a",
            title: "Alpha",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:01:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_b" && method === "GET") {
        return jsonResponse({
          chat: {
            id: "chat_b",
            title: "Bravo",
            created_at: "2026-03-22T00:00:00Z",
            updated_at: "2026-03-22T00:02:00Z",
            messages: [],
          },
        });
      }
      if (url === "/api/chats/chat_a/messages/stream") {
        return streamA.response;
      }
      if (url === "/api/health" && method === "GET") {
        return jsonResponse({ status: "ok", requires_token: false });
      }
      throw new Error(`Unhandled request: ${method} ${url}`);
    });

    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await screen.findByRole("heading", { name: "Alpha" });

    await userEvent.type(screen.getByLabelText("Ask DeepFind"), "Question A");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    await userEvent.click(screen.getByRole("button", { name: "Bravo" }));
    await screen.findByRole("heading", { name: "Bravo" });

    const alphaTile = screen.getByRole("button", { name: "Alpha" }).closest(".chat-tile") as HTMLElement | null;
    expect(alphaTile).not.toBeNull();
    if (alphaTile) {
      await waitFor(() => expect(within(alphaTile).getByText("Running")).toBeInTheDocument());
    }

    const bravoTile = screen.getByRole("button", { name: "Bravo" }).closest(".chat-tile") as HTMLElement | null;
    expect(bravoTile).not.toBeNull();
    if (bravoTile) {
      expect(within(bravoTile).queryByText("Running")).not.toBeInTheDocument();
    }

    streamA.close();
  });
});

describe("App session, deep links, and background runs", () => {
  const T0 = "2026-03-22T00:00:00Z";

  function userMessage(id: string, content: string) {
    return { id, role: "user", content, created_at: T0, mode: "fast", sources: [], artifacts: [] };
  }

  function assistantMessage(id: string, content: string, artifacts: unknown[] = []) {
    return { id, role: "assistant", content, created_at: T0, mode: "fast", sources: [], artifacts };
  }

  function chatPayload(id: string, title: string, messages: unknown[]) {
    return { id, title, created_at: T0, updated_at: T0, messages };
  }

  function summary(id: string, title: string) {
    return { id, title, created_at: T0, updated_at: T0, preview: "" };
  }

  function requestUrl(input: RequestInfo | URL): string {
    return typeof input === "string" ? input : input.toString();
  }

  function countCalls(fetchMock: ReturnType<typeof vi.fn>, url: string): number {
    return fetchMock.mock.calls.filter(([input, init]) => {
      const method = ((init as RequestInit | undefined)?.method ?? "GET").toUpperCase();
      return requestUrl(input as RequestInfo | URL) === url && method === "GET";
    }).length;
  }

  function setVisibility(state: "visible" | "hidden") {
    Object.defineProperty(document, "visibilityState", { configurable: true, get: () => state });
    document.dispatchEvent(new Event("visibilitychange"));
  }

  beforeEach(() => {
    localStorage.clear();
    window.history.replaceState(null, "", "/");
  });

  afterEach(() => {
    cleanup();
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    Reflect.deleteProperty(document, "visibilityState");
    window.history.replaceState(null, "", "/");
  });

  it("W-06 opens the chat from ?chat= and strips the parameter", async () => {
    window.history.replaceState(null, "", "/?chat=chat_deep&keep=1");
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = requestUrl(input);
      if (url === "/api/health") return jsonResponse({ status: "ok", requires_token: false });
      if (url === "/api/chats") return jsonResponse({ chats: [summary("chat_other", "Other")] });
      if (url === "/api/chats/chat_deep") {
        return jsonResponse({
          chat: chatPayload("chat_deep", "Shared video", [
            userMessage("m1", "Summarize this video"),
            assistantMessage("m2", "Deep link answer"),
          ]),
          running: false,
        });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    expect(await screen.findByText("Deep link answer")).toBeInTheDocument();
    expect(countCalls(fetchMock, "/api/chats/chat_other")).toBe(0);
    expect(window.location.search).toBe("?keep=1");
    expect(localStorage.getItem("deepfind_selected_chat_id") ?? "chat_deep").toBe("chat_deep");
  });

  it("W-07 shows an error and falls back to the chat list when ?chat= is missing", async () => {
    window.history.replaceState(null, "", "/?chat=chat_gone");
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = requestUrl(input);
      if (url === "/api/health") return jsonResponse({ status: "ok", requires_token: false });
      if (url === "/api/chats") return jsonResponse({ chats: [summary("chat_a", "Alpha")] });
      if (url === "/api/chats/chat_gone") return jsonResponse({ detail: "Chat not found" }, 404);
      if (url === "/api/chats/chat_a") {
        return jsonResponse({
          chat: chatPayload("chat_a", "Alpha", [userMessage("m1", "Hi"), assistantMessage("m2", "Alpha answer")]),
        });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    expect(await screen.findByText("Alpha answer")).toBeInTheDocument();
    expect(screen.getByText("Chat not found or has been deleted.")).toBeInTheDocument();
    expect(window.location.search).toBe("");
  });

  it("W-08 polls a running chat after 3s and doubles the interval", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = requestUrl(input);
      if (url === "/api/health") return jsonResponse({ status: "ok", requires_token: false });
      if (url === "/api/chats") return jsonResponse({ chats: [summary("chat_run", "Running")] });
      if (url === "/api/chats/chat_run") {
        return jsonResponse({ chat: chatPayload("chat_run", "Running", [userMessage("m1", "Long job")]), running: true });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    await screen.findByText("Long job");
    await screen.findByText(/正在后台运行/);
    const base = countCalls(fetchMock, "/api/chats/chat_run");
    expect(base).toBe(1);

    await vi.advanceTimersByTimeAsync(2_900);
    expect(countCalls(fetchMock, "/api/chats/chat_run")).toBe(1);
    await vi.advanceTimersByTimeAsync(200);
    await waitFor(() => expect(countCalls(fetchMock, "/api/chats/chat_run")).toBe(2));

    await vi.advanceTimersByTimeAsync(5_700);
    expect(countCalls(fetchMock, "/api/chats/chat_run")).toBe(2);
    await vi.advanceTimersByTimeAsync(400);
    await waitFor(() => expect(countCalls(fetchMock, "/api/chats/chat_run")).toBe(3));
    expect(screen.queryByText("查询已中断（服务可能已重启）")).not.toBeInTheDocument();
  });

  it("W-09 does not poll while hidden and refreshes as soon as the page is visible", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = requestUrl(input);
      if (url === "/api/health") return jsonResponse({ status: "ok", requires_token: false });
      if (url === "/api/chats") return jsonResponse({ chats: [summary("chat_run", "Running")] });
      if (url === "/api/chats/chat_run") {
        return jsonResponse({ chat: chatPayload("chat_run", "Running", [userMessage("m1", "Long job")]), running: true });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    await screen.findByText("Long job");
    await screen.findByText(/正在后台运行/);

    setVisibility("hidden");
    await vi.advanceTimersByTimeAsync(60_000);
    expect(countCalls(fetchMock, "/api/chats/chat_run")).toBe(1);

    setVisibility("visible");
    await waitFor(() => expect(countCalls(fetchMock, "/api/chats/chat_run")).toBe(2));
  });

  it("W-10 stops polling and renders the answer once the run finishes", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    let detailCalls = 0;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = requestUrl(input);
      if (url === "/api/health") return jsonResponse({ status: "ok", requires_token: false });
      if (url === "/api/chats") return jsonResponse({ chats: [summary("chat_run", "Running")] });
      if (url === "/api/chats/chat_run") {
        detailCalls += 1;
        if (detailCalls === 1) {
          return jsonResponse({ chat: chatPayload("chat_run", "Running", [userMessage("m1", "Long job")]), running: true });
        }
        return jsonResponse({
          chat: chatPayload("chat_run", "Running", [userMessage("m1", "Long job"), assistantMessage("m2", "Finished answer")]),
          running: false,
        });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    await screen.findByText("Long job");
    await screen.findByText(/正在后台运行/);

    await vi.advanceTimersByTimeAsync(3_100);
    expect(await screen.findByText("Finished answer")).toBeInTheDocument();
    expect(screen.queryByText(/正在后台运行/)).not.toBeInTheDocument();

    await vi.advanceTimersByTimeAsync(60_000);
    expect(detailCalls).toBe(2);
  });

  it("W-11 shows the interrupted notice and resends the last question", async () => {
    let streamBody = "";
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = requestUrl(input);
      if (url === "/api/health") return jsonResponse({ status: "ok", requires_token: false });
      if (url === "/api/chats") return jsonResponse({ chats: [summary("chat_int", "Interrupted")] });
      if (url === "/api/chats/chat_int") {
        return jsonResponse({ chat: chatPayload("chat_int", "Interrupted", [userMessage("m1", "Lost question")]), running: false });
      }
      if (url === "/api/chats/chat_int/messages/stream") {
        streamBody = String(init?.body ?? "");
        return streamResponse([
          {
            type: "answer_final",
            data: { answer_markdown: "Recovered answer", sources: [], artifacts: [], mode: "fast" },
          },
          { type: "done", data: { chat_id: "chat_int" } },
        ]);
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    expect(await screen.findByText("查询已中断（服务可能已重启）")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "重新发送" }));

    await waitFor(() => expect(streamBody).not.toBe(""));
    expect(JSON.parse(streamBody)).toMatchObject({ content: "Lost question" });
    expect(await screen.findAllByText("Recovered answer")).not.toHaveLength(0);
    expect(screen.queryByText("查询已中断（服务可能已重启）")).not.toBeInTheDocument();
  });

  it("W-12/W-13 sandboxes slides and navigates them with postMessage only", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = requestUrl(input);
      if (url === "/api/health") return jsonResponse({ status: "ok", requires_token: false });
      if (url === "/api/chats") return jsonResponse({ chats: [summary("chat_s", "Slides")] });
      if (url === "/api/chats/chat_s") {
        return jsonResponse({
          chat: chatPayload("chat_s", "Slides", [
            userMessage("m1", "Make slides"),
            assistantMessage("m2", "Here is the deck", [
              { kind: "slides", label: "deck.html", path: "C:/tmp/deck.html", url: "/api/files?path=deck" },
            ]),
          ]),
        });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    const { container } = render(<App />);
    await screen.findByText("Here is the deck");

    const iframe = await screen.findByTitle("deck.html");
    expect(iframe.getAttribute("sandbox")).toBe("allow-scripts");

    const contentDocumentGetter = vi.fn(() => null);
    Object.defineProperty(iframe, "contentDocument", { configurable: true, get: contentDocumentGetter });
    const postMessage = vi.fn();
    Object.defineProperty(iframe, "contentWindow", { configurable: true, get: () => ({ postMessage }) });

    const bubble = container.querySelector(".artifact-slides-bubble")!;
    fireEvent.wheel(bubble, { deltaY: 120 });
    fireEvent.wheel(bubble, { deltaY: -120 });

    expect(postMessage).toHaveBeenNthCalledWith(1, { type: "deepfind:slides-nav", key: "ArrowRight" }, "*");
    expect(postMessage).toHaveBeenNthCalledWith(2, { type: "deepfind:slides-nav", key: "ArrowLeft" }, "*");
    expect(contentDocumentGetter).not.toHaveBeenCalled();
  });

  it("W-14 logs in through POST /api/session without storing the token", async () => {
    let authenticated = false;
    let sessionAuth: string | null = null;
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = requestUrl(input);
      const method = (init?.method ?? "GET").toUpperCase();
      if (url === "/api/health") return jsonResponse({ status: "ok", requires_token: true });
      if (url === "/api/session" && method === "POST") {
        sessionAuth = new Headers(init?.headers).get("Authorization");
        authenticated = true;
        return new Response(null, { status: 204 });
      }
      if (url === "/api/chats") {
        if (new Headers(init?.headers).has("Authorization")) {
          throw new Error("Authorization header must not be sent after login");
        }
        return authenticated ? jsonResponse({ chats: [] }) : jsonResponse({ detail: "unauthorized" }, 401);
      }
      throw new Error(`Unexpected request: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await userEvent.type(await screen.findByPlaceholderText("Paste your token"), "secret-token");
    await userEvent.click(screen.getByRole("button", { name: "Authenticate" }));

    expect(await screen.findByRole("heading", { name: "New chat" })).toBeInTheDocument();
    expect(sessionAuth).toBe("Bearer secret-token");
    for (let index = 0; index < localStorage.length; index += 1) {
      expect(localStorage.getItem(localStorage.key(index)!)).not.toContain("secret-token");
    }
  });

  it("W-14 keeps the login form and reports an invalid token", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = requestUrl(input);
      const method = (init?.method ?? "GET").toUpperCase();
      if (url === "/api/health") return jsonResponse({ status: "ok", requires_token: true });
      if (url === "/api/session" && method === "POST") return jsonResponse({ detail: "unauthorized" }, 401);
      if (url === "/api/chats") return jsonResponse({ detail: "unauthorized" }, 401);
      throw new Error(`Unexpected request: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await userEvent.type(await screen.findByPlaceholderText("Paste your token"), "wrong");
    await userEvent.click(screen.getByRole("button", { name: "Authenticate" }));

    expect(await screen.findByText("Invalid access token.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Authenticate" })).toBeInTheDocument();
    expect(localStorage.length).toBe(0);
  });

  it("W-15 uses the server default_enabled flag over the name rule", async () => {
    let capturedBody = "";
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = requestUrl(input);
      const method = (init?.method ?? "GET").toUpperCase();
      if (url === "/api/health") return jsonResponse({ status: "ok", requires_token: false });
      if (url === "/api/chats" && method === "GET") {
        return jsonResponse({
          chats: [],
          tools: [
            { name: "web_search", description: "Search the web.", parameters: ["query"], default_enabled: false },
            { name: "gen_img", description: "Generate an image.", parameters: ["prompt"], default_enabled: true },
            { name: "xhs_search", description: "Search Xiaohongshu.", parameters: ["query"] },
          ],
        });
      }
      if (url === "/api/chats" && method === "POST") {
        return jsonResponse({ chat: chatPayload("chat_1", "New chat", []) });
      }
      if (url === "/api/chats/chat_1/messages/stream") {
        capturedBody = String(init?.body ?? "");
        return streamResponse([
          { type: "answer_final", data: { answer_markdown: "ok", sources: [], artifacts: [], mode: "fast" } },
          { type: "done", data: { chat_id: "chat_1" } },
        ]);
      }
      throw new Error(`Unexpected request: ${method} ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    const toolsButton = await screen.findByRole("button", { name: "Tools" });
    await waitFor(() => expect(toolsButton).toHaveTextContent("Tools 1"));
    await userEvent.type(screen.getByLabelText("Ask DeepFind"), "Draw a cat");
    await userEvent.click(screen.getByRole("button", { name: "Send" }));

    await waitFor(() => expect(capturedBody).not.toBe(""));
    expect(JSON.parse(capturedBody)).toMatchObject({ selected_tools: ["gen_img"] });
  });
});
