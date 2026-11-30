import { afterEach, describe, expect, it, vi } from "vitest";
import * as api from "./api";

afterEach(() => {
  vi.restoreAllMocks();
  localStorage.clear();
});

describe("session auth", () => {
  it("W-01 exchanges the token for a cookie without persisting it", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(null, { status: 204 }));
    await api.createSession("tkn");
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/session",
      expect.objectContaining({
        method: "POST",
        headers: expect.objectContaining({ Authorization: "Bearer tkn" }),
      }),
    );
    expect(localStorage.length).toBe(0);
  });

  it("W-01 rejects an invalid token with HttpError 401", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ detail: "unauthorized" }), { status: 401 }),
    );
    await expect(api.createSession("bad")).rejects.toMatchObject({ status: 401 });
  });

  it("W-02 migrates a legacy localStorage token and deletes it", async () => {
    localStorage.setItem("deepfind_auth_token", "old");
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(null, { status: 204 }));
    await expect(api.migrateLegacyToken()).resolves.toBe("migrated");
    expect(localStorage.getItem("deepfind_auth_token")).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("W-02 does nothing without a legacy token", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch");
    await expect(api.migrateLegacyToken()).resolves.toBe("none");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("W-03 deletes a rejected legacy token", async () => {
    localStorage.setItem("deepfind_auth_token", "old");
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response("unauthorized", { status: 401 }));
    await expect(api.migrateLegacyToken()).resolves.toBe("rejected");
    expect(localStorage.getItem("deepfind_auth_token")).toBeNull();
  });

  it("W-03 keeps the legacy token after a network error", async () => {
    localStorage.setItem("deepfind_auth_token", "old");
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new TypeError("Failed to fetch"));
    await expect(api.migrateLegacyToken()).resolves.toBe("deferred");
    expect(localStorage.getItem("deepfind_auth_token")).toBe("old");
  });

  it("W-04 does not attach Authorization headers to API calls", async () => {
    localStorage.setItem("deepfind_auth_token", "old");
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ chat: { id: "chat_1", messages: [] }, running: false }), { status: 200 }),
    );
    await api.getChat("chat_1");
    const init = fetchMock.mock.calls[0][1] ?? {};
    expect(new Headers(init.headers).has("Authorization")).toBe(false);
  });

  it("deleteSession sends DELETE /api/session", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(null, { status: 204 }));
    await api.deleteSession();
    expect(fetchMock).toHaveBeenCalledWith("/api/session", expect.objectContaining({ method: "DELETE" }));
  });
});

describe("deep link", () => {
  it("W-05 accepts only valid chat ids", () => {
    expect(api.parseChatDeepLink("?chat=chat_abc-1")).toBe("chat_abc-1");
    expect(api.parseChatDeepLink("?foo=1&chat=chat_X")).toBe("chat_X");
    expect(api.parseChatDeepLink("?chat=../x")).toBeNull();
    expect(api.parseChatDeepLink("?chat=chat_")).toBeNull();
    expect(api.parseChatDeepLink(`?chat=chat_${"a".repeat(65)}`)).toBeNull();
    expect(api.parseChatDeepLink("")).toBeNull();
  });
});

describe("chat detail", () => {
  it("returns the running flag with the chat", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ chat: { id: "chat_1", messages: [] }, running: true }), { status: 200 }),
    );
    await expect(api.getChatDetail("chat_1")).resolves.toMatchObject({ chat: { id: "chat_1" }, running: true });
  });

  it("W-08 backs off from 3 seconds to a 30 second cap", () => {
    expect([0, 1, 2, 3, 4, 5, 10].map(api.nextPollDelayMs)).toEqual([3000, 6000, 12000, 24000, 30000, 30000, 30000]);
  });
});
