import XCTest
@testable import DeepFindKit

final class ShareSubmitterTests: XCTestCase {
    static let sse = ["content-type": "text/event-stream; charset=utf-8"]
    static let tools: [[String: Any]] = [
        ["name": "web_search", "description": "", "parameters": [], "default_enabled": true],
        ["name": "x_search", "description": "", "parameters": [], "default_enabled": false],
        ["name": "gen_img", "description": "", "parameters": [], "default_enabled": false],
    ]

    private var directory: URL!
    private var transport: FakeTransport!
    private var store: SharedChatRecordStore!
    private var submitter: ShareSubmitter!

    override func setUp() async throws {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent("dfk-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        transport = FakeTransport()
        store = SharedChatRecordStore(fileURL: directory.appendingPathComponent("records.json"))
        let api = DeepFindAPI(baseURL: URL(string: "https://mac.tail1234.ts.net")!, token: "tok", transport: transport)
        submitter = ShareSubmitter(
            api: api,
            store: store,
            now: { Date(timeIntervalSince1970: 1_000) },
            statusWindowNanoseconds: 50_000_000
        )
    }

    override func tearDown() async throws {
        try? FileManager.default.removeItem(at: directory)
    }

    private func stubToolsAndCreate() async {
        await transport.on("GET", "/api/chats", .json(["chats": [], "tools": Self.tools]))
        await transport.on("POST", "/api/chats", .json(["chat": ["id": "chat_1", "title": "t", "created_at": "", "updated_at": "", "messages": []]]))
    }

    private func requestKeys() async -> [String] {
        await transport.requests.map { "\($0.method) \($0.url.path)" }
    }

    // K-21
    func testAcceptedOn200EventStreamWithoutRunStarted() async throws {
        await stubToolsAndCreate()
        await transport.on("POST", "/api/chats/chat_1/messages/stream",
                           .init(headers: Self.sse, lines: ["event: answer_final", "data: {}", "", "event: done", "data: {}", ""]))

        let outcome = await submitter.submit(content: "总结 https://example.com", chatTitle: "example.com")

        XCTAssertEqual(outcome, .accepted(chatID: "chat_1"))
        XCTAssertEqual(store.load().first?.state, .accepted)
        let requests = await transport.requests
        XCTAssertEqual(requests.map { "\($0.method) \($0.url.path)" },
                       ["GET /api/chats", "POST /api/chats", "POST /api/chats/chat_1/messages/stream"])
        for request in requests {
            XCTAssertEqual(request.headers["Authorization"], "Bearer tok")
        }
        XCTAssertEqual(requests[2].headers["Accept"], "text/event-stream")
        XCTAssertEqual(requests[2].headers["Content-Type"], "application/json")
        let create = try XCTUnwrap(JSONSerialization.jsonObject(with: requests[1].body ?? Data()) as? [String: Any])
        XCTAssertEqual(create["title"] as? String, "example.com")
        let body = try XCTUnwrap(JSONSerialization.jsonObject(with: requests[2].body ?? Data()) as? [String: Any])
        XCTAssertEqual(body["selected_tools"] as? [String], ["web_search"])
        XCTAssertEqual(body["content"] as? String, "总结 https://example.com")
        XCTAssertEqual(body["mode"] as? String, "fast")
        XCTAssertEqual(body["research_mode"] as? String, "research")
        XCTAssertNil(body["model_target"])
    }

    // K-22
    func testEndlessStreamIsStillAcceptedAfterStatusWindow() async throws {
        await stubToolsAndCreate()
        await transport.on("POST", "/api/chats/chat_1/messages/stream",
                           .init(headers: Self.sse, lines: ["event: run_started", "data: {}", ""], endless: true))

        let outcome = await submitter.submit(content: "q", chatTitle: "t")

        XCTAssertEqual(outcome, .accepted(chatID: "chat_1"))
        XCTAssertEqual(store.load().first?.state, .accepted)
    }

    // K-23
    func testSSEErrorMarksFailed() async throws {
        await stubToolsAndCreate()
        await transport.on("POST", "/api/chats/chat_1/messages/stream", .init(headers: Self.sse, lines: [
            "event: error",
            #"data: {"timestamp":"x","data":{"message":"Model is not configured"}}"#,
            "",
        ], endless: true))

        let outcome = await submitter.submit(content: "q", chatTitle: "t")

        XCTAssertEqual(outcome, .failed(chatID: "chat_1", message: "Model is not configured"))
        XCTAssertEqual(store.load().first?.state, .failed)
    }

    // K-24
    func testHTTPErrorsAreFailedWithDetail() async throws {
        await stubToolsAndCreate()
        await transport.on("POST", "/api/chats/chat_1/messages/stream",
                           .json(["detail": "content too long"], status: 400))

        let outcome = await submitter.submit(content: "q", chatTitle: "t")

        XCTAssertEqual(outcome, .failed(chatID: "chat_1", message: "content too long"))
        XCTAssertEqual(store.load().first?.state, .failed)
    }

    func testUnauthorizedIsReportedBeforeCreatingChat() async throws {
        await transport.on("GET", "/api/chats", .json(["detail": "unauthorized"], status: 401))

        let outcome = await submitter.submit(content: "q", chatTitle: "t")

        guard case .failed(nil, _) = outcome else {
            return XCTFail("expected failure without chat, got \(outcome)")
        }
        let keys = await requestKeys()
        XCTAssertEqual(keys, ["GET /api/chats"])
        XCTAssertEqual(store.load(), [])
    }

    // K-25
    func testNonEventStream200IsNotAccepted() async throws {
        await stubToolsAndCreate()
        await transport.on("POST", "/api/chats/chat_1/messages/stream",
                           .init(status: 200, headers: ["content-type": "text/html"], body: Data("<html>".utf8)))

        let outcome = await submitter.submit(content: "q", chatTitle: "t")

        guard case .failed(chatID: "chat_1", _) = outcome else {
            return XCTFail("expected failed, got \(outcome)")
        }
        XCTAssertEqual(store.load().first?.state, .failed)
    }

    // K-26
    func testTransportErrorLeavesStateUnknown() async throws {
        await stubToolsAndCreate()
        await transport.on("POST", "/api/chats/chat_1/messages/stream", .failure())

        let outcome = await submitter.submit(content: "q", chatTitle: "t")

        XCTAssertEqual(outcome, .unknown(chatID: "chat_1"))
        XCTAssertEqual(store.load().first?.state, .chatCreated)
    }

    // K-27
    func testServerWithoutDefaultEnabledIsRejectedBeforeCreatingChat() async throws {
        await transport.on("GET", "/api/chats", .json(["chats": [], "tools": [["name": "web_search", "description": "", "parameters": []]]]))

        let outcome = await submitter.submit(content: "q", chatTitle: "t")

        guard case .failed(nil, let message) = outcome else {
            return XCTFail("expected failed, got \(outcome)")
        }
        XCTAssertFalse(message.isEmpty)
        let keys = await requestKeys()
        XCTAssertEqual(keys, ["GET /api/chats"])
    }

    // K-28
    func testRetryDoesNotResendWhenUserMessageAlreadyStored() async throws {
        try store.record(chatID: "chat_1", state: .chatCreated, at: Date(timeIntervalSince1970: 1))
        await transport.on("GET", "/api/chats/chat_1", .json([
            "chat": ["id": "chat_1", "title": "t", "created_at": "", "updated_at": "",
                     "messages": [["id": "m1", "role": "user", "content": "总结这个", "created_at": ""]]],
            "running": true,
        ]))

        let outcome = await submitter.retry(chatID: "chat_1", content: "  总结这个\n")

        XCTAssertEqual(outcome, .accepted(chatID: "chat_1"))
        XCTAssertEqual(store.load().first?.state, .accepted)
        let keys = await requestKeys()
        XCTAssertEqual(keys, ["GET /api/chats/chat_1"])
    }

    // K-29
    func testRetryResendsWhenUserMessageMissing() async throws {
        try store.record(chatID: "chat_1", state: .chatCreated, at: Date(timeIntervalSince1970: 1))
        await transport.on("GET", "/api/chats/chat_1", .json([
            "chat": ["id": "chat_1", "title": "t", "created_at": "", "updated_at": "", "messages": []],
            "running": false,
        ]))
        await transport.on("GET", "/api/chats", .json(["chats": [], "tools": Self.tools]))
        await transport.on("POST", "/api/chats/chat_1/messages/stream",
                           .init(headers: Self.sse, lines: ["event: done", "data: {}", ""]))

        let outcome = await submitter.retry(chatID: "chat_1", content: "总结这个")

        XCTAssertEqual(outcome, .accepted(chatID: "chat_1"))
        let keys = await requestKeys()
        XCTAssertEqual(keys.filter { $0 == "POST /api/chats/chat_1/messages/stream" }.count, 1)
        XCTAssertEqual(store.load().first?.state, .accepted)
    }

    // K-30
    func testAbandonDeletesChatAndRecord() async throws {
        try store.record(chatID: "chat_1", state: .failed, at: Date(timeIntervalSince1970: 1))
        await transport.on("DELETE", "/api/chats/chat_1", .init(status: 204))

        try await submitter.abandon(chatID: "chat_1")

        let keys = await requestKeys()
        XCTAssertEqual(keys, ["DELETE /api/chats/chat_1"])
        XCTAssertEqual(store.load(), [])
    }
}
