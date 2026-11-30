import Foundation

public struct HTTPRequest: Sendable {
    public var method: String
    public var url: URL
    public var headers: [String: String]
    public var body: Data?

    public init(method: String, url: URL, headers: [String: String] = [:], body: Data? = nil) {
        self.method = method
        self.url = url
        self.headers = headers
        self.body = body
    }
}

public struct HTTPResponseHead: Sendable {
    public let status: Int
    /// Keys are lowercased.
    public let headers: [String: String]

    public init(status: Int, headers: [String: String]) {
        self.status = status
        self.headers = Dictionary(headers.map { ($0.key.lowercased(), $0.value) }, uniquingKeysWith: { _, last in last })
    }
}

/// Network seam: `URLSessionTransport` on Darwin, `FakeTransport` in tests.
public protocol HTTPTransport: Sendable {
    func send(_ request: HTTPRequest) async throws -> (HTTPResponseHead, Data)
    /// Returns the response head and the body as a stream of lines (without newline).
    func openStream(_ request: HTTPRequest) async throws -> (HTTPResponseHead, AsyncThrowingStream<String, Error>)
}

public enum APIError: Error, Equatable {
    case unauthorized
    case http(status: Int, detail: String)
    case notEventStream(contentType: String)
    case serverTooOld
    case decoding

    public var userMessage: String {
        switch self {
        case .unauthorized:
            return "Token 无效或已过期，请打开 DeepFind App 重新配置。"
        case .http(let status, let detail):
            return detail.isEmpty ? "服务端返回错误（HTTP \(status)）" : detail
        case .notEventStream(let contentType):
            return "服务端返回了非流式响应（\(contentType.isEmpty ? "无 Content-Type" : contentType)）"
        case .serverTooOld:
            return "DeepFind 服务端版本过旧，请先升级服务端。"
        case .decoding:
            return "无法解析服务端响应。"
        }
    }
}

public struct ChatMessageSnapshot: Equatable, Sendable {
    public let role: String
    public let content: String
}

public struct ChatSnapshot: Equatable, Sendable {
    public let id: String
    public let title: String
    public let messages: [ChatMessageSnapshot]
    public let running: Bool
}

/// Minimal client for the DeepFind web API used by the share extension.
public struct DeepFindAPI: Sendable {
    public let baseURL: URL
    private let token: String
    private let transport: HTTPTransport

    public init(baseURL: URL, token: String, transport: HTTPTransport) {
        self.baseURL = baseURL
        self.token = token
        self.transport = transport
    }

    /// `GET /api/health` → `requires_token`.
    public func requiresToken() async throws -> Bool {
        let object = try await sendJSON(method: "GET", path: "api/health")
        guard let requiresToken = object["requires_token"] as? Bool else {
            throw APIError.decoding
        }
        return requiresToken
    }

    /// `GET /api/chats` with the Bearer token; throws `.unauthorized` on 401.
    public func verifyToken() async throws {
        _ = try await sendJSON(method: "GET", path: "api/chats")
    }

    /// `POST /api/session`; returns the raw `Set-Cookie` header (nil when the server
    /// has no token configured and therefore issues no cookie).
    public func createSession() async throws -> String? {
        let (head, data) = try await transport.send(makeRequest(method: "POST", path: "api/session"))
        try Self.check(head, data)
        return head.headers["set-cookie"]
    }

    public func deleteSession() async throws {
        let (head, data) = try await transport.send(makeRequest(method: "DELETE", path: "api/session"))
        try Self.check(head, data)
    }

    /// Names of tools the server enables by default (`ToolOption.default_enabled`).
    public func defaultEnabledTools() async throws -> [String] {
        let object = try await sendJSON(method: "GET", path: "api/chats")
        guard let tools = object["tools"] as? [[String: Any]], !tools.isEmpty else {
            throw APIError.serverTooOld
        }
        var names: [String] = []
        for tool in tools {
            guard let name = tool["name"] as? String, let enabled = tool["default_enabled"] as? Bool else {
                throw APIError.serverTooOld
            }
            if enabled {
                names.append(name)
            }
        }
        return names
    }

    public func createChat(title: String) async throws -> String {
        let body = try JSONSerialization.data(withJSONObject: ["title": title])
        let object = try await sendJSON(method: "POST", path: "api/chats", body: body)
        guard let chat = object["chat"] as? [String: Any], let id = chat["id"] as? String, !id.isEmpty else {
            throw APIError.decoding
        }
        return id
    }

    public func chat(_ chatID: String) async throws -> ChatSnapshot {
        let object = try await sendJSON(method: "GET", path: "api/chats/\(chatID)")
        guard let chat = object["chat"] as? [String: Any], let id = chat["id"] as? String else {
            throw APIError.decoding
        }
        let messages = (chat["messages"] as? [[String: Any]] ?? []).compactMap { message -> ChatMessageSnapshot? in
            guard let role = message["role"] as? String, let content = message["content"] as? String else {
                return nil
            }
            return ChatMessageSnapshot(role: role, content: content)
        }
        return ChatSnapshot(
            id: id,
            title: chat["title"] as? String ?? "",
            messages: messages,
            running: object["running"] as? Bool ?? false
        )
    }

    public func deleteChat(_ chatID: String) async throws {
        let request = makeRequest(method: "DELETE", path: "api/chats/\(chatID)")
        let (head, data) = try await transport.send(request)
        if head.status == 404 {
            return
        }
        try Self.check(head, data)
    }

    /// Throws on non-200 or non-SSE responses; otherwise the request has been accepted
    /// (the server stores the user message and starts the worker before responding).
    public func sendMessage(chatID: String, content: String, selectedTools: [String]) async throws -> AsyncThrowingStream<SSEEvent, Error> {
        let payload: [String: Any] = [
            "content": content,
            "mode": "fast",
            "research_mode": "research",
            "selected_tools": selectedTools,
        ]
        var request = makeRequest(
            method: "POST",
            path: "api/chats/\(chatID)/messages/stream",
            body: try JSONSerialization.data(withJSONObject: payload)
        )
        request.headers["Accept"] = "text/event-stream"

        let (head, lines) = try await transport.openStream(request)
        guard head.status == 200 else {
            var collected: [String] = []
            do {
                for try await line in lines {
                    collected.append(line)
                    if collected.count > 200 { break }
                }
            } catch {
                // Best effort: the status code alone is enough to report the failure.
            }
            try Self.check(head, Data(collected.joined(separator: "\n").utf8))
            throw APIError.http(status: head.status, detail: "")
        }
        let contentType = head.headers["content-type"] ?? ""
        guard contentType.lowercased().hasPrefix("text/event-stream") else {
            throw APIError.notEventStream(contentType: contentType)
        }

        return AsyncThrowingStream { continuation in
            let task = Task {
                var parser = SSEParser()
                do {
                    for try await line in lines {
                        if let event = parser.consume(line: line) {
                            continuation.yield(event)
                        }
                    }
                    if let event = parser.consume(line: "") {
                        continuation.yield(event)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    // MARK: - Helpers

    private func makeRequest(method: String, path: String, body: Data? = nil) -> HTTPRequest {
        var headers = ["Accept": "application/json"]
        if !token.isEmpty {
            headers["Authorization"] = "Bearer \(token)"
        }
        if body != nil {
            headers["Content-Type"] = "application/json"
        }
        return HTTPRequest(method: method, url: baseURL.appendingPathComponent(path), headers: headers, body: body)
    }

    private func sendJSON(method: String, path: String, body: Data? = nil) async throws -> [String: Any] {
        let (head, data) = try await transport.send(makeRequest(method: method, path: path, body: body))
        try Self.check(head, data)
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw APIError.decoding
        }
        return object
    }

    static func check(_ head: HTTPResponseHead, _ data: Data) throws {
        if head.status == 401 {
            throw APIError.unauthorized
        }
        guard (200..<300).contains(head.status) else {
            throw APIError.http(status: head.status, detail: detail(from: data))
        }
    }

    /// FastAPI errors are `{"detail": "..."}`; some endpoints return plain text.
    static func detail(from data: Data) -> String {
        if let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let detail = object["detail"] as? String {
            return detail
        }
        let text = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        if text.lowercased().hasPrefix("<") {
            return ""
        }
        return String(text.prefix(500))
    }
}
