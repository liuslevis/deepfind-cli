import DeepFindKit
import Foundation
@testable import DeepFindIOS

struct StubTransportError: Error {}

/// Minimal `HTTPTransport` stub keyed by `"METHOD /path"`.
actor StubTransport: HTTPTransport {
    struct Response {
        var status: Int = 200
        var headers: [String: String] = [:]
        var body: Data = Data()
        var fails = false

        static func json(_ object: Any, status: Int = 200) -> Response {
            Response(status: status, headers: ["content-type": "application/json"],
                     body: try! JSONSerialization.data(withJSONObject: object))
        }

        static let failure = Response(fails: true)
    }

    private(set) var requests: [HTTPRequest] = []
    private var responses: [String: [Response]] = [:]

    func on(_ method: String, _ path: String, _ response: Response) {
        responses["\(method) \(path)", default: []].append(response)
    }

    func send(_ request: HTTPRequest) async throws -> (HTTPResponseHead, Data) {
        requests.append(request)
        let key = "\(request.method) \(request.url.path)"
        guard var queue = responses[key], !queue.isEmpty else {
            throw StubTransportError()
        }
        let response = queue.removeFirst()
        responses[key] = queue
        if response.fails {
            throw StubTransportError()
        }
        return (HTTPResponseHead(status: response.status, headers: response.headers), response.body)
    }

    func openStream(_ request: HTTPRequest) async throws -> (HTTPResponseHead, AsyncThrowingStream<String, Error>) {
        let (head, data) = try await send(request)
        let lines = String(decoding: data, as: UTF8.self).components(separatedBy: "\n")
        return (head, AsyncThrowingStream { continuation in
            lines.forEach { continuation.yield($0) }
            continuation.finish()
        })
    }
}

final class InMemoryTokenStore: TokenStoring {
    var token: String?
    init(_ token: String? = nil) { self.token = token }
    func load() -> String? { token }
    func save(_ token: String) throws { self.token = token }
    func delete() throws { token = nil }
}

final class InMemoryConfigurationStore: ConfigurationStoring {
    var configuration: DeepFindConfiguration?
    init(_ configuration: DeepFindConfiguration? = nil) { self.configuration = configuration }
    func load() -> DeepFindConfiguration? { configuration }
    func save(_ configuration: DeepFindConfiguration) { self.configuration = configuration }
    func clear() { configuration = nil }
}

@MainActor
final class InMemoryCookieStore: SessionCookieStore {
    var cookies: [HTTPCookie] = []
    var removedHosts: [String] = []
    func allCookies() async -> [HTTPCookie] { cookies }
    func setCookie(_ cookie: HTTPCookie) async {
        cookies.removeAll { $0.name == cookie.name && $0.domain == cookie.domain }
        cookies.append(cookie)
    }
    func removeWebsiteData(forHost host: String) async {
        removedHosts.append(host)
        cookies.removeAll { SessionCookieInstaller.domain($0.domain, matches: host) }
    }
}

let testBaseURL = URL(string: "https://mac.tail1234.ts.net")!
let testSetCookie = "deepfind_session=v1.123.sig; HttpOnly; Path=/; SameSite=strict; Secure; Max-Age=2592000"
