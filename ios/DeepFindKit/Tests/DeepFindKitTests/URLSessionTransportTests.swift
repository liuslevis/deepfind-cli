#if canImport(Darwin)
import XCTest
@testable import DeepFindKit

// K-32 (macOS only: URLSession is not available off Darwin without FoundationNetworking)
final class URLSessionTransportTests: XCTestCase {
    override func tearDown() {
        StubURLProtocol.handler = nil
        super.tearDown()
    }

    private func makeTransport() -> URLSessionTransport {
        let configuration = URLSessionTransport.makeConfiguration()
        configuration.protocolClasses = [StubURLProtocol.self]
        return URLSessionTransport(configuration: configuration)
    }

    func testConfigurationIsEphemeralAndCookieless() {
        let configuration = URLSessionTransport.makeConfiguration()
        XCTAssertFalse(configuration.httpShouldSetCookies)
        XCTAssertEqual(configuration.httpCookieAcceptPolicy, .never)
        XCTAssertNil(configuration.urlCache)
        XCTAssertNil(configuration.urlCredentialStorage, "ephemeral configurations have no persistent credential storage")
    }

    func testHeadersAreCaseInsensitiveAndRequestHeadersAreSent() async throws {
        StubURLProtocol.handler = { request in
            XCTAssertEqual(request.value(forHTTPHeaderField: "Authorization"), "Bearer tok")
            XCTAssertNil(request.value(forHTTPHeaderField: "Cookie"))
            return (200, ["Content-Type": "application/json", "Set-Cookie": "deepfind_session=v1.1.x; HttpOnly"], Data("{}".utf8))
        }
        let request = HTTPRequest(
            method: "GET",
            url: URL(string: "https://mac.tail1234.ts.net/api/chats")!,
            headers: ["Authorization": "Bearer tok"]
        )

        let (head, data) = try await makeTransport().send(request)

        XCTAssertEqual(head.status, 200)
        XCTAssertEqual(head.headers["content-type"], "application/json")
        XCTAssertEqual(head.headers["set-cookie"], "deepfind_session=v1.1.x; HttpOnly")
        XCTAssertEqual(data, Data("{}".utf8))
    }

    func testStreamYieldsLinesIncludingBlankSeparators() async throws {
        StubURLProtocol.handler = { _ in
            (200, ["Content-Type": "text/event-stream"], Data("event: done\r\ndata: {}\r\n\r\n: ping\n".utf8))
        }
        let request = HTTPRequest(method: "POST", url: URL(string: "https://mac.tail1234.ts.net/api/chats/chat_1/messages/stream")!)

        let (head, lines) = try await makeTransport().openStream(request)
        var collected: [String] = []
        for try await line in lines {
            collected.append(line)
        }

        XCTAssertEqual(head.headers["content-type"], "text/event-stream")
        XCTAssertEqual(collected, ["event: done", "data: {}", "", ": ping"])
    }
}

final class StubURLProtocol: URLProtocol {
    nonisolated(unsafe) static var handler: ((URLRequest) -> (Int, [String: String], Data))?

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let handler = Self.handler, let url = request.url else {
            client?.urlProtocol(self, didFailWithError: NSError(domain: "StubURLProtocol", code: 1))
            return
        }
        let (status, headers, body) = handler(request)
        let response = HTTPURLResponse(url: url, statusCode: status, httpVersion: "HTTP/1.1", headerFields: headers)!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: body)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}
#endif
