import XCTest
@testable import DeepFindKit

private let base = URL(string: "https://mac.tail1234.ts.net")!
private let cookieHeader = "deepfind_session=v1.123.sig; HttpOnly; Path=/; SameSite=strict; Secure; Max-Age=2592000"

// Logic behind A-03..A-06 (SetupModel / SessionCookieInstaller), testable off Darwin.
final class ConnectionSetupTests: XCTestCase {
    func testTokenRequiredVerifiesTokenAndExchangesSession() async throws {
        let transport = FakeTransport()
        await transport.on("GET", "/api/health", .json(["ok": true, "requires_token": true]))
        await transport.on("GET", "/api/chats", .json(["chats": [], "tools": []]))
        await transport.on("POST", "/api/session", .init(status: 204, headers: ["Set-Cookie": cookieHeader]))

        let result = await ConnectionSetup.verify(baseURL: base, token: " tok ", transport: transport)

        XCTAssertEqual(result, .success(SetupResult(baseURL: base, requiresToken: true, sessionSetCookie: cookieHeader)))
        let requests = await transport.requests
        XCTAssertEqual(requests.map { "\($0.method) \($0.url.path)" }, ["GET /api/health", "GET /api/chats", "POST /api/session"])
        XCTAssertEqual(requests[1].headers["Authorization"], "Bearer tok")
        XCTAssertEqual(requests[2].headers["Authorization"], "Bearer tok")
    }

    // A-04
    func testNoTokenRequiredSkipsVerificationAndSession() async {
        let transport = FakeTransport()
        await transport.on("GET", "/api/health", .json(["ok": true, "requires_token": false]))

        let result = await ConnectionSetup.verify(baseURL: base, token: "", transport: transport)

        XCTAssertEqual(result, .success(SetupResult(baseURL: base, requiresToken: false, sessionSetCookie: nil)))
        let count = await transport.requests.count
        XCTAssertEqual(count, 1)
    }

    func testMissingTokenWhenRequired() async {
        let transport = FakeTransport()
        await transport.on("GET", "/api/health", .json(["ok": true, "requires_token": true]))

        let result = await ConnectionSetup.verify(baseURL: base, token: "  ", transport: transport)

        XCTAssertEqual(result, .failure(.tokenRequired))
    }

    // A-05
    func testUnauthorizedIsInvalidToken() async {
        let transport = FakeTransport()
        await transport.on("GET", "/api/health", .json(["ok": true, "requires_token": true]))
        await transport.on("GET", "/api/chats", .json(["detail": "unauthorized"], status: 401))

        let result = await ConnectionSetup.verify(baseURL: base, token: "bad", transport: transport)

        XCTAssertEqual(result, .failure(.invalidToken))
        XCTAssertTrue(SetupFailure.invalidToken.userMessage.contains("Token"))
    }

    // A-06
    func testTransportErrorIsNetworkFailure() async {
        let transport = FakeTransport()
        await transport.on("GET", "/api/health", .failure())

        let result = await ConnectionSetup.verify(baseURL: base, token: "tok", transport: transport)

        XCTAssertEqual(result, .failure(.network))
        XCTAssertTrue(SetupFailure.network.userMessage.contains("Tailscale"))
    }

    func testSessionWithoutCookieIsReported() async {
        let transport = FakeTransport()
        await transport.on("GET", "/api/health", .json(["ok": true, "requires_token": true]))
        await transport.on("GET", "/api/chats", .json(["chats": [], "tools": []]))
        await transport.on("POST", "/api/session", .init(status: 204))

        let result = await ConnectionSetup.verify(baseURL: base, token: "tok", transport: transport)

        XCTAssertEqual(result, .failure(.missingSessionCookie))
    }

    func testServerErrorShowsDetail() async {
        let transport = FakeTransport()
        await transport.on("GET", "/api/health", .json(["detail": "boom"], status: 500))

        let result = await ConnectionSetup.verify(baseURL: base, token: "tok", transport: transport)

        XCTAssertEqual(result, .failure(.server("boom")))
        XCTAssertEqual(SetupFailure.server("boom").userMessage, "boom")
    }

    func testBaseURLErrorsHaveMessages() {
        let errors: [BaseURLError] = [.invalid, .notHTTPS, .hasCredentials, .hasPath, .hasQueryOrFragment, .notTailnetHost]
        for error in errors {
            XCTAssertFalse(SetupFailure.invalidURL(error).userMessage.isEmpty)
        }
        XCTAssertTrue(SetupFailure.invalidURL(.notTailnetHost).userMessage.contains(".ts.net"))
    }

    func testDeleteSession() async throws {
        let transport = FakeTransport()
        await transport.on("DELETE", "/api/session", .init(status: 204))

        try await DeepFindAPI(baseURL: base, token: "tok", transport: transport).deleteSession()

        let methods = await transport.requests.map(\.method)
        XCTAssertEqual(methods, ["DELETE"])
    }

    // A-03 (decision part)
    func testCookieRefreshWindow() {
        let now = Date(timeIntervalSince1970: 1_000_000)
        XCTAssertTrue(SessionCookiePolicy.needsRefresh(expiresAt: nil, now: now))
        XCTAssertTrue(SessionCookiePolicy.needsRefresh(expiresAt: now.addingTimeInterval(12 * 3600), now: now))
        XCTAssertFalse(SessionCookiePolicy.needsRefresh(expiresAt: now.addingTimeInterval(20 * 24 * 3600), now: now))
        XCTAssertTrue(SessionCookiePolicy.needsRefresh(expiresAt: now.addingTimeInterval(-1), now: now))
    }
}
