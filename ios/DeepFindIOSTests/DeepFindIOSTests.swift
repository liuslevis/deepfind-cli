import DeepFindKit
import WebKit
import XCTest
@testable import DeepFindIOS

// A-01
final class KeychainTokenStoreTests: XCTestCase {
    private var store: KeychainTokenStore!

    override func setUp() {
        super.setUp()
        store = KeychainTokenStore(account: "test-web-token", accessGroup: AppEnvironment.current().keychainAccessGroup)
        try? store.delete()
    }

    override func tearDown() {
        try? store.delete()
        super.tearDown()
    }

    func testRoundTripAndAttributes() throws {
        XCTAssertNil(store.load())

        try store.save("first")
        try store.save("second")
        XCTAssertEqual(store.load(), "second")

        let attributes = try XCTUnwrap(store.storedAttributes())
        XCTAssertEqual(attributes[kSecAttrAccessible as String] as? String,
                       kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly as String)
        if let group = store.accessGroup {
            XCTAssertEqual(attributes[kSecAttrAccessGroup as String] as? String, group)
        }

        try store.delete()
        XCTAssertNil(store.load())
    }
}

// A-02, A-03
@MainActor
final class SessionCookieInstallerTests: XCTestCase {
    func testInstallWritesHttpOnlySecureCookieIntoWebKit() async throws {
        let cookieStore = WebKitSessionCookieStore(dataStore: .nonPersistent())
        let installer = SessionCookieInstaller(baseURL: testBaseURL, tokenStore: InMemoryTokenStore("tok"),
                                               transport: StubTransport(), cookieStore: cookieStore)

        try await installer.install(setCookieHeader: testSetCookie)

        let cookies = await cookieStore.allCookies()
        let cookie = try XCTUnwrap(cookies.first { $0.name == "deepfind_session" })
        XCTAssertTrue(cookie.isHTTPOnly)
        XCTAssertTrue(cookie.isSecure)
        XCTAssertEqual(cookie.domain, "mac.tail1234.ts.net")
        let expires = try XCTUnwrap(cookie.expiresDate, "Max-Age must be parsed so ensureValid() can skip fresh cookies")
        XCTAssertEqual(expires.timeIntervalSinceNow, 2_592_000, accuracy: 60)
    }

    func testEnsureValidRefreshesCookieExpiringSoon() async throws {
        let now = Date()
        let cookieStore = InMemoryCookieStore()
        cookieStore.cookies = [makeCookie(expires: now.addingTimeInterval(12 * 3600))]
        let transport = StubTransport()
        await transport.on("POST", "/api/session", .init(status: 204, headers: ["Set-Cookie": testSetCookie]))
        let installer = SessionCookieInstaller(baseURL: testBaseURL, tokenStore: InMemoryTokenStore("tok"),
                                               transport: transport, cookieStore: cookieStore, now: { now })

        let refreshed = try await installer.ensureValid()

        XCTAssertTrue(refreshed)
        let requests = await transport.requests
        XCTAssertEqual(requests.count, 1)
        XCTAssertEqual(requests.first?.headers["Authorization"], "Bearer tok")
    }

    func testEnsureValidSkipsFreshCookie() async throws {
        let now = Date()
        let cookieStore = InMemoryCookieStore()
        cookieStore.cookies = [makeCookie(expires: now.addingTimeInterval(20 * 24 * 3600))]
        let transport = StubTransport()
        let installer = SessionCookieInstaller(baseURL: testBaseURL, tokenStore: InMemoryTokenStore("tok"),
                                               transport: transport, cookieStore: cookieStore, now: { now })

        let refreshed = try await installer.ensureValid()

        XCTAssertFalse(refreshed)
        let count = await transport.requests.count
        XCTAssertEqual(count, 0)
    }

    func testClearDeletesSessionAndWebsiteData() async {
        let cookieStore = InMemoryCookieStore()
        cookieStore.cookies = [makeCookie(expires: Date().addingTimeInterval(3600))]
        let transport = StubTransport()
        await transport.on("DELETE", "/api/session", .init(status: 204))
        let installer = SessionCookieInstaller(baseURL: testBaseURL, tokenStore: InMemoryTokenStore("tok"),
                                               transport: transport, cookieStore: cookieStore)

        await installer.clear()

        XCTAssertEqual(cookieStore.removedHosts, ["mac.tail1234.ts.net"])
        XCTAssertTrue(cookieStore.cookies.isEmpty)
    }

    private func makeCookie(expires: Date) -> HTTPCookie {
        HTTPCookie(properties: [
            .name: "deepfind_session",
            .value: "v1.old.sig",
            .domain: "mac.tail1234.ts.net",
            .path: "/",
            .secure: "TRUE",
            .expires: expires,
        ])!
    }
}

// A-04..A-06
@MainActor
final class SetupModelTests: XCTestCase {
    private var transport: StubTransport!
    private var tokens: InMemoryTokenStore!
    private var configurations: InMemoryConfigurationStore!
    private var installedCookies: [String] = []
    private var completed: [DeepFindConfiguration] = []

    override func setUp() async throws {
        transport = StubTransport()
        tokens = InMemoryTokenStore()
        configurations = InMemoryConfigurationStore()
        installedCookies = []
        completed = []
    }

    private func makeModel() -> SetupModel {
        let model = SetupModel(
            transport: transport,
            tokenStore: tokens,
            configurationStore: configurations,
            installCookie: { [weak self] header, _ in self?.installedCookies.append(header) },
            onComplete: { [weak self] configuration in self?.completed.append(configuration) }
        )
        model.urlText = testBaseURL.absoluteString
        return model
    }

    func testPrefillsDefaultHostOnlyWithoutSavedConfiguration() {
        let prefilled = SetupModel(transport: transport, tokenStore: tokens, configurationStore: configurations,
                                   defaultHost: "mmbp.tail1234.ts.net", installCookie: { _, _ in }, onComplete: { _ in })
        XCTAssertEqual(prefilled.urlText, "https://mmbp.tail1234.ts.net")

        configurations.configuration = DeepFindConfiguration(baseURL: testBaseURL, confirmedHost: "mac.tail1234.ts.net", requiresToken: false)
        let saved = SetupModel(transport: transport, tokenStore: tokens, configurationStore: configurations,
                               defaultHost: "mmbp.tail1234.ts.net", installCookie: { _, _ in }, onComplete: { _ in })
        XCTAssertEqual(saved.urlText, testBaseURL.absoluteString)
    }

    func testNewHostRequiresConfirmationBeforeAnyRequest() async {
        let model = makeModel()

        await model.submit()

        XCTAssertEqual(model.hostToConfirm, "mac.tail1234.ts.net")
        let count = await transport.requests.count
        XCTAssertEqual(count, 0)
    }

    func testSuccessfulSetupSavesTokenCookieAndConfiguration() async {
        await transport.on("GET", "/api/health", .json(["requires_token": true]))
        await transport.on("GET", "/api/chats", .json(["chats": [], "tools": []]))
        await transport.on("POST", "/api/session", .init(status: 204, headers: ["Set-Cookie": testSetCookie]))
        let model = makeModel()
        model.tokenText = "tok"

        await model.submit()
        await model.confirmHost()

        XCTAssertNil(model.errorMessage)
        XCTAssertEqual(tokens.token, "tok")
        XCTAssertEqual(installedCookies, [testSetCookie])
        let expected = DeepFindConfiguration(baseURL: testBaseURL, confirmedHost: "mac.tail1234.ts.net", requiresToken: true)
        XCTAssertEqual(configurations.configuration, expected)
        XCTAssertEqual(completed, [expected])
    }

    func testAlertDismissalBeforeConfirmStillConnects() async {
        await transport.on("GET", "/api/health", .json(["requires_token": false]))
        let model = makeModel()

        await model.submit()
        // SwiftUI resets the alert binding before the confirm button's Task runs.
        model.hostConfirmationDismissed()
        await model.confirmHost()

        XCTAssertNil(model.errorMessage)
        XCTAssertEqual(completed.count, 1)
    }

    // A-04
    func testNoTokenRequiredSkipsTokenVerification() async {
        await transport.on("GET", "/api/health", .json(["requires_token": false]))
        let model = makeModel()

        await model.connect(testBaseURL)

        let paths = await transport.requests.map(\.url.path)
        XCTAssertEqual(paths, ["/api/health"])
        XCTAssertEqual(configurations.configuration?.requiresToken, false)
        XCTAssertNil(tokens.token)
    }

    // A-05
    func testUnauthorizedShowsInvalidTokenAndSavesNothing() async {
        await transport.on("GET", "/api/health", .json(["requires_token": true]))
        await transport.on("GET", "/api/chats", .json(["detail": "unauthorized"], status: 401))
        let model = makeModel()
        model.tokenText = "bad"

        await model.connect(testBaseURL)

        XCTAssertEqual(model.errorMessage, SetupFailure.invalidToken.userMessage)
        XCTAssertNil(tokens.token)
        XCTAssertNil(configurations.configuration)
        XCTAssertTrue(completed.isEmpty)
    }

    // A-06
    func testNetworkErrorKeepsExistingConfiguration() async {
        let existing = DeepFindConfiguration(baseURL: testBaseURL, confirmedHost: "mac.tail1234.ts.net", requiresToken: true)
        configurations.configuration = existing
        tokens.token = "old"
        await transport.on("GET", "/api/health", .failure)
        let model = makeModel()
        model.tokenText = "new"

        await model.submit()

        XCTAssertNil(model.hostToConfirm, "confirmed host should not be asked again")
        XCTAssertTrue(model.errorMessage?.contains("Tailscale") ?? false)
        XCTAssertEqual(configurations.configuration, existing)
        XCTAssertEqual(tokens.token, "old")
    }
}

// A-07, A-08
@MainActor
final class ForegroundRouterTests: XCTestCase {
    private var directory: URL!
    private var records: SharedChatRecordStore!
    private var loaded: [URL] = []
    private var reloads = 0

    override func setUp() async throws {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        records = SharedChatRecordStore(fileURL: directory.appendingPathComponent("shares.json"))
        loaded = []
        reloads = 0
    }

    override func tearDown() async throws {
        try? FileManager.default.removeItem(at: directory)
    }

    private func makeRouter(refreshed: Bool = false) -> ForegroundRouter {
        ForegroundRouter(
            baseURL: testBaseURL,
            records: records,
            ensureSession: { refreshed },
            load: { [weak self] in self?.loaded.append($0) },
            reload: { [weak self] in self?.reloads += 1 }
        )
    }

    func testOpensNewestAcceptedShareAndMarksShown() async throws {
        let t0 = Date(timeIntervalSince1970: 1_000)
        try records.record(chatID: "chat_old", state: .accepted, at: t0)
        try records.record(chatID: "chat_new", state: .accepted, at: t0.addingTimeInterval(60))
        let router = makeRouter()

        await router.sceneBecameActive()

        XCTAssertEqual(loaded, [URL(string: "https://mac.tail1234.ts.net/?chat=chat_new")!])
        XCTAssertNil(records.nextChatToOpen(), "older accepted records are marked shown too")
    }

    func testNoRecordDoesNotReloadAfterInitialLoad() async {
        let router = makeRouter()

        await router.sceneBecameActive()
        await router.sceneBecameActive()

        XCTAssertEqual(loaded, [testBaseURL])
        XCTAssertEqual(reloads, 0)
    }

    func testRefreshedCookieReloadsCurrentPage() async {
        let router = makeRouter(refreshed: true)

        await router.sceneBecameActive()
        await router.sceneBecameActive()

        XCTAssertEqual(loaded, [testBaseURL])
        XCTAssertEqual(reloads, 1)
    }
}

// A-09
@MainActor
final class WebViewStoreTests: XCTestCase {
    func testNavigationPolicyMapping() {
        let store = WebViewStore(baseURL: testBaseURL, token: "secret-token", dataStore: .nonPersistent(), openExternal: { _ in })

        XCTAssertEqual(store.action(for: URL(string: "https://mac.tail1234.ts.net/?chat=chat_1"), isMainFrame: true), .allow)
        XCTAssertEqual(store.action(for: URL(string: "https://mac.tail1234.ts.net/api/files?path=a.pdf"), isMainFrame: true), .download)
        XCTAssertEqual(store.action(for: URL(string: "https://mac.tail1234.ts.net/api/files?path=deck.html"), isMainFrame: false), .allow)
        let external = URL(string: "https://example.com/article")!
        XCTAssertEqual(store.action(for: external, isMainFrame: true), .openExternal(external))
        XCTAssertEqual(store.action(for: URL(string: "javascript:alert(1)"), isMainFrame: true), .cancel)
        XCTAssertEqual(store.action(for: URL(string: "https://mac.tail1234.ts.net/?t=secret-token"), isMainFrame: true), .cancel)
        XCTAssertEqual(store.action(for: nil, isMainFrame: true), .cancel)
    }
}
