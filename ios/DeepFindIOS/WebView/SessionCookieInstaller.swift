import DeepFindKit
import Foundation
import WebKit

/// Abstraction over `WKWebsiteDataStore` so cookie logic can be tested with an in-memory store.
@MainActor
protocol SessionCookieStore: AnyObject {
    func allCookies() async -> [HTTPCookie]
    func setCookie(_ cookie: HTTPCookie) async
    func removeWebsiteData(forHost host: String) async
}

@MainActor
final class WebKitSessionCookieStore: SessionCookieStore {
    let dataStore: WKWebsiteDataStore

    init(dataStore: WKWebsiteDataStore? = nil) {
        self.dataStore = dataStore ?? .default()
    }

    func allCookies() async -> [HTTPCookie] {
        await dataStore.httpCookieStore.allCookies()
    }

    func setCookie(_ cookie: HTTPCookie) async {
        await dataStore.httpCookieStore.setCookie(cookie)
    }

    func removeWebsiteData(forHost host: String) async {
        for cookie in await allCookies() where SessionCookieInstaller.domain(cookie.domain, matches: host) {
            await dataStore.httpCookieStore.deleteCookie(cookie)
        }
        let types = WKWebsiteDataStore.allWebsiteDataTypes()
        let records = await dataStore.dataRecords(ofTypes: types)
        let matching = records.filter { SessionCookieInstaller.domain($0.displayName, matches: host) }
        await dataStore.removeData(ofTypes: types, for: matching)
    }
}

/// Exchanges the Keychain token for the HttpOnly `deepfind_session` cookie (DESIGN_IOS 7.3, B.4).
@MainActor
final class SessionCookieInstaller {
    let baseURL: URL
    private let tokenStore: TokenStoring
    private let transport: HTTPTransport
    private let cookieStore: SessionCookieStore
    private let now: () -> Date

    init(baseURL: URL, tokenStore: TokenStoring, transport: HTTPTransport,
         cookieStore: SessionCookieStore, now: @escaping () -> Date = Date.init) {
        self.baseURL = baseURL
        self.tokenStore = tokenStore
        self.transport = transport
        self.cookieStore = cookieStore
        self.now = now
    }

    private var host: String {
        baseURL.host?.lowercased() ?? ""
    }

    @discardableResult
    func install(setCookieHeader: String) async throws -> HTTPCookie {
        let cookies = HTTPCookie.cookies(withResponseHeaderFields: ["Set-Cookie": setCookieHeader], for: baseURL)
        guard let cookie = cookies.first(where: { $0.name == SessionCookiePolicy.cookieName }) else {
            throw SetupFailure.missingSessionCookie
        }
        await cookieStore.setCookie(cookie)
        return cookie
    }

    func currentCookie() async -> HTTPCookie? {
        await cookieStore.allCookies().first {
            $0.name == SessionCookiePolicy.cookieName && Self.domain($0.domain, matches: host)
        }
    }

    /// Re-exchanges the cookie when it is missing or expires within 24 hours.
    /// Returns true when a new cookie was installed. Throws `APIError.unauthorized` when
    /// the stored token is rejected, or a transport error when the server is unreachable.
    @discardableResult
    func ensureValid() async throws -> Bool {
        let cookie = await currentCookie()
        guard SessionCookiePolicy.needsRefresh(expiresAt: cookie?.expiresDate, now: now()) else {
            return false
        }
        guard let token = tokenStore.load(), !token.isEmpty else {
            return false
        }
        let api = DeepFindAPI(baseURL: baseURL, token: token, transport: transport)
        guard let header = try await api.createSession() else {
            return false
        }
        try await install(setCookieHeader: header)
        return true
    }

    func clear() async {
        let api = DeepFindAPI(baseURL: baseURL, token: "", transport: transport)
        try? await api.deleteSession()
        await cookieStore.removeWebsiteData(forHost: host)
    }

    nonisolated static func domain(_ domain: String, matches host: String) -> Bool {
        var normalized = domain.lowercased()
        if normalized.hasPrefix(".") {
            normalized.removeFirst()
        }
        return !normalized.isEmpty && normalized == host.lowercased()
    }
}
