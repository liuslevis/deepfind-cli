import Foundation

public struct SetupResult: Equatable, Sendable {
    public let baseURL: URL
    public let requiresToken: Bool
    /// Raw `Set-Cookie` header from `POST /api/session`; nil when no token is required.
    public let sessionSetCookie: String?

    public init(baseURL: URL, requiresToken: Bool, sessionSetCookie: String?) {
        self.baseURL = baseURL
        self.requiresToken = requiresToken
        self.sessionSetCookie = sessionSetCookie
    }
}

public enum SetupFailure: Error, Equatable, Sendable {
    case invalidURL(BaseURLError)
    case tokenRequired
    case invalidToken
    case network
    case missingSessionCookie
    case server(String)

    public var userMessage: String {
        switch self {
        case .invalidURL(let error):
            switch error {
            case .invalid: return "地址格式不正确。"
            case .notHTTPS: return "必须使用 Tailscale Serve 的 https:// 地址。"
            case .hasCredentials: return "地址中不能包含用户名或密码。"
            case .hasPath: return "地址只能包含主机名，不能包含路径。"
            case .hasQueryOrFragment: return "地址不能包含查询参数或 # 片段。"
            case .notTailnetHost: return "主机名必须是 Tailscale 地址（以 .ts.net 结尾）。"
            }
        case .tokenRequired:
            return "该服务需要 Token，请填写 DEEPFIND_WEB_TOKEN。"
        case .invalidToken:
            return "Token 无效，请检查与服务端 DEEPFIND_WEB_TOKEN 是否一致。"
        case .network:
            return "无法连接 DeepFind。请确认 iPhone 已连接 Tailscale，且电脑上的服务和 tailscale serve 正在运行。"
        case .missingSessionCookie:
            return "服务端没有返回会话 Cookie，请先升级 DeepFind 服务端。"
        case .server(let detail):
            return detail.isEmpty ? "服务端返回错误。" : detail
        }
    }
}

/// Steps 2–4 of the first-run flow (DESIGN_IOS 7.1, A.3). Persisting the token,
/// installing the cookie and saving the configuration stay in the app target.
public enum ConnectionSetup {
    public static func verify(baseURL: URL, token rawToken: String, transport: HTTPTransport) async -> Result<SetupResult, SetupFailure> {
        let token = rawToken.trimmingCharacters(in: .whitespacesAndNewlines)
        let api = DeepFindAPI(baseURL: baseURL, token: token, transport: transport)
        do {
            guard try await api.requiresToken() else {
                return .success(SetupResult(baseURL: baseURL, requiresToken: false, sessionSetCookie: nil))
            }
            guard !token.isEmpty else {
                return .failure(.tokenRequired)
            }
            try await api.verifyToken()
            guard let setCookie = try await api.createSession(), setCookie.contains("\(SessionCookiePolicy.cookieName)=") else {
                return .failure(.missingSessionCookie)
            }
            return .success(SetupResult(baseURL: baseURL, requiresToken: true, sessionSetCookie: setCookie))
        } catch let error as APIError {
            switch error {
            case .unauthorized:
                return .failure(.invalidToken)
            case .http(_, let detail):
                return .failure(.server(detail))
            default:
                return .failure(.server(error.userMessage))
            }
        } catch {
            return .failure(.network)
        }
    }
}

public enum SessionCookiePolicy {
    public static let cookieName = "deepfind_session"
    /// Re-exchange the cookie when it is missing or expires within 24 hours (DESIGN_IOS B.4).
    public static let refreshWindow: TimeInterval = 24 * 3600

    public static func needsRefresh(expiresAt: Date?, now: Date) -> Bool {
        guard let expiresAt else {
            return true
        }
        return expiresAt.timeIntervalSince(now) < refreshWindow
    }
}
