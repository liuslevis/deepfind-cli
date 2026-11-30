import Foundation

public enum NavigationDecision: Equatable {
    case allow
    case download
    case openExternal
    case cancel
}

/// WKWebView navigation rules (DESIGN_IOS 7.2). Pure logic so it can be tested off-device.
public struct NavigationPolicy {
    private static let downloadPaths: Set<String> = ["/api/files", "/api/rag/files"]

    private let origin: Origin?
    private let token: String?

    public init(origin: URL, token: String?) {
        self.origin = Origin(origin)
        self.token = (token?.isEmpty ?? true) ? nil : token
    }

    public func decide(_ url: URL, isMainFrame: Bool) -> NavigationDecision {
        if containsToken(url) {
            return .cancel
        }

        let scheme = url.scheme?.lowercased() ?? ""
        if scheme == "about" {
            return url.absoluteString.lowercased() == "about:blank" ? .allow : .cancel
        }
        guard scheme == "http" || scheme == "https", let target = Origin(url) else {
            return .cancel
        }

        if let origin, target == origin {
            if isMainFrame && Self.downloadPaths.contains(url.path) {
                return .download
            }
            return .allow
        }
        return isMainFrame ? .openExternal : .cancel
    }

    private func containsToken(_ url: URL) -> Bool {
        guard let token else { return false }
        let raw = url.absoluteString
        if raw.contains(token) {
            return true
        }
        if let decoded = raw.removingPercentEncoding, decoded.contains(token) {
            return true
        }
        return false
    }

    struct Origin: Equatable {
        let scheme: String
        let host: String
        let port: Int

        init?(_ url: URL) {
            guard let scheme = url.scheme?.lowercased(), let host = url.host?.lowercased(), !host.isEmpty else {
                return nil
            }
            self.scheme = scheme
            self.host = host
            self.port = url.port ?? (scheme == "https" ? 443 : 80)
        }
    }
}

/// `/?chat=<id>` links the native app loads after a share (DESIGN_IOS 7.5, 9.1).
public enum ChatDeepLink {
    public static func isValidChatID(_ id: String) -> Bool {
        let prefix = "chat_"
        guard id.hasPrefix(prefix) else { return false }
        let rest = id.dropFirst(prefix.count)
        guard (1...64).contains(rest.count) else { return false }
        return rest.unicodeScalars.allSatisfy { scalar in
            switch scalar {
            case "a"..."z", "A"..."Z", "0"..."9", "_", "-":
                return true
            default:
                return false
            }
        }
    }

    public static func url(base: URL, chatID: String) -> URL? {
        guard isValidChatID(chatID), var components = URLComponents(url: base, resolvingAgainstBaseURL: false) else {
            return nil
        }
        components.path = "/"
        components.queryItems = [URLQueryItem(name: "chat", value: chatID)]
        components.fragment = nil
        return components.url
    }
}
