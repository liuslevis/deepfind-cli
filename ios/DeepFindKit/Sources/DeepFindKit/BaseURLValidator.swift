import Foundation

public enum BaseURLError: Error, Equatable {
    case invalid
    case notHTTPS
    case hasCredentials
    case hasPath
    case hasQueryOrFragment
    case notTailnetHost
}

/// Validates the DeepFind origin the user types during setup (DESIGN_IOS 7.1).
public enum BaseURLValidator {
    public static func validate(_ raw: String, allowCustomDomain: Bool = false) throws -> URL {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              !trimmed.contains(where: { $0.isWhitespace }),
              let components = URLComponents(string: trimmed),
              let scheme = components.scheme?.lowercased(),
              let host = components.host?.lowercased(),
              !host.isEmpty
        else {
            throw BaseURLError.invalid
        }
        guard scheme == "https" else {
            throw BaseURLError.notHTTPS
        }
        if components.user != nil || components.password != nil {
            throw BaseURLError.hasCredentials
        }
        if components.query != nil || components.fragment != nil {
            throw BaseURLError.hasQueryOrFragment
        }
        if !components.path.isEmpty && components.path != "/" {
            throw BaseURLError.hasPath
        }
        if !allowCustomDomain && !isTailnetHost(host) {
            throw BaseURLError.notTailnetHost
        }

        var normalized = URLComponents()
        normalized.scheme = "https"
        normalized.host = host
        normalized.port = components.port
        guard let url = normalized.url else {
            throw BaseURLError.invalid
        }
        return url
    }

    /// `<machine>.<tailnet>.ts.net`: at least two labels before `ts.net`.
    static func isTailnetHost(_ host: String) -> Bool {
        let labels = host.split(separator: ".", omittingEmptySubsequences: false)
        guard labels.count >= 4, labels.suffix(2).elementsEqual(["ts", "net"]) else {
            return false
        }
        return labels.allSatisfy { !$0.isEmpty }
    }
}
