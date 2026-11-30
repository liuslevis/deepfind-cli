import Foundation

public enum ShareInput: Equatable {
    case url(URL)
    case text(String)
    case title(String)
    /// UTType identifier of a file attachment (Phase 1 rejects files).
    case file(String)
}

public struct ShareDraft: Equatable {
    public var title: String?
    public var urls: [URL]
    public var selectedURL: URL?
    public var sourceText: String?

    public init(title: String? = nil, urls: [URL] = [], selectedURL: URL? = nil, sourceText: String? = nil) {
        self.title = title
        self.urls = urls
        self.selectedURL = selectedURL
        self.sourceText = sourceText
    }

    /// The link that goes into the prompt: the user's choice, else the first URL.
    public var effectiveURL: URL? {
        if let selectedURL, urls.contains(selectedURL) || urls.isEmpty {
            return selectedURL
        }
        return urls.first
    }
}

public enum ShareError: Error, Equatable {
    case empty
    case unsupportedFile
}

/// Turns raw NSItemProvider payloads into a draft (DESIGN_IOS 8.3, B.3).
public enum ShareNormalizer {
    public static let sourceTextLimit = 4000
    public static let truncationMarker = "（已截断）"

    static let urlPattern = #"https?://[^\s<>"'，。！？；：、（）【】《》「」『』]+"#
    private static let trailingPunctuation: Set<Character> = [".", ",", ";", ":", "!", "?", "'", "\""]

    public static func normalize(_ inputs: [ShareInput]) throws -> ShareDraft {
        var title: String?
        var urls: [URL] = []
        var seen = Set<String>()
        var texts: [String] = []
        var sawFile = false

        func addURL(_ url: URL) {
            if seen.insert(url.absoluteString).inserted {
                urls.append(url)
            }
        }

        // Provider URLs take precedence over URLs found in free text.
        for input in inputs {
            switch input {
            case .url(let url):
                if isWebURL(url) {
                    addURL(url)
                } else {
                    sawFile = true
                }
            case .title(let raw):
                let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                if title == nil, !trimmed.isEmpty {
                    title = trimmed
                }
            case .file:
                sawFile = true
            case .text:
                break
            }
        }

        for input in inputs {
            guard case .text(let raw) = input else { continue }
            let (found, remainder) = extractURLs(from: raw)
            found.forEach(addURL)
            let cleaned = cleanRemainder(remainder)
            if !cleaned.isEmpty, cleaned != title, !texts.contains(cleaned) {
                texts.append(cleaned)
            }
        }

        let sourceText = texts.isEmpty ? nil : truncate(texts.joined(separator: "\n"))

        if urls.isEmpty && sourceText == nil {
            if sawFile {
                throw ShareError.unsupportedFile
            }
            if title == nil {
                throw ShareError.empty
            }
        }

        return ShareDraft(title: title, urls: urls, selectedURL: urls.first, sourceText: sourceText)
    }

    static func isWebURL(_ url: URL) -> Bool {
        guard let scheme = url.scheme?.lowercased() else { return false }
        return (scheme == "http" || scheme == "https") && url.host != nil
    }

    /// Returns URLs in order and the text with those URLs removed.
    static func extractURLs(from text: String) -> ([URL], String) {
        guard let regex = try? NSRegularExpression(pattern: urlPattern, options: [.caseInsensitive]) else {
            return ([], text)
        }
        let nsText = text as NSString
        var urls: [URL] = []
        var remainder = ""
        var cursor = 0
        for match in regex.matches(in: text, range: NSRange(location: 0, length: nsText.length)) {
            let candidate = trimTrailing(nsText.substring(with: match.range))
            let candidateLength = (candidate as NSString).length
            remainder += nsText.substring(with: NSRange(location: cursor, length: match.range.location - cursor))
            cursor = match.range.location + candidateLength
            if let url = URL(string: candidate), isWebURL(url) {
                urls.append(url)
            } else {
                remainder += candidate
            }
        }
        remainder += nsText.substring(from: cursor)
        return (urls, remainder)
    }

    static func trimTrailing(_ raw: String) -> String {
        var value = raw
        while let last = value.last {
            if trailingPunctuation.contains(last) {
                value.removeLast()
            } else if last == ")" && value.filter({ $0 == ")" }).count > value.filter({ $0 == "(" }).count {
                value.removeLast()
            } else {
                break
            }
        }
        return value
    }

    private static func cleanRemainder(_ text: String) -> String {
        let lines = text
            .replacingOccurrences(of: "\r\n", with: "\n")
            .components(separatedBy: "\n")
            .map { $0.trimmingCharacters(in: .whitespaces) }
        var collapsed: [String] = []
        for line in lines {
            if line.isEmpty && (collapsed.last?.isEmpty ?? true) {
                continue
            }
            collapsed.append(line)
        }
        return collapsed.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func truncate(_ text: String) -> String {
        let scalars = text.unicodeScalars
        guard scalars.count > sourceTextLimit else { return text }
        var view = String.UnicodeScalarView()
        view.append(contentsOf: scalars.prefix(sourceTextLimit))
        return String(view) + truncationMarker
    }
}
