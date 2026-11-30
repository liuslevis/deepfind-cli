import Foundation

public enum PromptError: Error, Equatable {
    case emptyInstruction
    case startsWithSlash
    case tooLong
}

/// Builds the plain-text message sent to DeepFind (DESIGN_IOS 8.4).
public enum PromptBuilder {
    public static let defaultInstruction = "请解析并总结这个视频，重点说明核心观点。"
    /// Mirrors `SendMessageRequest.content` max_length (Python counts code points).
    public static let maxContentScalars = 20_000

    public static func build(instruction: String, draft: ShareDraft) throws -> String {
        let trimmedInstruction = instruction.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedInstruction.isEmpty else {
            throw PromptError.emptyInstruction
        }
        // The server treats messages starting with "/" as slash commands.
        guard !trimmedInstruction.hasPrefix("/") else {
            throw PromptError.startsWithSlash
        }

        var sections = [trimmedInstruction]

        var meta: [String] = []
        if let title = nonEmpty(draft.title) {
            meta.append("标题：\(title)")
        }
        if let url = draft.effectiveURL {
            meta.append("链接：\(url.absoluteString)")
        }
        if !meta.isEmpty {
            sections.append(meta.joined(separator: "\n"))
        }

        if let source = nonEmpty(draft.sourceText) {
            sections.append("原始分享内容：\n\(source)")
        }

        let content = sections.joined(separator: "\n\n")
        guard content.unicodeScalars.count <= maxContentScalars else {
            throw PromptError.tooLong
        }
        return content
    }

    static func nonEmpty(_ value: String?) -> String? {
        guard let trimmed = value?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmed.isEmpty else {
            return nil
        }
        return trimmed
    }
}

/// Title for the chat created by a share, e.g. `Bilibili：示例标题`.
public enum ChatTitle {
    static let detailLimit = 30
    static let fallbackLabel = "分享"

    private static let knownSources: [(label: String, domains: [String])] = [
        ("YouTube", ["youtube.com", "youtu.be", "youtube-nocookie.com"]),
        ("Bilibili", ["bilibili.com", "b23.tv"]),
        ("小红书", ["xiaohongshu.com", "xhslink.com"]),
    ]

    public static func make(_ draft: ShareDraft) -> String {
        let label = sourceLabel(for: draft.effectiveURL) ?? fallbackLabel
        guard let detail = detail(for: draft) else {
            return label
        }
        return "\(label)：\(detail)"
    }

    static func sourceLabel(for url: URL?) -> String? {
        guard let host = url?.host?.lowercased(), !host.isEmpty else {
            return nil
        }
        for source in knownSources where source.domains.contains(where: { host == $0 || host.hasSuffix(".\($0)") }) {
            return source.label
        }
        return host
    }

    static func detail(for draft: ShareDraft) -> String? {
        let candidate = PromptBuilder.nonEmpty(draft.title)
            ?? draft.sourceText?
                .components(separatedBy: .newlines)
                .lazy
                .map { $0.trimmingCharacters(in: .whitespaces) }
                .first { !$0.isEmpty }
        guard let candidate, !candidate.isEmpty else {
            return nil
        }
        var view = String.UnicodeScalarView()
        view.append(contentsOf: candidate.unicodeScalars.prefix(detailLimit))
        return String(view)
    }
}
