import Foundation

public enum ShareAction: Equatable, Sendable {
    case submit(content: String, chatTitle: String)
    case retry(chatID: String, content: String)
}

/// UI state for the share extension (DESIGN_IOS 8.6, B.5). The SwiftUI view model wraps
/// this value and performs the returned `ShareAction` with `ShareSubmitter`.
public struct ShareComposer: Equatable {
    public enum Phase: Equatable {
        case needsConfiguration
        case unavailable(String)
        case editing
        case submitting
        case finished(SubmissionOutcome)
    }

    public private(set) var phase: Phase
    public private(set) var draft: ShareDraft
    public var instruction: String = PromptBuilder.defaultInstruction
    /// Content of the last submission; retries must resend exactly this.
    public private(set) var submittedContent: String?

    public init(inputs: [ShareInput], isConfigured: Bool) {
        do {
            draft = try ShareNormalizer.normalize(inputs)
            phase = isConfigured ? .editing : .needsConfiguration
        } catch let error as ShareError {
            draft = ShareDraft()
            phase = isConfigured ? .unavailable(Self.message(for: error)) : .needsConfiguration
        } catch {
            draft = ShareDraft()
            phase = .unavailable("无法读取分享内容。")
        }
    }

    public var selectedURL: URL? {
        get { draft.effectiveURL }
        set { draft.selectedURL = newValue }
    }

    public var validationMessage: String? {
        do {
            _ = try PromptBuilder.build(instruction: instruction, draft: draft)
            return nil
        } catch let error as PromptError {
            switch error {
            case .emptyInstruction: return "请填写要求。"
            case .startsWithSlash: return "要求不能以 “/” 开头，否则会被当作斜杠命令。"
            case .tooLong: return "内容过长，请删减后再提交。"
            }
        } catch {
            return "无法生成消息。"
        }
    }

    public var canSubmit: Bool {
        primaryAction() != nil
    }

    public var showsRetry: Bool {
        if case .finished(.unknown) = phase { return true }
        return false
    }

    public var abandonChatID: String? {
        switch phase {
        case .finished(.unknown(let chatID)):
            return chatID
        case .finished(.failed(let chatID?, _)):
            return chatID
        default:
            return nil
        }
    }

    public var showsAbandon: Bool {
        abandonChatID != nil
    }

    /// What the main button does now: nothing, a fresh submit, or a check-then-resend retry.
    public func primaryAction() -> ShareAction? {
        switch phase {
        case .finished(.unknown(let chatID)):
            guard let submittedContent else { return nil }
            return .retry(chatID: chatID, content: submittedContent)
        case .finished(.failed(let chatID?, _)):
            guard let submittedContent else { return nil }
            return .retry(chatID: chatID, content: submittedContent)
        case .editing, .finished(.failed(nil, _)):
            guard let content = try? PromptBuilder.build(instruction: instruction, draft: draft) else {
                return nil
            }
            return .submit(content: content, chatTitle: ChatTitle.make(draft))
        default:
            return nil
        }
    }

    public mutating func begin(_ action: ShareAction) {
        switch action {
        case .submit(let content, _):
            submittedContent = content
        case .retry(_, let content):
            submittedContent = content
        }
        phase = .submitting
    }

    public mutating func finish(_ outcome: SubmissionOutcome) {
        phase = .finished(outcome)
    }

    /// After `abandon` succeeds the user may edit and submit from scratch.
    public mutating func resetAfterAbandon() {
        submittedContent = nil
        phase = .editing
    }

    static func message(for error: ShareError) -> String {
        switch error {
        case .empty:
            return "没有可提交的链接或文字。"
        case .unsupportedFile:
            return "暂不支持分享图片或视频文件，请分享链接或文字。"
        }
    }
}
