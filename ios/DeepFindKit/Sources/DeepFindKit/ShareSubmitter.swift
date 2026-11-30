import Foundation

public enum SubmissionOutcome: Equatable, Sendable {
    /// HTTP 200 + `text/event-stream`: the server stored the message and is running it.
    case accepted(chatID: String)
    case failed(chatID: String?, message: String)
    /// Transport error or timeout after the chat was created; check before resending.
    case unknown(chatID: String)
}

/// Share submission state machine (DESIGN_IOS 8.5, 11, A.3).
public final class ShareSubmitter {
    private let api: DeepFindAPI
    private let store: SharedChatRecordStore
    private let now: () -> Date
    private let statusWindowNanoseconds: UInt64

    public init(
        api: DeepFindAPI,
        store: SharedChatRecordStore,
        now: @escaping () -> Date = Date.init,
        statusWindowNanoseconds: UInt64 = 3_000_000_000
    ) {
        self.api = api
        self.store = store
        self.now = now
        self.statusWindowNanoseconds = statusWindowNanoseconds
    }

    public func submit(content: String, chatTitle: String) async -> SubmissionOutcome {
        let tools: [String]
        let chatID: String
        do {
            tools = try await api.defaultEnabledTools()
            chatID = try await api.createChat(title: chatTitle)
        } catch {
            return .failed(chatID: nil, message: Self.message(for: error))
        }
        try? store.record(chatID: chatID, state: .chatCreated, at: now())
        return await send(chatID: chatID, content: content, tools: tools)
    }

    /// Never resends blindly: if the user message is already stored, the earlier
    /// attempt was accepted.
    public func retry(chatID: String, content: String) async -> SubmissionOutcome {
        let expected = content.trimmingCharacters(in: .whitespacesAndNewlines)
        do {
            let snapshot = try await api.chat(chatID)
            if snapshot.messages.contains(where: { $0.role == "user" && $0.content == expected }) {
                try? store.record(chatID: chatID, state: .accepted, at: now())
                return .accepted(chatID: chatID)
            }
            let tools = try await api.defaultEnabledTools()
            return await send(chatID: chatID, content: content, tools: tools)
        } catch let error as APIError {
            return .failed(chatID: chatID, message: error.userMessage)
        } catch {
            return .unknown(chatID: chatID)
        }
    }

    public func abandon(chatID: String) async throws {
        try await api.deleteChat(chatID)
        try store.remove(chatID: chatID)
    }

    private func send(chatID: String, content: String, tools: [String]) async -> SubmissionOutcome {
        let events: AsyncThrowingStream<SSEEvent, Error>
        do {
            events = try await api.sendMessage(chatID: chatID, content: content, selectedTools: tools)
        } catch let error as APIError {
            try? store.record(chatID: chatID, state: .failed, at: now())
            return .failed(chatID: chatID, message: error.userMessage)
        } catch {
            return .unknown(chatID: chatID)
        }

        try? store.record(chatID: chatID, state: .accepted, at: now())

        if let message = await firstErrorWithinStatusWindow(events) {
            try? store.record(chatID: chatID, state: .failed, at: now())
            return .failed(chatID: chatID, message: message)
        }
        return .accepted(chatID: chatID)
    }

    /// Watches the stream briefly so an immediate `error` event is surfaced.
    /// `done`, disconnects, and the window expiring all keep the submission accepted.
    private func firstErrorWithinStatusWindow(_ events: AsyncThrowingStream<SSEEvent, Error>) async -> String? {
        let window = statusWindowNanoseconds
        return await withTaskGroup(of: String?.self) { group in
            group.addTask {
                do {
                    for try await event in events {
                        if let message = event.errorMessage {
                            return message
                        }
                        if event.type == "done" {
                            return nil
                        }
                    }
                } catch {
                    return nil
                }
                return nil
            }
            group.addTask {
                try? await Task.sleep(nanoseconds: window)
                return nil
            }
            let first = await group.next() ?? nil
            group.cancelAll()
            return first
        }
    }

    static func message(for error: Error) -> String {
        if let apiError = error as? APIError {
            return apiError.userMessage
        }
        return "无法连接 DeepFind，请确认已连接 Tailscale。"
    }
}
