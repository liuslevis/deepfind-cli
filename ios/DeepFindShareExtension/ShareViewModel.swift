import DeepFindKit
import Foundation

/// Wraps `ShareComposer` (pure state, tested in DeepFindKit) and runs `ShareSubmitter`.
@MainActor
final class ShareViewModel: ObservableObject {
    @Published var composer: ShareComposer
    @Published private(set) var isWorking = false
    @Published var actionError: String?
    @Published private(set) var submittedTitle: String?

    let rawInputs: [ShareInput]
    let close: () -> Void
    private let submitter: ShareSubmitter?

    init(inputs: [ShareInput], environment: AppEnvironment, close: @escaping () -> Void) {
        rawInputs = inputs
        self.close = close
        let configuration = environment.makeConfigurationStore()?.load()
        let token = environment.makeTokenStore().load() ?? ""
        let records = environment.makeRecordStore()
        if let configuration, let records, !configuration.requiresToken || !token.isEmpty {
            let api = DeepFindAPI(baseURL: configuration.baseURL, token: token, transport: URLSessionTransport())
            submitter = ShareSubmitter(api: api, store: records)
        } else {
            submitter = nil
        }
        composer = ShareComposer(inputs: inputs, isConfigured: submitter != nil)
    }

    init(inputs: [ShareInput], submitter: ShareSubmitter?, close: @escaping () -> Void = {}) {
        rawInputs = inputs
        self.close = close
        self.submitter = submitter
        composer = ShareComposer(inputs: inputs, isConfigured: submitter != nil)
    }

    func performPrimaryAction() async {
        guard let submitter, let action = composer.primaryAction() else { return }
        isWorking = true
        defer { isWorking = false }
        actionError = nil
        composer.begin(action)
        let outcome: SubmissionOutcome
        switch action {
        case .submit(let content, let chatTitle):
            submittedTitle = chatTitle
            outcome = await submitter.submit(content: content, chatTitle: chatTitle)
        case .retry(let chatID, let content):
            outcome = await submitter.retry(chatID: chatID, content: content)
        }
        composer.finish(outcome)
    }

    func abandon() async {
        guard let submitter, let chatID = composer.abandonChatID else { return }
        isWorking = true
        defer { isWorking = false }
        do {
            try await submitter.abandon(chatID: chatID)
            composer.resetAfterAbandon()
        } catch let error as APIError {
            actionError = error.userMessage
        } catch {
            actionError = SetupFailure.network.userMessage
        }
    }

    /// DEBUG aid for collecting share samples (DESIGN_IOS B.5); never contains the token.
    var rawInputsJSON: String {
        let objects: [[String: String]] = rawInputs.map { input in
            switch input {
            case .url(let url): return ["type": "url", "value": url.absoluteString]
            case .text(let text): return ["type": "text", "value": text]
            case .title(let title): return ["type": "title", "value": title]
            case .file(let identifier): return ["type": "file", "value": identifier]
            }
        }
        guard let data = try? JSONSerialization.data(withJSONObject: objects, options: [.prettyPrinted, .sortedKeys]) else {
            return "[]"
        }
        return String(decoding: data, as: UTF8.self)
    }
}
