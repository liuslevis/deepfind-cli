import DeepFindKit
import Foundation

/// First-run / settings flow (DESIGN_IOS 7.1, A.3). Nothing is persisted unless every step succeeds.
@MainActor
final class SetupModel: ObservableObject {
    @Published var urlText: String
    @Published var tokenText = ""
    /// Non-nil while waiting for the user to confirm a host they have not confirmed before.
    @Published var hostToConfirm: String?
    @Published var errorMessage: String?
    @Published private(set) var isWorking = false

    let hasStoredToken: Bool
    private var pendingURL: URL?
    private let transport: HTTPTransport
    private let tokenStore: TokenStoring
    private let configurationStore: ConfigurationStoring
    private let installCookie: (String, URL) async throws -> Void
    private let onComplete: (DeepFindConfiguration) -> Void

    init(transport: HTTPTransport,
         tokenStore: TokenStoring,
         configurationStore: ConfigurationStoring,
         defaultHost: String? = nil,
         installCookie: @escaping (String, URL) async throws -> Void,
         onComplete: @escaping (DeepFindConfiguration) -> Void) {
        self.transport = transport
        self.tokenStore = tokenStore
        self.configurationStore = configurationStore
        self.installCookie = installCookie
        self.onComplete = onComplete
        urlText = configurationStore.load()?.baseURL.absoluteString ?? "https://\(defaultHost ?? "")"
        hasStoredToken = !(tokenStore.load() ?? "").isEmpty
    }

    /// Step 1: validate, then either ask for host confirmation or connect.
    func submit() async {
        errorMessage = nil
        let url: URL
        do {
            url = try BaseURLValidator.validate(urlText)
        } catch let error as BaseURLError {
            errorMessage = SetupFailure.invalidURL(error).userMessage
            return
        } catch {
            errorMessage = SetupFailure.invalidURL(.invalid).userMessage
            return
        }
        let host = url.host?.lowercased() ?? ""
        if host == configurationStore.load()?.confirmedHost {
            await connect(url)
        } else {
            pendingURL = url
            hostToConfirm = host
        }
    }

    func confirmHost() async {
        guard let url = pendingURL else { return }
        hostToConfirm = nil
        pendingURL = nil
        await connect(url)
    }

    func cancelHostConfirmation() {
        hostToConfirm = nil
        pendingURL = nil
    }

    /// The alert binding is reset before the confirm button's `Task` runs, so only hide the
    /// alert here; clearing `pendingURL` would make `confirmHost()` a no-op.
    func hostConfirmationDismissed() {
        hostToConfirm = nil
    }

    /// Steps 2–7. Leaving the token field empty keeps the stored token.
    func connect(_ url: URL) async {
        isWorking = true
        defer { isWorking = false }
        errorMessage = nil

        let typed = tokenText.trimmingCharacters(in: .whitespacesAndNewlines)
        let token = typed.isEmpty ? (tokenStore.load() ?? "") : typed

        switch await ConnectionSetup.verify(baseURL: url, token: token, transport: transport) {
        case .failure(let failure):
            errorMessage = failure.userMessage
        case .success(let result):
            do {
                if result.requiresToken {
                    try tokenStore.save(token)
                }
                if let header = result.sessionSetCookie {
                    try await installCookie(header, url)
                }
                let configuration = DeepFindConfiguration(
                    baseURL: url,
                    confirmedHost: url.host?.lowercased() ?? "",
                    requiresToken: result.requiresToken
                )
                configurationStore.save(configuration)
                tokenText = ""
                onComplete(configuration)
            } catch {
                errorMessage = "保存配置失败：\(error.localizedDescription)"
            }
        }
    }
}
