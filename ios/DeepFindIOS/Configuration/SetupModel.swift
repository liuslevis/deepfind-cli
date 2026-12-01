import DeepFindKit
import Foundation

/// First-run / settings flow (DESIGN_IOS 7.1, A.3). Nothing is persisted unless every step succeeds.
@MainActor
final class SetupModel: ObservableObject {
    @Published var urlText: String
    @Published var tokenText = ""
    @Published var errorMessage: String?
    @Published private(set) var isWorking = false

    let hasStoredToken: Bool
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
        urlText = configurationStore.load().map { Self.urlTextWithDefaultPort($0.baseURL) }
            ?? Self.defaultURLText(host: defaultHost)
        hasStoredToken = !(tokenStore.load() ?? "").isEmpty
    }

    static let defaultPort = 62000

    static func defaultURLText(host: String?) -> String {
        guard let host = host?.trimmingCharacters(in: .whitespaces), !host.isEmpty else { return "https://" }
        return "https://\(host):\(defaultPort)"
    }

    /// Saved URLs from before the :62000 default are shown with the default port; explicit ports are kept.
    static func urlTextWithDefaultPort(_ url: URL) -> String {
        guard url.port == nil, var components = URLComponents(url: url, resolvingAgainstBaseURL: false) else {
            return url.absoluteString
        }
        components.port = defaultPort
        return components.url?.absoluteString ?? url.absoluteString
    }

    /// Step 1: validate, then connect.
    func submit() async {
        errorMessage = nil
        do {
            await connect(try BaseURLValidator.validate(urlText))
        } catch let error as BaseURLError {
            errorMessage = SetupFailure.invalidURL(error).userMessage
        } catch {
            errorMessage = SetupFailure.invalidURL(.invalid).userMessage
        }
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
