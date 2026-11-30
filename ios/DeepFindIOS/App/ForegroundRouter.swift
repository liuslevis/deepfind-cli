import DeepFindKit
import Foundation

/// Foreground flow (DESIGN_IOS 7.5, A.3): refresh the session cookie, then open the
/// newest accepted share that has not been shown yet.
@MainActor
final class ForegroundRouter {
    private let baseURL: URL
    private let records: SharedChatRecordStore?
    /// Returns true when a new session cookie was installed.
    private let ensureSession: () async -> Bool
    private let load: (URL) -> Void
    private let reload: () -> Void
    private let now: () -> Date
    private(set) var didLoadInitialPage = false

    init(baseURL: URL,
         records: SharedChatRecordStore?,
         ensureSession: @escaping () async -> Bool,
         load: @escaping (URL) -> Void,
         reload: @escaping () -> Void,
         now: @escaping () -> Date = Date.init) {
        self.baseURL = baseURL
        self.records = records
        self.ensureSession = ensureSession
        self.load = load
        self.reload = reload
        self.now = now
    }

    func sceneBecameActive() async {
        let refreshed = await ensureSession()

        if let records, let record = records.nextChatToOpen(),
           let url = ChatDeepLink.url(base: baseURL, chatID: record.chatID) {
            load(url)
            didLoadInitialPage = true
            try? records.markShown(upTo: record, at: now())
            return
        }

        if !didLoadInitialPage {
            load(baseURL)
            didLoadInitialPage = true
        } else if refreshed {
            // The web UI may be showing the login form after a 401; reload with the new cookie.
            reload()
        }
        // Otherwise keep the current page; the web UI refreshes itself on visibilitychange.
    }
}
