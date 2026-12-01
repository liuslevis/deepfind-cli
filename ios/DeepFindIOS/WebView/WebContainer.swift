import DeepFindKit
import SwiftUI
import UIKit
import WebKit

enum WebNavigationAction: Equatable {
    case allow
    case download
    case openExternal(URL)
    case cancel
}

/// Owns the `WKWebView` and applies `NavigationPolicy` (DESIGN_IOS 7.2).
/// No script message handlers are registered: the page cannot reach the token.
@MainActor
final class WebViewStore: NSObject, ObservableObject {
    let webView: WKWebView
    let baseURL: URL
    private let policy: NavigationPolicy
    private let openExternal: (URL) -> Void
    private var downloadDestinations: [ObjectIdentifier: URL] = [:]

    @Published var downloadedFile: URL?
    @Published var downloadError: String?

    init(baseURL: URL, token: String?,
         dataStore: WKWebsiteDataStore? = nil,
         openExternal: ((URL) -> Void)? = nil) {
        self.baseURL = baseURL
        self.policy = NavigationPolicy(origin: baseURL, token: token)
        self.openExternal = openExternal ?? { UIApplication.shared.open($0) }
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = dataStore ?? .default()
        webView = WKWebView(frame: .zero, configuration: configuration)
        super.init()
        webView.navigationDelegate = self
        webView.uiDelegate = self
        #if DEBUG
        if #available(iOS 16.4, *) {
            webView.isInspectable = true
        }
        #endif
    }

    func load(_ url: URL) {
        webView.load(URLRequest(url: url))
    }

    func reload() {
        if webView.url == nil {
            load(baseURL)
        } else {
            webView.reload()
        }
    }

    func action(for url: URL?, isMainFrame: Bool) -> WebNavigationAction {
        guard let url else {
            return .cancel
        }
        switch policy.decide(url, isMainFrame: isMainFrame) {
        case .allow:
            return .allow
        case .download:
            return .download
        case .openExternal:
            return .openExternal(url)
        case .cancel:
            return .cancel
        }
    }

    private func navigationPolicy(for action: WebNavigationAction) -> WKNavigationActionPolicy {
        switch action {
        case .allow:
            return .allow
        case .download:
            return .download
        case .openExternal(let url):
            openExternal(url)
            return .cancel
        case .cancel:
            return .cancel
        }
    }
}

extension WebViewStore: WKNavigationDelegate {
    func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction) async -> WKNavigationActionPolicy {
        let isMainFrame = navigationAction.targetFrame?.isMainFrame ?? true
        return navigationPolicy(for: action(for: navigationAction.request.url, isMainFrame: isMainFrame))
    }

    func webView(_ webView: WKWebView, decidePolicyFor navigationResponse: WKNavigationResponse) async -> WKNavigationResponsePolicy {
        navigationResponse.canShowMIMEType ? .allow : .download
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {
        download.delegate = self
    }

    func webView(_ webView: WKWebView, navigationResponse: WKNavigationResponse, didBecome download: WKDownload) {
        download.delegate = self
    }
}

extension WebViewStore: WKUIDelegate {
    /// `target=_blank` links: open external ones in Safari, keep same-origin ones in place.
    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration,
                 for navigationAction: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        switch action(for: navigationAction.request.url, isMainFrame: true) {
        case .allow:
            webView.load(navigationAction.request)
        case .download:
            webView.startDownload(using: navigationAction.request) { [weak self] download in
                download.delegate = self
            }
        case .openExternal(let url):
            openExternal(url)
        case .cancel:
            break
        }
        return nil
    }
}

extension WebViewStore: WKDownloadDelegate {
    func download(_ download: WKDownload, decideDestinationUsing response: URLResponse, suggestedFilename: String) async -> URL? {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let name = suggestedFilename.isEmpty ? "download" : suggestedFilename
        let destination = directory.appendingPathComponent(name)
        downloadDestinations[ObjectIdentifier(download)] = destination
        return destination
    }

    func downloadDidFinish(_ download: WKDownload) {
        downloadedFile = downloadDestinations.removeValue(forKey: ObjectIdentifier(download))
    }

    func download(_ download: WKDownload, didFailWithError error: Error, resumeData: Data?) {
        downloadDestinations.removeValue(forKey: ObjectIdentifier(download))
        downloadError = "下载失败：\(error.localizedDescription)"
    }
}

struct WebContainer: UIViewRepresentable {
    @ObservedObject var store: WebViewStore

    func makeUIView(context: Context) -> WKWebView {
        store.webView
    }

    func updateUIView(_ uiView: WKWebView, context: Context) {}
}

struct ActivityView: UIViewControllerRepresentable {
    let items: [Any]

    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }

    func updateUIViewController(_ controller: UIActivityViewController, context: Context) {}
}
