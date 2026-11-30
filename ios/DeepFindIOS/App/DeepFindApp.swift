import DeepFindKit
import SwiftUI

@main
struct DeepFindApp: App {
    @StateObject private var model = AppModel()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            RootView(model: model)
        }
        .onChange(of: scenePhase) { phase in
            if phase == .active {
                Task { await model.sceneBecameActive() }
            }
        }
    }
}

@MainActor
final class AppModel: ObservableObject {
    enum Screen {
        case setup
        case web(WebViewStore)
    }

    @Published private(set) var screen: Screen = .setup
    @Published var showSettings = false
    @Published var banner: String?

    let environment: AppEnvironment
    let tokenStore: KeychainTokenStore
    let configurationStore: ConfigurationStoring
    let transport: HTTPTransport = URLSessionTransport()
    private var router: ForegroundRouter?
    private var cookieInstaller: SessionCookieInstaller?

    init(environment: AppEnvironment = .current()) {
        self.environment = environment
        tokenStore = environment.makeTokenStore()
        // Without an App Group (misconfigured signing) fall back to standard defaults so the
        // app still works; the share extension will then ask the user to finish setup.
        configurationStore = environment.makeConfigurationStore() ?? ConfigurationStore(defaults: .standard)
        if let configuration = configurationStore.load() {
            startWeb(configuration, loadNow: false)
        }
    }

    func makeSetupModel() -> SetupModel {
        SetupModel(
            transport: transport,
            tokenStore: tokenStore,
            configurationStore: configurationStore,
            installCookie: { [weak self] header, url in
                guard let self else { return }
                try await self.makeCookieInstaller(baseURL: url).install(setCookieHeader: header)
            },
            onComplete: { [weak self] configuration in
                self?.showSettings = false
                self?.startWeb(configuration, loadNow: true)
            }
        )
    }

    func sceneBecameActive() async {
        await router?.sceneBecameActive()
    }

    func clearConfiguration() async {
        await cookieInstaller?.clear()
        try? tokenStore.delete()
        configurationStore.clear()
        router = nil
        cookieInstaller = nil
        showSettings = false
        screen = .setup
    }

    private func makeCookieInstaller(baseURL: URL) -> SessionCookieInstaller {
        SessionCookieInstaller(
            baseURL: baseURL,
            tokenStore: tokenStore,
            transport: transport,
            cookieStore: WebKitSessionCookieStore()
        )
    }

    private func startWeb(_ configuration: DeepFindConfiguration, loadNow: Bool) {
        let installer = makeCookieInstaller(baseURL: configuration.baseURL)
        let store = WebViewStore(baseURL: configuration.baseURL, token: tokenStore.load())
        cookieInstaller = installer
        router = ForegroundRouter(
            baseURL: configuration.baseURL,
            records: environment.makeRecordStore(),
            ensureSession: { [weak self] in
                do {
                    let refreshed = try await installer.ensureValid()
                    self?.banner = nil
                    return refreshed
                } catch APIError.unauthorized {
                    self?.banner = "Token 已失效，请在设置中更新。"
                } catch {
                    self?.banner = SetupFailure.network.userMessage
                }
                return false
            },
            load: { [weak store] url in store?.load(url) },
            reload: { [weak store] in store?.reload() }
        )
        screen = .web(store)
        if loadNow {
            Task { await router?.sceneBecameActive() }
        }
    }
}

struct RootView: View {
    @ObservedObject var model: AppModel

    var body: some View {
        switch model.screen {
        case .setup:
            NavigationView {
                SetupScreen(make: model.makeSetupModel)
                    .navigationTitle("DeepFind")
            }
            .navigationViewStyle(.stack)
        case .web(let store):
            WebScreen(store: store, model: model)
        }
    }
}

private struct WebScreen: View {
    @ObservedObject var store: WebViewStore
    @ObservedObject var model: AppModel

    var body: some View {
        WebContainer(store: store)
            .ignoresSafeArea(.container, edges: .bottom)
            .overlay(alignment: .top) {
                if let banner = model.banner {
                    Text(banner)
                        .font(.footnote)
                        .padding(8)
                        .frame(maxWidth: .infinity)
                        .background(.thinMaterial)
                        .onTapGesture { model.banner = nil }
                }
            }
            .overlay(alignment: .bottomTrailing) {
                Button {
                    model.showSettings = true
                } label: {
                    Image(systemName: "gearshape")
                        .padding(10)
                        .background(.thinMaterial, in: Circle())
                }
                .accessibilityLabel("设置")
                .padding()
            }
            .sheet(isPresented: $model.showSettings) {
                NavigationView {
                    SetupScreen(make: model.makeSetupModel) {
                        Task { await model.clearConfiguration() }
                    }
                    .navigationTitle("设置")
                }
            }
            .sheet(item: Binding(
                get: { store.downloadedFile.map(DownloadedFile.init) },
                set: { if $0 == nil { store.downloadedFile = nil } }
            )) { file in
                ActivityView(items: [file.url])
            }
            .alert(store.downloadError ?? "", isPresented: Binding(
                get: { store.downloadError != nil },
                set: { if !$0 { store.downloadError = nil } }
            )) {
                Button("好", role: .cancel) {}
            }
    }
}

/// Keeps one SetupModel alive for the lifetime of the screen.
private struct SetupScreen: View {
    @StateObject private var setup: SetupModel
    private let onClearConfiguration: (() -> Void)?

    init(make: @escaping () -> SetupModel, onClearConfiguration: (() -> Void)? = nil) {
        _setup = StateObject(wrappedValue: make())
        self.onClearConfiguration = onClearConfiguration
    }

    var body: some View {
        SetupView(model: setup, onClearConfiguration: onClearConfiguration)
    }
}

/// Keeps one `SetupModel` alive for the lifetime of the screen.
private struct SetupScreen: View {
    @StateObject private var setup: SetupModel
    private let onClearConfiguration: (() -> Void)?

    init(make: @escaping () -> SetupModel, onClearConfiguration: (() -> Void)? = nil) {
        _setup = StateObject(wrappedValue: make())
        self.onClearConfiguration = onClearConfiguration
    }

    var body: some View {
        SetupView(model: setup, onClearConfiguration: onClearConfiguration)
    }
}

private struct DownloadedFile: Identifiable {
    let url: URL
    var id: URL { url }
}
