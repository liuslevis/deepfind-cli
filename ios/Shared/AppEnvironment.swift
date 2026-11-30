import DeepFindKit
import Foundation

/// Values injected through Info.plist (`DFAppGroup`, `DFKeychainAccessGroup`), see DESIGN_IOS B.4/B.6.
struct AppEnvironment {
    let appGroup: String?
    let keychainAccessGroup: String?

    static func current(bundle: Bundle = .main) -> AppEnvironment {
        AppEnvironment(
            appGroup: infoValue("DFAppGroup", bundle),
            keychainAccessGroup: infoValue("DFKeychainAccessGroup", bundle)
        )
    }

    private static func infoValue(_ key: String, _ bundle: Bundle) -> String? {
        guard let value = bundle.object(forInfoDictionaryKey: key) as? String,
              !value.isEmpty, !value.contains("$(") else {
            return nil
        }
        return value
    }

    var sharedDefaults: UserDefaults? {
        appGroup.flatMap { UserDefaults(suiteName: $0) }
    }

    var recordsFileURL: URL? {
        appGroup
            .flatMap { FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: $0) }?
            .appendingPathComponent("shares.json")
    }

    func makeTokenStore() -> KeychainTokenStore {
        KeychainTokenStore(accessGroup: keychainAccessGroup)
    }

    func makeConfigurationStore() -> ConfigurationStore? {
        sharedDefaults.map { ConfigurationStore(defaults: $0) }
    }

    func makeRecordStore() -> SharedChatRecordStore? {
        recordsFileURL.map { SharedChatRecordStore(fileURL: $0) }
    }
}
