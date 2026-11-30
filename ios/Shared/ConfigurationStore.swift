import DeepFindKit
import Foundation

/// Non-secret configuration (DESIGN_IOS 6.1). Never stores the token.
struct DeepFindConfiguration: Codable, Equatable {
    let baseURL: URL
    /// Host the user confirmed on first connect; a different host needs confirmation again.
    let confirmedHost: String
    let requiresToken: Bool
}

protocol ConfigurationStoring: AnyObject {
    func load() -> DeepFindConfiguration?
    func save(_ configuration: DeepFindConfiguration)
    func clear()
}

final class ConfigurationStore: ConfigurationStoring {
    static let key = "deepfind.configuration"
    private let defaults: UserDefaults

    init(defaults: UserDefaults) {
        self.defaults = defaults
    }

    func load() -> DeepFindConfiguration? {
        guard let data = defaults.data(forKey: Self.key),
              let configuration = try? JSONDecoder().decode(DeepFindConfiguration.self, from: data),
              // Re-validate in case the stored value was tampered with or rules tightened.
              let url = try? BaseURLValidator.validate(configuration.baseURL.absoluteString),
              url.host?.lowercased() == configuration.confirmedHost else {
            return nil
        }
        return configuration
    }

    func save(_ configuration: DeepFindConfiguration) {
        if let data = try? JSONEncoder().encode(configuration) {
            defaults.set(data, forKey: Self.key)
        }
    }

    func clear() {
        defaults.removeObject(forKey: Self.key)
    }
}
