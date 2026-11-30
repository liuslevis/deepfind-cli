#if canImport(Darwin)
import Foundation
import UniformTypeIdentifiers

/// Converts `NSExtensionItem`s into `ShareInput`s (DESIGN_IOS 8.2).
/// Each provider is read as URL, then plain text, then text; anything else is a file.
public enum ItemProviderLoader {
    public static func load(_ items: [NSExtensionItem]) async -> [ShareInput] {
        var inputs: [ShareInput] = []
        for item in items {
            if let title = item.attributedTitle?.string, !title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                inputs.append(.title(title))
            }
            if let text = item.attributedContentText?.string, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                inputs.append(.text(text))
            }
            for provider in item.attachments ?? [] {
                if let input = await load(provider) {
                    inputs.append(input)
                }
            }
        }
        return inputs
    }

    public static func load(_ provider: NSItemProvider) async -> ShareInput? {
        if provider.hasItemConformingToTypeIdentifier(UTType.url.identifier),
           let url = await loadURL(provider) {
            return .url(url)
        }
        for type in [UTType.plainText, UTType.text] where provider.hasItemConformingToTypeIdentifier(type.identifier) {
            if let text = await loadText(provider, type: type) {
                return .text(text)
            }
        }
        if let identifier = provider.registeredTypeIdentifiers.first {
            return .file(identifier)
        }
        return nil
    }

    private static func loadURL(_ provider: NSItemProvider) async -> URL? {
        let item = await loadItem(provider, typeIdentifier: UTType.url.identifier)
        switch item {
        case let url as URL:
            return url
        case let url as NSURL:
            return url as URL
        case let data as Data:
            return URL(dataRepresentation: data, relativeTo: nil)
                ?? URL(string: String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines))
        case let string as String:
            return URL(string: string.trimmingCharacters(in: .whitespacesAndNewlines))
        default:
            return nil
        }
    }

    private static func loadText(_ provider: NSItemProvider, type: UTType) async -> String? {
        let item = await loadItem(provider, typeIdentifier: type.identifier)
        switch item {
        case let string as String:
            return string
        case let string as NSString:
            return string as String
        case let attributed as NSAttributedString:
            return attributed.string
        case let data as Data:
            return String(data: data, encoding: .utf8)
        default:
            return nil
        }
    }

    private static func loadItem(_ provider: NSItemProvider, typeIdentifier: String) async -> Any? {
        await withCheckedContinuation { (continuation: CheckedContinuation<Any?, Never>) in
            provider.loadItem(forTypeIdentifier: typeIdentifier, options: nil) { item, _ in
                continuation.resume(returning: item)
            }
        }
    }
}
#endif
