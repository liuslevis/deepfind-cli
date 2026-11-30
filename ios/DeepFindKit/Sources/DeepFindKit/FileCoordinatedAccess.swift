import Foundation

/// Serializes App Group file access between the app and the share extension.
/// Off Darwin (Linux/Windows `swift test`) it simply runs the body.
enum FileCoordinatedAccess {
    static func read(_ url: URL, _ body: (URL) -> Void) {
        #if canImport(Darwin)
        var coordinationError: NSError?
        var ran = false
        NSFileCoordinator(filePresenter: nil).coordinate(readingItemAt: url, options: [], error: &coordinationError) { coordinated in
            ran = true
            body(coordinated)
        }
        if !ran {
            body(url)
        }
        #else
        body(url)
        #endif
    }

    static func write(_ url: URL, _ body: (URL) -> Void) {
        #if canImport(Darwin)
        var coordinationError: NSError?
        var ran = false
        NSFileCoordinator(filePresenter: nil).coordinate(
            writingItemAt: url,
            options: [.forReplacing],
            error: &coordinationError
        ) { coordinated in
            ran = true
            body(coordinated)
        }
        if !ran {
            body(url)
        }
        #else
        body(url)
        #endif
    }
}
