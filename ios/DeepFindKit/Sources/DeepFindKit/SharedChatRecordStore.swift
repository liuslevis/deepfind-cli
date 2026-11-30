import Foundation

public enum SubmissionState: String, Codable, Equatable, Sendable {
    case chatCreated
    case accepted
    case failed
}

public struct SharedChatRecord: Codable, Equatable, Sendable {
    public let chatID: String
    public var state: SubmissionState
    public let createdAt: Date
    /// Set once the main app has auto-opened this chat (DESIGN_IOS 7.5).
    public var shownAt: Date?

    public init(chatID: String, state: SubmissionState, createdAt: Date, shownAt: Date? = nil) {
        self.chatID = chatID
        self.state = state
        self.createdAt = createdAt
        self.shownAt = shownAt
    }
}

/// Share history kept in the App Group container as one atomically replaced JSON file.
/// On Darwin every read-modify-write is wrapped in `NSFileCoordinator` because the
/// extension and the app may write concurrently.
public final class SharedChatRecordStore {
    public let fileURL: URL
    public let maxRecords: Int

    public init(fileURL: URL, maxRecords: Int = 20) {
        self.fileURL = fileURL
        self.maxRecords = maxRecords
    }

    public func load() -> [SharedChatRecord] {
        var records: [SharedChatRecord] = []
        FileCoordinatedAccess.read(fileURL) { url in
            records = Self.decode(url)
        }
        return records
    }

    /// Inserts a record, or only updates `state` when the chat is already known.
    public func record(chatID: String, state: SubmissionState, at date: Date) throws {
        try mutate { records in
            if let index = records.firstIndex(where: { $0.chatID == chatID }) {
                records[index].state = state
            } else {
                records.append(SharedChatRecord(chatID: chatID, state: state, createdAt: date))
            }
        }
    }

    public func remove(chatID: String) throws {
        try mutate { records in
            records.removeAll { $0.chatID == chatID }
        }
    }

    /// The newest accepted record, if it has not been auto-opened yet.
    public func nextChatToOpen() -> SharedChatRecord? {
        guard let newest = load().first(where: { $0.state == .accepted }), newest.shownAt == nil else {
            return nil
        }
        return newest
    }

    /// Marks `record` and every older accepted record as shown.
    public func markShown(upTo record: SharedChatRecord, at date: Date) throws {
        try mutate { records in
            for index in records.indices
            where records[index].state == .accepted
                && records[index].shownAt == nil
                && (records[index].chatID == record.chatID || records[index].createdAt <= record.createdAt) {
                records[index].shownAt = date
            }
        }
    }

    private func mutate(_ change: (inout [SharedChatRecord]) -> Void) throws {
        var thrown: Error?
        FileCoordinatedAccess.write(fileURL) { url in
            do {
                var records = Self.decode(url)
                change(&records)
                records.sort { $0.createdAt > $1.createdAt }
                if records.count > maxRecords {
                    records.removeLast(records.count - maxRecords)
                }
                let data = try Self.encoder.encode(records)
                try data.write(to: url, options: .atomic)
            } catch {
                thrown = error
            }
        }
        if let thrown {
            throw thrown
        }
    }

    private static let encoder: JSONEncoder = {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .secondsSince1970
        return encoder
    }()

    private static let decoder: JSONDecoder = {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .secondsSince1970
        return decoder
    }()

    private static func decode(_ url: URL) -> [SharedChatRecord] {
        guard let data = try? Data(contentsOf: url),
              let records = try? decoder.decode([SharedChatRecord].self, from: data)
        else {
            return []
        }
        return records.sorted { $0.createdAt > $1.createdAt }
    }
}
