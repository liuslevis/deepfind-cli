import XCTest
@testable import DeepFindKit

// K-31
final class SharedChatRecordStoreTests: XCTestCase {
    private var directory: URL!
    private var fileURL: URL { directory.appendingPathComponent("shared-chats.json") }

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent("dfk-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: directory)
    }

    private func date(_ seconds: TimeInterval) -> Date { Date(timeIntervalSince1970: seconds) }

    func testUpdatingStateKeepsCreatedAt() throws {
        let store = SharedChatRecordStore(fileURL: fileURL)
        try store.record(chatID: "chat_1", state: .chatCreated, at: date(100))
        try store.record(chatID: "chat_1", state: .accepted, at: date(200))

        let records = SharedChatRecordStore(fileURL: fileURL).load()
        XCTAssertEqual(records.count, 1)
        XCTAssertEqual(records[0].state, .accepted)
        XCTAssertEqual(records[0].createdAt, date(100))
    }

    func testKeepsAtMostMaxRecordsNewestFirst() throws {
        let store = SharedChatRecordStore(fileURL: fileURL, maxRecords: 20)
        for index in 0..<25 {
            try store.record(chatID: "chat_\(index)", state: .accepted, at: date(TimeInterval(index)))
        }
        let records = store.load()
        XCTAssertEqual(records.count, 20)
        XCTAssertEqual(records.first?.chatID, "chat_24")
        XCTAssertEqual(records.last?.chatID, "chat_5")
    }

    func testOpensOnlyNewestUnshownAcceptedAndMarksOlderShown() throws {
        let store = SharedChatRecordStore(fileURL: fileURL)
        try store.record(chatID: "chat_old", state: .accepted, at: date(1))
        try store.record(chatID: "chat_mid", state: .accepted, at: date(2))
        try store.record(chatID: "chat_failed", state: .failed, at: date(3))
        try store.record(chatID: "chat_pending", state: .chatCreated, at: date(4))

        let next = try XCTUnwrap(store.nextChatToOpen())
        XCTAssertEqual(next.chatID, "chat_mid")

        try store.markShown(upTo: next, at: date(10))
        XCTAssertNil(store.nextChatToOpen())
        let shown = store.load().filter { $0.shownAt != nil }.map(\.chatID)
        XCTAssertEqual(Set(shown), ["chat_mid", "chat_old"])

        try store.record(chatID: "chat_pending", state: .accepted, at: date(11))
        XCTAssertEqual(store.nextChatToOpen()?.chatID, "chat_pending")
    }

    func testRemoveDeletesRecord() throws {
        let store = SharedChatRecordStore(fileURL: fileURL)
        try store.record(chatID: "chat_1", state: .chatCreated, at: date(1))
        try store.record(chatID: "chat_2", state: .chatCreated, at: date(2))
        try store.remove(chatID: "chat_1")
        XCTAssertEqual(store.load().map(\.chatID), ["chat_2"])
        XCTAssertNoThrow(try store.remove(chatID: "missing"))
    }

    func testCorruptFileIsTreatedAsEmpty() throws {
        try Data("{not json".utf8).write(to: fileURL)
        let store = SharedChatRecordStore(fileURL: fileURL)
        XCTAssertEqual(store.load(), [])
        XCTAssertNil(store.nextChatToOpen())
        try store.record(chatID: "chat_1", state: .accepted, at: date(1))
        XCTAssertEqual(store.load().map(\.chatID), ["chat_1"])
    }
}
