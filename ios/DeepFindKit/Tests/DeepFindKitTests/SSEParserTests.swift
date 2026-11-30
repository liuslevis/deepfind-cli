import XCTest
@testable import DeepFindKit

// K-19
final class SSEParserTests: XCTestCase {
    func testParsesServerErrorEvent() {
        var parser = SSEParser()
        XCTAssertNil(parser.consume(line: "event: error"))
        XCTAssertNil(parser.consume(line: #"data: {"timestamp":"2026-03-22T12:00:00Z","data":{"message":"模型未配置"}}"#))
        let event = parser.consume(line: "")
        XCTAssertEqual(event?.type, "error")
        XCTAssertEqual(event?.errorMessage, "模型未配置")
    }

    func testMultilineDataCRLFAndComments() {
        var parser = SSEParser()
        XCTAssertNil(parser.consume(line: ": keep-alive\r"))
        XCTAssertNil(parser.consume(line: ""), "a comment alone must not dispatch an event")
        XCTAssertNil(parser.consume(line: "event:answer_delta\r"))
        XCTAssertNil(parser.consume(line: "data: first\r"))
        XCTAssertNil(parser.consume(line: "data:second\r"))
        let event = parser.consume(line: "\r")
        XCTAssertEqual(event?.type, "answer_delta")
        XCTAssertEqual(event?.data, "first\nsecond")
        XCTAssertNil(event?.errorMessage)
    }

    func testDefaultsTypeToMessageAndResetsBetweenEvents() {
        var parser = SSEParser()
        XCTAssertNil(parser.consume(line: "data: hello"))
        XCTAssertEqual(parser.consume(line: "")?.type, "message")
        XCTAssertNil(parser.consume(line: "event: done"))
        let done = parser.consume(line: "")
        XCTAssertEqual(done?.type, "done")
        XCTAssertEqual(done?.data, "")
        XCTAssertNil(parser.consume(line: "data: again"))
        XCTAssertEqual(parser.consume(line: "")?.type, "message")

        var errorParser = SSEParser()
        _ = errorParser.consume(line: "event: error")
        _ = errorParser.consume(line: "data: not json")
        XCTAssertEqual(errorParser.consume(line: "")?.errorMessage, "not json")
    }
}
