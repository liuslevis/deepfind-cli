import XCTest
@testable import DeepFindKit

final class PromptBuilderTests: XCTestCase {
    // K-14
    func testGoldenPromptMatchesDesignExample() throws {
        let draft = ShareDraft(
            title: "示例标题",
            urls: [URL(string: "https://example.com/video")!],
            sourceText: "示例 App 的分享文案"
        )
        let content = try PromptBuilder.build(instruction: PromptBuilder.defaultInstruction, draft: draft)
        XCTAssertEqual(content, """
        请解析并总结这个视频，重点说明核心观点。

        标题：示例标题
        链接：https://example.com/video

        原始分享内容：
        示例 App 的分享文案
        """)
    }

    // K-15
    func testOmitsEmptySections() throws {
        let urlOnly = ShareDraft(title: nil, urls: [URL(string: "https://example.com/v")!], sourceText: nil)
        XCTAssertEqual(
            try PromptBuilder.build(instruction: "  总结  ", draft: urlOnly),
            "总结\n\n链接：https://example.com/v"
        )

        let textOnly = ShareDraft(title: "", urls: [], sourceText: "正文")
        XCTAssertEqual(
            try PromptBuilder.build(instruction: "总结", draft: textOnly),
            "总结\n\n原始分享内容：\n正文"
        )

        let second = URL(string: "https://example.com/b")!
        var selected = ShareDraft(title: nil, urls: [URL(string: "https://example.com/a")!, second], sourceText: nil)
        selected.selectedURL = second
        XCTAssertEqual(try PromptBuilder.build(instruction: "总结", draft: selected), "总结\n\n链接：https://example.com/b")
    }

    // K-16
    func testRejectsEmptyAndSlashInstructions() {
        let draft = ShareDraft(title: nil, urls: [URL(string: "https://example.com")!], sourceText: nil)
        XCTAssertThrowsError(try PromptBuilder.build(instruction: " \n ", draft: draft)) {
            XCTAssertEqual($0 as? PromptError, .emptyInstruction)
        }
        XCTAssertThrowsError(try PromptBuilder.build(instruction: "  /list-tool", draft: draft)) {
            XCTAssertEqual($0 as? PromptError, .startsWithSlash)
        }
    }

    // K-17
    func testRejectsContentOverServerLimit() throws {
        let draft = ShareDraft(title: nil, urls: [], sourceText: nil)
        let atLimit = String(repeating: "字", count: PromptBuilder.maxContentScalars)
        XCTAssertNoThrow(try PromptBuilder.build(instruction: atLimit, draft: draft))
        XCTAssertThrowsError(try PromptBuilder.build(instruction: atLimit + "多", draft: draft)) {
            XCTAssertEqual($0 as? PromptError, .tooLong)
        }
    }

    // K-18
    func testChatTitleUsesKnownSourceLabels() {
        XCTAssertEqual(
            ChatTitle.make(ShareDraft(title: "示例标题", urls: [URL(string: "https://www.bilibili.com/video/BV1")!], sourceText: nil)),
            "Bilibili：示例标题"
        )
        XCTAssertEqual(
            ChatTitle.make(ShareDraft(title: nil, urls: [URL(string: "https://youtu.be/abc")!], sourceText: nil)),
            "YouTube"
        )
        XCTAssertEqual(
            ChatTitle.make(ShareDraft(title: nil, urls: [URL(string: "http://xhslink.com/a/x")!], sourceText: "\n第一行\n第二行")),
            "小红书：第一行"
        )
        XCTAssertEqual(
            ChatTitle.make(ShareDraft(title: nil, urls: [URL(string: "https://Example.com/a")!], sourceText: nil)),
            "example.com"
        )
        XCTAssertEqual(ChatTitle.make(ShareDraft(title: nil, urls: [], sourceText: nil)), "分享")
        XCTAssertEqual(ChatTitle.make(ShareDraft(title: nil, urls: [], sourceText: "随手记")), "分享：随手记")

        let long = String(repeating: "长", count: 40)
        XCTAssertEqual(
            ChatTitle.make(ShareDraft(title: long, urls: [URL(string: "https://youtube.com/watch?v=1")!], sourceText: nil)),
            "YouTube：" + String(repeating: "长", count: 30)
        )
    }
}
