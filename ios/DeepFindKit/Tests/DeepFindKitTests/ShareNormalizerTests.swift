import XCTest
@testable import DeepFindKit

final class ShareNormalizerTests: XCTestCase {
    private func url(_ raw: String) -> URL { URL(string: raw)! }

    // K-05
    func testSafariURLOnly() throws {
        let draft = try ShareNormalizer.normalize([.url(url("https://example.com/article?id=1"))])
        XCTAssertNil(draft.title)
        XCTAssertEqual(draft.urls, [url("https://example.com/article?id=1")])
        XCTAssertEqual(draft.selectedURL, url("https://example.com/article?id=1"))
        XCTAssertNil(draft.sourceText)
    }

    // K-06
    func testProviderURLAndSameURLInTextAreDeduplicated() throws {
        let video = "https://youtu.be/dQw4w9WgXcQ?si=abc"
        let draft = try ShareNormalizer.normalize([.url(url(video)), .text(video)])
        XCTAssertEqual(draft.urls, [url(video)])
        XCTAssertNil(draft.sourceText)
    }

    // K-07
    func testExplicitTitleIsUsedAndNotRepeatedAsSourceText() throws {
        let draft = try ShareNormalizer.normalize([
            .title("Never Gonna Give You Up"),
            .url(url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")),
            .text("Never Gonna Give You Up"),
        ])
        XCTAssertEqual(draft.title, "Never Gonna Give You Up")
        XCTAssertNil(draft.sourceText)
    }

    // K-08
    func testTextOnlyShareExtractsURLAndKeepsRemainingText() throws {
        let draft = try ShareNormalizer.normalize([
            .text("【示例标题-哔哩哔哩】 https://b23.tv/AbCdEf"),
        ])
        XCTAssertNil(draft.title)
        XCTAssertEqual(draft.urls, [url("https://b23.tv/AbCdEf")])
        XCTAssertEqual(draft.sourceText, "【示例标题-哔哩哔哩】")
    }

    // K-09
    func testKeepsFullQueryAndStopsAtCJKPunctuation() throws {
        let link = "http://xhslink.com/a/AbC123?xsec_token=XYZ&xsec_source=app_share"
        let draft = try ShareNormalizer.normalize([
            .text("看看这篇笔记 \(link)，复制本条信息，打开小红书App查看精彩内容！"),
        ])
        XCTAssertEqual(draft.urls, [url(link)])
        XCTAssertEqual(draft.sourceText, "看看这篇笔记 ，复制本条信息，打开小红书App查看精彩内容！")
    }

    // K-10
    func testTrimsTrailingPunctuationButKeepsBalancedParentheses() throws {
        let draft = try ShareNormalizer.normalize([
            .text("see (https://example.com/a). and https://en.wikipedia.org/wiki/Foo_(bar), \"https://example.com/q?x=1\"!"),
        ])
        XCTAssertEqual(draft.urls, [
            url("https://example.com/a"),
            url("https://en.wikipedia.org/wiki/Foo_(bar)"),
            url("https://example.com/q?x=1"),
        ])
    }

    // K-11
    func testPlainTextWithoutURL() throws {
        let draft = try ShareNormalizer.normalize([.text("  这是一段普通文本\n第二行  ")])
        XCTAssertEqual(draft.urls, [])
        XCTAssertNil(draft.selectedURL)
        XCTAssertEqual(draft.sourceText, "这是一段普通文本\n第二行")
    }

    // K-12
    func testEmptyAndFileOnlySharesAreRejected() {
        XCTAssertThrowsError(try ShareNormalizer.normalize([])) { XCTAssertEqual($0 as? ShareError, .empty) }
        XCTAssertThrowsError(try ShareNormalizer.normalize([.text("   ")])) { XCTAssertEqual($0 as? ShareError, .empty) }
        XCTAssertThrowsError(try ShareNormalizer.normalize([.file("public.jpeg")])) {
            XCTAssertEqual($0 as? ShareError, .unsupportedFile)
        }
        XCTAssertThrowsError(try ShareNormalizer.normalize([.url(URL(fileURLWithPath: "/tmp/a.mov"))])) {
            XCTAssertEqual($0 as? ShareError, .unsupportedFile)
        }
        XCTAssertNoThrow(try ShareNormalizer.normalize([.file("public.jpeg"), .text("caption")]))
    }

    // K-13
    func testLongSourceTextIsTruncatedByUnicodeScalars() throws {
        let emoji = "🏳️‍⚧️" // U+1F3F3 U+FE0F U+200D U+26A7 U+FE0F
        XCTAssertEqual(emoji.unicodeScalars.count, 5)
        let draft = try ShareNormalizer.normalize([.text(String(repeating: emoji, count: 3000))])
        let source = try XCTUnwrap(draft.sourceText)
        XCTAssertTrue(source.hasSuffix(ShareNormalizer.truncationMarker))
        XCTAssertEqual(
            source.unicodeScalars.count,
            ShareNormalizer.sourceTextLimit + ShareNormalizer.truncationMarker.unicodeScalars.count
        )
    }
}
