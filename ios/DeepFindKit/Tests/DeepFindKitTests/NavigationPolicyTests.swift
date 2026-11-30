import XCTest
@testable import DeepFindKit

// K-20
final class NavigationPolicyTests: XCTestCase {
    private let origin = URL(string: "https://mac.tail1234.ts.net")!
    private var policy: NavigationPolicy { NavigationPolicy(origin: origin, token: "s3cr3t+tok/en") }

    private func url(_ raw: String) -> URL { URL(string: raw)! }

    func testSameOriginIsAllowed() {
        XCTAssertEqual(policy.decide(url("https://mac.tail1234.ts.net/?chat=chat_1"), isMainFrame: true), .allow)
        XCTAssertEqual(policy.decide(url("https://MAC.tail1234.ts.net:443/assets/a.js"), isMainFrame: false), .allow)
        XCTAssertEqual(policy.decide(url("https://mac.tail1234.ts.net:8443/"), isMainFrame: true), .openExternal)
    }

    func testFileEndpointsDownloadInMainFrameButLoadInSubframes() {
        XCTAssertEqual(policy.decide(url("https://mac.tail1234.ts.net/api/files?path=a.pdf"), isMainFrame: true), .download)
        XCTAssertEqual(policy.decide(url("https://mac.tail1234.ts.net/api/rag/files?path=b"), isMainFrame: true), .download)
        XCTAssertEqual(policy.decide(url("https://mac.tail1234.ts.net/api/files?path=deck.html"), isMainFrame: false), .allow)
    }

    func testExternalLinksOpenInBrowserOnlyFromMainFrame() {
        XCTAssertEqual(policy.decide(url("https://example.com/article"), isMainFrame: true), .openExternal)
        XCTAssertEqual(policy.decide(url("http://example.com/article"), isMainFrame: true), .openExternal)
        XCTAssertEqual(policy.decide(url("https://example.com/tracker"), isMainFrame: false), .cancel)
    }

    func testUnknownSchemesAreCancelledButAboutBlankIsAllowed() {
        XCTAssertEqual(policy.decide(url("javascript:alert(1)"), isMainFrame: true), .cancel)
        XCTAssertEqual(policy.decide(url("file:///etc/passwd"), isMainFrame: true), .cancel)
        XCTAssertEqual(policy.decide(url("tel:123"), isMainFrame: true), .cancel)
        XCTAssertEqual(policy.decide(url("about:blank"), isMainFrame: false), .allow)
    }

    func testURLsCarryingTheTokenAreCancelled() {
        XCTAssertEqual(policy.decide(url("https://mac.tail1234.ts.net/?t=s3cr3t+tok/en"), isMainFrame: true), .cancel)
        XCTAssertEqual(policy.decide(url("https://example.com/?t=s3cr3t%2Btok%2Fen"), isMainFrame: true), .cancel)
        let noToken = NavigationPolicy(origin: origin, token: nil)
        XCTAssertEqual(noToken.decide(url("https://mac.tail1234.ts.net/?t=s3cr3t"), isMainFrame: true), .allow)
        let emptyToken = NavigationPolicy(origin: origin, token: "")
        XCTAssertEqual(emptyToken.decide(url("https://mac.tail1234.ts.net/"), isMainFrame: true), .allow)
    }

    func testChatDeepLinkValidation() {
        XCTAssertTrue(ChatDeepLink.isValidChatID("chat_abc-1"))
        XCTAssertFalse(ChatDeepLink.isValidChatID("../x"))
        XCTAssertFalse(ChatDeepLink.isValidChatID("chat_"))
        XCTAssertFalse(ChatDeepLink.isValidChatID("abc"))
        XCTAssertFalse(ChatDeepLink.isValidChatID("chat_a b"))
        XCTAssertFalse(ChatDeepLink.isValidChatID("chat_" + String(repeating: "a", count: 65)))
        XCTAssertEqual(
            ChatDeepLink.url(base: origin, chatID: "chat_abc-1")?.absoluteString,
            "https://mac.tail1234.ts.net/?chat=chat_abc-1"
        )
        XCTAssertNil(ChatDeepLink.url(base: origin, chatID: "chat_../../x"))
    }
}
