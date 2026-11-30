import XCTest
@testable import DeepFindKit

final class BaseURLValidatorTests: XCTestCase {
    // K-01
    func testAcceptsTailnetOriginAndNormalizes() throws {
        let url = try BaseURLValidator.validate("  https://Mac-Mini.Tail1234.ts.net/ ")
        XCTAssertEqual(url.absoluteString, "https://mac-mini.tail1234.ts.net")
    }

    // K-02
    func testKeepsExplicitPort() throws {
        let url = try BaseURLValidator.validate("https://mac.tail1234.ts.net:8443")
        XCTAssertEqual(url.absoluteString, "https://mac.tail1234.ts.net:8443")
    }

    // K-03
    func testRejectsUnsafeOrNonTailnetURLs() {
        let cases: [(String, BaseURLError)] = [
            ("not a url", .invalid),
            ("", .invalid),
            ("http://mac.tail1234.ts.net", .notHTTPS),
            ("https://user:pass@mac.tail1234.ts.net", .hasCredentials),
            ("https://mac.tail1234.ts.net/deepfind", .hasPath),
            ("https://mac.tail1234.ts.net/?x=1", .hasQueryOrFragment),
            ("https://mac.tail1234.ts.net#top", .hasQueryOrFragment),
            ("https://example.com", .notTailnetHost),
            ("https://ts.net", .notTailnetHost),
            ("https://mac.ts.net.evil.com", .notTailnetHost),
        ]
        for (raw, expected) in cases {
            XCTAssertThrowsError(try BaseURLValidator.validate(raw), raw) { error in
                XCTAssertEqual(error as? BaseURLError, expected, raw)
            }
        }
    }

    // K-04
    func testCustomDomainRequiresExplicitOptIn() throws {
        XCTAssertThrowsError(try BaseURLValidator.validate("https://deepfind.example.com")) { error in
            XCTAssertEqual(error as? BaseURLError, .notTailnetHost)
        }
        let url = try BaseURLValidator.validate("https://DeepFind.example.com/", allowCustomDomain: true)
        XCTAssertEqual(url.absoluteString, "https://deepfind.example.com")
        XCTAssertThrowsError(try BaseURLValidator.validate("http://deepfind.example.com", allowCustomDomain: true))
    }
}
