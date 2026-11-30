#if canImport(Darwin)
import UniformTypeIdentifiers
import XCTest
@testable import DeepFindKit

// K-33 (macOS only)
final class ItemProviderLoaderTests: XCTestCase {
    func testURLProviderBecomesURL() async {
        let provider = NSItemProvider(object: NSURL(string: "https://youtu.be/abc")!)
        let input = await ItemProviderLoader.load(provider)
        XCTAssertEqual(input, .url(URL(string: "https://youtu.be/abc")!))
    }

    func testPlainTextBecomesText() async {
        let provider = NSItemProvider(object: "【标题】 https://b23.tv/x" as NSString)
        let input = await ItemProviderLoader.load(provider)
        XCTAssertEqual(input, .text("【标题】 https://b23.tv/x"))
    }

    func testAttributedTitleBecomesTitle() async {
        let item = NSExtensionItem()
        item.attributedTitle = NSAttributedString(string: "Video title")
        item.attachments = [NSItemProvider(object: NSURL(string: "https://youtu.be/abc")!)]

        let inputs = await ItemProviderLoader.load([item])

        XCTAssertEqual(inputs, [.title("Video title"), .url(URL(string: "https://youtu.be/abc")!)])
    }

    func testImageBecomesFile() async {
        let provider = NSItemProvider(item: Data([0xFF, 0xD8, 0xFF]) as NSData, typeIdentifier: UTType.jpeg.identifier)
        let input = await ItemProviderLoader.load(provider)
        XCTAssertEqual(input, .file(UTType.jpeg.identifier))
    }
}
#endif
