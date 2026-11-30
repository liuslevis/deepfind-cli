import XCTest
@testable import DeepFindKit

// Logic behind E-01..E-04 (share extension view model), testable off Darwin.
final class ShareComposerTests: XCTestCase {
    private let youtube = URL(string: "https://youtu.be/abc")!
    private let bilibili = URL(string: "https://b23.tv/xyz")!

    // E-01
    func testUnconfiguredShowsSetupGuide() {
        let composer = ShareComposer(inputs: [.url(youtube)], isConfigured: false)

        XCTAssertEqual(composer.phase, .needsConfiguration)
        XCTAssertFalse(composer.canSubmit)
        XCTAssertNil(composer.primaryAction())
    }

    func testFileOnlyShareIsUnsupported() {
        let composer = ShareComposer(inputs: [.file("public.jpeg")], isConfigured: true)

        guard case .unavailable(let message) = composer.phase else {
            return XCTFail("expected unavailable, got \(composer.phase)")
        }
        XCTAssertTrue(message.contains("不支持"))
        XCTAssertFalse(composer.canSubmit)
    }

    func testDefaultsAndSubmitAction() {
        var composer = ShareComposer(inputs: [.title("标题"), .url(youtube)], isConfigured: true)

        XCTAssertEqual(composer.phase, .editing)
        XCTAssertEqual(composer.instruction, PromptBuilder.defaultInstruction)
        XCTAssertTrue(composer.canSubmit)
        XCTAssertNil(composer.validationMessage)

        let action = composer.primaryAction()
        let expected = try! PromptBuilder.build(instruction: PromptBuilder.defaultInstruction, draft: composer.draft)
        XCTAssertEqual(action, .submit(content: expected, chatTitle: "YouTube：标题"))

        composer.begin(action!)
        XCTAssertEqual(composer.phase, .submitting)
        XCTAssertFalse(composer.canSubmit)
    }

    // E-02
    func testSlashInstructionDisablesSubmit() {
        var composer = ShareComposer(inputs: [.url(youtube)], isConfigured: true)
        composer.instruction = "/x"

        XCTAssertFalse(composer.canSubmit)
        XCTAssertNotNil(composer.validationMessage)
        XCTAssertTrue(composer.validationMessage!.contains("/"))
        XCTAssertNil(composer.primaryAction())

        composer.instruction = "   "
        XCTAssertFalse(composer.canSubmit)
        XCTAssertNotNil(composer.validationMessage)
    }

    // E-03
    func testUnknownOutcomeOffersRetryWithOriginalContent() {
        var composer = ShareComposer(inputs: [.url(youtube)], isConfigured: true)
        guard let submit = composer.primaryAction(), case .submit(let content, _) = submit else {
            return XCTFail("expected submit")
        }
        composer.begin(submit)
        composer.finish(.unknown(chatID: "chat_1"))
        composer.instruction = "edited later"

        XCTAssertTrue(composer.showsRetry)
        XCTAssertTrue(composer.showsAbandon)
        XCTAssertEqual(composer.primaryAction(), .retry(chatID: "chat_1", content: content))
    }

    func testAcceptedOutcomeIsFinal() {
        var composer = ShareComposer(inputs: [.url(youtube)], isConfigured: true)
        composer.begin(composer.primaryAction()!)
        composer.finish(.accepted(chatID: "chat_1"))

        XCTAssertEqual(composer.phase, .finished(.accepted(chatID: "chat_1")))
        XCTAssertFalse(composer.showsRetry)
        XCTAssertFalse(composer.showsAbandon)
        XCTAssertNil(composer.primaryAction())
    }

    func testFailedBeforeChatCreatedCanSubmitAgain() {
        var composer = ShareComposer(inputs: [.url(youtube)], isConfigured: true)
        composer.begin(composer.primaryAction()!)
        composer.finish(.failed(chatID: nil, message: "boom"))

        XCTAssertFalse(composer.showsAbandon)
        guard case .submit = composer.primaryAction() else {
            return XCTFail("expected submit to be offered again")
        }
    }

    func testFailedAfterChatCreatedOffersAbandon() {
        var composer = ShareComposer(inputs: [.url(youtube)], isConfigured: true)
        composer.begin(composer.primaryAction()!)
        composer.finish(.failed(chatID: "chat_1", message: "boom"))

        XCTAssertTrue(composer.showsAbandon)
        XCTAssertEqual(composer.abandonChatID, "chat_1")
    }

    // E-04
    func testMultipleURLsDefaultToFirstAndSelectionChangesPrompt() {
        var composer = ShareComposer(inputs: [.text("\(youtube.absoluteString) \(bilibili.absoluteString)")], isConfigured: true)

        XCTAssertEqual(composer.draft.urls, [youtube, bilibili])
        XCTAssertEqual(composer.selectedURL, youtube)
        guard case .submit(let first, _) = composer.primaryAction() else { return XCTFail() }
        XCTAssertTrue(first.contains("链接：\(youtube.absoluteString)"))

        composer.selectedURL = bilibili

        guard case .submit(let second, let title) = composer.primaryAction() else { return XCTFail() }
        XCTAssertTrue(second.contains("链接：\(bilibili.absoluteString)"))
        XCTAssertTrue(title.hasPrefix("Bilibili"))
    }
}
