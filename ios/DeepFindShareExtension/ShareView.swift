import DeepFindKit
import SwiftUI

struct ShareView: View {
    @ObservedObject var model: ShareViewModel
    @State private var showRawInputs = false

    var body: some View {
        NavigationView {
            content
                .navigationTitle("DeepFind")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItem(placement: .cancellationAction) {
                        if !isFinishedAccepted {
                            Button("取消", action: model.close)
                        }
                    }
                    ToolbarItem(placement: .confirmationAction) {
                        if model.composer.phase == .editing {
                            Button("提交") { Task { await model.performPrimaryAction() } }
                                .disabled(!model.composer.canSubmit || model.isWorking)
                        }
                    }
                }
        }
        .navigationViewStyle(.stack)
        .sheet(isPresented: $showRawInputs) {
            ScrollView {
                Text(model.rawInputsJSON)
                    .font(.system(.footnote, design: .monospaced))
                    .textSelection(.enabled)
                    .padding()
            }
        }
    }

    private var isFinishedAccepted: Bool {
        if case .finished(.accepted) = model.composer.phase { return true }
        return false
    }

    @ViewBuilder
    private var content: some View {
        switch model.composer.phase {
        case .needsConfiguration:
            message("请先打开 DeepFind App 完成配置。")
        case .unavailable(let text):
            message(text)
        case .editing, .submitting:
            editor
        case .finished(let outcome):
            result(outcome)
        }
    }

    private func message(_ text: String) -> some View {
        VStack(spacing: 16) {
            Text(text).multilineTextAlignment(.center)
            Button("关闭", action: model.close)
            debugExport
        }
        .padding()
    }

    private var editor: some View {
        Form {
            Section("分享内容") {
                if let title = model.composer.draft.title {
                    Text(title).font(.headline)
                }
                if model.composer.draft.urls.count > 1 {
                    Picker("链接", selection: $model.composer.selectedURL) {
                        ForEach(model.composer.draft.urls, id: \.self) { url in
                            Text(url.absoluteString).lineLimit(1).tag(Optional(url))
                        }
                    }
                } else if let url = model.composer.selectedURL {
                    Text(url.absoluteString).font(.footnote).lineLimit(2)
                }
                if let source = model.composer.draft.sourceText {
                    Text(source).font(.footnote).foregroundColor(.secondary).lineLimit(4)
                }
            }
            Section {
                TextEditor(text: $model.composer.instruction)
                    .frame(minHeight: 90)
            } header: {
                Text("要求")
            } footer: {
                if let validation = model.composer.validationMessage {
                    Text(validation).foregroundColor(.red)
                }
            }
            if model.composer.phase == .submitting {
                Section {
                    HStack {
                        ProgressView()
                        Text("正在提交…")
                    }
                }
            }
        }
        .disabled(model.composer.phase == .submitting)
    }

    @ViewBuilder
    private func result(_ outcome: SubmissionOutcome) -> some View {
        Form {
            switch outcome {
            case .accepted:
                Section {
                    Text("已提交到 DeepFind").font(.headline)
                    Text("对话：\(model.submittedTitle ?? "")")
                    Text("状态：处理中")
                }
                Section {
                    Button("完成", action: model.close)
                }
            case .failed(_, let text):
                Section {
                    Text("提交失败").font(.headline)
                    Text(text)
                }
                actions
            case .unknown:
                Section {
                    Text("提交状态未知").font(.headline)
                    Text("网络中断，暂时无法确认服务端是否已收到。“检查并重试”会先查询对话，不会重复发送。")
                }
                actions
            }
            if let error = model.actionError {
                Section {
                    Text(error).foregroundColor(.red)
                }
            }
            debugExport
        }
        .disabled(model.isWorking)
    }

    @ViewBuilder
    private var actions: some View {
        Section {
            if model.composer.primaryAction() != nil {
                Button(model.composer.showsRetry ? "检查并重试" : "重试") {
                    Task { await model.performPrimaryAction() }
                }
            }
            if model.composer.showsAbandon {
                Button("放弃", role: .destructive) {
                    Task { await model.abandon() }
                }
            }
            Button("关闭", action: model.close)
        }
    }

    @ViewBuilder
    private var debugExport: some View {
        #if DEBUG
        Button("导出原始分享") { showRawInputs = true }
            .font(.footnote)
        #endif
    }
}
