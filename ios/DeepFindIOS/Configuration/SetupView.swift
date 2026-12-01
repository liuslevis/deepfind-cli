import SwiftUI

struct SetupView: View {
    @ObservedObject var model: SetupModel
    var onClearConfiguration: (() -> Void)?

    var body: some View {
        Form {
            Section {
                TextField("https://<machine>.<tailnet>.ts.net", text: $model.urlText)
                    .keyboardType(.URL)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                SecureField(model.hasStoredToken ? "Token（留空保留已保存的）" : "DeepFind Token", text: $model.tokenText)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
            } header: {
                Text("连接 DeepFind")
            } footer: {
                Text("在电脑上运行 `tailscale serve --bg 62000`，然后填写 Tailscale Serve 的 HTTPS 地址和 DEEPFIND_WEB_TOKEN。")
            }

            if let message = model.errorMessage {
                Section {
                    Text(message).foregroundColor(.red)
                }
            }

            Section {
                Button {
                    Task { await model.submit() }
                } label: {
                    HStack {
                        Text("连接")
                        if model.isWorking {
                            Spacer()
                            ProgressView()
                        }
                    }
                }
                .disabled(model.isWorking)
            }

            if let onClearConfiguration {
                Section {
                    Button("清除配置", role: .destructive, action: onClearConfiguration)
                }
            }
        }
        .alert(
            "确认服务器",
            isPresented: Binding(
                get: { model.hostToConfirm != nil },
                set: { if !$0 { model.hostConfirmationDismissed() } }
            )
        ) {
            Button("取消", role: .cancel) { model.cancelHostConfirmation() }
            Button("确认并连接") { Task { await model.confirmHost() } }
        } message: {
            Text("将连接到：\n\(model.hostToConfirm ?? "")\n\n请确认这是你自己的 DeepFind 服务。")
        }
    }
}
