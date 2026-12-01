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
    }
}
