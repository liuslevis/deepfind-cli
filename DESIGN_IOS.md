# DeepFind iOS App 设计

## 1. 概述

DeepFind iOS App 是现有 DeepFind Web 的原生 iOS 容器，而不是另一套聊天客户端。

App 使用 `WKWebView` 加载运行在这台机器上的 DeepFind Web UI，通过 Tailscale Serve HTTPS 访问现有 FastAPI 服务。App 同时提供 Share Extension，让你可以从 Safari、YouTube、Bilibili、小红书等应用分享链接或文字，直接创建 DeepFind 对话并执行查询。

```text
iPhone
├── DeepFind iOS App
│   ├── WKWebView
│   ├── 连接配置
│   └── 最近分享状态
│
└── DeepFind Share Extension
    ├── NSItemProvider 解析
    ├── Prompt 预览
    └── DeepFind API 客户端

        Tailscale 网络
              |
              v
https://<machine>.<tailnet>.ts.net
              |
       Tailscale Serve
              |
              v
 http://127.0.0.1:62000
              |
     DeepFind FastAPI + Web
```

Safari PWA 与 iOS App 使用同一个服务端和 ChatStore，因此可以看到相同的对话和结果。

## 2. 目标

- 在原生 iOS App 内使用现有 DeepFind Web UI。
- 通过 Tailscale 安全访问这台机器，不向公网开放 DeepFind。
- 从 iOS 分享面板提交 URL 或文字。
- 分享内容继续使用现有 chat 和 message 数据结构。
- 分享后不要求扩展等待完整回答。
- App 下次打开或回到前台时自动打开对应 chat。
- 保留 Safari PWA 访问方式。

## 3. Phase 1 范围

| 能力 | Phase 1 |
| --- | --- |
| WKWebView 中运行 DeepFind Web | 支持 |
| Safari PWA | 支持 |
| Safari URL 分享 | 支持 |
| YouTube URL 和标题 | 支持 |
| Bilibili 标题和 URL 文本 | 支持 |
| 小红书分享文案和短链接 | 支持 |
| 普通文本 | 支持 |
| 相册图片或视频文件 | 不支持 |
| `/api/shares` | 不增加 |
| `POST/DELETE /api/session`（Cookie 会话） | 增加 |
| `/api/files`、`/api/rag/files` 鉴权 | 增加 |
| `GET /api/chats/{chat_id}` 返回 `running` | 增加 |
| APNs 完成通知 | 不支持 |
| 服务端持久化任务队列 | 不增加 |

## 4. 关键设计结论

### 4.1 iOS App 是 Web 容器

App 的主要界面是 `WKWebView`，加载：

```text
https://<machine>.<tailnet>.ts.net/
```

聊天列表、消息展示、工具选择、SSE 渲染和引用展示仍由现有 React Web UI 负责。原生层不复制这些功能。

原生层只负责：

- 初次配置服务器地址和 Token；
- 用 Token 换取 Web 会话 Cookie 并写入 WKWebView；
- Tailscale/网络错误提示；
- WKWebView 生命周期；
- Share Extension 配置共享；
- 打开指定 chat；
- 限制不可信导航。

### 4.2 Share Extension 直接调用 API

Share Extension 不能可靠地自动唤起 containing app。App Group 可以共享数据，但不能唤醒未运行的主 App。

因此采用：

```text
来源 App
  -> Share Extension
  -> 归一化 NSItemProvider
  -> POST /api/chats
  -> POST /api/chats/{chat_id}/messages/stream
  -> 收到 HTTP 200 + text/event-stream
  -> 保存 chat_id
  -> 完成扩展
```

用户之后打开 DeepFind iOS App 时，App 从 App Group 读取最近的 `chat_id`，让 WKWebView 打开该对话。

不采用：

```text
Share Extension -> 自动启动主 App -> 主 App 再提交任务
```

Apple 的扩展模型不保证这条链路可用：

- [App Extension Programming Guide: Extension Overview](https://developer.apple.com/library/archive/documentation/General/Conceptual/ExtensibilityPG/ExtensionOverview.html)
- [NSItemProvider](https://developer.apple.com/documentation/foundation/nsitemprovider)

### 4.3 Tailscale Serve 是唯一推荐入口

推荐链路：

```text
WKWebView / Share Extension
  -> HTTPS tailnet 地址
  -> Tailscale Serve
  -> 127.0.0.1:62000
```

DeepFind 后端应只监听本机回环地址。注意现有 `script/start-deepfind-cli.sh` 和 `script/start-deepfind-cli.ps1` 默认绑定 `0.0.0.0`，必须显式设置：

```text
DEEPFIND_HOST=127.0.0.1
DEEPFIND_PORT=62000
```

`DEEPFIND_HOST`/`DEEPFIND_PORT` 只由启动脚本读取；直接运行 `deepfind-web` 时使用 `--host 127.0.0.1 --port 62000`（`--host` 默认即为 `127.0.0.1`）。

不要把 `62000` 直接暴露到局域网或公网：

- 启动脚本改为默认 `127.0.0.1`，需要局域网访问时再显式设置 `0.0.0.0`；
- 主机防火墙拒绝外部访问 `62000`；
- 只使用 `tailscale serve`，确认 Tailscale Funnel 关闭。

Tailscale 官方也建议 Serve 的后端只监听 localhost：

- [Tailscale Serve](https://tailscale.com/docs/features/tailscale-serve)

Tailscale ACL 负责限制哪些 tailnet 用户或设备可以访问 Serve 地址；DeepFind Token 继续作为应用层鉴权，覆盖所有 `/api/*` 端点（`/api/health` 除外）。

Serve 会为 `<machine>.<tailnet>.ts.net` 申请公开 TLS 证书，机器名和 tailnet 名会出现在 Certificate Transparency 日志中。机器名不要包含敏感信息。

## 5. iOS 工程结构

建议新增：

```text
ios/
├── DeepFindIOS.xcodeproj
├── DeepFindIOS/
│   ├── App/
│   ├── Configuration/
│   ├── Keychain/
│   ├── WebView/
│   └── Shared/
├── DeepFindShareExtension/
│   ├── ShareViewController.swift
│   ├── ItemProviderLoader.swift
│   ├── ShareNormalizer.swift
│   └── ShareSubmitter.swift
└── DeepFindIOSTests/
```

Xcode targets：

- `DeepFindIOS`
- `DeepFindShareExtension`
- `DeepFindIOSTests`

两个生产 target 使用相同：

- App Group；
- Keychain access group；
- API 模型和配置读取代码。

## 6. 配置与凭证

### 6.1 共享配置

非敏感配置保存在 App Group `UserDefaults`：

```swift
struct DeepFindConfiguration: Codable {
    let baseURL: URL
}
```

App Group 中还可以保存：

```swift
struct LastSharedChat: Codable {
    let chatID: String
    let state: SubmissionState
    let createdAt: Date
}

enum SubmissionState: String, Codable {
    case chatCreated
    case streamStarted
    case completed
    case failed
}
```

### 6.2 Token

`DEEPFIND_WEB_TOKEN` 对应的 Token 存储在 App 与 Share Extension 共享的 Keychain access group 中。

禁止将 Token 放入：

- `UserDefaults`；
- App Group 普通文件；
- URL 查询参数；
- WKWebView 初始 URL；
- 日志；
- 剪贴板。

Apple 提供共享 Keychain access group 机制：

- [Sharing access to keychain items among a collection of apps](https://developer.apple.com/documentation/security/sharing-access-to-keychain-items-among-a-collection-of-apps)

## 7. 主 App

### 7.1 首次启动

首次启动显示原生配置界面：

1. 输入 Tailscale Serve HTTPS 地址。
2. 输入 DeepFind Token。
3. 调用 `GET /api/health`。
4. 若 `requires_token=true`，携带 Token 调用 `GET /api/chats` 验证。
5. 成功后保存配置并进入 WKWebView。

Base URL 必须满足：

- scheme 为 `https`；
- 不包含用户名或密码；
- 不包含 query 或 fragment；
- host 属于用户确认的 tailnet 地址。

### 7.2 WKWebView 配置

使用持久化的 `WKWebsiteDataStore.default()`，保留 Web 登录状态、Local Storage 和 PWA 数据。

WKWebView 仅允许在配置的 DeepFind origin 内部导航：

```text
https://<machine>.<tailnet>.ts.net
```

导航策略：

| 目标 | 行为 |
| --- | --- |
| DeepFind 同源 URL | WKWebView 内打开 |
| DeepFind `/api/files`、RAG 文件 | 交给下载处理 |
| 外部 HTTP/HTTPS 引用 | 使用系统浏览器打开 |
| 未知 scheme | 拒绝 |
| Token 出现在 URL | 拒绝并记录安全错误 |

### 7.3 Web Token 注入

当前 Web UI 从 Local Storage 的 `deepfind_auth_token` 读取 Token。原生 App 可以在受信任的 DeepFind origin 中注入一个 document-start `WKUserScript`：

```javascript
localStorage.setItem("deepfind_auth_token", "<encoded-token>");
```

实现必须满足：

- 仅为配置的 DeepFind origin 注入；
- 使用 JSON 编码生成 JavaScript 字符串，不能字符串拼接；
- 不注册允许网页读取 Keychain 的通用 message handler；
- Token 变更后重新生成 WKWebView configuration；
- 清除配置时同时清除对应网站数据。

注入后，现有 Web API 客户端会继续发送：

```http
Authorization: Bearer <token>
```

如果不实现注入，用户也可以在 WKWebView 中手动输入一次 Token，但主 App 与 Share Extension 会形成两份凭证状态，不推荐。

### 7.4 打开最近分享

App 进入前台时：

1. 从 App Group 读取 `LastSharedChat`。
2. 与 App 已处理的最后一个 chat ID 比较。
3. 若为新分享，加载：

```text
/?chat=<chat_id>
```

4. Web UI 打开对应对话。
5. 原生层记录该 chat 已展示，但不删除分享历史。

## 8. Share Extension

### 8.1 支持的输入

| 来源 | 常见输入 |
| --- | --- |
| Safari | URL |
| YouTube App | URL，可能带标题 |
| Bilibili App | 标题与 URL 的纯文本 |
| 小红书 App | 分享文案与短链接 |
| 其他 App | URL 或普通文本 |
| 相册 | 图片或视频文件，Phase 1 拒绝 |

扩展激活规则只声明 Phase 1 支持的 URL 和文本类型，避免用户在纯文件分享场景中看到一个最终无法工作的入口。

### 8.2 NSItemProvider 加载

遍历所有 `NSExtensionItem.attachments`，每个 provider 按以下优先级读取：

1. `UTType.url`
2. `UTType.plainText`
3. `UTType.text`

不能假设一个分享只有一个 provider，也不能假设 provider 返回 DeepFind 数据结构。

加载完成后立即转换为：

```swift
struct NormalizedShare {
    let title: String?
    let url: URL?
    let sourceText: String?
    let userInstruction: String
}
```

### 8.3 归一化规则

- provider 直接提供 URL 时优先使用。
- 只有文本时，从中提取第一个 `http://` 或 `https://` URL。
- 保留完整 query，尤其不能删除小红书访问参数。
- 去除 URL 末尾由文案引入的明显标点。
- 同一 URL 只保留一次。
- 不在 iOS 端展开短链接。
- URL 之外的非空文本作为标题或原始文案候选。
- 无法可靠识别标题时省略标题，不猜测。
- 多个不同 URL 时展示选择界面，默认选择第一个。

### 8.4 Prompt

默认用户要求：

```text
请解析并总结这个视频，重点说明核心观点。
```

扩展允许用户编辑要求。最终转换为普通文本：

```text
请解析并总结这个视频，重点说明核心观点。

标题：示例标题
链接：https://example.com/video

原始分享内容：
示例 App 的分享文案
```

字段为空时整段省略，不发送“未知”占位符。

### 8.5 提交流程

创建 chat：

```http
POST /api/chats
Authorization: Bearer <token>
Content-Type: application/json

{
  "title": "Bilibili：示例标题"
}
```

发送消息：

```http
POST /api/chats/{chat_id}/messages/stream
Authorization: Bearer <token>
Accept: text/event-stream
Content-Type: application/json

{
  "content": "请解析并总结这个视频……",
  "mode": "fast",
  "model_target": "deepseek",
  "research_mode": "research"
}
```

扩展处理以下 SSE 事件：

| 事件 | 行为 |
| --- | --- |
| `run_started` | 保存 `streamStarted`，任务已被后端接受 |
| `answer_final` | 保存 `completed` |
| `error` | 保存 `failed` 并展示具体错误 |
| `done` | 正常结束读取 |

收到 `run_started` 后，用户即可关闭分享窗口。当前后端会在独立工作线程中继续执行，并在完成后将 assistant 消息写入现有 ChatStore。

仅收到 HTTP `200` 不代表查询完成。

### 8.6 扩展完成页面

扩展显示：

```text
已提交到 DeepFind
对话：<title>
状态：处理中

[完成]
```

不要显示一个承诺自动打开主 App 的按钮。Share Extension 无法可靠唤起 containing app。

## 9. Web UI 改动

### 9.1 Chat deep link

新增：

```text
/?chat=<chat_id>
```

Web 启动顺序：

1. 读取 `chat` 参数。
2. 调用 `GET /api/chats`。
3. 若目标 chat 存在，调用 `GET /api/chats/{chat_id}`。
4. 若不存在，显示错误并回退到聊天列表。
5. 打开成功后使用 `history.replaceState` 移除一次性参数。

### 9.2 获取后台结果

Share Extension 关闭后，WKWebView 不能接续原 SSE。Web UI 通过以下接口读取已持久化结果：

```http
GET /api/chats/{chat_id}
```

刷新时机：

- App/WKWebView 首次打开指定 chat；
- `visibilitychange` 变为 `visible`；
- window 获得 `focus`；
- 原生 App 回到前台；
- 用户手动刷新；
- 当前 chat 只有 user 消息时，每 3 秒轮询一次，最多 2 分钟。

检测到 assistant 消息后立即停止轮询。

这些改动同时适用于 Safari PWA。

### 9.3 原生到 Web 的最小通信

优先使用 URL 和标准 Web 生命周期，不建立功能庞杂的 JavaScript bridge。

允许的原生动作：

- 加载 `/?chat=<chat_id>`；
- 调用 `reload()`；
- 监听导航状态；
- 处理外部链接和下载。

Web 页面不应获得任意原生文件、Keychain 或命令执行权限。

## 10. Context 兼容

分享最终仍是普通的 `SendMessageRequest.content`，因此完全复用现有：

- chat 存储；
- user/assistant 消息；
- ChatStore；
- SSE 事件；
- 工具调用；
- 引用与产物；
- Web 渲染。

Phase 1 每次分享创建新 chat：

- 不污染当前对话；
- 容易定位来源；
- 失败后容易重试；
- iOS App 与 Safari PWA 都能打开。

未来可以增加“追加到现有 chat”，但必须让用户明确选择目标，不能默认追加到最近对话。

## 11. 错误处理

| 场景 | 行为 |
| --- | --- |
| iPhone 未连接 Tailscale | 显示网络提示，不清除配置 |
| Tailscale Serve 地址不可达 | 保留分享预览，允许重试 |
| 未配置 Base URL | 引导先打开主 App |
| 未配置 Token | 引导先打开主 App |
| `401` | 提示 Token 无效 |
| `400` | 展示后端具体错误 |
| chat 创建成功但消息失败 | 保留 chat ID，允许用户确认后重试 |
| 收到 SSE `error` | 标记失败，不伪装成成功 |
| 扩展在 `run_started` 后被终止 | 后端继续执行，App 通过 chat ID 获取结果 |
| App 找不到目标 chat | 刷新列表，仍不存在则显示已删除或不可用 |
| 分享图片或视频文件 | 明确提示 Phase 1 不支持文件上传 |

自动重试必须避免重复发送同一消息。没有服务端幂等键时，不应在未知提交状态下自动重发。

## 12. 安全

- DeepFind 只监听 `127.0.0.1:62000`。
- 远程访问只通过 Tailscale Serve HTTPS。
- 使用 Tailscale ACL 限制设备和用户。
- DeepFind Bearer Token 继续启用。
- Token 保存在共享 Keychain。
- WKWebView 只信任配置的 DeepFind origin。
- 外部链接交给系统浏览器。
- 禁止忽略 TLS 错误。
- 禁止在日志中记录 Token、完整 prompt 或敏感 URL query。
- 禁止通过 query 参数向 Web 页面传递 Token。
- Share Extension 使用原生 `URLSession`，不需要放宽 CORS。

## 13. 非目标

- 将 DeepFind 重写为 Swift 原生聊天 UI；
- 在 iPhone 本地运行 DeepFind Python 后端；
- 向公网暴露端口；
- 自动绕过 Tailscale 登录；
- Share Extension 自动唤起主 App；
- 上传相册图片或视频；
- `/api/shares`；
- 服务重启后恢复执行中的查询；
- APNs 完成通知。

## 14. 实施顺序

1. 将 DeepFind 后端限制为 `127.0.0.1:62000`。
2. 配置 Tailscale Serve HTTPS，并验证 iPhone Safari 可以访问。
3. 为 Web UI 实现 `?chat=`、前台刷新和处理中轮询。
4. 创建 `DeepFindIOS` WKWebView 容器。
5. 实现原生配置、共享 Keychain 和 Token 注入。
6. 创建 Share Extension 和 App Group。
7. 实现 NSItemProvider 归一化。
8. 实现 chat 创建、SSE 提交和状态保存。
9. 实现 App 前台打开最近分享。
10. 完成真实 App 分享兼容测试。

## 15. 测试

### 15.1 Web

- `?chat=<id>` 打开正确对话。
- 无效 chat ID 显示明确错误。
- 页面回到前台时刷新当前 chat。
- 后台完成后轮询能够取得 assistant 消息。
- Safari PWA 行为不回退。

### 15.2 iOS App

- 首次配置成功后加载 Web UI。
- Token 注入后 API 请求带有 Authorization header。
- App 重启后配置和登录状态保留。
- 外部链接在系统浏览器打开。
- 非 DeepFind origin 无法读取注入 Token。
- 回到前台后打开最近分享 chat。

### 15.3 Share Extension

- Safari URL 正确提交。
- YouTube URL 与标题不重复。
- Bilibili 标题和 URL 文本正确拆分。
- 小红书短链接及 query 保持完整。
- 普通文本可以提交。
- 图片或视频文件得到明确提示。
- `401`、断网和 SSE `error` 可见。
- 收到 `run_started` 后关闭扩展，最终回答仍写入 chat。

### 15.4 网络与安全

- 未连接 Tailscale 时无法访问。
- 未获 ACL 权限的设备无法访问。
- DeepFind 端口不能从局域网直接访问。
- TLS 错误不会被忽略。
- Token 不出现在 URL、日志和普通 App Group 数据中。

## 16. 验收标准

- DeepFind iOS App 通过 WKWebView 显示现有 Web UI。
- iPhone 通过 Tailscale Serve HTTPS 访问本机 DeepFind。
- Safari PWA 仍可访问相同服务。
- 分享 URL 或文本可以创建新 chat 并启动查询。
- Share Extension 不需要等待最终回答。
- App 下次打开时自动显示最近分享的 chat。
- Web UI 可以刷新并显示后台完成的结果。
- 不修改现有聊天数据结构。
- 不新增 `/api/shares`。
- Token 始终保存在共享 Keychain，且不进入 URL。
