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
├── project.yml                  # XcodeGen 工程描述，Mac 上生成 .xcodeproj
├── DeepFindKit/                 # SwiftPM 包：纯逻辑，Windows 与 Mac 均可 swift test
│   ├── Package.swift
│   ├── Sources/DeepFindKit/
│   └── Tests/DeepFindKitTests/
├── DeepFindIOS/
│   ├── App/
│   ├── Configuration/
│   ├── Keychain/
│   └── WebView/
├── DeepFindShareExtension/
│   └── ShareViewController.swift
└── DeepFindIOSTests/
```

`ShareNormalizer`、`ShareSubmitter` 等与 UIKit/WebKit 无关的逻辑放在 `DeepFindKit`，详见附录 A.2。

Xcode targets：

- `DeepFindIOS`
- `DeepFindShareExtension`
- `DeepFindIOSTests`

两个生产 target 使用相同：

- App Group；
- Keychain access group；
- `DeepFindKit`（API 模型、配置读取、分享归一化与提交）。

## 6. 配置与凭证

### 6.1 共享配置

非敏感配置保存在 App Group `UserDefaults`：

```swift
struct DeepFindConfiguration: Codable {
    let baseURL: URL
}
```

App Group 中还可以保存最近的分享记录（最多保留 20 条，按 `createdAt` 倒序）：

```swift
struct SharedChatRecord: Codable {
    let chatID: String
    var state: SubmissionState
    let createdAt: Date
    var shownAt: Date?   // 主 App 已自动打开（见 7.5）
}

enum SubmissionState: String, Codable {
    case chatCreated
    case accepted
    case failed
}
```

扩展与主 App 可能同时读写，写入时使用 `NSFileCoordinator` 或以单个 JSON 文件原子替换，不要依赖多个 `UserDefaults` key 拼合状态。

`completed` 不在 App Group 中记录：扩展在受理后即关闭，最终状态以服务端 chat 为准。

### 6.2 Token

`DEEPFIND_WEB_TOKEN` 对应的 Token 存储在 App 与 Share Extension 共享的 Keychain access group 中，可访问性为 `kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly`，不随备份迁移到其他设备。

Token 只由原生代码使用：Share Extension 用它发送 `Authorization: Bearer`，主 App 用它换取 Web 会话 Cookie（见 7.3）。Token 本身不进入 WKWebView。

禁止将 Token 放入：

- `UserDefaults`；
- App Group 普通文件；
- URL 查询参数；
- WKWebView 初始 URL；
- WKWebView 的 Local Storage、JavaScript 或非 HttpOnly Cookie；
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
5. 调用 `POST /api/session` 换取会话 Cookie 并写入 WKWebView（见 7.3）。
6. 成功后保存配置并进入 WKWebView。

Base URL 必须满足：

- scheme 为 `https`；
- 不包含用户名或密码；
- 不包含 path（或仅为 `/`）、query 或 fragment；
- host 以 `.ts.net` 结尾；
- 首次连接时向用户展示完整 host 并要求确认，确认后固定保存；之后 host 变化需要重新确认。

若需要支持 Tailscale 自定义域名，作为显式的高级选项，不放宽默认校验。

### 7.2 WKWebView 配置

使用持久化的 `WKWebsiteDataStore.default()`，保留会话 Cookie 和 PWA 数据。

WKWebView 仅允许在配置的 DeepFind origin 内部导航：

```text
https://<machine>.<tailnet>.ts.net
```

导航策略：

| 目标 | 行为 |
| --- | --- |
| DeepFind 同源 URL | WKWebView 内打开 |
| DeepFind `/api/files`、`/api/rag/files` | 交给 `WKDownload` 处理；请求依赖会话 Cookie 鉴权 |
| 外部 HTTP/HTTPS 引用 | 使用系统浏览器打开 |
| 未知 scheme | 拒绝 |
| Token 出现在 URL | 拒绝并记录安全错误（日志不含 Token 值） |

### 7.3 Web 会话 Cookie

不向网页注入 Token。服务端新增会话端点，用 Token 换取 HttpOnly Cookie：

```http
POST /api/session
Authorization: Bearer <token>
```

```http
HTTP/1.1 204 No Content
Set-Cookie: deepfind_session=<signed>; HttpOnly; Secure; SameSite=Strict; Path=/; Max-Age=2592000
```

```http
DELETE /api/session
```

服务端要求：

- `deepfind_session` 是服务端签名值（例如以 `DEEPFIND_WEB_TOKEN` 派生的密钥对过期时间做 HMAC），不包含 Token 原文；更换 `DEEPFIND_WEB_TOKEN` 后旧会话自动失效。
- `require_auth` 接受 `Authorization: Bearer` 或有效的 `deepfind_session` Cookie。
- 以 Cookie 鉴权的非 GET 请求必须校验 `Origin` 与服务地址同源，防止 CSRF。
- `/api/files` 与 `/api/rag/files` 接入 `require_auth`。这两个端点目前没有鉴权，tailnet 内任何设备都能读取仓库文件和 RAG 文档。
- `DELETE /api/session` 清除 Cookie。

原生 App 流程：

1. 用 `URLSession` 携带 Keychain 中的 Token 调用 `POST /api/session`。
2. 从响应中取出 `deepfind_session`，通过 `WKWebsiteDataStore.default().httpCookieStore.setCookie` 写入 WKWebView。
3. 之后加载 DeepFind origin。
4. Token 变更或 Web 返回 `401` 时，重新执行步骤 1，然后 `reload()`。
5. 清除配置时调用 `DELETE /api/session`，并清除该 origin 的网站数据。

不注册允许网页读取 Keychain 或请求 Token 的 message handler。

Web UI 同步调整（Safari PWA 同样适用）：

- 登录表单把用户输入的 Token 提交到 `POST /api/session`，不再写入 Local Storage。
- 启动时若发现旧的 `deepfind_auth_token`，先用它换取 Cookie，然后删除该 key。
- API 请求依赖 Cookie，不再手动添加 `Authorization` 头。

### 7.4 HTML 产物隔离

当前幻灯片产物 iframe 使用 `sandbox="allow-scripts allow-same-origin"`，加载同源 `/api/files` 的 HTML。HTML 由 LLM 或工具生成，同源执行时可以带着会话 Cookie 调用任意 API。

要求：

- iframe 去掉 `allow-same-origin`，只保留 `allow-scripts`。
- `/api/files` 返回 HTML 时附加 `Content-Security-Policy: sandbox allow-scripts`，使用户直接打开时也运行在 opaque origin 中；`SameSite=Strict` Cookie 不会随其请求发送。
- 当前通过 `iframe.contentDocument` 转发滚轮翻页的逻辑改为 `postMessage`，并在接收端校验消息格式。

### 7.5 打开最近分享

App 进入前台时：

1. 从 App Group 读取分享记录。
2. 找出 `createdAt` 最新、状态为 `accepted` 且尚未展示过的记录。
3. 若存在，加载：

```text
/?chat=<chat_id>
```

4. Web UI 打开对应对话。
5. 原生层记录该 chat 已展示，并把更早的 `accepted` 记录一并标记为已展示，但不删除分享历史。连续多次分享时只自动打开最新一条，其余在 Web 聊天列表中可见，之后也不会再被自动打开。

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
- 原始分享文案超过 4000 字符时截断并标注“（已截断）”，保证最终 `content` 不超过服务端上限 20000 字符。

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

服务端会把以 `/` 开头的消息当作斜杠命令处理。用户编辑后的要求若以 `/` 开头，扩展应提示并阻止提交，或在前面加上普通文字。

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
  "research_mode": "research",
  "selected_tools": ["<默认启用的工具>"]
}
```

- 不发送 `model_target`，使用服务端默认模型，避免与服务端默认值漂移。
- 必须显式发送 `selected_tools`。服务端收到 `null` 时会启用全部工具，与 Web 默认关闭 `x_search`、`gen_*`、`xhs_*` 等工具的行为不一致。
- 默认工具规则目前只在 Web 的 `defaultSelectedTools` 中实现。Phase 1 将其下沉为服务端 `ToolOption.default_enabled`，Web 与扩展都从 `GET /api/chats` 的 `tools` 中读取，不各自维护一份列表。

受理判定：

服务端在返回 HTTP 响应前，已同步保存 user 消息并启动后台工作线程。因此：

- 收到 HTTP `200` 且 `Content-Type` 为 `text/event-stream`，即视为已受理，保存 `accepted`；
- 不等待 `run_started`。Chat 模式和斜杠命令不会发出该事件；
- 非 `200` 响应保存 `failed` 并展示具体错误。

受理后扩展可以继续短暂读取 SSE，用于展示状态：

| 事件 | 行为 |
| --- | --- |
| `error` | 展示具体错误，并将记录标记为 `failed` |
| `done` | 正常结束读取 |
| 其他事件 | 忽略 |

受理后用户即可关闭分享窗口。当前后端会在独立工作线程中继续执行，并在完成后将 assistant 消息写入现有 ChatStore。服务重启会中断执行中的查询（见 9.2 的 `running`）。

扩展使用 `URLSessionConfiguration.ephemeral`，不缓存响应和 Cookie。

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

1. 读取 `chat` 参数，校验格式 `^chat_[a-zA-Z0-9_-]{1,64}$`，不合法时忽略。
2. 直接调用 `GET /api/chats/{chat_id}`。
3. 返回 `404` 时显示错误并回退到聊天列表。
4. 打开成功后使用 `history.replaceState` 移除一次性参数。

### 9.2 获取后台结果

Share Extension 关闭后，WKWebView 不能接续原 SSE。Web UI 通过以下接口读取已持久化结果：

```http
GET /api/chats/{chat_id}
```

服务端在响应中增加内存计算字段 `running: bool`：服务端为执行中的 chat ID 维护一个内存集合，工作线程开始时加入，结束时（含异常）移除。该字段不写入 ChatStore，不改变存储结构。

```json
{
  "chat": { "...": "..." },
  "running": true
}
```

刷新时机：

- App/WKWebView 首次打开指定 chat；
- `visibilitychange` 变为 `visible`；
- window 获得 `focus`；
- 原生 App 回到前台；
- 用户手动刷新；
- `running=true` 时轮询，间隔从 3 秒退避到 30 秒，页面不可见时暂停。

状态展示：

| 条件 | 展示 |
| --- | --- |
| `running=true` | 处理中 |
| 最后一条为 assistant 消息 | 停止轮询，展示结果 |
| `running=false` 且最后一条为 user 消息 | 停止轮询，提示“查询已中断（服务可能已重启）”，提供重新发送按钮 |

这些改动同时适用于 Safari PWA。

### 9.3 原生到 Web 的最小通信

优先使用 URL 和标准 Web 生命周期，不建立功能庞杂的 JavaScript bridge。

允许的原生动作：

- 加载 `/?chat=<chat_id>`；
- 写入会话 Cookie；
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
| `401` | 提示 Token 无效；主 App 中先尝试重新换取会话 Cookie |
| `400` | 展示后端具体错误 |
| chat 创建成功但消息失败 | 保留 chat ID；用户确认重试前先 `GET /api/chats/{chat_id}`，若 user 消息已存在则视为已受理，不再重发 |
| 消息请求超时或连接中断（状态未知） | 同上，先查询 chat 再决定是否重发 |
| 收到 SSE `error` | 标记失败，不伪装成成功 |
| 扩展在受理后被终止 | 后端继续执行，App 通过 chat ID 获取结果 |
| 服务在执行中重启 | Web 根据 `running=false` 且无 assistant 消息提示已中断 |
| App 找不到目标 chat | 显示已删除或不可用，回退到聊天列表 |
| 分享图片或视频文件 | 明确提示 Phase 1 不支持文件上传 |

自动重试必须避免重复发送同一消息。没有服务端幂等键时，只能通过查询 chat 中是否已有该 user 消息来判断，不应在未知提交状态下直接重发。

另外，若消息请求最终失败，扩展创建的空 chat 会留在列表中。用户放弃重试时，扩展调用 `DELETE /api/chats/{chat_id}` 清理。

## 12. 安全

- DeepFind 只监听 `127.0.0.1:62000`；启动脚本默认值改为 `127.0.0.1`。
- 远程访问只通过 Tailscale Serve HTTPS，Funnel 保持关闭。
- 使用 Tailscale ACL 限制设备和用户。
- DeepFind Token 继续启用，所有 `/api/*`（`/api/health` 除外）均需鉴权，包括 `/api/files` 与 `/api/rag/files`。
- Token 只保存在共享 Keychain（`ThisDeviceOnly`），只由原生代码使用。
- WKWebView 只持有 HttpOnly、Secure、`SameSite=Strict` 的签名会话 Cookie，网页 JavaScript 无法读取。
- Cookie 鉴权的非 GET 请求校验 `Origin`。
- LLM/工具生成的 HTML 产物在 opaque origin 中运行，不能以用户身份调用 API。
- WKWebView 只信任配置的 DeepFind origin。
- 外部链接交给系统浏览器。
- 禁止忽略 TLS 错误。
- 禁止在日志中记录 Token、会话 Cookie、完整 prompt 或敏感 URL query。
- 禁止通过 query 参数向 Web 页面传递 Token。
- Share Extension 使用原生 `URLSession`（ephemeral），不需要放宽 CORS。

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

1. 将启动脚本默认绑定改为 `127.0.0.1`，后端限制为 `127.0.0.1:62000`。
2. 服务端安全改动：`/api/files`、`/api/rag/files` 接入鉴权；新增 `POST/DELETE /api/session`；Cookie 鉴权与 `Origin` 校验；HTML 产物 CSP sandbox。
3. Web UI 改用会话 Cookie，迁移旧 `deepfind_auth_token`；产物 iframe 去掉 `allow-same-origin`。
4. 服务端增加 `running` 字段与 `ToolOption.default_enabled`。
5. 配置 Tailscale Serve HTTPS，并验证 iPhone Safari 可以访问。
6. 为 Web UI 实现 `?chat=`、前台刷新和基于 `running` 的轮询。
7. 创建 `DeepFindIOS` WKWebView 容器。
8. 实现原生配置、共享 Keychain 和会话 Cookie 写入。
9. 创建 Share Extension 和 App Group。
10. 实现 NSItemProvider 归一化。
11. 实现 chat 创建、消息提交、受理判定和状态保存。
12. 实现 App 前台打开最近分享。
13. 完成真实 App 分享兼容测试。

## 15. 测试

### 15.1 Web

- `?chat=<id>` 打开正确对话。
- 格式非法或不存在的 chat ID 显示明确错误。
- 页面回到前台时刷新当前 chat。
- `running=true` 时轮询，后台完成后能取得 assistant 消息。
- `running=false` 且无 assistant 消息时显示“已中断”。
- 登录后 Local Storage 中不存在 Token；旧 `deepfind_auth_token` 被迁移并删除。
- 产物 iframe 中的脚本无法以用户身份调用 `/api/chats`。
- Safari PWA 行为不回退。

### 15.2 iOS App

- 首次配置成功后加载 Web UI。
- 写入会话 Cookie 后 API 请求通过鉴权，`/api/files` 下载可用。
- 网页 JavaScript 无法读取 Token 或会话 Cookie。
- App 重启后配置和登录状态保留。
- 会话过期或 Token 更换后，App 自动重新换取 Cookie。
- 外部链接在系统浏览器打开。
- 回到前台后打开最近分享 chat。

### 15.3 Share Extension

- Safari URL 正确提交。
- YouTube URL 与标题不重复。
- Bilibili 标题和 URL 文本正确拆分。
- 小红书短链接及 query 保持完整。
- 普通文本可以提交。
- 超长分享文案被截断，请求不因超过 20000 字符被拒绝。
- 以 `/` 开头的要求被拦截。
- 提交请求携带默认 `selected_tools`，不包含 `x_search`。
- 图片或视频文件得到明确提示。
- `401`、断网和 SSE `error` 可见。
- Chat 模式（无 `run_started`）也能判定为已受理。
- 受理后关闭扩展，最终回答仍写入 chat。
- 超时后重试不会产生重复 user 消息。

### 15.4 网络与安全

- 未连接 Tailscale 时无法访问。
- 未获 ACL 权限的设备无法访问。
- DeepFind 端口不能从局域网直接访问（包括通过启动脚本启动时）。
- 未鉴权请求访问 `/api/files`、`/api/rag/files` 返回 `401`。
- 跨 origin 携带 Cookie 的 POST/DELETE 被拒绝。
- TLS 错误不会被忽略。
- Token 不出现在 URL、日志、Local Storage 和普通 App Group 数据中。

## 16. 验收标准

- DeepFind iOS App 通过 WKWebView 显示现有 Web UI。
- iPhone 通过 Tailscale Serve HTTPS 访问本机 DeepFind。
- Safari PWA 仍可访问相同服务。
- 分享 URL 或文本可以创建新 chat 并启动查询。
- Share Extension 不需要等待最终回答。
- App 下次打开时自动显示最近分享的 chat。
- Web UI 可以刷新并显示后台完成的结果。
- 不修改现有聊天数据结构（`running` 为内存计算字段）。
- 不新增 `/api/shares`。
- Token 始终保存在共享 Keychain，不进入 URL 或 WKWebView；Web 只持有 HttpOnly 会话 Cookie。
- 所有文件下载端点均需鉴权。

---

## 附录 A：架构

### A.1 组件与边界

```text
┌──────────────────────── iPhone ─────────────────────────┐
│ DeepFindIOS (App)                DeepFindShareExtension  │
│ ├─ SetupView / SetupModel        └─ ShareViewController  │
│ ├─ WebContainer (WKWebView)         (SwiftUI 预览/编辑)  │
│ ├─ ForegroundRouter                                      │
│ ├─ KeychainTokenStore ◄── 共享 Keychain access group ──► │
│ └─ SessionCookieInstaller                                │
│                 │                         │              │
│                 ▼   DeepFindKit (SwiftPM)  ▼              │
│   BaseURLValidator   NavigationPolicy   ChatDeepLink     │
│   ShareNormalizer    PromptBuilder      ChatTitle        │
│   SSEParser          DeepFindAPI ── HTTPTransport（协议）│
│   ShareSubmitter     SharedChatRecordStore ◄ App Group   │
│   [仅 Darwin] URLSessionTransport  ItemProviderLoader    │
└───────────────────────────┬─────────────────────────────┘
                            │ HTTPS（Tailscale）
                   Tailscale Serve (:443)
                            │ http://127.0.0.1:62000
┌───────────────────────────┴─────────────────────────────┐
│ FastAPI deepfind/web_api.py                              │
│ ├─ require_auth：Bearer 或 deepfind_session Cookie       │
│ ├─ deepfind/web_session.py：签名、校验、同源检查（新增） │
│ ├─ /api/session、/api/chats…、/api/files、/api/rag/files │
│ └─ DeepFindWebService：ChatStore、工作线程、running 计数 │
│ Web（React，web/dist）：会话 Cookie、?chat=、轮询、iframe│
└─────────────────────────────────────────────────────────┘
```

边界原则：

- 服务端是唯一的状态来源（chat、消息、`running`）。iOS 只在 App Group 中保存“哪些 chat 由分享创建、是否已自动打开”。
- Web UI 是唯一的聊天界面。原生层不解析、不渲染消息内容。
- 所有不依赖 Apple 系统框架的逻辑集中在 `DeepFindKit`，以便在 Windows 上按 TDD 开发；只有系统框架胶水代码留在 Xcode target 中。

### A.2 iOS 模块划分与依赖规则

| 模块 | 位置 | 依赖 | Windows `swift test` | Mac 测试方式 |
| --- | --- | --- | --- | --- |
| 纯逻辑（校验、归一化、Prompt、SSE、导航策略、记录存储、API、提交状态机） | `ios/DeepFindKit/Sources/DeepFindKit/` | 仅 `Foundation` | 是 | `swift test` |
| `URLSessionTransport`、`ItemProviderLoader`、`FileCoordinatedAccess` | 同上，文件内 `#if canImport(Darwin)` | `Foundation`、`UniformTypeIdentifiers` | 否（被条件编译排除） | `swift test`（macOS） |
| Keychain、WKWebView、Cookie 写入、SwiftUI 视图、前台路由 | `ios/DeepFindIOS/` | `DeepFindKit`、`Security`、`WebKit`、`SwiftUI` | 否 | `DeepFindIOSTests`（模拟器） |
| Share Extension 入口与界面 | `ios/DeepFindShareExtension/` | `DeepFindKit`、`UIKit`、`SwiftUI` | 否 | `DeepFindIOSTests` + 真机 |

依赖规则（Code review 时检查）：

1. `DeepFindKit` 中非条件编译的代码不得 `import UIKit / WebKit / Security / SwiftUI`，也不得直接使用 `URLSession`、`URLRequest`、`URLError`（在 Windows/Linux 上它们位于 `FoundationNetworking`）。网络统一经过 `HTTPTransport` 协议与 `HTTPRequest` 值类型。
2. 字符长度与服务端一致：Python `str` 长度按 Unicode code point 计数，Swift 端一律使用 `unicodeScalars.count`，不用 `String.count`（grapheme 数会偏小）。
3. 时间、文件路径、传输层全部可注入，测试中不访问真实网络和真实 App Group。
4. Token 只出现在 `KeychainTokenStore`、`DeepFindAPI` 请求头和 `SessionCookieInstaller` 的请求头中。

### A.3 关键时序

首次配置（主 App）：

```text
SetupModel
  1. BaseURLValidator.validate(raw)            → URL 或错误；向用户展示 host 并确认
  2. GET  /api/health                          → requires_token
  3. GET  /api/chats（Bearer）                  → 验证 Token（requires_token=true 时）
  4. POST /api/session（Bearer）                → Set-Cookie: deepfind_session
  5. KeychainTokenStore.save(token)
  6. WKHTTPCookieStore.setCookie(deepfind_session)
  7. ConfigurationStore.save(baseURL) → 加载 origin
```

分享提交（扩展）：

```text
ItemProviderLoader → [ShareInput] → ShareNormalizer → ShareDraft → （用户编辑）→ PromptBuilder → content
ShareSubmitter.submit(content, ChatTitle.make(draft))
  GET  /api/chats                → tools 中 default_enabled 的名称（缺字段 → serverTooOld，不建 chat）
  POST /api/chats                → chat_id；记录 chatCreated
  POST /api/chats/{id}/messages/stream
       非 200 或非 SSE           → failed（记录 failed）
       传输错误/超时              → unknown（记录保持 chatCreated，界面提供“检查并重试”）
       200 + text/event-stream    → accepted（记录 accepted）
  观察 SSE 最多 3 秒：error → failed；done、超时或断开 → accepted
retry(chat_id)  ：GET chat；已有相同 user 消息 → accepted，不重发；否则发送一次
abandon(chat_id)：DELETE chat，删除记录
```

前台打开（主 App）：

```text
scenePhase == .active
  → SessionCookieInstaller.ensureValid()      # 无 Cookie 或 24 小时内过期时重新换取
  → SharedChatRecordStore.nextChatToOpen()    # 最新的 accepted 且未展示
  → 有：加载 ChatDeepLink.url → markShown(upTo:)
  → 无：保持当前页面；Web 自身监听 visibilitychange 刷新
```

### A.4 开发与测试环境

| 工作 | Windows 11（PC） | Mac + Xcode | iPhone |
| --- | --- | --- | --- |
| 服务端改动与 `unittest` | 是 | 可选 | - |
| Web 改动与 `vitest` | 是 | 可选 | Safari PWA 手动验证 |
| `DeepFindKit` 纯逻辑 TDD | 是（Swift for Windows） | 是 | - |
| Darwin 适配层（`URLSessionTransport`、`ItemProviderLoader`） | 否 | `swift test` | - |
| App / Extension target、Keychain、WKWebView | 否 | `xcodebuild test`（模拟器） | - |
| Tailscale、真实 App 分享、Cookie 持久化 | Tailscale Serve 运行在 PC 上 | - | 手动用例 M-* |

Windows 准备（来自 [swift.org Windows 安装说明](https://www.swift.org/install/windows/)）：

```powershell
winget install --id Microsoft.VisualStudio.2022.Community --exact --force --custom "--add Microsoft.VisualStudio.Component.Windows11SDK.22621 --add Microsoft.VisualStudio.Component.VC.Tools.x86.x64 --add Microsoft.VisualStudio.Component.VC.Tools.ARM64" --source winget
winget install --id Swift.Toolchain -e --source winget
```

VS Code 安装 Swift 扩展（`swiftlang.swift-vscode`）即可运行和调试 `DeepFindKit` 测试。

Mac 准备：Xcode 15 及以上（支持 `swift-tools-version:5.9`），以及 `brew install xcodegen`。

测试命令：

| 层 | 命令（仓库根目录） |
| --- | --- |
| 服务端（单文件） | `.venv\Scripts\python.exe -m unittest tests.test_web_session -v` |
| 服务端（全部） | `python -m unittest discover -s tests -v` |
| Web（单文件） | `cd web; npx vitest run src/api.test.ts` |
| Web（全部） | `cd web; npm test` |
| DeepFindKit | `cd ios/DeepFindKit; swift test` |
| iOS target（Mac） | `cd ios && xcodegen generate && xcodebuild test -project DeepFindIOS.xcodeproj -scheme DeepFindIOS -destination 'platform=iOS Simulator,name=<已安装的模拟器>'` |

## 附录 B：详细设计（TDD）

### B.0 TDD 约定

每个功能点按以下顺序进行，不允许先写实现：

1. **写测试**：按本附录的用例 ID 写测试，测试名或注释中带上 ID（例如 `test_s01_...`、`it("W-01 ...")`、Swift 测试注释 `// K-21`）。
2. **跑红灯**：只运行该测试文件，确认失败原因是“功能缺失”（404/405、缺少属性、找不到类型、断言不符），而不是导入错误或测试本身写错。
3. **最小实现**：只写让该测试通过的代码。
4. **跑绿灯**：先跑单个文件，再跑该层全部测试，确认没有回归。
5. **重构**：保持绿灯。
6. **提交**：测试与实现放在同一个提交中直接提交到 `main`，保证 `main` 始终是绿的。提交信息注明覆盖的用例 ID。

用例 ID 前缀：`S` 服务端、`W` Web、`K` DeepFindKit、`A` 主 App（Mac 模拟器）、`E` Share Extension（Mac 模拟器）、`M` 真机手动。

真实分享样本（M-11～M-14 采集）去除个人信息后加入 `ios/DeepFindKit/Tests/DeepFindKitTests/Fixtures/`，先写成失败的 `K` 回归用例，再修改 `ShareNormalizer`。

### B.1 服务端

#### B.1.1 启动脚本默认绑定

- `script/start-deepfind-cli.ps1` 第 11 行与 `script/start-deepfind-cli.sh` 第 17 行的默认值由 `0.0.0.0` 改为 `127.0.0.1`。
- 脚本没有自动化测试，按 M-01 手动验证：

```powershell
Get-NetTCPConnection -LocalPort 62000 -State Listen | Select-Object LocalAddress
```

期望只看到 `127.0.0.1`。

#### B.1.2 会话 Cookie 与鉴权（新文件 `deepfind/web_session.py`）

接口：

```python
SESSION_COOKIE = "deepfind_session"
SESSION_TTL_SECONDS = 2_592_000  # 30 天

def issue_session(token: str, now: float, ttl: int = SESSION_TTL_SECONDS) -> str: ...
def verify_session(value: str | None, token: str, now: float) -> bool: ...
def is_same_origin_request(request: Request) -> bool: ...
```

Cookie 值格式：`v1.<过期 Unix 秒>.<HMAC-SHA256 十六进制>`。

- 签名密钥为 `HMAC-SHA256(key=token, msg=b"deepfind-session-v1")`。更换 `DEEPFIND_WEB_TOKEN` 后旧 Cookie 自动失效；Cookie 中不含 Token 原文。
- 校验使用 `secrets.compare_digest`，并检查过期时间。

`require_auth` 改为基于 `Request`：

```text
未配置 Token                          → 放行（保持现状）
Authorization: Bearer 正确            → 放行（不做同源检查，供 Share Extension 使用）
deepfind_session 有效
  ├─ GET / HEAD / OPTIONS             → 放行
  └─ 其他方法：is_same_origin_request → 放行，否则 403
其他                                  → 401
```

`is_same_origin_request`（CSRF 检查）：

1. 有 `Sec-Fetch-Site` 头：仅 `same-origin` 通过。浏览器经 Vite 代理访问时，浏览器视角仍是同源，因此本地开发不受影响。
2. 没有 `Sec-Fetch-Site`：`Origin` 在 `DEEPFIND_TRUSTED_ORIGINS`（逗号分隔，可选）中，或 `Origin` 的 host:port 等于 `X-Forwarded-Host`（没有则用 `Host`）时通过。
3. 两者都没有：拒绝。

注意：`web/vite.config.ts` 的代理设置了 `changeOrigin: true`，后端看到的 `Host` 是 `127.0.0.1:62000`，所以不能只比较 `Origin` 与 `Host`。Tailscale Serve 是否原样转发 `Host` 在官方文档中没有明确说明，需要在 M-03 中确认；规则 1 不依赖它。

端点：

| 端点 | 行为 |
| --- | --- |
| `POST /api/session` | 只接受 Bearer。正确时返回 `204` 和 `Set-Cookie: deepfind_session=…; HttpOnly; Secure; SameSite=Strict; Path=/; Max-Age=2592000`；错误时返回 `401` 且不设置 Cookie；未配置 Token 时返回 `204` 且不设置 Cookie |
| `DELETE /api/session` | 总是返回 `204` 并清除 Cookie |

新增环境变量：

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `DEEPFIND_TRUSTED_ORIGINS` | 空 | 没有 `Sec-Fetch-Site` 时额外信任的 origin |
| `DEEPFIND_SESSION_COOKIE_SECURE` | `1` | 设为 `0` 仅用于明确的局域网 HTTP 场景。浏览器只对 `localhost` 豁免 `Secure` 要求，局域网 HTTP 访问时 `Secure` Cookie 不会被保存，Web 登录会失效 |

测试文件：`tests/test_web_session.py`（新增）。

| ID | 用例 | 期望 |
| --- | --- | --- |
| S-01 | 正确 Bearer 调用 `POST /api/session` | `204`；`Set-Cookie` 含 `HttpOnly`、`Secure`、`SameSite=strict`、`Path=/`；不含 Token |
| S-02 | 错误 Bearer | `401`，没有 `Set-Cookie` |
| S-03 | 登录后只带 Cookie 调用 `GET /api/chats` | `200` |
| S-04 | Cookie 加 `Sec-Fetch-Site: cross-site` 的 POST；Cookie 加 `same-origin`；Cookie 且没有 `Origin`/`Sec-Fetch-Site`；Cookie 加同 host 的 `Origin` | 依次为 `403`、`200`、`403`、`200` |
| S-05 | 更换 `DEEPFIND_WEB_TOKEN` 后使用旧 Cookie | `401` |
| S-06 | 未鉴权访问 `/api/files`、`/api/rag/files` | 均为 `401`（当前为 `200`/`403`） |
| S-07 | 过期或被篡改的 Cookie（单元测试 `verify_session`） | `False` |
| S-08 | `DELETE /api/session` 后访问 `/api/chats` | `401` |
| S-09 | 用 Bearer 调用非 GET 端点，不带 `Origin` | 不做同源检查，`200` |
| S-10 | 未配置 Token | 行为与现状一致（现有 `tests/test_web_api.py` 全部通过） |

测试要点：`TestClient` 必须使用 `base_url="https://testserver"`，否则客户端不会回传 `Secure` Cookie（已验证）。

示例（S-01、S-04～S-06；已在当前代码上验证为红灯）：

```python
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from deepfind.chat_store import ChatStore
from deepfind.web_api import build_app
from deepfind.web_service import DeepFindWebService
from tests.test_web_api import FakeApp

TOKEN = "test-token"
BEARER = {"Authorization": f"Bearer {TOKEN}"}


class WebSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        env = patch.dict(
            "os.environ",
            {"DEEPFIND_WEB_TOKEN": TOKEN, "DEEPFIND_TRUSTED_ORIGINS": ""},
            clear=False,
        )
        env.start()
        self.addCleanup(env.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        service = DeepFindWebService(
            store=ChatStore(Path(tmp.name)),
            app_factory=lambda progress: FakeApp(progress),
        )
        # Secure cookies are only replayed over https.
        self.client = TestClient(build_app(service), base_url="https://testserver")

    def login(self) -> None:
        self.assertEqual(self.client.post("/api/session", headers=BEARER).status_code, 204)

    def test_s01_post_session_sets_signed_httponly_cookie(self) -> None:
        response = self.client.post("/api/session", headers=BEARER)
        self.assertEqual(response.status_code, 204)
        set_cookie = response.headers["set-cookie"].lower()
        for attr in ("deepfind_session=", "httponly", "secure", "samesite=strict", "path=/"):
            self.assertIn(attr, set_cookie)
        self.assertNotIn(TOKEN, response.headers["set-cookie"])

    def test_s04_cookie_post_requires_same_origin(self) -> None:
        self.login()
        cross = self.client.post(
            "/api/chats",
            json={},
            headers={"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(cross.status_code, 403)
        same = self.client.post("/api/chats", json={}, headers={"Sec-Fetch-Site": "same-origin"})
        self.assertEqual(same.status_code, 200)

    def test_s05_rotating_token_invalidates_session(self) -> None:
        self.login()
        with patch.dict("os.environ", {"DEEPFIND_WEB_TOKEN": "rotated"}):
            self.assertEqual(self.client.get("/api/chats").status_code, 401)

    def test_s06_file_endpoints_require_auth(self) -> None:
        self.assertEqual(self.client.get("/api/files", params={"path": "README.md"}).status_code, 401)
        self.assertEqual(self.client.get("/api/rag/files", params={"citation": "x"}).status_code, 401)
```

#### B.1.3 文件端点与 HTML 产物隔离

- `get_file`、`get_rag_file` 增加 `Depends(require_auth)`。
- `get_file` 在目标后缀为 `.html`/`.htm` 时返回头 `Content-Security-Policy: sandbox allow-scripts`。
- `gen_slides` 生成的 HTML 注入一段监听脚本：只处理来自 `window.parent`、`type === "deepfind:slides-nav"`、`key` 为 `ArrowLeft`/`ArrowRight` 的消息，并在文档上派发对应的 `keydown`。
- 当前幻灯片 HTML 不引用 `/api/files` 子资源（`deepfind/gen_slides.py` 中没有 `src=` 或 `<link>`）。若将来引用，这些请求在 opaque origin 中不会携带 `SameSite=Strict` Cookie，会得到 `401`，需要改为内联资源。

| ID | 用例 | 期望 |
| --- | --- | --- |
| S-11 | 登录后获取 `.html` 文件（测试中把 `deepfind.web_api.repo_root` patch 到临时目录） | `200`，带 `Content-Security-Policy: sandbox allow-scripts` |
| S-12 | 登录后获取 `.png` 文件 | 没有该 CSP 头 |
| S-13 | `gen_slides` 输出（`tests/test_gen_slides.py`） | 包含 `deepfind:slides-nav` 监听，并校验 `event.source === window.parent` |

#### B.1.4 `running` 字段

- `DeepFindWebService` 增加 `_running: dict[str, int]` 与 `threading.Lock`，用计数支持同一 chat 的并发请求。
- `stream_message` 在 `Thread(...).start()` 之前加一，在 `run_turn` 的 `finally` 中减一（为 0 时删除 key）。斜杠命令分支不计数。
- 新增 `is_running(chat_id) -> bool`；`ChatDetailResponse` 增加 `running: bool = False`；`GET /api/chats/{chat_id}` 填充该字段。

| ID | 用例 | 期望 |
| --- | --- | --- |
| S-14 | `FakeApp` 在 `threading.Event` 上阻塞，调用 `stream_message` 后立即检查 | `is_running` 为 `True`；放行并消费完事件后为 `False` |
| S-15 | 工作线程抛出异常 | 结束后 `is_running` 为 `False` |
| S-16 | 斜杠命令 `/list-tool` | 始终不为 `True` |
| S-17 | 同一 chat 两个并发请求，其中一个先完成 | 仍为 `True`；两个都完成后为 `False` |
| S-18 | API 层：patch `service.is_running` 返回 `True` | 响应 JSON 中 `running == true`；ChatStore 文件中没有 `running` |

S-14 示例（已验证为红灯：`AttributeError: 'DeepFindWebService' object has no attribute 'is_running'`）：

```python
    def test_s14_running_true_while_worker_active(self) -> None:
        gate = threading.Event()

        class BlockingApp(FakeApp):
            def _run_turn_detailed(self, **kwargs):
                gate.wait(5)
                return super()._run_turn_detailed(**kwargs)

        with tempfile.TemporaryDirectory() as temp_dir:
            service = DeepFindWebService(
                store=ChatStore(Path(temp_dir)),
                app_factory=lambda progress: BlockingApp(progress),
            )
            chat_id = service.create_chat().id
            events = service.stream_message(chat_id, "hello", "fast", selected_tools=["web_search"])
            self.assertTrue(service.is_running(chat_id))
            gate.set()
            list(events)
            self.assertFalse(service.is_running(chat_id))
```

#### B.1.5 `ToolOption.default_enabled`

- `ToolOption` 增加 `default_enabled: bool = True`。
- 规则从 `web/src/App.tsx` 的 `defaultSelectedTools` 下沉到 `deepfind/web_service.py`：`gen_img`、`gen_slides`、`zhihu_search`、`x_search` 以及 `xhs_*`、`boss_*` 为 `False`，其余为 `True`。

| ID | 用例 | 期望 |
| --- | --- | --- |
| S-19 | `DeepFindWebService().tool_options()` | `web_search` 为 `True`；上述工具均为 `False` |
| S-20 | `GET /api/chats` 的 `tools` | 每一项都有 `default_enabled` |

### B.2 Web UI

改动集中在 `web/src/api.ts`、`web/src/App.tsx`，新增 `web/src/api.test.ts`。`web/src/App.test.tsx` 中依赖 Local Storage Token 的用例（“requires authentication on first open when the server has a token”“returns to authentication when the saved token is rejected”）需要同步改写。

`api.ts` 新接口：

```ts
export async function createSession(token: string): Promise<void>;     // POST /api/session，401 时抛出 HttpError
export async function deleteSession(): Promise<void>;                  // DELETE /api/session
export async function migrateLegacyToken(): Promise<"none" | "migrated" | "rejected" | "deferred">;
export function parseChatDeepLink(search: string): string | null;      // ^chat_[a-zA-Z0-9_-]{1,64}$
export async function getChatDetail(chatId: string): Promise<{ chat: WebChatDetail; running: boolean }>;
export function nextPollDelayMs(attempt: number): number;              // 3000、6000、12000、24000、30000…
```

- 删除 `authHeaders()`、`getAuthToken()`、`setAuthToken()`。`fetch` 默认 `credentials: "same-origin"`，不需要额外设置。
- `migrateLegacyToken`：换取成功或返回 `401` 时删除 `deepfind_auth_token`；网络错误时保留，下次启动重试（`deferred`）。
- 轮询：`running=true` 时按 `nextPollDelayMs` 调度；`document.visibilityState === "hidden"` 时暂停；`visibilitychange` 或 `focus` 时立即刷新并重置退避。
- 中断提示：`running=false` 且最后一条为 user 消息时，显示“查询已中断（服务可能已重启）”和“重新发送”。重新发送会追加一条新的 user 消息（服务端不支持替换）。
- 幻灯片 iframe：`sandbox="allow-scripts"`；滚轮翻页改为 `iframe.contentWindow?.postMessage({ type: "deepfind:slides-nav", key }, "*")`。opaque origin 无法指定具体的 `targetOrigin`，因此由接收端校验 `event.source`。

| ID | 用例 | 期望 |
| --- | --- | --- |
| W-01 | `createSession("tkn")` | `POST /api/session` 带 `Authorization: Bearer tkn`；Local Storage 为空 |
| W-02 | 存在旧 `deepfind_auth_token`，换取成功 | 返回 `migrated`，key 被删除 |
| W-03 | 旧 Token 换取时返回 `401` / 网络错误 | `rejected` 并删除 / `deferred` 并保留 |
| W-04 | 任意 API 调用（即使 Local Storage 中仍有旧 Token） | 请求不带 `Authorization` |
| W-05 | `parseChatDeepLink` | 合法 ID 返回 ID；`../x`、空串、超长 ID 返回 `null` |
| W-06 | App 以 `?chat=<id>` 启动 | 直接请求 `GET /api/chats/<id>` 并显示该 chat；之后 URL 中没有 `chat` 参数（`history.replaceState`） |
| W-07 | `?chat=<id>` 返回 `404` | 显示错误并回到聊天列表 |
| W-08 | `running=true`（`vi.useFakeTimers`） | 3 秒后再次请求；之后间隔依次加倍，上限 30 秒 |
| W-09 | 页面隐藏 | 不发起轮询；恢复可见时立即刷新 |
| W-10 | 轮询拿到 assistant 消息 | 停止轮询并渲染结果 |
| W-11 | `running=false` 且最后一条为 user 消息 | 显示中断提示与重新发送按钮 |
| W-12 | 幻灯片 iframe | `sandbox` 属性恰好为 `allow-scripts` |
| W-13 | 在幻灯片上滚动 | 调用 `contentWindow.postMessage`，不访问 `contentDocument` |
| W-14 | 登录表单提交 Token | 调用 `createSession`；Local Storage 中没有 Token |
| W-15 | 默认工具 | 来自服务端 `default_enabled`；现有 “does not select image or social/job tools by default” 用例继续通过 |

示例（W-01、W-02、W-04、W-05；已在当前代码上验证为红灯）：

```ts
import { afterEach, describe, expect, it, vi } from "vitest";
import * as api from "./api";

afterEach(() => {
  vi.restoreAllMocks();
  localStorage.clear();
});

describe("session auth", () => {
  it("W-01 exchanges the token for a cookie without persisting it", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(null, { status: 204 }));
    await api.createSession("tkn");
    expect(fetchMock).toHaveBeenCalledWith("/api/session", expect.objectContaining({
      method: "POST",
      headers: expect.objectContaining({ Authorization: "Bearer tkn" }),
    }));
    expect(localStorage.length).toBe(0);
  });

  it("W-02 migrates a legacy localStorage token and deletes it", async () => {
    localStorage.setItem("deepfind_auth_token", "old");
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response(null, { status: 204 }));
    await expect(api.migrateLegacyToken()).resolves.toBe("migrated");
    expect(localStorage.getItem("deepfind_auth_token")).toBeNull();
  });

  it("W-04 does not attach Authorization headers to API calls", async () => {
    localStorage.setItem("deepfind_auth_token", "old");
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ chat: { id: "chat_1", messages: [] }, running: false }), { status: 200 }),
    );
    await api.getChat("chat_1");
    const init = fetchMock.mock.calls[0][1] ?? {};
    expect(new Headers(init.headers).has("Authorization")).toBe(false);
  });
});

describe("deep link", () => {
  it("W-05 accepts only valid chat ids", () => {
    expect(api.parseChatDeepLink("?chat=chat_abc-1")).toBe("chat_abc-1");
    expect(api.parseChatDeepLink("?chat=../x")).toBeNull();
    expect(api.parseChatDeepLink("")).toBeNull();
  });
});
```

### B.3 DeepFindKit（Windows + Mac）

`ios/DeepFindKit/Package.swift`：

```swift
// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "DeepFindKit",
    platforms: [.iOS(.v16), .macOS(.v13)],
    products: [.library(name: "DeepFindKit", targets: ["DeepFindKit"])],
    targets: [
        .target(name: "DeepFindKit"),
        .testTarget(name: "DeepFindKitTests", dependencies: ["DeepFindKit"]),
    ]
)
```

公开接口（签名摘要，省略 `public`）：

```swift
// BaseURLValidator.swift
enum BaseURLError: Error { case invalid, notHTTPS, hasCredentials, hasPath, hasQueryOrFragment, notTailnetHost }
enum BaseURLValidator { static func validate(_ raw: String, allowCustomDomain: Bool = false) throws -> URL }

// ShareNormalizer.swift
enum ShareInput { case url(URL), text(String), title(String), file(String /* UTType 标识符 */) }
struct ShareDraft { var title: String?; var urls: [URL]; var selectedURL: URL?; var sourceText: String? }
enum ShareError: Error { case empty, unsupportedFile }
enum ShareNormalizer {
    static let sourceTextLimit = 4000
    static let truncationMarker = "（已截断）"
    static func normalize(_ inputs: [ShareInput]) throws -> ShareDraft
}

// PromptBuilder.swift
enum PromptError: Error { case emptyInstruction, startsWithSlash, tooLong }
enum PromptBuilder {
    static let defaultInstruction = "请解析并总结这个视频，重点说明核心观点。"
    static let maxContentScalars = 20_000
    static func build(instruction: String, draft: ShareDraft) throws -> String
}
enum ChatTitle { static func make(_ draft: ShareDraft) -> String }

// SSEParser.swift
struct SSEEvent { let type: String; let data: String; var errorMessage: String? { get } }
struct SSEParser { mutating func consume(line: String) -> SSEEvent? }

// NavigationPolicy.swift
enum NavigationDecision { case allow, download, openExternal, cancel }
struct NavigationPolicy {
    init(origin: URL, token: String?)
    func decide(_ url: URL, isMainFrame: Bool) -> NavigationDecision
}
enum ChatDeepLink {
    static func isValidChatID(_ id: String) -> Bool
    static func url(base: URL, chatID: String) -> URL?
}

// SharedChatRecordStore.swift
final class SharedChatRecordStore {
    init(fileURL: URL, maxRecords: Int = 20)
    func load() -> [SharedChatRecord]
    func record(chatID: String, state: SubmissionState, at: Date) throws   // 已存在时只更新 state
    func remove(chatID: String) throws
    func nextChatToOpen() -> SharedChatRecord?
    func markShown(upTo: SharedChatRecord, at: Date) throws
}

// DeepFindAPI.swift
struct HTTPRequest { var method: String; var url: URL; var headers: [String: String]; var body: Data? }
struct HTTPResponseHead { let status: Int; let headers: [String: String] /* key 为小写 */ }
protocol HTTPTransport: Sendable {
    func send(_ request: HTTPRequest) async throws -> (HTTPResponseHead, Data)
    func openStream(_ request: HTTPRequest) async throws -> (HTTPResponseHead, AsyncThrowingStream<String, Error>)
}
enum APIError: Error { case unauthorized, http(status: Int, detail: String), notEventStream(contentType: String), serverTooOld, decoding }
struct DeepFindAPI {
    init(baseURL: URL, token: String, transport: HTTPTransport)
    func defaultEnabledTools() async throws -> [String]
    func createChat(title: String) async throws -> String
    func chat(_ chatID: String) async throws -> ChatSnapshot          // messages + running
    func deleteChat(_ chatID: String) async throws
    func sendMessage(chatID: String, content: String, selectedTools: [String]) async throws -> AsyncThrowingStream<SSEEvent, Error>
}

// ShareSubmitter.swift
enum SubmissionOutcome { case accepted(chatID: String), failed(chatID: String?, message: String), unknown(chatID: String) }
final class ShareSubmitter {
    init(api: DeepFindAPI, store: SharedChatRecordStore,
         now: @escaping () -> Date = Date.init, statusWindowNanoseconds: UInt64 = 3_000_000_000)
    func submit(content: String, chatTitle: String) async -> SubmissionOutcome
    func retry(chatID: String, content: String) async -> SubmissionOutcome
    func abandon(chatID: String) async throws
}
```

关键规则：

- **标题**：只取 `ShareInput.title`（来自 `NSExtensionItem.attributedTitle`），不从自由文本中猜测（对应 8.3 “不猜测”）。URL 之外的文本全部进入 `sourceText`；与标题相同的文本不重复。
- **URL 提取**：正则 `https?://[^\s<>"'，。！？；：、（）【】《》「」『』]+`；去掉末尾的 `. , ; : ! ? ' "`；`)` 仅在括号不配对时去掉；保留完整 query；按 `absoluteString` 去重并保持顺序。
- **文件**：只有文件或非 http(s) URL 时抛出 `unsupportedFile`；同时有 URL 或文本时忽略文件。
- **截断与上限**：按 `unicodeScalars` 计数。
- **会话标题**：`ChatTitle` 根据 host 映射为 `YouTube`、`Bilibili`、`小红书`，否则使用 host；细节取标题或 `sourceText` 第一行（最多 30 个 scalar）。
- **请求体**：`{"content", "mode": "fast", "research_mode": "research", "selected_tools"}`，不含 `model_target`。
- **服务端版本**：`tools` 中缺少 `default_enabled` 时报 `serverTooOld`，不创建 chat，客户端也不维护工具列表。
- **重试判定**：`GET /api/chats/{id}` 中存在 `role == "user"` 且 `content` 等于去除首尾空白后的 prompt（与服务端 `content.strip()` 一致）时，视为已受理。
- **App Group 并发**：`SharedChatRecordStore` 每次写入都以 `.atomic` 替换单个 JSON 文件；Darwin 下由 `FileCoordinatedAccess` 用 `NSFileCoordinator` 包装 `record`、`markShown`、`remove` 的读-改-写过程。

| ID | 测试（`Tests/DeepFindKitTests/`） | 期望 |
| --- | --- | --- |
| K-01 | `BaseURLValidatorTests.testAcceptsTailnetOriginAndNormalizes` | `"  https://Mac-Mini.Tail1234.ts.net/ "` → `https://mac-mini.tail1234.ts.net` |
| K-02 | `…testKeepsExplicitPort` | 保留 `:8443` |
| K-03 | `…testRejectsUnsafeOrNonTailnetURLs` | 非 URL、`http`、带凭据、带 path、带 query/fragment、非 `.ts.net`、`ts.net`、`mac.ts.net.evil.com` 分别得到对应错误 |
| K-04 | `…testCustomDomainRequiresExplicitOptIn` | 默认拒绝；`allowCustomDomain: true` 时通过 |
| K-05 | `ShareNormalizerTests.testSafariURLOnly` | 只有 URL，没有标题和原文 |
| K-06 | `…testProviderURLAndSameURLInTextAreDeduplicated` | YouTube URL 不重复 |
| K-07 | `…testExplicitTitleIsUsedAndNotRepeatedAsSourceText` | 标题来自 `.title`，不重复进入原文 |
| K-08 | `…testTextOnlyShareExtractsURLAndKeepsRemainingText` | Bilibili 文本拆分为 URL 与原文，不猜标题 |
| K-09 | `…testKeepsFullQueryAndStopsAtCJKPunctuation` | 小红书 query 完整，在 `，` 处截止 |
| K-10 | `…testTrimsTrailingPunctuationButKeepsBalancedParentheses` | `a).` → `a`；`Foo_(bar)` 保留 |
| K-11 | `…testPlainTextWithoutURL` | 纯文本可以提交 |
| K-12 | `…testEmptyAndFileOnlySharesAreRejected` | `empty` / `unsupportedFile` |
| K-13 | `…testLongSourceTextIsTruncatedByUnicodeScalars` | 3000 个由 5 个 scalar 组成的 emoji → 4000 个 scalar 加截断标记 |
| K-14 | `PromptBuilderTests.testGoldenPromptMatchesDesignExample` | 与 8.4 示例逐字一致 |
| K-15 | `…testOmitsEmptySections` | 空字段整段省略 |
| K-16 | `…testRejectsEmptyAndSlashInstructions` | 空要求、`  /list-tool` 被拒绝 |
| K-17 | `…testRejectsContentOverServerLimit` | 超过 20000 个 scalar 时被拒绝 |
| K-18 | `…testChatTitleUsesKnownSourceLabels` | `Bilibili：示例标题`、`YouTube`、`小红书：第一行`、host、`分享` |
| K-19 | `SSEParserTests`（3 个） | 解析服务端 `error` 格式、多行 data、CRLF、注释，以及默认类型 `message` |
| K-20 | `NavigationPolicyTests`（6 个） | 同源允许；主框架访问 `/api/files`、`/api/rag/files` 时下载，子框架允许；外部链接在主框架中交给系统浏览器，在子框架中取消；未知 scheme 取消，`about:blank` 允许；URL 中含 Token（包括百分号编码）时取消；`ChatDeepLink` 校验 |
| K-21 | `ShareSubmitterTests.testAcceptedOn200EventStreamWithoutRunStarted` | 请求顺序为 `GET /api/chats` → `POST /api/chats` → `POST …/stream`；带 Bearer 与 `Accept`；`selected_tools == ["web_search"]`；没有 `model_target`；记录为 `accepted` |
| K-22 | `…testEndlessStreamIsStillAcceptedAfterStatusWindow` | 观察窗口到期后仍为 `accepted` |
| K-23 | `…testSSEErrorMarksFailed` | `failed`，消息来自 `data.message` |
| K-24 | `…testHTTPErrorsAreFailedWithDetail` | `400 {"detail": …}` → `failed` 并展示 detail |
| K-25 | `…testNonEventStream200IsNotAccepted` | `failed` |
| K-26 | `…testTransportErrorLeavesStateUnknown` | `unknown`，记录保持 `chatCreated` |
| K-27 | `…testServerWithoutDefaultEnabledIsRejectedBeforeCreatingChat` | 只请求了 `GET /api/chats` |
| K-28 | `…testRetryDoesNotResendWhenUserMessageAlreadyStored` | 不再 POST stream |
| K-29 | `…testRetryResendsWhenUserMessageMissing` | 恰好 POST 一次 |
| K-30 | `…testAbandonDeletesChatAndRecord` | 发送 `DELETE` 并删除记录 |
| K-31 | `SharedChatRecordStoreTests`（5 个） | 更新状态时保留 `createdAt`；最多 20 条并倒序；只打开最新的 accepted 且未展示的记录，同时标记更早的记录；删除；损坏的文件视为空 |
| K-32 | `URLSessionTransportTests`（macOS，`URLProtocol` 桩） | 头部大小写不敏感；流按行输出；使用 `ephemeral` 配置；`httpShouldSetCookies == false` |
| K-33 | `ItemProviderLoaderTests`（macOS） | `NSItemProvider(object: NSURL)` → `.url`；纯文本 → `.text`；`attributedTitle` → `.title`；`public.jpeg` → `.file` |

测试替身：`FakeTransport` 是实现 `HTTPTransport` 的 `actor`，按 `"METHOD /path"` 排队返回响应并记录所有请求。不要在测试中使用 `URLError`（Windows/Linux 上需要 `FoundationNetworking`），改用测试内定义的错误类型。示例（K-14、K-21）：

```swift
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

func testAcceptedOn200EventStreamWithoutRunStarted() async throws {
    await transport.on("POST", "/api/chats/chat_1/messages/stream",
                       .init(headers: Self.sse, lines: ["event: answer_final", "data: {}", "", "event: done", "data: {}", ""]))

    let outcome = await submitter.submit(content: "总结 https://example.com", chatTitle: "example.com")

    XCTAssertEqual(outcome, .accepted(chatID: "chat_1"))
    XCTAssertEqual(store.load().first?.state, .accepted)
    let requests = await transport.requests
    XCTAssertEqual(requests.map { "\($0.method) \($0.url.path)" },
                   ["GET /api/chats", "POST /api/chats", "POST /api/chats/chat_1/messages/stream"])
    let body = try XCTUnwrap(JSONSerialization.jsonObject(with: requests[2].body ?? Data()) as? [String: Any])
    XCTAssertEqual(body["selected_tools"] as? [String], ["web_search"])
    XCTAssertNil(body["model_target"])
}
```

### B.4 主 App（Mac）

| 组件 | 职责 | 依赖 |
| --- | --- | --- |
| `AppEnvironment` | 从 Info.plist 读取 `DFAppGroup`、`DFKeychainAccessGroup`；构造 App Group 中 `shares.json` 的路径 | `Bundle`、`FileManager.containerURL(forSecurityApplicationGroupIdentifier:)` |
| `KeychainTokenStore` | `kSecClassGenericPassword`，service 为 `deepfind`，account 为 `web-token`，设置 `kSecAttrAccessGroup` 与 `kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly` | `Security` |
| `ConfigurationStore` | 在 App Group `UserDefaults` 中保存 `baseURL` 与已确认的 host | `BaseURLValidator` |
| `SetupModel` / `SetupView` | 执行 7.1 流程；按第 11 节把错误映射为提示文案 | `DeepFindAPI`、`KeychainTokenStore`、`SessionCookieInstaller` |
| `SessionCookieInstaller` | `POST /api/session`，用 `HTTPCookie.cookies(withResponseHeaderFields:for:)` 取出 `deepfind_session` 并写入 `WKWebsiteDataStore.default().httpCookieStore`；`ensureValid()` 在 Cookie 缺失或 24 小时内过期时重新换取；`clear()` 调用 `DELETE /api/session` 并清除该 origin 的网站数据 | `WebKit`、`URLSessionTransport` |
| `WebContainer` | 用 `UIViewRepresentable` 包装 `WKWebView`；`decidePolicyFor` 委托给 `NavigationPolicy`；`.download` 走 `WKDownload`；`.openExternal` 调用 `UIApplication.shared.open` | `WebKit`、`DeepFindKit` |
| `ForegroundRouter` | 监听 `scenePhase == .active`，执行 A.3 的前台流程 | `SharedChatRecordStore`、`ChatDeepLink` |

7.3 第 4 步的实现方式：原生层无法观察网页内 `fetch` 返回的 `401`。为了不引入 JavaScript bridge，App 在启动和每次回到前台时调用 `ensureValid()`。如果 Cookie 仍被拒绝（例如服务端已更换 Token），Web 会显示登录表单，用户可以在原生“设置”中更新 Token。

| ID | 测试（`DeepFindIOSTests`，模拟器） | 期望 |
| --- | --- | --- |
| A-01 | `KeychainTokenStore` 保存、读取、删除 | 往返一致；属性为 `AfterFirstUnlockThisDeviceOnly` 且带 access group |
| A-02 | `SessionCookieInstaller` 使用桩传输返回 `Set-Cookie` | `WKHTTPCookieStore` 中出现 `deepfind_session`，`isHTTPOnly`、`isSecure` 为真 |
| A-03 | `ensureValid()`：Cookie 剩余 12 小时 / 20 天 | 重新换取 / 不发请求 |
| A-04 | `SetupModel`：`requires_token=false` | 跳过 Token 验证 |
| A-05 | `SetupModel`：`401` | 提示 Token 无效，不保存配置 |
| A-06 | `SetupModel`：网络错误 | 提示检查 Tailscale，保留已有配置 |
| A-07 | `ForegroundRouter`：存在新的 accepted 记录 | 加载 `/?chat=<id>` 并调用 `markShown` |
| A-08 | `ForegroundRouter`：没有记录 | 不重新加载页面 |
| A-09 | `WebContainer` 的导航委托 | 将 `NavigationPolicy` 的每种结果映射为允许、下载、打开外部或取消 |

### B.5 Share Extension（Mac）

- `Info.plist` 的 `NSExtensionActivationRule` 只声明 `NSExtensionActivationSupportsWebURLWithMaxCount = 1` 和 `NSExtensionActivationSupportsText = YES`，不声明图片或视频。
- `ItemProviderLoader`（位于 `DeepFindKit`，`#if canImport(UniformTypeIdentifiers)`）遍历所有 `NSExtensionItem.attachments`，按 `UTType.url` → `UTType.plainText` → `UTType.text` 的顺序加载为 `[ShareInput]`，并把 `attributedTitle` 读取为 `.title`。
- `ShareViewController` 用 `UIHostingController` 承载 SwiftUI 界面：预览、可编辑的要求、多 URL 选择、提交、结果页（8.6）、“检查并重试”（`unknown` 时）、“放弃”（调用 `abandon`）。
- 未配置 Base URL 或 Token 时显示“请先打开 DeepFind App 完成配置”，不发送请求。
- DEBUG 构建的结果页提供“导出原始分享”，显示 `[ShareInput]` 的 JSON，用于采集样本（不含 Token）。

| ID | 测试 | 期望 |
| --- | --- | --- |
| E-01 | 未配置时加载扩展视图模型 | 显示引导，不发请求 |
| E-02 | 视图模型：用户把要求改成 `/x` | 提交按钮禁用并提示 |
| E-03 | 视图模型：结果为 `unknown` | 显示“检查并重试”，点击后调用 `retry` 而不是 `submit` |
| E-04 | 视图模型：多个 URL | 默认选中第一个；切换后 prompt 中的链接随之改变 |

### B.6 Xcode 工程（XcodeGen）

Windows 上无法生成或编辑 `.xcodeproj`，因此用 `ios/project.yml` 描述工程，在 Mac 上执行 `xcodegen generate` 生成。`ios/*.xcodeproj` 不提交。

```yaml
name: DeepFindIOS
options:
  deploymentTarget:
    iOS: "16.0"
configFiles:
  Debug: Config/Local.xcconfig
  Release: Config/Local.xcconfig
packages:
  DeepFindKit:
    path: DeepFindKit
targets:
  DeepFindIOS:
    type: application
    platform: iOS
    sources: [DeepFindIOS]
    dependencies:
      - package: DeepFindKit
      - target: DeepFindShareExtension
    entitlements:
      path: DeepFindIOS/DeepFindIOS.entitlements
      properties:
        com.apple.security.application-groups: [$(DF_APP_GROUP)]
        keychain-access-groups: [$(AppIdentifierPrefix)$(DF_KEYCHAIN_GROUP)]
    settings:
      base:
        PRODUCT_BUNDLE_IDENTIFIER: $(DF_BUNDLE_ID)
  DeepFindShareExtension:
    type: app-extension
    platform: iOS
    sources: [DeepFindShareExtension]
    dependencies:
      - package: DeepFindKit
    entitlements:
      path: DeepFindShareExtension/DeepFindShareExtension.entitlements
      properties:
        com.apple.security.application-groups: [$(DF_APP_GROUP)]
        keychain-access-groups: [$(AppIdentifierPrefix)$(DF_KEYCHAIN_GROUP)]
    settings:
      base:
        PRODUCT_BUNDLE_IDENTIFIER: $(DF_BUNDLE_ID).share
  DeepFindIOSTests:
    type: bundle.unit-test
    platform: iOS
    sources: [DeepFindIOSTests]
    dependencies:
      - target: DeepFindIOS
```

- 提交 `ios/Config/Local.example.xcconfig`，其中包含 `DEVELOPMENT_TEAM`、`DF_BUNDLE_ID`、`DF_APP_GROUP`、`DF_KEYCHAIN_GROUP` 占位；开发者复制为 `ios/Config/Local.xcconfig` 后填写，该文件不提交。
- `.gitignore` 增加 `ios/*.xcodeproj/`、`ios/Config/Local.xcconfig`、`ios/DeepFindKit/.build/`。
- 两个 target 的 Info.plist 写入 `DFAppGroup = $(DF_APP_GROUP)` 和 `DFKeychainAccessGroup = $(AppIdentifierPrefix)$(DF_KEYCHAIN_GROUP)`。

### B.7 真机手动测试（iPhone + Tailscale）

| ID | 场景 | 期望 |
| --- | --- | --- |
| M-01 | PC 上启动服务后检查监听地址（B.1.1） | 只监听 `127.0.0.1:62000` |
| M-02 | 从局域网另一台设备访问 `http://<PC 局域网 IP>:62000` | 连接失败 |
| M-03 | 执行 `tailscale serve --bg 62000` 后，用 iPhone Safari 访问 `https://<machine>.<tailnet>.ts.net/` 并登录；记录后端收到的 `Host`、`X-Forwarded-Host`、`Sec-Fetch-Site` | 登录成功；把观察结果补充到 B.1.2 |
| M-04 | `tailscale funnel status` | 未开启 |
| M-05 | iPhone 断开 Tailscale 后打开 App | 显示网络提示，配置不丢失 |
| M-06 | App 完成首次配置后杀进程重启 | 直接进入 Web UI，无需重新登录 |
| M-07 | 用 Safari Web Inspector 检查 WKWebView：执行 `document.cookie`，查看 Local Storage | 看不到 `deepfind_session` 和 Token |
| M-08 | 点击外部引用链接；下载 `/api/files`；在幻灯片上翻页 | 在系统浏览器中打开；下载成功；滚轮与按键翻页正常 |
| M-09 | 服务端更换 `DEEPFIND_WEB_TOKEN` 后 App 回到前台 | 出现登录提示；在设置中更新 Token 后恢复 |
| M-10 | 从 Safari 分享网页 | 提交成功；App 回到前台后打开该 chat |
| M-11 | 从 YouTube App 分享 | URL 不重复 |
| M-12 | 从 Bilibili App 分享 | URL 与文案正确拆分 |
| M-13 | 从小红书 App 分享 | 短链接与 query 完整 |
| M-14 | 从备忘录分享纯文本；从相册分享图片 | 纯文本可以提交；分享图片时面板中不出现 DeepFind |
| M-15 | 受理后立即关闭扩展，几分钟后打开 App | 结果已写入 chat |
| M-16 | 查询执行中重启服务端 | Web 显示“查询已中断” |
| M-17 | 开启飞行模式后提交，恢复网络后点击“检查并重试” | 不产生重复的 user 消息 |

M-11～M-14 采集的原始样本按 B.0 加入 Fixtures，并先写成失败的 K 回归用例。

### B.8 开发顺序与里程碑

| 里程碑 | 环境 | 内容（先写测试） | 完成标准 |
| --- | --- | --- | --- |
| P0 | Win11 | B.1.1 启动脚本；S-01～S-10（会话与鉴权） | 服务端测试全绿；M-01、M-02 通过 |
| P1 | Win11 | S-11～S-20（文件端点、CSP、`running`、`default_enabled`） | 服务端测试全绿 |
| P2 | Win11 | W-01～W-15（会话 Cookie、迁移、deep link、轮询、iframe） | `npm test` 全绿；用 iPhone Safari 通过 M-03、M-04 |
| P3 | Win11 | K-01～K-31（`DeepFindKit` 纯逻辑） | Windows 上 `swift test` 全绿 |
| P4 | Mac | `project.yml`、K-32、K-33、A-01～A-09、E-01～E-04 | Mac 上 `swift test` 与 `xcodebuild test` 全绿 |
| P5 | iPhone | M-05～M-17；采集样本并补充 K 回归用例 | 满足第 16 节全部验收标准 |

### B.9 验证记录与待确认事项

编写本附录时已完成以下验证：

- **服务端红灯**：S-01～S-06、S-14、S-19 的测试代码在当前代码上运行，全部因功能缺失而失败（`POST /api/session` 返回 `405`；`/api/files` 未鉴权时返回 `200`；缺少 `is_running` 和 `default_enabled`），没有导入或语法错误。
- **服务端设计可行性**：用独立的 FastAPI 原型实现 B.1.2 的签名格式、`require_auth` 判定顺序和同源规则，S-01～S-05、S-07、S-08 对应的 8 个用例全部通过；同时确认普通 `http://testserver` 的 `TestClient` 不会回传 `Secure` Cookie。
- **Web 红灯**：W-01、W-02、W-04、W-05 在当前代码上失败（缺少导出函数；W-04 证实当前请求仍携带 `Authorization`）。
- **DeepFindKit**：按 B.3 的接口先写测试，在官方 `swift:6.0` Linux 镜像（与 Windows 使用相同的 swift-corelibs-foundation）中确认编译失败（红灯），再编写实现；K-01～K-31 对应的 42 个 XCTest 全部通过，没有编译警告。
- 上述原型和临时测试均未提交到仓库。

尚未验证、需要在对应里程碑中确认：

| 事项 | 确认时机 |
| --- | --- |
| Windows 上的 Swift 工具链能运行 `swift test`（目前只在 Linux 镜像中验证） | P3 开始时 |
| Tailscale Serve 转发给后端的 `Host`/`X-Forwarded-Host`，以及 Safari/WKWebView 发送的 `Sec-Fetch-Site` | M-03 |
| `setCookie` 后 WKWebView 的请求会携带该 Cookie（`HttpOnly`、`Secure`、`Max-Age` 的解析已由 A-02 在 iOS 模拟器中确认） | M-06 |
| 沙箱 iframe（没有 `allow-same-origin`）加载 `/api/files` 时，iframe 自身的导航请求携带 `SameSite=Strict` Cookie | M-08 |

## 附录 C：Mac 待办（TODO）

PC 上已完成并提交：P0～P3。Mac（Xcode 27.2）上已完成 P4：`DeepFindKit` 69 个测试全绿（含 K-32、K-33）；XcodeGen 工程可生成，模拟器上 `DeepFindIOSTests` 14 个测试全绿，构建无警告；免费 Personal Team 可以为 App Group 与共享 Keychain 签名并安装到真机（描述文件 7 天过期，需要重新构建安装）。

### C.1 仓库设置

- [ ] `.gitignore` 增加 `ios/*.xcodeproj/`、`ios/Config/Local.xcconfig`、`ios/DeepFindKit/.build/`、`ios/DeepFindKit/.swiftpm/`（PC 和 Mac 上的 Copilot 均受内容策略限制无法修改，需要手动添加；XcodeGen 生成的 `Info.plist` 与 `.entitlements` 也不提交）。
- [x] 确认 Apple 开发者账号支持 App Group 与共享 Keychain：免费 Personal Team 可以；`-allowProvisioningUpdates` 会自动注册 App ID 与 App Group。
- [x] `cp ios/Config/Local.example.xcconfig ios/Config/Local.xcconfig`，填写 `DEVELOPMENT_TEAM`、`DF_BUNDLE_ID`、`DF_APP_GROUP`、`DF_KEYCHAIN_GROUP`。

### C.2 构建与测试（P4）

- [x] `brew install xcodegen`
- [x] `cd ios/DeepFindKit && swift test`：在 macOS 上首次运行 K-32（`URLSessionTransportTests`）和 K-33（`ItemProviderLoaderTests`）。Darwin 的 ephemeral 配置自带内存凭证存储，已显式设为 `nil`。
- [x] `cd ios && xcodegen generate`，修复 `project.yml` 的问题（Info.plist、entitlements、scheme、测试 target 的 `TEST_HOST`）。只需补充 `UIInterfaceOrientationPortraitUpsideDown` 消除方向警告。
- [x] 修复编译错误（重复的 `SetupScreen`；`@MainActor` 初始化方法的默认参数改为在方法体内取 `.default()`/`UIApplication.shared`），重点检查过：
  - `WebContainer.swift` 中 `WKNavigationDelegate`、`WKDownloadDelegate` 的 async 方法签名，以及 `@MainActor` 隔离的警告；
  - `SessionCookieInstaller.swift` 中 `WKHTTPCookieStore` 和 `WKWebsiteDataStore` 的 async API；
  - `DeepFindApp.swift` 中 `onChange(of:)` 的用法（iOS 16 部署目标）。
- [x] `xcodebuild test -project DeepFindIOS.xcodeproj -scheme DeepFindIOS -destination 'platform=iOS Simulator,name=iPhone 16'`，确认 A-01～A-09 全绿。
  - A-01 在模拟器中带 access group 运行通过，没有出现 `-34018`。
  - A-02 确认 `HTTPCookie.cookies(withResponseHeaderFields:for:)` 保留 `HttpOnly`、`Secure`，并把 `Max-Age` 解析为 `expiresDate`。
- [ ] E-01～E-04 已在 `DeepFindKit` 的 `ShareComposerTests` 中覆盖；如需要，再为 `ShareViewModel` 补充 target 测试。

### C.3 真机（P5）

- [ ] 电脑上执行 `tailscale serve --bg 62000`；完成 M-01～M-04，把观察到的 `Host`、`X-Forwarded-Host`、`Sec-Fetch-Site` 补充到 B.1.2；必要时设置 `DEEPFIND_TRUSTED_ORIGINS`。
- [ ] 完成 M-05～M-17。
- [ ] 用 DEBUG 构建的“导出原始分享”采集 YouTube、Bilibili、小红书的样本，按 B.0 加入 Fixtures 并补充 K 回归用例。
- [ ] 确认沙箱 iframe 中幻灯片的加载与翻页（M-08）。旧的幻灯片产物没有 postMessage 翻页桥，需要重新生成。

### C.4 已知注意事项

- Windows 上执行 `npm run build` 时，如果 esbuild 报 “Access is denied”，可以把 `TEMP`/`TMP` 指向仓库内的目录（例如 `web\node_modules\.tmp-build`）。
