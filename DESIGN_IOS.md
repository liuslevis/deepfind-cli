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

App Group 中还可以保存最近的分享记录（最多保留 20 条，按 `createdAt` 倒序）：

```swift
struct SharedChatRecord: Codable {
    let chatID: String
    let state: SubmissionState
    let createdAt: Date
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
5. 原生层记录该 chat 已展示，但不删除分享历史。连续多次分享时只自动打开最新一条，其余在 Web 聊天列表中可见。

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
