# Bloomberg 视频每日总结 → Kindle SOP

跟踪表见本文件末尾「转译记录」，每次执行完都要更新它。

**范围：只处理 Bloomberg/BB。** 上传标题必须在可选的 `YYMMDD` 日期后明确以
`Bloomberg` 或 `BB` 标识来源。ABC、CNN、NBC、CBS、CNBC、BBC、MSNBC、FOX
及其他频道全部跳过，不转译、不生成 PDF、不发送。

**已配置每天 07:00（Asia/Shanghai）自动执行**（Windows 计划任务
`DeepFind Daily BB News`）。自动任务由 `run.ps1` 驱动，按「抓取 → 检测 → agent 复核 → 幂等发送 → 核对 → 重试」跑一遍。
触发时依赖：Chrome 开着且 opencli 扩展 connected、`.env` 里的 SMTP/Kindle 配置有效、
`127.0.0.1:62000` 的 deepfind-web 健康、`dsh` CLI 存在且 `DEEPSEEK_API_KEY` 可读。
任一项失效，`run.ps1` 会以非 0 退出码结束并在日志里写明是哪一步失败。

### 执行环境（硬约束，别指望 PowerShell 的“宽容”）

**本流程的所有 `.ps1` 都由 Windows PowerShell 5.1 执行**（计划任务里写死的是
`powershell.exe`，不是 `pwsh`）。这一点决定了下面的铁律：

1. 任何交给计划任务跑的 `.ps1` **必须存成 UTF-8 带 BOM + CRLF**。无 BOM 时 PS 5.1
   按 ANSI 读文件，中文变乱码、续行反引号解析失败，报 `Unexpected token '$('` 后
   **立即退出且日志为 0 字节**——11/23、11/24、11/25、11/26 早上的“什么都没发生”全是这个。
2. `& $cmd (Join-Path ...)` 这种「可执行文件 + 括号表达式参数」的写法在 PS 5.1 下会
   解析失败；先把参数放进变量再调用。
3. **不要解析中文文本判状态。** PS 5.1 用控制台代码页（GBK）解码子进程的 UTF-8
   输出，`是` 会变成 `鏄?`。状态一律用 `verify_videos.py --json`（纯 ASCII 转义），
   11/27 的假失败（5 条全发了却 exit 4）就是这个原因。
4. 一次失败要写进本文件的运行记录，别只修一半。

### 定时任务配置

- 调度器：Windows Task Scheduler
- 任务名：`DeepFind Daily BB News`
- 触发时间：每天 07:00（Asia/Shanghai），执行时限 6 小时
- 启动脚本：`scheduled-tasks/daily-bb-news/run.ps1`（仓库根目录下）
- Agent 提示词：`scheduled-tasks/daily-bb-news/prompt.txt`
- 任务定义 XML：`scheduled-tasks/daily-bb-news/task.xml`
- 工作目录：仓库根目录
- 运行日志：`tmp/daily-bb-logs/`（每轮 `<时间戳>.stdout.log` + `.agent-N.log`）
- 运行条件：仅用户登录时运行；错过 07:00 不补跑；不唤醒电脑
- 退出码：`0` 全部完成 / `1` 预检或抓取失败 / `4` 重试后仍有待办

排查顺序：`Get-ScheduledTaskInfo "DeepFind Daily BB News"` 看 `LastTaskResult` →
读最新 `.stdout.log` 的阶段行（`preflight` / `fetch` / `attention` / `agent` / `verify`）→
`Get-Command dsh` 与后端健康检查 → 手工 `powershell.exe -File scheduled-tasks\daily-bb-news\run.ps1 -CheckOnly` 复现。

### 稳定产物清单（只用这些，别依赖 `tmp/`）

`tmp/` 是 gitignored 的，随时可能被清理；下面这些才是受版本管理的入口：

| 文件 | 用途 |
|---|---|
| `skill/scripts/fetch_uploads.py` | opencli 抓投稿页、筛 D-1 Bloomberg/BB，写 `tmp/bili_uploads.json` |
| `skill/scripts/run_batch.py` | **确定性批量执行**：转写 → 质检 → 渲染 → 幂等发送 → 归档 |
| `skill/scripts/send_summaries_kindle.py` | Kindle 标题映射 `kindle_title()` 与单条补发 `send_one()` |
| `skill/scripts/verify_videos.py` | 只读核对，`--json` 给出机器可读状态 |
| `scheduled-tasks/daily-bb-news/` | `run.ps1` / `prompt.txt` / `task.xml` |

**禁止临时写新的批量脚本**（历史上每天一个 `tmp/run_batch_11xx.py`，每个都可能带新 bug）。
需要新行为就改 `skill/scripts/run_batch.py` 并跑一次 `--dry-run` 验证。

## 0. 必读：当前环境已知限制

先读一遍，别在这几个坑上浪费时间：

1. **取视频列表用 opencli 抓页面，不用 `bili user-videos`。**
   `bili user-videos` 依赖登录态（`~/.bilibili-cli/credential.json` 的 `sessdata`
   经常是空的），一未登录就 412，`-n 30` 也容易 412。
   opencli 走你已登录的 Chrome（扩展已装好、`opencli doctor` 显示 connected），
   从投稿页第一页直接读卡片，还能拿到相对发布时间。见第 1 节。
2. **标题里的 `YYMMDD` 是节目日期，不是上架日期。** 261107 的节目可能在 11/08 上架
   （批量上传）。opencli 拿到的相对时间才是上架时间；两者不一致**很正常**，
   `fetch_uploads.py` 只会在整页都没人用这个日期时才标「日期冲突」。
   判断是否属于前一天 D-1 用**上架时间**。
3. **`send_kindle` 工具在当前宿主机上必定失败。** 它在进程临时目录
   （`%TEMP%\dsh-*\deepfind-kindle-*`）里渲染 PDF 时权限被拒：
   `Failed to render summary.md as PDF: [Errno 13] Permission denied`。
   改标题、改文件名、换成 `.txt` 都没用，`kindle_pdf.convert_to_pdf` 的兜底
   也会因为同级子目录写不进去而失败。**不要在这个错误上反复重试。**
   要发 Kindle 就用「4. 发送」里的直发脚本：在工作目录里渲染 PDF，再调
   `send_kindle._deliver`，SMTP 参数和标题规则完全一样。
4. **`bili_summary` 有 `summary.md` 缓存。** 同一个 BV 调第二次会直接返回
   `cached: true`，不会重新转写。需要重做时才传 `refresh=True`。
5. **QQ 邮箱 SMTP 授权码会失效/限频。** 2026-11-09 21:50 起返回
   `535 Login fail … login frequency limited`，11/10 上午换新授权码后恢复
   （`235 Authentication successful`）。每封邮件最多重试 1 次、间隔 60 秒，再失败就停并记录待补发。
   判断方法：直接用 `smtplib.SMTP_SSL('smtp.qq.com',465).login(...)` 打一次，
   `535` 是账号侧问题（换授权码/解限频），超时或断连才是网络问题。

## 1. 只取前一天的视频（opencli）

今天是 D 日，只取上架日期为 D-1、且来源明确为 Bloomberg/BB 的视频
（比如 11/16 运行时只取 11/15 的 Bloomberg/BB 条目）。
当天 D、D-2 和更早日期都不处理，也不补转或补发 D-1 以外的未完成条目。

```powershell
& ".\.venv\Scripts\python.exe" `
  ".\skill\scripts\fetch_uploads.py"
```

它会：
- `opencli browser bili open https://space.bilibili.com/670833898/upload/video`，
  读**第一页**所有 `.bili-video-card`：标题（`title` 属性，完整原文）、BV 链接、
  相对时间（`15小时前` / `昨天 07:56` / `2天前` / `11月6日`）、时长；
- 按页面相对时间定上架日期，`YYMMDD` 只作兜底；整页其他视频都没用过的标题日期
  才标 `<-- 日期冲突`；
- 默认只保留上架日期等于 D-1、且标题来源为 Bloomberg/BB 的条目，写进
  `tmp/bili_uploads.json`，格式和
  `bili user-videos --json` 兼容（另外多了 `published_date` / `relative` /
  `date_conflict` 字段）。

opencli 的两个坑（脚本已经处理，改脚本时注意）：
- 要用 `opencli browser <session> eval <js>`，`<session>` 是位置参数，必须放在
  `eval` 前面；`--window` 只能放在 `browser` 之后、session 之前；
- JS 会被 PowerShell 按行拆开，**必须写成单行、只用单引号、用 IIFE 包住并
  `return JSON.stringify(...)`**，否则报 `SyntaxError: Unexpected end of input`。

`bili` 只用来补元数据（可选），例如 `bili video BVxxxx --json` 拿时长/作者。

输出里第一行就是前一天最靠前的条目：

- 只接受上架日期等于 D-1、来源明确为 Bloomberg/BB 的条目；
- 一条都没有，就报告“昨天没有 Bloomberg/BB 上传”，**不要**处理当天、更早日期
  或其他频道；
- opencli 连不上就 `opencli doctor` 看扩展是否 connected；不要改用
  `bili user-videos`。

筛选规则：
- 只留**上架日期**等于 D-1，且上传标题在可选日期后以 `Bloomberg` 或 `BB`
  开头的条目（`fetch_uploads.py` 默认已经过滤好）；
- ABC、CNN、NBC、CBS、CNBC、BBC、MSNBC、FOX 及其他频道全部跳过；
- 已在本文件「转译记录」里、且「转译」「发送」都打勾的，跳过；
- 转译过但没发送的，只补发送（见第 4 步），不重新转写；
- D-1 以外的条目无论状态如何都不处理；
- 拿不准的逐条看 `relative`；**别猜**。

## 2. 转写 + 生成摘要

标准路径是 **web CLI**（它会把过程落到 Web UI，并走和 UI 一样的 agent 流程）：

```powershell
& ".\.venv\Scripts\deepfind-chat.exe" "总结视频【261109 Bloomberg Weekend】并发送 kindle https://www.bilibili.com/video/BV1AKWx6BEKp/"
```

要点：
- 后端在 `http://127.0.0.1:62000`（`script/start-deepfind-cli.ps1` 默认就是 62000），要先确认
  `/api/health` 可用：`Invoke-WebRequest http://127.0.0.1:62000/api/health`。
  `deepfind-chat` 优先读 `.env` 里的 `DEEPFIND_WEB_URL`，所以 `.env` 里保留
  `DEEPFIND_WEB_URL=http://127.0.0.1:62000`；手动临时指向别的端口时加 `--base-url` 或
  改这个环境变量即可。
- **后端 token 必须和 `.env` 里的 `DEEPFIND_WEB_TOKEN` 一致。** 健康检查返回
  `requires_token: true`、而 `/api/chats` 返回 401，就说明这个后端是用别的
  token 起的：停掉它（`netstat -ano | Select-String ':62000\s+.*LISTENING'`
  拿到 PID → `Stop-Process`），再跑 `.\script\start-deepfind-cli.ps1 -Restart`
  （等价于 `.venv\Scripts\deepfind-web.exe --host 127.0.0.1 --port 62000`）让它重新读 `.env`。
  **不要自己编一个 token。**
- `bili_summary` 输出一般 3–10 分钟一条，直接跑会超时；用后台 job 跑，完成后读
  job 输出。日志里的中文是 GBK 乱码，不用管。
- web CLI 跑到 `send_kindle` 报 `[Errno 13] Permission denied` 是正常的
  （见第 0 节第 3 条）。关键看 `bili_summary` 是否 `ok`，并确认
  `doc/video/bili/<BV>/text/summary.md` 已生成。
- 一条视频一个 chat，把 chat id 记下来（`Chat ready in the UI: chat_xxx`）。

批量执行（**默认路径，优先用它**）：确定性脚本，一条命令完成
「跳过已发 → 转写 → 质检 → 渲染 → 幂等发送 → 归档」：

```powershell
# 先看它打算做什么（不发信、不转写）
& ".\.venv\Scripts\python.exe" ".\skill\scripts\run_batch.py" --dry-run

# 正式执行
& ".\.venv\Scripts\python.exe" ".\skill\scripts\run_batch.py" --json
```

退出码：`0` 全部完成 / `2` 有摘要没过质检 / `3` 有 SMTP 失败 / `1` 异常。
`--json` 的 `REPORT` 行给出 `sent` / `already_sent` / `failed` / `smtp_failed` / `date_conflicts`。

只有在 `run_batch.py` 明确报错、需要人工介入时，才按下面的思路手工调工具：

```python
from deepfind import tools
from deepfind.config import Settings
toolset = tools.Toolset(Settings.from_env())
print(toolset.bili_summary("BV1AKWx6BEKp", title="261109 Bloomberg Weekend"))
```

## 3. 检查摘要

`run_batch.py` 已内置质检门（不过关会自动 `refresh=True` 重做一次，仍不过则**不发**，
退出码 2）。人工复核时同样按这四条：

- 第一行必须是 `# <标题>`；
- 至少要有「摘要」「要点」这类小节，中文正文充足；
- 发现 `We need ...`、`Need ...` 这类思考残留，重跑 `refresh=True`；
- **正文明细日期与标题 `YYMMDD` 不一致时不再阻塞**（定时任务无人可问）：
  `run_batch.py` 会把它记进 `date_conflicts`，你在本文件运行记录里标注即可。
  只有“正文明确说的是另一期节目、内容对不上”这种实质性冲突才停下来问人。

## 4. 发送 Kindle

`run_batch.py` 已包含渲染与直发。单条补发用 `send_one()`（同目录的
`send_summaries_kindle.py`）：

```powershell
& ".\.venv\Scripts\python.exe" `
  ".\skill\scripts\send_summaries_kindle.py" BV1AKWx6BEKp
```

**发送幂等（硬规则，别绕过）：** 发送前必须确认
`doc/kd/<Kindle 标题>.md` 不存在、或已明显旧于当前 PDF
（`pdf.mtime >= archive.mtime - 300s` 才算「这份 PDF 就是发出去的那份」）。
满足即视为已发送，**只补记录、不发信**——否则重试链路会把同一期节目发两遍。
`run_batch.py` 的 `already_sent` 状态就是这条规则的实现。

**SMTP 会限频。** 2026-11-09 晚上 QQ 邮箱返回
`535 Login fail. … login frequency limited`，白天完全正常。规则：
- 每封邮件最多重试 **1 次**，间隔 60 秒；再失败就停，别连续重试；
- 失败时 PDF 已渲染，等限频解除后直接重跑 `run_batch.py` 补发即可
  （幂等规则保证已发的条目不会再发）；
- 判断是不是限频：单独跑一次 `smtplib.SMTP_SSL('smtp.qq.com',465).login(...)`，
  报 `535` 就是账号侧限流，报超时/断连才是网络问题。

规则：
- **PDF 文件名 = 邮件标题 = Kindle 标题**，统一用
  `MM/DD BB <节目名> [P1/P2]`：
  - `261109 Bloomberg Weekend` → `11/09 BB Weekend`
  - `261107 Bloomberg wall street week` → `11/07 BB Wall Street Week`
  - `261107 Bloomberg Money` → `11/07 BB Money`
  - `261107 Bloomberg Tech …` → `11/07 BB Tech …`（节目标题里多出来的修饰语保留）
  - `261109 Bloomberg｜The Asia Trade P2` → `11/09 BB Asia Trade P2`
  - `261113 Bloomberg｜The China Show P1` → `11/13 BB China Show P1`
  - ABC、CNN 及其他非 Bloomberg/BB 条目不进入转译或发送流程；
  - 只有**上传标题**明确出现 `P1` 或 `P2` 时才追加；不要从摘要正文猜测分集；
    分集标记必须保留，避免 P1/P2 使用相同标题和存档名；
  - 标题不是 `YYMMDD` 开头的（如 `Bloomberg Surveillance 1106`）→ 去掉网络前缀后
    保留节目名 → `BB Surveillance 1106`，**不要编造日期**；
  - 转换逻辑在 `skill/scripts/send_summaries_kindle.py` 的 `kindle_title()`；只想看映射结果时：
    `python skill/scripts/send_summaries_kindle.py --names "261107 Bloomberg Money"`。
- 收件人 `KINDLE_EMAIL`，发件人 `SMTP_USER`，`smtp.qq.com:465` 走 SSL，全部从 `.env` 读；
- 成功标志：`doc/kd/<stem>.md` 已写入 **且** SMTP 返回 `235`；两者缺一都不算发出；
- 整个流程**跑完自己核对，不要只信 agent 的口头汇报**：agent 常说「已发送」，
  实际 SMTP 根本没走。以 SMTP 返回结果为准。

## 5. 核对并更新跟踪表

```powershell
# 人看的表格
& ".\.venv\Scripts\python.exe" `
  ".\skill\scripts\verify_videos.py" `
  --from-uploads ".\tmp\bili_uploads.json"

# 机器/脚本用的 JSON（纯 ASCII，任何代码页都不会解码错）
& ".\.venv\Scripts\python.exe" `
  ".\skill\scripts\verify_videos.py" `
  --from-uploads ".\tmp\bili_uploads.json" --json
```

`--json` 的形状：`{"ok": <全部完成>, "checked": N, "pending": [<BVID>...], "rows": [...]}`。
`run.ps1` 只读 `ok` / `pending`，**不要再解析中文表格**。

`verify_videos.py` 只读检查 `<BV>/text/` 和 `doc/kd/`，判断「转译」「发送」：
- 转译 = 有 `summary.md`；
- 发送 = 有 PDF **且** 有对应 `doc/kd/*.md` 存档，且 PDF 时间不早于存档太多
  （防止把旧 PDF 误判成已发）；
- `--from-uploads` 会把 `tmp/bili_uploads.json`（opencli 抓的页面）里的标题写进
  `tmp/bili_titles.json`；没有 `YYMMDD` 前缀的条目会继承上一条更新的 Bloomberg
  视频日期——所以别把列表打乱顺序；
- 已知盲区 1：`doc/kd` 是从 11/9 才开始写的，更早单独发过的不在存档里，
  会显示「否」，需要人工确认后手动改表；
- 已知盲区 2：PDF 在存档之前生成，所以一旦重新生成了 PDF（比如换了标题），
  「发送」会掉成「否」，提醒你补发一次——这是有意的保守行为；
- 已知盲区 3：归档名有新旧两套（`Bloomberg 261107 …` 与 `11/08 BB …`），
  脚本两套都认，但存档名不改，表格里以脚本结果为准；
- 已知盲区 4：同一节目重发过多次时，脚本只认**最新**那份 PDF 与其后写入的存档；
  标题换过名（如 Wall street week 的「纪要」版）会显示「否」，需人工确认后手动标注。

把 D-1 结果贴回本文件末尾的「转译记录」表；其他日期移到「历史记录」。
历史记录只保留最近两周，更早的删掉。

## 6. 转译记录

<!-- 2026-11-25 起：计划任务 `DeepFind Daily BB News` 已重建，触发时间仍为每天 07:00
     （Asia/Shanghai），注册信息见 `scheduled-tasks/daily-bb-news/task.xml`（仓库内）。
     重建前的问题：11/23、11/24 的日志每次只有 0 字节的 stdout/stderr 一对，11/25 连日志都没
     有；重建后查 `Get-ScheduledTaskInfo` 显示 `LastRunTime=11/25 07:00:01`、
     `LastTaskResult=1`——任务当时确实被触发过，但 run.ps1 在写出 `run.ps1 started` 那行之前
     就退出了（0 字节 stdout），所以不能只凭「日志目录里有没有文件」判断有没有触发。
     run.ps1 现在会在第一行写入 `run.ps1 started`，再跑 fetch_uploads.py → copilot 按
     prompt.txt 执行 SOP → 最后自动跑 verify_videos.py 做独立核对。
     排查顺序：`Get-ScheduledTaskInfo "DeepFind Daily BB News"` 看 LastTaskResult 和日志内容 →
     `Get-Command copilot` 确认 CLI 在 PATH 上 → 手动 `powershell -File run.ps1` 复现。
     已知限制：重建前 07:00 之前的那一轮依赖 `copilot` CLI 的联网鉴权，与 `bili_summary`
     的后端（127.0.0.1:62000 的 deepfind-web）是两条独立路径；后端没起时 SOP 里第 2 节的
     deepfind-chat 路径会失败，需要先跑 `.\script\start-deepfind-cli.ps1`
     （默认 `--host 0.0.0.0 --port 62000`，日志在 `%LOCALAPPDATA%\DeepFind\logs`）。 -->

<!-- 2026-11-27 07:00 定时任务（dsh headless / DeepSeek，Asia/Shanghai）：D-1 = 11/26，
     run.ps1 抓取并写入 tmp/bili_uploads.json 的允许列表共 5 条，全部为 Bloomberg/BB：
     China Show（BV1ZJyUzfEwu）、Asia Trade P1（BV16oyUzeENa）、Balance of Power
     （BV1ndyUzNEGi）、Surveilliance P1（BV1xiyyzaEYZ）、Breif（BV12iyyzaEUs）。
     5 条均新转写（无缓存、无需 refresh），摘要首行均为“# 上传标题”、中文正文充足、
     无英文思考残留，随后渲染 PDF 并逐条直发。5 封 SMTP 均首次返回
     `235 Authentication successful`，`send_message` 拒收列表均为空，无 535，
     未发送 PDF 列表为空（证据：`tmp/daily-bb-logs/run_batch_1127.log` 中 5 组
     SMTP_LOGIN/SMTP_SEND 与 `"unsent_pdfs": []`）。
     其他频道：D-1 页面共 8 条，除上述 5 条 BB 外另有 3 条非 Bloomberg/BB
     （ABC `BV1aty2z1EMB`、CNN `BV1AtymzvEgV`、NBC `BV1tvyyzAEAp`），均未转写、
     未生成 PDF、未发送；审计见 `tmp/daily-bb-logs/audit_d1_2026-11-26_attempt2.txt`。
     运行期 run.ps1 把仓库 .env 移到日志目录，批量脚本从
     `tmp/daily-bb-logs/2026-11-27_07-00-01.env-backup` 读取 SMTP/DeepSeek 配置，
     未创建或修改 .env。批量脚本 `tmp/run_batch_1127.py`；初/终核对分别为
     `tmp/daily-bb-logs/verify_initial_2026-11-27.txt`、`verify_final_2026-11-27.txt`
     （终检 5 条均为“是”）。
     补充：run.ps1 用 Windows PowerShell 5.1 捕获 verify_videos.py 的 UTF-8 输出时
     按控制台 ANSI/GBK 代码页解码，中文“是/否”变乱码，把已完成的 5 条误判为 pending
     并触发第二次 agent；第二次只读复核（`verify_attempt2_2026-11-27.txt`）确认 5 条
     均已发送，未重发。 -->

<!-- 2026-11-28 07:00 定时任务（dsh headless / DeepSeek，Asia/Shanghai）：D-1 = 11/27。
     opencli 页面共 40 条，D-1 共 6 条；严格筛出 4 条 Bloomberg/BB：
     China Show P1（BV18J1Wz2EcT）、The Asia Trade（BV18J1Wz2EgF）、Daybreak Eruop
     （BV11N1pzTERT，标题日期 261126）、The Pulse（BV1KN1pzME9p，标题日期 261126）；
     后两条是 11/27 上架、节目日期 11/26，按上架日期 D-1 处理。
     4 条全部转写（China Show 在首轮 07:01–07:06 生成、重试复用缓存；其余 3 条新转写），
     质检全部通过（首行标题、中文正文充足、无思考残留），未触发 refresh；随后渲染 PDF、
     幂等检查为 0 条已发，逐条直发。4 封 SMTP 均首次返回
     `235 Authentication successful`，`refused_recipients` 均为空，无 535
     （证据：`tmp/daily-bb-logs/run_batch_1128_retry.log` 中 4 组 SMTP_LOGIN、
     4 条 `"code": 235`、4 组 SMTP_SEND，REPORT `sent: 4`）。
     其他频道：D-1 另 2 条全部跳过，未转写、未生成 PDF、未发送——ABC World News Tonight
     （BV1xU1sz1Eke）、BBC Business News（BV1FB1HzoEMF）；审计见
     `tmp/daily-bb-logs/audit_d1_2026-11-27.txt`。
     date_conflicts（只记录不阻塞）：China Show P1 正文提及 12 月 7 日市场催化剂；
     Daybreak Eruop 正文提及 12 月 1 日事件；均非“另一期节目”的实质冲突。
     事故与修复：首轮 `skill/scripts/run_batch.py` 在 `date_conflict()` 用 `m.group(3)`
     读取只有两组的日期正则，抛 `IndexError: no such group`（见 `run_batch_1128.log`），
     在发送前中止、未发出任何邮件；已改为二元组并以“正文完全没提标题日期”才标记冲突，
     重试即成功，China Show 摘要走缓存，未重复转写或发送。
     运行期 run.ps1 把 .env 移到 `tmp/daily-bb-logs/2026-11-28_07-00-02.env-backup`，
     批量脚本从该备份读取 SMTP/DeepSeek 配置，未创建或修改 .env。
     独立核对：`verify_videos.py --from-uploads tmp/bili_uploads.json --json` →
     `{"ok": true, "checked": 4, "pending": []}`。 -->

<!-- 由 `verify_videos.py --from-uploads tmp/bili_uploads.json` 生成；Kindle 标题用新规范，上传标题留作对账 -->

| Kindle 标题 | 上传标题 | BID 链接 | 转译 | 发送 |
|---|---|---|---|---|
| 11/27 BB China Show P1 | 261127 Bloomberg｜The China Show P1 | https://www.bilibili.com/video/BV18J1Wz2EcT | 是 | 是 2026-11-28 07:06 |
| 11/27 BB Asia Trade | 261127 Bloomberg｜The Asia Trade | https://www.bilibili.com/video/BV18J1Wz2EgF | 是 | 是 2026-11-28 07:13 |
| 11/26 BB Daybreak Eruop | 261126 Bloomberg Daybreak Eruop | https://www.bilibili.com/video/BV11N1pzTERT | 是 | 是 2026-11-28 07:17 |
| 11/26 BB -The Pulse | 261126 Bloomberg -The Pulse | https://www.bilibili.com/video/BV1KN1pzME9p | 是 | 是 2026-11-28 07:21 |

<!-- 2026-11-26 07:54 手工跑 run.ps1 验证（Asia/Shanghai，不是 07:00 定时触发）：当天
     07:00 的定时触发在 run.ps1 解析阶段就失败了（见下方 11/26 修复说明），所以由人工重跑。
     opencli 页面共 40 条，D-1（11/25）5 条全部为 Bloomberg/BB，无其他频道条目可跳过；
     5 条均新转写、检查、渲染并发送，5 份摘要首轮检查全部通过，无需 refresh。
     5 封 SMTP 均首次返回 `235 Authentication successful`，`send_message` 拒收列表均为空，
     无 535，未发送 PDF 列表为空（证据：`tmp/daily-bb-logs/run_batch_1126_send.log` 中
     5 组 SMTP_LOGIN/SMTP_SEND 和 `"unsent_pdfs": []`）。
     Agent 用 dsh headless（DeepSeek）运行，日志
     `tmp/daily-bb-logs/2026-11-26_07-54-25.agent-1.log`；批量脚本 `tmp/run_batch_1126.py`；
     最终核对来自 `run.ps1` 的 verify 阶段（`verify: 0 pending`），无独立 verify 文件。 -->

<!-- 2026-11-26 08:30 修复（定时任务从 copilot 换成 dsh/DeepSeek 时踩到的四个坑，都已修进
     `scheduled-tasks/daily-bb-news/run.ps1`）：
     1) run.ps1 必须存成 UTF-8 **带 BOM** + CRLF。Windows PowerShell 5.1 会按 ANSI 读无 BOM
        的文件，中文变乱码、续行反引号解析失败，报 "Unexpected token '$('" 后立即退出，
        日志为 0 字节——11/23、11/24、11/25、11/26 的失败都是这一类。
     2) 不能把仓库 .env 留在原地给 dsh：dsh 读工作目录的 .env，遇到 DEEPSEEK_BASE_URL 这类
        「只能由启动环境设置」的变量会拒绝启动。run.ps1 现在把 .env 临时改名、跑完在 finally
        里恢复（备份留在日志目录），并从仓库目录直接启动 dsh。
     3) 不能用 `--add-dir`：dsh 的 Windows 沙箱报 "Windows ACL confinement does not support
        additional writable directories"，所以必须 cwd=仓库、不给额外目录。
     4) dsh 的诊断信息走 stderr，PS 5.1 会把它当成 NativeCommandError，在
        `$ErrorActionPreference='Stop'` 下把 run.ps1 弄死。调用处现在用 `*>>` 合并输出并临时
        把 preference 降成 Continue。
     另外修掉一个「假成功」：原先用 `1>>` 重定向 native 输出，PS 5.1 按 UTF-16 追加到 UTF-8
     日志里，待办检测永远匹配不到行 → 永远报告 0 pending、永远 exit 0。现在统一用
     `Invoke-Capture` 取文本，并且在解析不到任何 D-1 行时直接抛错而不是当作成功。 -->

<!-- 2026-11-27 19:10 SOP / 流水线整改（P0–P2），本轮无新增视频处理：
     P0-1 `verify_videos.py` 新增 `--json`（`{"ok","checked","pending","rows"}`，纯 ASCII 转义），
          `run.ps1` 改为只读该 JSON，不再解析中文表格。
     P0-2 新增受版本管理的 `skill/scripts/run_batch.py`（跳过已发 → 转写 → 质检 → 渲染 →
          幂等发送 → 归档），SOP 禁止现场写批量脚本。
     P1-1 文件头新增「执行环境（硬约束）」：PS 5.1、UTF-8 带 BOM + CRLF、禁止 `& cmd (expr)`。
     P1-2 第 4 节新增发送幂等硬规则：`doc/kd/<标题>.md` 不旧于 PDF 即视为已发，只补记录不发信。
     P2-1 新增「稳定产物清单」，`send_summaries_kindle.py` 从 `tmp/` 移入 `skill/scripts/`，
          标题规则与 `send_one()` 补发能力不再随 `tmp/` 被清理而丢失。
     P2-2 第 3 节日期冲突改为「记录不阻塞」（`run_batch.py` 的 `date_conflicts`），
          仅在正文实质讲的是另一期节目时才停下来问人。
     验证：`run_batch.py --dry-run` 对 11/26 五条全部判 `already_sent`；临时隐藏
     `doc/kd/1126 BB Breif.md` 后，`verify_videos.py --json` 立刻把 BV12iyyzaEUs 列为
     pending、`run_batch.py --dry-run` 只把该条判 `would_process`，其余 4 条仍
     `already_sent`（幂等生效），存档已还原。`run.ps1 -CheckOnly` 在 PS 5.1 下输出
     「attention: 0 pending of 5」，exit 0。 -->

<!-- 2026-11-27 07:00 定时任务首次真正跑通（Asia/Shanghai）。opencli 页面共 40 条，D-1（11/26）
     5 条全部为 Bloomberg/BB：China Show（BV1ZJyUzfEwu）、Asia Trade P1（BV16oyUzeENa）、
     Balance of Power（BV1ndyUzNEGi）、Surveilliance P1（BV1xiyyzaEYZ）、Breif（BV12iyyzaEUs）；
     无其他频道条目可跳过。5 条均新转写、渲染并发送，发送时间 07:06 / 07:10 / 07:15 / 07:22 / 07:26。
     5 封 SMTP 均返回 `235 Authentication successful`，`send_message` 拒收列表均为空，
     `"unsent_pdfs": []`（证据 `tmp/daily-bb-logs/run_batch_1127.log`）。
     这一轮 `run.ps1` 的退出码是 4（假失败）：5 条其实全部发送成功，但 PS 5.1 用控制台代码页
     （GBK）解码 `verify_videos.py` 的 UTF-8 输出，`是` 变成乱码 `鏄?`，待办检测把 5 行都当成
     未完成，于是白跑了第二次 agent、并以 exit 4 结束。已在 08:22 修复并验证（见下条），
     第二次 agent 没有重复发送任何条目（存档与 PDF 时间未变）。 -->

<!-- 2026-11-27 08:20 修复「乱码假失败」（`run.ps1`）：`Invoke-Capture` 改为把子进程输出重定向到
     独立 capture 文件，再用 `Get-Content -Encoding UTF8` 读回，并在脚本开头把
     `[Console]::OutputEncoding` / `$OutputEncoding` 设为 UTF-8。待办判定也简化为只看
     「发送」列是否以 `是` 开头（`verify_videos.py` 只会打印 `是 <时间>` 或 `否`）。
     修复后 `run.ps1 -CheckOnly` 从「5 pending」变为「0 pending」，并用构造的 `| 是 | 否 |`
     行验证过反向用例仍能识别。 -->

<!-- 2026-11-25 08:41 手工补跑（当天 07:00 定时任务没有留下任何日志，Windows 任务
     `DeepFind Daily BB News` 也已不存在，07:41 才手工跑 fetch_uploads.py）。opencli 页面共
     42 条，D-1（11/24）共 4 条，全部为 Bloomberg/BB，无其他频道条目。4 条均新转写、检查、
     渲染并发送：Surveilliance P1（BV1JuydzSEeS）、Breif（BV1mRyRzFEP1）、China Show P1
     （BV1cL1FzAENi）、Asia Trade（BV1tc1FzrETc）。Breif 首次摘要因中文正文不足，
     按规则 `refresh=True` 重做后通过；其余三份首次即通过。4 封 SMTP 均首次返回
     `235 Authentication successful`，`send_message` 拒收列表均为空，无 535，未发送 PDF
     列表为空。批量脚本 `tmp/run_batch_1125.py`（不带 `--send` 先转写渲染，再带 `--send` 发信），
     日志 `tmp/daily-bb-logs/run_batch_1125.log`、`run_batch_1125_send.log`，最终核对
     `tmp/daily-bb-logs/verify_2026-11-25.txt`。同日已重建 07:00 计划任务（见下方说明）。 -->

<!-- 2026-11-23 13:24 手工处理（补录，Asia/Shanghai）：`1123 BB China Show P1`
     （BV1Y6ynzrEPh）与 `1123 BB weekend P1`（BV1o5yHzEEpB）当天 13:17–13:24 转写完、
     渲染并发信，`doc/kd` 存档齐全；当时未回填本表，2026-11-25 用
     `verify_videos.py --list` 核对后补录，核对结果见
     `tmp/daily-bb-logs/verify_backfill_2026-11-25.txt`。 -->

<!-- 2026-11-24 13:13 手工处理（补录，Asia/Shanghai）：`1122 BB weekend P1`
     （BV1Lqy3zXE2r）于 11/24 13:05–13:13 转写完、渲染并发信，`doc/kd` 存档齐全；11/22
     07:00 那轮只处理了 11/21 的 Tech，这条 weekend 是隔天补做的。2026-11-25 核对后补录。 -->

<!-- 2026-11-22 07:00 手工执行（Asia/Shanghai）：opencli 页面共 42 条，D-1（11/21）
     共 2 条；严格筛出 1 条 Bloomberg/BB 并完成新转写、检查、渲染和发送。跳过 1 条
     ABC（BV1g2yazTE5p，`261121 ABC World News Tonight`），未转译、未生成 PDF、未发送。
     Tech 首次摘要检查不合格，按规则 `refresh=True` 重做后通过；最终首行为标题、中文正文
     充足且无英文思考残留。SMTP 首次返回 `235 Authentication successful`，
     `send_message` 拒收列表为空，无 535，未发送 PDF 列表为空。批量脚本
     `tmp/run_batch_1122.py`，完整日志 `tmp/daily-bb-logs/run_batch_1122.log`，抓取与跳过
     审计分别为 `fetch_2026-11-22.txt`、`d1_all_2026-11-21.txt`，初次/最终核对分别为
     `verify_initial_2026-11-22.txt`、`verify_final_2026-11-22.txt`。 -->

<!-- 2026-11-21 07:00 手工执行（Asia/Shanghai）：opencli 页面共 40 条，D-1（11/20）
     共 3 条；严格筛出 2 条 Bloomberg/BB 并全部新转写、检查、渲染和发送。跳过 1 条
     ABC（BV1MWsq6UEti，`261120 ABC World News Tonight`），未转译、未生成 PDF、未发送。
     两份摘要首次检查均通过，首行为标题、中文正文充足且无英文思考残留。2 封 SMTP 均
     首次返回 `235 Authentication successful`，`send_message` 拒收列表均为空，无 535。
     批量脚本 `tmp/run_batch_1121.py`，完整日志 `tmp/daily-bb-logs/run_batch_1121.log`，
     抓取与跳过审计分别为 `fetch_2026-11-21.txt`、`d1_all_2026-11-20.txt`，最终核对
     `tmp/daily-bb-logs/verify_final_2026-11-21.txt`。 -->

<!-- 2026-11-20 07:00 手工执行（Asia/Shanghai）：opencli 页面共 42 条，D-1（11/19）
     共 3 条；严格筛出 2 条 Bloomberg/BB 并全部新转写、检查、渲染和发送。跳过 1 条
     ABC（BV1uPs46QEAT，`261119 ABC World News Tonight`），未转译、未生成 PDF、未发送。
     Balance of Power 首次检查发现英文原话触发思考残留规则，refresh 后仍保留该原话，
     将该句准确译为中文后重新检查并渲染；Tech 首次检查通过。2 封 SMTP 均首次返回
     `235 Authentication successful`，`send_message` 拒收列表均为空，无 535。
     批量脚本 `tmp/run_batch_1120.py`，日志 `tmp/daily-bb-logs/run_batch_1120.log`
     与 `tmp/daily-bb-logs/run_batch_1120_balance.log`，最终核对
     `tmp/daily-bb-logs/verify_1120.txt`。 -->

<!-- 2026-11-19 07:00 手工执行（Asia/Shanghai）：opencli 页面共 42 条，D-1（11/18）
     共 7 条；严格筛出 6 条 Bloomberg/BB 并全部新转写、检查、渲染和发送。跳过 1 条
     ABC（BV1gis16kE5i，`261118 ABC World News Tonight`），未转译、未生成 PDF、未发送。
     首次运行因缺少 qwen_asr 中止，按错误提示执行 `uv sync --extra media` 后重跑成功；
     6 份摘要首次检查均通过，无 refresh。6 封 SMTP 均首次返回
     `235 Authentication successful`，`send_message` 拒收列表均为空，无 535。
     前五份 PDF 因批量摘要耗时与发送存档相差超过 verify 的 5 分钟窗口，发送后仅重新渲染
     同一摘要（未重复发信），最终 verify 六条均为“是”。批量脚本
     `tmp/run_batch_1119.py`，完整日志 `tmp/daily-bb-logs/run_batch_1119.log`，
     最终核对 `tmp/daily-bb-logs/verify_1119.txt`。 -->

<!-- 2026-11-17 07:00 手工执行（Asia/Shanghai）：opencli 页面共 40 条，D-1（11/16）
     共 7 条；严格按“可选 YYMMDD 后明确 Bloomberg/BB”筛出 4 条并全部新转写、检查、
     渲染和发送。跳过 3 条：`1114 Bloomberg Tech Europe ：Nvidia in Crisis` 不符合
     可选六位 YYMMDD 后紧跟来源的标题规则，另两条为 ABC。Asia Trade P1 首次摘要检查
     不合格，按规则 `refresh=True` 重做后通过；其余三条首次通过。4 封 SMTP 均首次返回
     `235 Authentication successful`，`send_message` 拒收列表均为空，无 535。
     前三份 PDF 因批量摘要耗时与发送存档相差超过 verify 的 5 分钟窗口，发送后仅重新渲染
     同一摘要（未重复发信），最终 verify 四条均为“是”。批量脚本
     `tmp/run_batch_1117.py`，完整日志 `tmp/daily-bb-logs/run_batch_1117.log`，
     最终核对 `tmp/daily-bb-logs/verify_1117.txt`。 -->

<!-- 2026-11-16 07:00 手工执行（Asia/Shanghai）：opencli 页面共 40 条。页面将最新三条
     显示为 18/20/22 小时前；按本次指定运行时间换算，上架日期均为 D-1（11/15）。
     `fetch_uploads.py` 当前把不足 24 小时统一判成当天，首次输出因而误报 0 条；本次未改脚本，
     只在任务产物 `tmp/bili_uploads.json` 中按运行时间校正。D-1 共 3 条：Bloomberg/BB
     2 条全部新转写并发送；CNN 1 条跳过，未转译、未生成 PDF、未发送。
     Weekend 首次摘要检查不合格，按规则 `refresh=True` 重做后通过；Wall Street Week
     首次即通过。两封 SMTP 均首次成功，无 535。Wall Street Week PDF 在等待第二条摘要期间
     与发送存档相差超过 verify 的 5 分钟窗口，发送后仅重新渲染同一摘要（未重复发信），
     最终 verify 两条均为“是”。批量脚本 `tmp/run_batch_1116.py`，完整 SMTP/路径日志
     `tmp/daily-bb-logs/run_batch_1116.log`，最终报告
     `tmp/daily-bb-logs/run_report_2026-11-16.txt`。 -->

<!-- 2026-11-15 07:00 手工执行（Asia/Shanghai）：页面 40 条，D-2 ~ D（11/13 ~ 11/15）
     共 11 条；11/15 当天新上架 3 条。首次 verify 发现 6 条“转译 否/发送 否”，均完成转写、
     中文摘要检查、PDF 渲染和 Kindle SMTP 直发；6 封均首次 SMTP 成功，无 535。
     BV1TeWv6gEag 首次摘要检查不合格，按规则 refresh=True 重做后通过。
     本次脚本 `tmp/run_batch_1115.py`，完整日志 `tmp/run_batch_1115.log`，最终核对
     `tmp/verify_1115.txt`。China Show P1/P2 共用 `1113 BB China Show.md` 存档名；
     P1 本次发送覆盖存档时间，导致最终 verify 对已有 11/14 09:46 PDF/存档的 P2 保守显示“否”；
     该次原始 SMTP 返回未单独留存。
     11/12 与 11/11 条目已滑出三天窗口，移入历史记录。 -->

<!-- 2026-11-13 09:16 手工补跑（当天 07:00 定时任务没跑成：本会话 schedule 列表里已没有
     schedule-cfc66597…，tmp/bili_uploads.json 也停在 07:00:20 没往下走，原因未确认）。
     抓取结果：页面 40 条，D-2 ~ D 窗口（11/11 ~ 11/13）共 21 条；11/13 当天新上架 9 条，
     加上 11/12 上架但没处理的 2 条（Tech BV1KTWX6QE2f、CNN News Central BV1cEWX65EBC），
     共 11 条全部新转写并发出（09:20 ~ 10:05，每条 SMTP attempts=1，没有 535）。
     11/11 那批上轮已发，未重跑。批量脚本：`tmp/run_batch_1113.py`，日志 `tmp/run_batch_1113.log`。
     注意：`run_batch.py` 模式的邮件/PDF 标题取自 `kindle_title(上传标题)`，和 send_summaries_kindle.py
     取自 summary H1 略有出入；Tech 那条的全角「：」被 `kindle_title` 折叠成空格：
     `1112 BB Tech CoreWeave平息AI恐惧,Anthropic IPO需求增加`。
     11/10 那批（China Show/Tech/ABC/AC360/NBC）已滑出 D-2 窗口，移到下方历史记录。
     表格时区为 Asia/Shanghai；「发送」时间以 doc/kd 存档写入时间为准。 -->

<!-- 2026-11-12 07:00 定时任务：页面 40 条，11/12 新上架 10 条（约 11 小时音频），全部转译并发出。
     CNN News Central（BV1KZWV65EkA）首次 `bili audio` 下载 90 秒超时，单独重试后成功（08:00）。
     其中 Tech（BV1KTWX6QE2f）与 CNN News Central（BV1cEWX65EBC）在 07:00 扫描时页面还显示
     「22小时前」，被记成 11/13 上架，实际是 11/12 pre-09:00 发布；11/13 补跑时按 11/12 处理。
     11/09 那批已滑出 D-2 窗口，移到下方历史记录。
     表格时区为 Asia/Shanghai；「发送」时间以 doc/kd 存档写入时间为准。 -->

### 历史记录（不属于当前 D-1）

| Kindle 标题 | 上传标题 | BID 链接 | 转译 | 发送 |
|---|---|---|---|---|
| 11/26 BB China Show | 261126 Bloomberg｜The China Show | https://www.bilibili.com/video/BV1ZJyUzfEwu | 是 | 是 2026-11-27 07:06 |
| 11/26 BB Asia Trade P1 | 261126 Bloomberg｜The Asia Trade P1 | https://www.bilibili.com/video/BV16oyUzeENa | 是 | 是 2026-11-27 07:10 |
| 11/26 BB Balance of Power | 261126 Bloomberg Balance of Power | https://www.bilibili.com/video/BV1ndyUzNEGi | 是 | 是 2026-11-27 07:15 |
| 11/26 BB Surveilliance P1 | 261126 Bloomberg Surveilliance P1 | https://www.bilibili.com/video/BV1xiyyzaEYZ | 是 | 是 2026-11-27 07:22 |
| 11/26 BB Breif | 261126 Bloomberg Breif | https://www.bilibili.com/video/BV12iyyzaEUs | 是 | 是 2026-11-27 07:26 |
| 11/25 BB Balance of Power | 261125 Bloomberg Balance of Power | https://www.bilibili.com/video/BV1iKy6ziEfT | 是 | 是 2026-11-26 08:20 |
| 11/25 BB Asia Trade P1 | 261125 Bloomberg｜The Asia Trade P1 | https://www.bilibili.com/video/BV1pvy6z2Edf | 是 | 是 2026-11-26 08:20 |
| 11/25 BB China Show | 261125 Bloomberg｜The China Show | https://www.bilibili.com/video/BV14uyrzWEgj | 是 | 是 2026-11-26 08:20 |
| 11/25 BB Tech | 261125 Bloomberg Tech | https://www.bilibili.com/video/BV1pvy6z2EBj | 是 | 是 2026-11-26 08:20 |
| 11/25 BB Surveilliance P1 | 261125 Bloomberg Surveilliance P1 | https://www.bilibili.com/video/BV18ByzzdE9z | 是 | 是 2026-11-26 08:20 |
| 11/24 BB China Show P1 | 261124 Bloomberg｜The China Show P1 | https://www.bilibili.com/video/BV1cL1FzAENi | 是 | 是 2026-11-25 08:41 |
| 11/24 BB Asia Trade | 261124 Bloomberg｜The Asia Trade | https://www.bilibili.com/video/BV1tc1FzrETc | 是 | 是 2026-11-25 08:41 |
| 11/24 BB Surveilliance P1 | 261124 Bloomberg Surveilliance  P1 | https://www.bilibili.com/video/BV1JuydzSEeS | 是 | 是 2026-11-25 08:41 |
| 11/24 BB Breif | 261124 Bloomberg Breif | https://www.bilibili.com/video/BV1mRyRzFEP1 | 是 | 是 2026-11-25 08:41 |
| 11/20 BB Tech：Anthropic纳斯达克IPO创纪录,估值约2万亿美元 | 261120 Bloomberg Tech：Anthropic纳斯达克IPO创纪录，估值约2万亿美元 | https://www.bilibili.com/video/BV1fRyWzZEHw | 是 | 是 2026-11-21 07:09 |
| 11/19 BB Breif | 261119 Bloomberg Breif | https://www.bilibili.com/video/BV1FBsv6hEcv | 是 | 是 2026-11-21 07:09 |
| 11/19 BB Balance of Power | 261119 Bloomberg Balance of Power | https://www.bilibili.com/video/BV1dvsb6MEXP | 是 | 是 2026-11-20 07:10 |
| 11/19 BB Tech | 261119 Bloomberg Tech | https://www.bilibili.com/video/BV1dvsb6MELk | 是 | 是 2026-11-20 07:09 |
| 11/18 BB Asia Trade P1 | 261118 Bloomberg｜The Asia Trade P1 | https://www.bilibili.com/video/BV1NdsS6LEF9 | 是 | 是 2026-11-19 07:42 |
| 11/18 BB China Show P1 | 261118 Bloomberg｜The China Show P1 | https://www.bilibili.com/video/BV1T2sm6CEnH | 是 | 是 2026-11-19 07:42 |
| 11/18 BB Asia Trade P2 | 261118 Bloomberg｜The Asia Trade P2 | https://www.bilibili.com/video/BV1eYsm6pETr | 是 | 是 2026-11-19 07:42 |
| 11/18 BB Surveillance 财经观察 P2 | 261118 Bloomberg Surveillance 财经观察 P2 | https://www.bilibili.com/video/BV1ows269EUH | 是 | 是 2026-11-19 07:42 |
| 11/18 BB Tech | 261118 Bloomberg Tech | https://www.bilibili.com/video/BV1fZs164Evi | 是 | 是 2026-11-19 07:42 |
| 11/18 BB Surveillance 财经观察 P1 | 261118 Bloomberg Surveillance 财经观察 P1 | https://www.bilibili.com/video/BV1kvs26wE7N | 是 | 是 2026-11-19 07:42 |
| 11/16 BB China Show P1 | 261116 Bloomberg｜The China Show P1 | https://www.bilibili.com/video/BV1DPsK6cEi8 | 是 | 是 2026-11-17 07:23 |
| 11/16 BB Asia Trade P2 | 261116 Bloomberg｜The Asia Trade P2 | https://www.bilibili.com/video/BV19Dsc6WETu | 是 | 是 2026-11-17 07:23 |
| 11/16 BB Asia Trade P1 | 261116 Bloomberg｜The Asia Trade P1 | https://www.bilibili.com/video/BV13Rsc6QEMX | 是 | 是 2026-11-17 07:23 |
| 11/16 BB Weekend | 261116 Bloomberg Weekend | https://www.bilibili.com/video/BV188WZ63E4M | 是 | 是 2026-11-17 07:23 |
| 11/15 BB Weekend | 261115 Bloomberg Weekend | https://www.bilibili.com/video/BV1tVsJ6aEYV | 是 | 是 2026-11-16 07:17 |
| 11/13 BB Wall Street Week | 261113 Bloomberg Wall Street Week | https://www.bilibili.com/video/BV1EgsE61E3R | 是 | 是 2026-11-16 07:17 |
| 11/13 BB Money | 261113 Bloomberg Money | https://www.bilibili.com/video/BV1Zfs36ZETi | 是 | 是 2026-11-15 07:18 |
| 11/14 BB ABC World News Tonight | 261114 ABC World News Tonight | https://www.bilibili.com/video/BV1r6Wk6EEkU | 是 | 是 2026-11-15 07:19 |
| 11/14 BB Tech | 261114 Bloomberg Tech | https://www.bilibili.com/video/BV1WLWC6sEni | 是 | 是 2026-11-15 07:19 |
| 11/13 BB Asia Trade | 261113 Bloomberg｜The Asia Trade P2 | https://www.bilibili.com/video/BV1QmWi6JE4i | 是 | 是 2026-11-14 09:54 |
| 11/13 BB Asia Trade | 261113 Bloomberg｜The Asia Trade P1 | https://www.bilibili.com/video/BV1SQWi62ECF | 是 | 是 2026-11-14 09:54 |
| 11/13 BB China Show | 261113 Bloomberg｜The China Show P2 | https://www.bilibili.com/video/BV1eWWq6REBk | 是 | 是 2026-11-14 09:46（既有 PDF/当时存档；同名 P1 于 11/15 覆盖存档时间后，最终 verify 保守显示“否”） |
| 11/13 BB China Show | 261113 Bloomberg｜The China Show P1 | https://www.bilibili.com/video/BV15xWq6WEFt | 是 | 是 2026-11-15 07:19 |
| 11/13 BB ABC World News Tonight【中英】 | 261113 ABC World News Tonight【中英】 | https://www.bilibili.com/video/BV1WFWv6YEnT | 是 | 是 2026-11-15 07:19 |
| 11/13 BB Surveillance 财经观察P2 | 261113 Bloomberg Surveillance 财经观察P2 | https://www.bilibili.com/video/BV1SSWe6gELR | 是 | 是 2026-11-14 09:40 |
| 11/13 BB Surveillance 财经观察P1 | 261113 Bloomberg Surveillance 财经观察P1 | https://www.bilibili.com/video/BV1gsWY6BEFM | 是 | 是 2026-11-14 09:32 |
| 11/13 BB ABC World News Tonight | 261113 ABC World News Tonight | https://www.bilibili.com/video/BV1TeWv6gEag | 是 | 是 2026-11-15 07:19 |
| 11/12 BB CNN News -The Lead | 261112 CNN News -The Lead | https://www.bilibili.com/video/BV1DyWR6PELf | 是 | 是 2026-11-13 09:20 |
| 11/12 BB China Show | 261112 Bloomberg｜The China Show P1 | https://www.bilibili.com/video/BV1fpWX66EBH | 是 | 是 2026-11-13 09:27 |
| 11/12 BB China Show | 261112 Bloomberg｜The China Show | https://www.bilibili.com/video/BV1qTW966EEG | 是 | 是 2026-11-13 09:27 |
| 11/12 BB Asia Trade | 261112 Bloomberg｜The Asia Trade | https://www.bilibili.com/video/BV1qTW966EDw | 是 | 是 2026-11-13 09:32 |
| 11/12 BB Balance of Power | 261112 Bloomberg Balance of Power | https://www.bilibili.com/video/BV1qTW966Ez1 | 是 | 是 2026-11-13 09:37 |
| 11/12 BB ABC World News Tonight【Cut黄】 | 261112 ABC World News Tonight【Cut黄】 | https://www.bilibili.com/video/BV1HzW96UEtR | 是 | 是 2026-11-13 09:39 |
| 11/12 BB Surveillance 财经观察 P2 | 261112 Bloomberg Surveillance 财经观察 P2 | https://www.bilibili.com/video/BV1nkW962EsU | 是 | 是 2026-11-13 09:45 |
| 11/12 BB Surveillance 财经观察 | 261112 Bloomberg Surveillance 财经观察 | https://www.bilibili.com/video/BV1tEWS62EzZ | 是 | 是 2026-11-13 09:50 |
| 11/12 BB NBC Morning News NOW | 261112 NBC  Morning News NOW | https://www.bilibili.com/video/BV1nBWQ6rE3P | 是 | 是 2026-11-13 09:57 |
| 11/12 BB Tech ：CoreWeave平息AI恐惧,Anthropic IPO需求增加 | 261112 Bloomberg Tech ：CoreWeave平息AI恐惧，Anthropic IPO需求增加 | https://www.bilibili.com/video/BV1KTWX6QE2f | 是 | 是 2026-11-13 10:01（PDF/邮件标题里全角冒号被折叠成空格） |
| 11/12 BB CNN News Central | 261112 CNN News Central | https://www.bilibili.com/video/BV1cEWX65EBC | 是 | 是 2026-11-13 10:05 |
| 11/11 BB China Show | 261111 Bloomberg｜The China Show | https://www.bilibili.com/video/BV1wNW26fEb3 | 是 | 是 2026-11-12 07:11 |
| 11/11 BB CNN News -Anderson Cooper 360 | 261111 CNN News -Anderson Cooper 360 | https://www.bilibili.com/video/BV1uaW263ECn | 是 | 是 2026-11-12 07:14 |
| 11/11 BB Asia Trade | 261111 Bloomberg｜The Asia Trade | https://www.bilibili.com/video/BV1fUWy6DEv3 | 是 | 是 2026-11-12 07:24 |
| 11/11 BB Tech | 261111 Bloomberg Tech | https://www.bilibili.com/video/BV1XAW163EMt | 是 | 是 2026-11-12 07:28 |
| 11/11 BB ABC World News Tonight【中英】 | 261111 ABC World News Tonight【中英】 | https://www.bilibili.com/video/BV131W16kEkH | 是 | 是 2026-11-12 07:31 |
| 11/11 BB ABC World News Tonight | 261111 ABC World News Tonight | https://www.bilibili.com/video/BV1WMWj6LEaS | 是 | 是 2026-11-12 07:33 |
| 11/11 BB Balance of Power | 261111 Bloomberg Balance of Power | https://www.bilibili.com/video/BV1f7Wj6MEQy | 是 | 是 2026-11-12 07:39 |
| 11/10 BB Brief | 261110 Bloomberg Brief | https://www.bilibili.com/video/BV1ndWj6VEd3 | 是 | 是 2026-11-12 07:43 |
| 11/11 BB Surveillance 财经观察 | 261111 Bloomberg Surveillance 财经观察 | https://www.bilibili.com/video/BV1m6Wj6pEUY | 是 | 是 2026-11-12 07:56 |
| 11/11 BB CNN News Central | 261111 CNN News Central | https://www.bilibili.com/video/BV1KZWV65EkA | 是 | 是 2026-11-12 08:00 |
| 11/10 BB China Show | 261110 Bloomberg｜The China Show | https://www.bilibili.com/video/BV1SsWg6uEQN | 是 | 是 2026-11-11 07:15 |
| 11/10 BB Tech | 261110 Bloomberg Tech | https://www.bilibili.com/video/BV1SsWg6uEa8 | 是 | 是 2026-11-11 07:19 |
| 11/10 BB ABC World News Tonight | 261110 ABC World News Tonight | https://www.bilibili.com/video/BV1TyWT6fENe | 是 | 是 2026-11-11 07:21 |
| 11/10 BB CNN News -Anderson Cooper 360 | 261110 CNN News -Anderson Cooper 360 | https://www.bilibili.com/video/BV1tsWM6aEyt | 是 | 是 2026-11-11 07:24 |
| 11/10 BB NBC Morning News NOW | 261110 NBC  Morning News NOW | https://www.bilibili.com/video/BV1hYWN6bEUt | 是 | 是 2026-11-11 07:31 |
| 11/09 BB Asia Trade | 261109 Bloomberg｜The Asia Trade | https://www.bilibili.com/video/BV1aVWb68Edc | 是 | 是 2026-11-10 08:58 |
| 11/09 BB China Show | 261109 Bloomberg｜The China Show | https://www.bilibili.com/video/BV1nXWx6KEKb | 是 | 是 2026-11-10 09:08 |
| 11/09 BB 采访：米塔尔与印度电信崛起 | 261109 Bloomberg 采访：米塔尔与印度电信崛起 | https://www.bilibili.com/video/BV1UhWW6kEtN | 是 | 是 2026-11-10 09:11 |
| 11/09 BB CNN News -Anderson Cooper 360 | 261109 CNN News -Anderson Cooper 360 | https://www.bilibili.com/video/BV1uJWb6xEYC | 是 | 是 2026-11-10 09:15 |
| 11/09 BB Weekend | 261109 Bloomberg Weekend | https://www.bilibili.com/video/BV1AKWx6BEKp | 是 | 是 2026-11-09 09:40 |
| 11/08 BB Wall Street Week | 261107 Bloomberg Wall street week | https://www.bilibili.com/video/BV18jW76ZE4f | 是 | 是 2026-11-09 09:44 |
| 11/08 BB Money | 261107 Bloomberg Money | https://www.bilibili.com/video/BV1TPWE6dEKV | 是 | 是 2026-11-09 08:59 |
| 11/08 BB Weekend | 261107 Bloomberg Weekend | https://www.bilibili.com/video/BV1oK446TEW9 | 是 | 是 2026-11-09 08:59 |
| 11/08 BB CNN News -Anderson Cooper 360 | 261108 CNN News -Anderson Cooper 360 | https://www.bilibili.com/video/BV18jW76ZEBv | 是 | 是 2026-11-09 09:44 |
| 11/08 BB CNN News -The Source | 261108 CNN News -The Source | https://www.bilibili.com/video/BV1AQ4x6mEgg | 是 | 是 2026-11-10 08:49 |

### 其他有用路径

- 原始转录：`doc/video/bili/<BV>/text/transcript.txt`
- 摘要：`doc/video/bili/<BV>/text/summary.md`
- PDF：`doc/video/bili/<BV>/text/<Kindle 标题>.pdf`
- Kindle 存档：`doc/kd/<Kindle 标题>.md`（旧文件是 `Bloomberg <上传标题>.md`）
- 计划任务日志：`tmp/daily-bb-logs/<时间戳>.stdout.log`（阶段行）、`.agent-N.log`（agent 全过程）
- 本次抓取：`tmp/bili_uploads.json`；标题缓存：`tmp/bili_titles.json`
- 受版本管理的入口脚本见本文开头的「稳定产物清单」

### 更新记录

| 日期 | 改动 | 解决的问题 |
|---|---|---|
| 2026-11-27 | `verify_videos.py --json`；`run.ps1` 只读 JSON | PS 5.1 用 GBK 解码 UTF-8，中文单元格匹配恒失败 → 假失败 exit 4 |
| 2026-11-27 | 新增 `skill/scripts/run_batch.py`，禁止现场写批量脚本 | 每天一个新脚本、每个都可能带新 bug |
| 2026-11-27 | `send_summaries_kindle.py` 从 `tmp/` 移入 `skill/scripts/` | `tmp/` 被清理后标题规则与补发能力丢失 |
| 2026-11-27 | 明确「执行环境 = PS 5.1、文件必须 BOM+CRLF」 | 11/23~11/26 的 0 字节日志与 `ParserError` |
| 2026-11-27 | 发送幂等规则（`already_sent`） | 重试链路可能把同一期发两遍 |
| 2026-11-27 | 日期冲突改为「记录不阻塞」 | 定时任务无人可问，原规则会让 agent 卡住或自行决策 |
| 2026-11-28 | 修复 `run_batch.py` 的 `date_conflict()` 正则取值 | `m.group(3)` 读取只有两组的正则 → `IndexError: no such group`，首轮转写后、发信前中止 |
