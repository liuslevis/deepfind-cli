# Bloomberg 视频每日总结 → Kindle

只处理 **Bloomberg/BB**：上传标题在可选的 `YYMMDD` 之后必须以 `Bloomberg` 或 `BB` 开头。
ABC、CNN、NBC、CBS、CNBC、BBC、MSNBC、FOX 及其他频道一律跳过（不转写、不生成 PDF、不发送）。

只处理**上架日期 = D-1** 的视频；当天、D-2 及更早的不处理，也不补发 D-1 以外的条目。
每次执行完都要更新文末「转译记录」。

## 每天怎么跑

定时：Windows 计划任务 `DeepFind Daily BB News`，每天 07:00（Asia/Shanghai），
入口 `scheduled-tasks/daily-bb-news/run.ps1`（按「抓取 → 检测 → agent 复核 → 幂等发送 → 核对 → 重试」跑）。
agent 默认由 Copilot CLI 驱动（`copilot -p --model gemini-4-carbon --allow-all`），换模型用 `run.ps1 -Model <id>`；
切回 DeepSeek 用 `run.ps1 -Agent dsh`（长期切回就把 `run.ps1` 里 `$Agent` 默认值改成 `'dsh'`）。

手动等价（仓库根目录，三步）：

```powershell
# 1. 抓 D-1 列表（opencli 读投稿页，只留 D-1 的 Bloomberg/BB）
& ".\.venv\Scripts\python.exe" ".\skill\scripts\fetch_uploads.py"

# 2. 看它打算做什么（不转写、不发信）
& ".\.venv\Scripts\python.exe" ".\skill\scripts\run_batch.py" --dry-run

# 3. 转写 → 质检 → 渲染 → 幂等发送 → 归档
& ".\.venv\Scripts\python.exe" ".\skill\scripts\run_batch.py" --json
```

一条都没抓到就报「昨天没有 Bloomberg/BB 上传」并结束，不碰其他日期或频道。

前提：Chrome 开着且 `opencli doctor` 显示 connected、`http://127.0.0.1:62000/api/health` 正常、
`.env` 里的 SMTP/Kindle 配置有效、`copilot` 在 PATH 上且已登录（`-Agent dsh` 时改为 `dsh` 可用且 `.env` 有 `DEEPSEEK_API_KEY`）。

退出码：`run_batch.py` 0 全完成 / 2 摘要没过质检 / 3 SMTP 失败 / 1 异常；
`run.ps1` 0 完成 / 1 预检或抓取失败 / 4 重试后仍有待办。
排查：`Get-ScheduledTaskInfo "DeepFind Daily BB News"` → 最新 `tmp/daily-bb-logs/<时间戳>.stdout.log`
的 stage 行（`preflight` / `fetch` / `attention` / `agent` / `verify`）→ 手动 `powershell.exe -File scheduled-tasks\daily-bb-news\run.ps1 -CheckOnly` 复现。

## 环境约定

- 计划任务用 **Windows PowerShell 5.1** 跑 `.ps1`：文件存 **UTF-8 带 BOM + CRLF**；可执行文件与括号表达式不要连写（`& $cmd (Join-Path ...)`），参数先放变量。
- 判状态一律用 `verify_videos.py --json`，不要解析中文表格。
- 不临时写批量脚本：要改行为就改 `skill/scripts/run_batch.py`，先 `--dry-run` 验一遍。

## 稳定入口（别依赖 tmp/）

| 文件 | 用途 |
|---|---|
| `skill/scripts/fetch_uploads.py` | opencli 抓投稿页，筛 D-1 的 Bloomberg/BB，写 `tmp/bili_uploads.json` |
| `skill/scripts/run_batch.py` | 批量执行：转写 → 质检 → 渲染 → 幂等发送 → 归档 |
| `skill/scripts/send_summaries_kindle.py` | 标题映射 `kindle_title()`、单条补发 `send_one()` |
| `skill/scripts/verify_videos.py` | 只读核对，`--json` 给机器可读状态 |
| `scheduled-tasks/daily-bb-news/` | `run.ps1` / `prompt.txt` / `task.xml` |

## 已知限制

1. 取列表用 opencli 抓页面，不用 `bili user-videos`（未登录会 412）。
2. 标题里的 `YYMMDD` 是**节目日期**，上架日期看页面相对时间（`18小时前` / `昨天 07:56` / `11月6日`）；两者不一致是常态，判断 D-1 用上架日期。
3. `send_kindle` 工具在这台机器上必定 `[Errno 13] Permission denied`，不要重试；发送统一走 `run_batch.py`（工作目录渲染 PDF 后直调 `send_kindle._deliver`）。
4. `bili_summary` 有 `summary.md` 缓存，重做要传 `refresh=True`。
5. SMTP 可能 535 限频：每封最多重试 1 次、间隔 60 秒；仍失败就停，之后重跑 `run_batch.py` 补发（幂等，不会重发）。

## 转写与质检

`run_batch.py` 自动完成：转写 → 质检 → 渲染 PDF → 幂等检查 → 发送 → 归档。

质检四条（不过关自动 `refresh=True` 重做一次，仍不过则**不发**，退出码 2）：

- 首行是 `# <标题>`；
- 有「摘要」「要点」这类小节，中文正文充足；
- 没有 `We need ...` / `Need ...` 这类英文思考残留；
- 正文日期与标题 `YYMMDD` 不一致**不阻塞**，记进 `date_conflicts` 并在记录里标注；只有「正文明显是另一期节目」才停下来问人。

## 发送规则

- **PDF 文件名 = 邮件标题 = Kindle 标题**：`MM/DD BB <节目名> [P1/P2]`，转换在 `send_summaries_kindle.py::kindle_title()`。
  例：`261109 Bloomberg Weekend` → `11/09 BB Weekend`；`261109 Bloomberg｜The Asia Trade P2` → `11/09 BB Asia Trade P2`；
  标题不是 `YYMMDD` 开头（如 `Bloomberg Surveillance 1106`）→ `BB Surveillance 1106`，**不要编造日期**。
- 只有上传标题明确出现 `P1` / `P2` 才追加分集标记，不从正文猜。
- **幂等（硬规则）**：`doc/kd/<Kindle 标题>.md` 不存在，或已明显旧于当前 PDF（`pdf.mtime >= archive.mtime - 300s`）时才发送；
  满足「已发」就只补记录、不发信。
- 收件人 `KINDLE_EMAIL`、发件人 `SMTP_USER`、`smtp.qq.com:465` 走 SSL，全部从 `.env` 读。
- 成功 = `doc/kd/<stem>.md` 已写入 **且** SMTP 返回 `235`，两者缺一都不算发出；以 SMTP 结果为准，不信口头汇报。

## 核对与记录

```powershell
& ".\.venv\Scripts\python.exe" ".\skill\scripts\verify_videos.py" --from-uploads ".\tmp\bili_uploads.json" --json
```

`--json` 形状：`{"ok": <全部完成>, "checked": N, "pending": [<BVID>...], "rows": [...]}`。

- 转译 = 有 `summary.md`；发送 = 有 PDF **且** 有对应 `doc/kd/*.md` 存档，且 PDF 不早于存档太多（防旧 PDF 误判）。
- `--from-uploads` 会把标题写进 `tmp/bili_titles.json`；没有 `YYMMDD` 前缀的条目继承上一条更新的 Bloomberg 日期，所以别打乱列表顺序。
- 归档名新旧两套（`Bloomberg 261107 …` 与 `11/27 BB …`）都认；`doc/kd` 从 11/9 才开始写，更早单独发过的不在存档里，会显示「否」，人工确认后手动标注。
- 跑完把 D-1 结果贴进下面「转译记录」，旧日期移到「历史记录」；历史只留最近两周，更早的删掉。

## 转译记录

<!-- 2026-12-02 运行记录：D-1=2026-12-01。页面共 40 条，抓取筛出 4 条 Bloomberg/BB（D-1 4 条）；累计新转译 4 条、发送 4 封（首轮完成前 3 条转译与发送，第 4 条 BV1nG1azWEtm 因 02:23:27 长视频转写耗时触发等待超时；次轮按幂等跳过已发 3 条，仅补完成第 4 条摘要、PDF、发送与归档）；其余 36 条其他频道（ABC/CNN/NBC/CBS/CNBC/BBC/MSNBC/FOX 等）及非 D-1 内容全部跳过，未转写、未生成 PDF、未发送。SMTP：共 4 次 235（smtp.qq.com），证据见 tmp/daily-bb-logs/run_batch_1202.log（3 个 235）与 tmp/daily-bb-logs/run_batch_1202_2.log、2026-12-02_07-00-01.agent-2.log（1 个 235）。date_conflicts：BV1qB1hz2EGh（body cites 12/11 but upload title is 12/01，正文提及 12/11 政府拨款截止与 12/7 人事日程，实为当期节目，不阻塞）、BV1nG1azWEtm（body cites 12/10 but upload title is 12/01，正文提及 12/3 听证、12/9 议息与 12/10 日程，实为当期节目，不阻塞）。 -->

| Kindle 标题 | 上传标题 | BID 链接 | 转译 | 发送 |
|---|---|---|---|---|
| 12/01 BB China Show | 261201 Bloomberg｜The China Show | https://www.bilibili.com/video/BV1Da1az6ES3 | 是 | 是 2026-12-02 07:05 |
| 12/01 BB Asia Trade P1 | 261201 Bloomberg｜The Asia Trade P1 | https://www.bilibili.com/video/BV1Ls1azLEEb | 是 | 是 2026-12-02 07:09 |
| 12/01 BB Balance of Power | 261201 Bloomberg Balance of Power | https://www.bilibili.com/video/BV1qB1hz2EGh | 是 | 是 2026-12-02 07:14 |
| 12/01 BB Surveilliance | 261201 Bloomberg Surveilliance | https://www.bilibili.com/video/BV1nG1azWEtm | 是 | 是 2026-12-02 07:29 |

### 历史记录（不属于当前 D-1）

| Kindle 标题 | 上传标题 | BID 链接 | 转译 | 发送 |
|---|---|---|---|---|
| 11/30 BB Asia Trade | 261130 Bloomberg｜The Asia Trade | https://www.bilibili.com/video/BV1gT1QzbEBz | 是 | 是 2026-12-01 07:07 |
| 11/30 BB China Show | 261130 Bloomberg｜The China Show | https://www.bilibili.com/video/BV1gT1QzbEXM | 是 | 是 2026-12-01 07:15 |
| 11/30 BB This Weekend P2 | 261130 Bloomberg This Weekend p2 | https://www.bilibili.com/video/BV1Ku1mzrEL1 | 是 | 是 2026-12-01 07:24 |
| 11/29 BB - Next Africa | 261129 Bloomberg - Next Africa | https://www.bilibili.com/video/BV12m1Vz2EU9 | 是 | 是 2026-11-30 07:04 |
| 11/29 BB This Weekend P1 | 261129 Bloomberg This Weekend p1 | https://www.bilibili.com/video/BV19u1Gz9Er2 | 是 | 是 2026-11-30 07:08 |
| 11/27 BB Daybreak Eruop | 261127 Bloomberg Daybreak Eruop | https://www.bilibili.com/video/BV1kH1KzHE6Y | 是 | 是 2026-11-29 07:36 |
| 11/27 BB Breif | 261127 Bloomberg Breif | https://www.bilibili.com/video/BV1Es1PzrERg | 是 | 是 2026-11-29 07:41 |
| 11/28 Yahoo Finance ：Market Hang 人工智能贸易是否已改变？ | 261128 Yahoo Fiance ：Market Hang 人工智能贸易是否已改变？ | https://www.bilibili.com/video/BV1Js1PzrEyZ | 是 | 是 2026-11-29 08:08 |
| 11/27 BB China Show P1 | 261127 Bloomberg｜The China Show P1 | https://www.bilibili.com/video/BV18J1Wz2EcT | 是 | 是 2026-11-28 07:06 |
| 11/27 BB Asia Trade | 261127 Bloomberg｜The Asia Trade | https://www.bilibili.com/video/BV18J1Wz2EgF | 是 | 是 2026-11-28 07:13 |
| 11/26 BB Daybreak Eruop | 261126 Bloomberg Daybreak Eruop | https://www.bilibili.com/video/BV11N1pzTERT | 是 | 是 2026-11-28 07:17 |
| 11/26 BB -The Pulse | 261126 Bloomberg -The Pulse | https://www.bilibili.com/video/BV1KN1pzME9p | 是 | 是 2026-11-28 07:21 |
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

> Yahoo Finance 那条是用户指定的**例外**（非 Bloomberg/BB，不在 D-1 抓取列表里），当时临时用只含该条的列表跑 `run_batch.py --uploads <临时列表>` 单条发送，仅记录备查。

## 其他路径

- 转录 `doc/video/bili/<BV>/text/transcript.txt`；摘要 `summary.md`；PDF `<Kindle 标题>.pdf`
- Kindle 存档 `doc/kd/<Kindle 标题>.md`（旧文件是 `Bloomberg <上传标题>.md`）
- 计划任务日志 `tmp/daily-bb-logs/<时间戳>.stdout.log`（阶段行）、`.agent-N.log`（agent 全过程）
- 本次抓取 `tmp/bili_uploads.json`；标题缓存 `tmp/bili_titles.json`
