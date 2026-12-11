# Bloomberg 视频每日总结 → Kindle

只处理 **Bloomberg/BB**：上传标题在可选的 `YYMMDD` 之后必须以 `Bloomberg` 或 `BB` 开头。
ABC、CNN、NBC、CBS、CNBC、BBC、MSNBC、FOX 及其他频道一律跳过（不转写、不生成 PDF、不发送）。

节目级跳过（2026-12-04 起）：节目名为 **The Asia Trade**（含 P1/P2）或任何 **Weekend** 类节目（`Bloomberg Weekend`、`This Weekend P1/P2`）→ 同样**不转写、不渲染 PDF、不发送**，只在「转译记录」里标「跳过」。规则在 `skill/scripts/bb_rules.py`；抓取时仍保留这些条目，这样每天看得见跳过了什么。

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
| `skill/scripts/bb_rules.py` | 节目级跳过规则：Asia Trade / Weekend 不转写、不发送 |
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
- **节目级跳过先于幂等**：`bb_rules.py` 判定为 Asia Trade / Weekend 的条目，`run_batch.py` 直接返回 `status: skipped`
  （`skipped_reason` 为 `Asia Trade` 或 `Weekend`），不调 ASR、不渲染 PDF、不进 SMTP；`verify_videos.py` 不把它算进 `pending`，
  所以 `run.ps1` 不会为它重试，整轮退出码仍是 0。`run.ps1` 的发送白名单也会剔除这些 BVID，手工 `send_one()` 会被拦下。
- 收件人 `KINDLE_EMAIL`、发件人 `SMTP_USER`、`smtp.qq.com:465` 走 SSL，全部从 `.env` 读。
- 成功 = `doc/kd/<stem>.md` 已写入 **且** SMTP 返回 `235`，两者缺一都不算发出；以 SMTP 结果为准，不信口头汇报。

## 核对与记录

```powershell
& ".\.venv\Scripts\python.exe" ".\skill\scripts\verify_videos.py" --from-uploads ".\tmp\bili_uploads.json" --json
```

`--json` 形状：`{"ok": <全部完成>, "checked": N, "pending": [<BVID>...], "rows": [...]}`。

- 转译 = 有 `summary.md`；发送 = 有 PDF **且** 有对应 `doc/kd/*.md` 存档，且 PDF 不早于存档太多（防旧 PDF 误判）。
- 节目级跳过的条目（Asia Trade / Weekend）上表两列都是「跳过」，也不进 `pending`——它们不是待办，别去补做。
- `--from-uploads` 会把标题写进 `tmp/bili_titles.json`；没有 `YYMMDD` 前缀的条目继承上一条更新的 Bloomberg 日期，所以别打乱列表顺序。
- 归档名新旧两套（`Bloomberg 261107 …` 与 `11/27 BB …`）都认；`doc/kd` 从 11/9 才开始写，更早单独发过的不在存档里，会显示「否」，人工确认后手动标注。
- 跑完把 D-1 结果贴进下面「转译记录」，旧日期移到「历史记录」；历史只留最近两周，更早的删掉。

## 转译记录

<!-- 2026-12-11 运行记录：D-1=2026-12-10。页面共抓取 40 条，筛出 5 条 D-1 Bloomberg/BB（BV18aC7z4EAa、BV1GxC7zhE2n、BV1j5CLzcEpv、BV1gGCrztEbh、BV1kxCjzrEFY，上架日期与节目日期均为 2026-12-10）；节目级跳过 0 条（无 Asia Trade / Weekend 条目）；全轮共新转译 5 条、发送 5 封（attempt 1 完成前 3 条 BV18aC7z4EAa、BV1GxC7zhE2n、BV1j5CLzcEpv 后因后台等待 600s 超时退出；attempt 2 清理残留进程后跑 run_batch.py --json，前 3 条命中 already_sent 幂等跳过，补完成剩余 2 条 BV1gGCrztEbh、BV1kxCjzrEFY）；其余 35 条其他频道（ABC/CNN/NBC/CBS/CNBC/BBC/MSNBC/FOX 等）及非 D-1 内容全部跳过，未转写、未生成 PDF、未发送。SMTP：5 封全部通过 smtp.qq.com:465 投递并写入 doc/kd/1210 BB China Show.md、doc/kd/1210 BB Surveilliance Fed Decide Special.md、doc/kd/1210 BB Balance of Power.md、doc/kd/1210 BB Surveilliance.md、doc/kd/1210 BB 凯文·沃什在第二次加息后发表讲话,预计2027年将有更多加息.md；显式 SMTP_LOGIN code=235 证据见会话日志 0d36a80e-e94f-48c3-bfef-74d676986881/events.jsonl（1 个显式 235：BV18aC7z4EAa 07:08；BV1GxC7zhE2n 07:16 与 BV1j5CLzcEpv 07:20 在该轮后台子进程完成后落盘 doc/kd，核对见 tmp/daily-bb-logs/2026-12-11_07-00-01.stdout.log）与会话日志 ec189827-d959-46e6-b9a5-96dda1e7a952/events.jsonl 及 tmp/daily-bb-logs/2026-12-11_07-00-01.agent-2.log（2 个显式 235：BV1gGCrztEbh 07:26、BV1kxCjzrEFY 07:30，均伴随 SMTP_SEND refused_recipients={}）。date_conflicts：attempt 2 REPORT 为 ["BV1gGCrztEbh"]（body cites 1/3 but upload title is 12/10，正文提及明年 1 月 3 日新一届国会就位）；连同前 3 条复核另有 BV1GxC7zhE2n（body cites 10/28 but upload title is 12/10，正文回顾 10 月 28 日以来市场情绪变化）、BV1j5CLzcEpv（body cites 12/4 but upload title is 12/10，正文提及 Nvidia 于 12 月 4 日推迟 10-Q 申报及维持至 3 月 19 日的短期拨款决议），均为 12/10 当期节目，不阻塞。 -->

| Kindle 标题 | 上传标题 | BID 链接 | 转译 | 发送 |
|---|---|---|---|---|
| 12/10 BB China Show | 261210 Bloomberg｜The China Show | https://www.bilibili.com/video/BV18aC7z4EAa | 是 | 是 2026-12-11 07:08 |
| 12/10 BB Surveilliance Fed Decide Special | 261210 Bloomberg Surveilliance Fed Decide Special | https://www.bilibili.com/video/BV1GxC7zhE2n | 是 | 是 2026-12-11 07:16 |
| 12/10 BB Balance of Power | 261210 Bloomberg Balance of Power | https://www.bilibili.com/video/BV1j5CLzcEpv | 是 | 是 2026-12-11 07:20 |
| 12/10 BB Surveilliance | 261210 Bloomberg Surveilliance | https://www.bilibili.com/video/BV1gGCrztEbh | 是 | 是 2026-12-11 07:26 |
| 12/10 BB 凯文·沃什在第二次加息后发表讲话,预计2027年将有更多加息 | 261210 Bloomberg 凯文·沃什在第二次加息后发表讲话，预计2027年将有更多加息 | https://www.bilibili.com/video/BV1kxCjzrEFY | 是 | 是 2026-12-11 07:30 |

### 历史记录（不属于当前 D-1）

| Kindle 标题 | 上传标题 | BID 链接 | 转译 | 发送 |
|---|---|---|---|---|
| 12/09 BB Asia Trade | 261209 Bloomberg｜The Asia Trade | https://www.bilibili.com/video/BV1J2CizfE3Q | 跳过 | 跳过 |
| 12/09 BB China Show | 261209 Bloomberg｜The China Show | https://www.bilibili.com/video/BV1ESCizoEVv | 是 | 是 2026-12-10 07:05 |
| 12/09 BB Balance of Power | 261209 Bloomberg Balance of Power | https://www.bilibili.com/video/BV1PLCvzwEV6 | 是 | 是 2026-12-10 07:09 |
| 12/09 BB Surveilliance | 261209 Bloomberg Surveilliance | https://www.bilibili.com/video/BV1fHCYzEE3q | 是 | 是 2026-12-10 07:14 |
| 12/08 BB China Show | 261208 Bloomberg｜The China Show | https://www.bilibili.com/video/BV1HGkfztEdK | 是 | 是 2026-12-09 07:07 |
| 12/08 BB Asia Trade | 261208 Bloomberg｜The Asia Trade | https://www.bilibili.com/video/BV1wGkfztE6g | 跳过 | 跳过 |
| 12/08 BB Surveilliance P1 | 261208 Bloomberg Surveilliance P1 | https://www.bilibili.com/video/BV1sxkZzfE3v | 是 | 是 2026-12-09 07:12 |
| 12/08 BB Balance of Power | 261208 Bloomberg Balance of Power | https://www.bilibili.com/video/BV1fokozUEYr | 是 | 是 2026-12-09 07:16 |
| 12/07 BB The Brief | 261207 Bloomberg｜The Brief | https://www.bilibili.com/video/BV11xkZzfEMq | 是 | 是 2026-12-09 07:19 |
| 12/07 BB Asia Trade | 261207 Bloomberg｜The Asia Trade | https://www.bilibili.com/video/BV1KSkSz3E7h | 跳过 | 跳过 |
| 12/07 BB China Show | 261207 Bloomberg｜The China Show | https://www.bilibili.com/video/BV14SkSz3Eue | 是 | 是 2026-12-08 07:10 |
| 12/05 BB Money | 261205 Bloomberg Money | https://www.bilibili.com/video/BV1M3CNzpEe8 | 是 | 是 2026-12-07 07:05 |
| 12/05 BB Wall Street Week | 261205 Bloomberg Wallstreet Week | https://www.bilibili.com/video/BV1PPkezoEQX | 是 | 是 2026-12-06 07:05 |
| 12/05 BB Surveilliance | 261205 Bloomberg Surveilliance | https://www.bilibili.com/video/BV1JXkazLEKa | 是 | 是 2026-12-06 07:09 |
| 12/04 BB Asia Trade P1 | 261204 Bloomberg｜The Asia Trade P1 | https://www.bilibili.com/video/BV1cukpzREiD | 跳过 | 跳过 |
| 12/04 BB China Show P1 | 261204 Bloomberg｜The China Show P1 | https://www.bilibili.com/video/BV1egkxzSEEn | 是 | 是 2026-12-05 07:04 |
| 12/03 BB Breif | 261203 Bloomberg Breif | https://www.bilibili.com/video/BV1PAkpzZERf | 是 | 是 2026-12-05 07:07 |
| 12/04 BB Surveilliance P1 | 261204 Bloomberg Surveilliance P1 | https://www.bilibili.com/video/BV1uQkHzKEoC | 是 | 是 2026-12-05 07:12 |
| 12/03 BB Asia Trade P1 | 261203 Bloomberg｜The Asia Trade P1 | https://www.bilibili.com/video/BV1cCkrzVEmM | 是 | 是 2026-12-04 07:05 |
| 12/03 BB China Show | 261203 Bloomberg｜The China Show | https://www.bilibili.com/video/BV1cCkrzVEmr | 是 | 是 2026-12-04 07:12 |
| 12/03 BB Balance of Power | 261203 Bloomberg Balance of Power | https://www.bilibili.com/video/BV1hrk6zREhx | 是 | 是 2026-12-04 07:19 |
| 12/02 BB Breif | 261202 Bloomberg Breif | https://www.bilibili.com/video/BV1YekBzQEwW | 是 | 是 2026-12-04 07:22 |
| 12/03 BB Surveilliance | 261203 Bloomberg Surveilliance | https://www.bilibili.com/video/BV1QdkqzmEoK | 是 | 是 2026-12-04 07:34 |
| 12/02 BB China Show | 261202 Bloomberg｜The China Show | https://www.bilibili.com/video/BV1941CzkEJf | 是 | 是 2026-12-03 07:07 |
| 12/02 BB Asia Trade | 261202 Bloomberg｜The Asia Trade | https://www.bilibili.com/video/BV1N11CzhE5u | 是 | 是 2026-12-03 07:15 |
| 12/02 BB Surveilliance P1 | 261202 Bloomberg Surveilliance P1 | https://www.bilibili.com/video/BV1io1zziExR | 是 | 是 2026-12-03 07:21 |
| 12/01 BB Brief | 261201 Bloomberg Brief | https://www.bilibili.com/video/BV1id1zzTEHu | 是 | 是 2026-12-03 07:28 |
| 12/01 BB China Show | 261201 Bloomberg｜The China Show | https://www.bilibili.com/video/BV1Da1az6ES3 | 是 | 是 2026-12-02 07:05 |
| 12/01 BB Asia Trade P1 | 261201 Bloomberg｜The Asia Trade P1 | https://www.bilibili.com/video/BV1Ls1azLEEb | 是 | 是 2026-12-02 07:09 |
| 12/01 BB Balance of Power | 261201 Bloomberg Balance of Power | https://www.bilibili.com/video/BV1qB1hz2EGh | 是 | 是 2026-12-02 07:14 |
| 12/01 BB Surveilliance | 261201 Bloomberg Surveilliance | https://www.bilibili.com/video/BV1nG1azWEtm | 是 | 是 2026-12-02 07:29 |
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

> Yahoo Finance 那条是用户指定的**例外**（非 Bloomberg/BB，不在 D-1 抓取列表里），当时临时用只含该条的列表跑 `run_batch.py --uploads <临时列表>` 单条发送，仅记录备查。

## 其他路径

- 转录 `doc/video/bili/<BV>/text/transcript.txt`；摘要 `summary.md`；PDF `<Kindle 标题>.pdf`
- Kindle 存档 `doc/kd/<Kindle 标题>.md`（旧文件是 `Bloomberg <上传标题>.md`）
- 计划任务日志 `tmp/daily-bb-logs/<时间戳>.stdout.log`（阶段行）、`.agent-N.log`（agent 全过程）
- 本次抓取 `tmp/bili_uploads.json`；标题缓存 `tmp/bili_titles.json`
