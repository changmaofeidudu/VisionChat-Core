![VisionChat-Core：从桌面像素到可核验的回复决策](docs/banner.png)

# VisionChat-Core

[![CI](https://github.com/changmaofeidudu/VisionChat-Core/actions/workflows/ci.yml/badge.svg)](https://github.com/changmaofeidudu/VisionChat-Core/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**基于本地视觉识别（OCR/CV）与多模型路由的非侵入式桌面端智能交互引擎。**

VisionChat-Core 通过 Windows 窗口捕获读取聊天画面，使用 RapidOCR、OpenCV 和规则引擎生成可检查的回复决策。窗口交互使用系统接口和屏幕坐标，无需注入进程、读取目标内存或接入私有协议。社区版 CLI 提供文本回放、截图识别、布局检查与指定窗口抓屏，所有命令都以预演结果为输出。

## 工程亮点

| 问题 | 代码如何处理 |
| --- | --- |
| 跨显示器或分辨率变化导致框选错位 | [calibration.py](src/adapters/calibration.py) 读取窗口 DPI，按客户区像素计算区域。窗口尺寸或 DPI 变化时重做视觉定位，条件允许时用保存的区域比例回退。窗口身份与尺寸复核贯穿抓屏和输入。 |
| 新消息混入、列表滚动或进程重启导致漏回或重回 | [vision.py](src/adapters/vision.py) 和 [im.py](src/adapters/im.py) 使用气泡外观签名比较聊天帧，核验未读数量、会话身份和新增尾部。 [session.py](src/core/session.py) 在决策前查询会话状态。 [store.py](src/core/store.py) 为消息或视觉身份保存内容哈希和发送占位，崩溃后待确认的会话会暂停等待人工核对。 |
| OCR 读不清、话术覆盖不全或高风险关键词 | [handoff_keywords.example.csv](handoff_keywords.example.csv) 定义关键词与转人工原因。OCR 低置信度、方向不明、未命中本地规则且模型不可用时输出人工核对决策。 [llm.py](src/core/llm.py) 支持文本与视觉端点分开配置，并识别模型的转人工标记。 |
| 点击错窗口、覆盖人工草稿或破坏剪贴板 | [paste.py](src/adapters/paste.py) 的兼容输入会核对目标焦点，临时备份并恢复可安全处理的剪贴板格式。 [scheduler.py](src/core/scheduler.py) 提供随机等待区间。参考适配器在输入前核对草稿，在提交前复核窗口与聊天帧，提交后检查回显。 |

视觉识别依赖窗口布局、主题和可见性。换客户端时需要适配区域坐标、气泡样式和输入行为。

## 架构

![从屏幕采集到回复的四步流程](docs/architecture-card.png)

```mermaid
flowchart LR
    A["屏幕区域捕获"] --> B["视觉定位与本地 OCR"]
    B --> C{"会话核验与内容去重"}
    C -->|置信度不足或状态变化| H["暂停 / 转人工 / 重新采样"]
    C -->|核验通过| D{"规则过滤与关键词熔断"}
    D -->|命中转人工规则| H
    D -->|命中 FAQ| F["候选回复"]
    D -->|需要推理| E["LLM 路由：文本或视觉模型"]
    E -->|建议回复| F
    E -->|需人工| H
    E -->|接口异常| G["本地规则回退"]
    G -->|可匹配| F
    G -->|无法匹配| H
    F --> I["Community CLI 输出 JSON"]
    F --> J["输入适配器：节奏、草稿与焦点复核"]
    J --> K["发送并检查屏幕回显"]
    K --> B
```

## 快速开始

Windows 10/11 x64，Python 3.12。以下命令在解压后的仓库根目录用 PowerShell 运行。首次运行 OCR 时，RapidOCR 可能需要下载模型权重。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 cli_demo.py init
.\.venv\Scripts\python.exe -X utf8 cli_demo.py text "物流"
.\.venv\Scripts\python.exe -X utf8 cli_demo.py text "我要退款"
```

两条预演命令分别输出 `reply` 和 `handoff`。初始化会从 `config.example.json` 和两个 CSV 示例创建 `.visionchat/config/` 下的本地配置。修改本地副本即可定制话术和转人工词，重复初始化会保留已有文件。

```powershell
# Windows 客户区像素坐标。标题、进程和聊天区坐标替换为你的测试窗口数据。
.\.venv\Scripts\python.exe -X utf8 cli_demo.py capture --title "示例聊天" --process "ChatDemo.exe" --region 200 120 900 620

# 使用已裁出的聊天区截图，输出 OCR 行与最后一条消息的预演判断。
.\.venv\Scripts\python.exe -X utf8 cli_demo.py image sample-chat.png

# 使用完整窗口截图，尝试定位七个区域。未找到时 boxes 为 null。
.\.venv\Scripts\python.exe -X utf8 cli_demo.py layout sample-window.png --dpi 144
```

如需体验云模型，将本地 `config.json` 中的 `models.enabled` 设为 `true`，填写文本接口的 `base_url` 和 `model`。在当前会话里通过 `VISIONCHAT_TEXT_API_KEY` 提供密钥，然后加上 `--cloud`。图片路由可进一步配置 `vision_enabled`、`vision_base_url`、`vision_model` 和 `VISIONCHAT_VISION_API_KEY`，再用 `text "请描述这张图" --media sample.png --cloud` 测试。云端推理会发送所需文本，显式指定 `--media` 时还会发送该图片。

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest -q
```

## Community 与 Pro 商业工作台

| 能力 | Community | Pro 商业工作台 |
| --- | --- | --- |
| 本地 OCR、视觉定位、规则与模型路由 | 核心源码、单元测试 | 集成在可视化接待流程中 |
| 运行方式 | CLI 调试与预演、Windows 输入适配器参考实现 | 零代码工作台、可视化接待与人工跟进 |
| 窗口校准 | 客户区坐标、DPI 分析、截图布局检查 | 一键框选校准 |
| 话术更新 | 修改本地 CSV 后重新预演 | 当前工作台支持运行时重载话术。多店铺配置与热更新按定制范围确认 |
| 异常处理 | 会话暂停、发送限额、SQLite 状态 | 连续异常可暂停托管并提示。7×24 小时异常守护的部署与值守范围按方案确认 |

![Pro 接待工作台实拍，品牌标识已脱敏](docs/pro-dashboard-preview.png)

## English summary

VisionChat-Core is a Windows-oriented, non-intrusive desktop chat interaction engine. It combines local OCR and computer vision with rule-first routing, optional text and vision models, and SQLite-backed delivery state. The MIT-licensed Community edition includes a preview CLI and a Windows input adapter reference. The commercial Pro workbench provides a visual operator workflow with in-app calibration and manual handoff.

## 商业版获取 / 定制开发 / 技术交流

- **商业版获取** · 备注「Pro 演示」，可了解工作台、报价及适配范围。
- **定制开发** · 可附应用类型、典型截图及期望工作流程。
- **技术交流** · 欢迎在 GitHub 提交 Issue，分享可复现的最小样例。

商务邮箱： [feiduxiaodu@gmail.com](mailto:feiduxiaodu@gmail.com)

<img src="docs/contact-qr.png" alt="微信商务联系二维码" width="240">
