# 智能作业初批系统

拍照交作业，AI 先过一遍。

## 功能

- 手写作业图片 OCR 识别（Qwen-VL）
- 逐题自动判分（DeepSeek + SymPy 本地验算）
- 智能批改评语生成
- 模型结果与本地验算冲突时自动标记待复核
- 完整 Agent 对话历史可导出

## 环境配置

```bash
# 激活虚拟环境
conda activate ai_agent_work

# 安装依赖
pip install -r requirements.txt

# 配置 API Key
cp .env.example .env
# 编辑 .env 填入你的 API Key
```

## 运行

### Web UI 模式
```bash
python app.py
# 访问 http://localhost:7860
```

### CLI 模式
```bash
python main.py path/to/homework.jpg
python main.py path/to/homework.jpg -o result.json
```

## 项目结构

```
workspace/
├── app.py              # Web UI (Gradio)
├── main.py             # CLI 入口
├── config/             # 配置文件
├── agents/             # 三个 Agent 实现
├── skills/             # 三类技能（图像/数值/文本）
├── models/             # 大模型 API 客户端
├── orchestrator/       # Agent 协同调度
├── utils/              # 工具模块
└── logs/               # 日志与对话历史
```

## 技术栈

- 框架: AutoGen / Python
- 视觉模型: Qwen-VL (阿里云 DashScope)
- 推理模型: DeepSeek
- 本地验算: SymPy
- Web UI: Gradio
