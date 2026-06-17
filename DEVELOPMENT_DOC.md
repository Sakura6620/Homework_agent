# 智能作业初批系统 — 开发文档

## 一、项目概述

**项目名称**：智能作业初批系统 —— "拍照交作业，AI 先过一遍"

**业务场景**：学生拍照上传手写数学/编程作业，系统识别内容、核对答案、生成批改意见，供教师复核。

**技术路线**：
- 开发框架：AutoGen（或 CrewAI）多智能体框架
- 大模型：Qwen-VL（图像识别）+ DeepSeek（推理判分）；备选 GLM-4V
- 语言：Python

---

## 二、系统架构

```
┌─────────────────────────────────────────────────────┐
│                   用户界面层                          │
│          (Web UI / CLI 上传手写作业照片)              │
└─────────────────┬───────────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────────┐
│              Agent 协同调度层 (AutoGen/CrewAI)        │
│                                                      │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐          │
│  │ 识别Agent│→ │ 判分Agent│→ │ 评语Agent│          │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘          │
└───────┼──────────────┼──────────────┼───────────────┘
        │              │              │
┌───────▼──────────────▼──────────────▼───────────────┐
│                  Skills 技能层                        │
│                                                      │
│  [图像类]         [数值类]         [文本类]           │
│  - OCR识别        - SymPy验算      - 评语生成        │
│  - 版面理解       - 数值计算       - 错误归类        │
└─────────────────────────────────────────────────────┘
        │              │
┌───────▼──────────────▼──────────────────────────────┐
│              大模型 API 层                            │
│                                                      │
│  ┌─────────────┐       ┌─────────────┐              │
│  │  Qwen-VL    │       │  DeepSeek   │              │
│  │ (图像识别)   │       │ (推理判分)   │              │
│  └─────────────┘       └─────────────┘              │
└─────────────────────────────────────────────────────┘
```

---

## 三、Agent 职责划分

### 3.1 识别 Agent（Recognition Agent）

| 项目 | 说明 |
|------|------|
| 职责 | 调用图像 Skill 将手写作业照片转为结构化文本 |
| 输入 | 学生上传的作业照片（JPG/PNG） |
| 输出 | 结构化 JSON：题号、题目内容、学生解答 |
| 调用模型 | Qwen-VL / GLM-4V |
| 调用 Skill | 图像类 — OCR 识别、版面理解 |

### 3.2 判分 Agent（Grading Agent）

| 项目 | 说明 |
|------|------|
| 职责 | 逐题核对答案，数值题调用计算 Skill 验算 |
| 输入 | 识别 Agent 输出的结构化文本 |
| 输出 | 每题判分结果（正确/错误/待复核）+ 验算过程 |
| 调用模型 | DeepSeek |
| 调用 Skill | 数值类 — SymPy 符号验算、数值计算 |

### 3.3 评语 Agent（Feedback Agent）

| 项目 | 说明 |
|------|------|
| 职责 | 汇总错误类型，生成针对性学习建议 |
| 输入 | 判分 Agent 的判分结果 |
| 输出 | 批改评语、错误分类、学习建议 |
| 调用模型 | DeepSeek |
| 调用 Skill | 文本类 — 评语生成、错误类型归类 |

---

## 四、Skills 接口定义

### 4.1 图像类 Skills

#### `ocr_recognize(image_path: str) -> dict`
- **功能**：对手写作业图片进行 OCR 识别与版面分析
- **输入**：图片文件路径
- **输出**：
```json
{
  "questions": [
    {
      "question_id": 1,
      "question_text": "题目内容",
      "student_answer": "学生手写解答内容"
    }
  ],
  "confidence": 0.92,
  "ocr_warnings": ["第3题部分字迹模糊"]
}
```
- **实现**：调用 Qwen-VL API，结合 prompt 进行结构化输出

### 4.2 数值类 Skills

#### `math_verify(expression: str, expected_answer: str) -> dict`
- **功能**：使用 SymPy 对数学题答案进行符号或数值验算
- **输入**：数学表达式、学生给出的答案
- **输出**：
```json
{
  "correct": true/false,
  "computed_answer": "正确答案",
  "student_answer": "学生答案",
  "verification_steps": "验算过程",
  "method": "symbolic/numerical"
}
```
- **实现**：本地 Python + SymPy 执行，不依赖大模型

#### `code_verify(code: str, test_cases: list) -> dict`
- **功能**：对编程作业代码进行沙箱执行与测试
- **输入**：学生代码、测试用例列表
- **输出**：
```json
{
  "passed": 2,
  "total": 3,
  "results": [
    {"input": "...", "expected": "...", "actual": "...", "pass": true}
  ]
}
```
- **实现**：本地 Python subprocess 沙箱执行

### 4.3 文本类 Skills

#### `generate_feedback(grading_results: list) -> dict`
- **功能**：根据判分结果生成批改评语和学习建议
- **输入**：所有题目的判分结果列表
- **输出**：
```json
{
  "overall_score": "7/10",
  "error_categories": ["计算错误", "概念错误", "书写不清"],
  "feedback": "总体评语...",
  "suggestions": ["建议1", "建议2"],
  "error_details": [
    {"question_id": 2, "type": "计算错误", "detail": "分式约分步骤遗漏"}
  ]
}
```
- **实现**：调用 DeepSeek API 生成

---

## 五、大模型对接方案

### 5.1 Qwen-VL（阿里云通义千问视觉模型）

| 项目 | 说明 |
|------|------|
| 用途 | 手写作业图片识别（OCR + 版面理解） |
| API 端点 | 阿里云 DashScope API |
| 鉴权方式 | API Key（环境变量 `QWEN_API_KEY`） |
| 关键能力 | 多模态输入（图片+文本 prompt） |
| 容错 | 超时重试（3次）、降级到 GLM-4V |

### 5.2 DeepSeek（深度求索）

| 项目 | 说明 |
|------|------|
| 用途 | 推理判分、评语生成 |
| API 端点 | DeepSeek OpenAI-Compatible API |
| 鉴权方式 | API Key（环境变量 `DEEPSEEK_API_KEY`） |
| 关键能力 | 强推理、Function Calling |
| 容错 | 超时重试（3次）、流式输出 |

### 5.3 备选：GLM-4V（智谱）

| 项目 | 说明 |
|------|------|
| 用途 | Qwen-VL 不可用时的降级方案 |
| API 端点 | 智谱 AI 开放平台 |
| 鉴权方式 | API Key（环境变量 `GLM_API_KEY`） |

---

## 六、消息传递与协同机制

### Agent 间通信流程

```
[用户上传图片]
       │
       ▼
┌──────────────┐    结构化文本     ┌──────────────┐
│  识别 Agent  │ ──────────────→  │  判分 Agent  │
└──────────────┘                   └──────┬───────┘
                                          │ 判分结果
                                          ▼
                                   ┌──────────────┐
                                   │  评语 Agent  │
                                   └──────┬───────┘
                                          │ 最终报告
                                          ▼
                                   [教师复核界面]
```

### 消息格式规范

Agent 间使用统一 JSON 消息格式：
```json
{
  "from_agent": "recognition",
  "to_agent": "grading",
  "message_type": "task_result",
  "timestamp": "2026-06-17T10:00:00Z",
  "payload": { ... },
  "metadata": {
    "model_used": "qwen-vl-max",
    "confidence": 0.92
  }
}
```

### 冲突处理机制

当模型识别结果与本地验算结果冲突时：
1. 系统自动标记为"待人工复核"
2. 同时保留模型识别结果和本地验算结果作为双重证据
3. 在最终报告中高亮显示冲突项

---

## 七、项目目录结构

```
workspace/
├── README.md                  # 项目说明
├── DEVELOPMENT_DOC.md         # 开发文档（本文件）
├── requirements.txt           # Python 依赖
├── .env.example               # 环境变量模板
├── config/
│   └── settings.yaml          # 配置文件（模型参数、重试策略等）
├── agents/
│   ├── __init__.py
│   ├── recognition_agent.py   # 识别 Agent
│   ├── grading_agent.py       # 判分 Agent
│   └── feedback_agent.py      # 评语 Agent
├── skills/
│   ├── __init__.py
│   ├── image_skills.py        # 图像类技能（OCR）
│   ├── math_skills.py         # 数值类技能（SymPy 验算）
│   └── text_skills.py         # 文本类技能（评语生成）
├── models/
│   ├── __init__.py
│   ├── qwen_client.py         # Qwen-VL API 客户端
│   ├── deepseek_client.py     # DeepSeek API 客户端
│   └── glm_client.py          # GLM-4V API 客户端（备选）
├── orchestrator/
│   ├── __init__.py
│   └── workflow.py            # Agent 协同调度逻辑
├── utils/
│   ├── __init__.py
│   ├── logger.py              # 日志模块
│   └── exceptions.py          # 自定义异常
├── tests/
│   ├── test_skills.py
│   ├── test_agents.py
│   └── test_integration.py
├── logs/                      # 运行日志与对话历史
└── samples/                   # 测试用手写作业样本
```

---

## 八、Function Calling / Tool Use 设计

Skills 通过 Function Calling 机制注册给 Agent，使 Agent 可自主选择调用：

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "ocr_recognize",
            "description": "对手写作业图片进行OCR识别，返回结构化文本",
            "parameters": {
                "type": "object",
                "properties": {
                    "image_path": {
                        "type": "string",
                        "description": "图片文件路径"
                    }
                },
                "required": ["image_path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "math_verify",
            "description": "使用SymPy对数学表达式进行符号验算",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式"
                    },
                    "expected_answer": {
                        "type": "string",
                        "description": "学生给出的答案"
                    }
                },
                "required": ["expression", "expected_answer"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "generate_feedback",
            "description": "根据判分结果生成批改评语",
            "parameters": {
                "type": "object",
                "properties": {
                    "grading_results": {
                        "type": "array",
                        "description": "所有题目的判分结果"
                    }
                },
                "required": ["grading_results"]
            }
        }
    }
]
```

---

## 九、容错与异常处理

### 9.1 OCR 识别失败策略

| 场景 | 处理方式 |
|------|----------|
| 图片模糊/不清晰 | 返回低置信度标记，提示用户重拍 |
| 部分题目无法识别 | 标记为"识别失败"，跳过该题判分 |
| API 超时 | 重试3次，降级到备选模型(GLM-4V) |
| 格式无法解析 | 返回原始 OCR 文本，标记"待人工处理" |

### 9.2 通用异常处理

- 所有 API 调用包含超时设置（默认 30s）
- 指数退避重试（最多 3 次）
- 完整的日志记录（请求/响应/错误）
- API Key 通过环境变量管理，不硬编码

---

## 十、验收标准对照

| 验收要求 | 实现方案 |
|----------|----------|
| 现场拍摄3份手写作业 | 支持实时拍照上传，即时处理 |
| 识别率与判分正确性 | OCR + 本地验算双重验证 |
| 显示双重证据 | 输出中同时展示模型结果和验算结果 |
| 冲突时标记待复核 | 自动对比，冲突项高亮 + 标记 |
| 对话历史可导出 | JSON 格式保存完整 Agent 对话链 |
| OCR 容错策略 | 见第九节容错设计 |

---

## 十一、开发计划

| 阶段 | 时间 | 任务 |
|------|------|------|
| 第1周 | 选题与开题 | 提交架构图、Agent 职责表 |
| 第2~3周 | 模型对接 | 完成 Qwen-VL 和 DeepSeek 接入，单 Agent 跑通 |
| 第4~5周 | 多 Agent 协同 | 实现三个 Agent 协同 + 三类 Skills |
| 第6周 | 联调与文档 | 端到端测试、编写文档 |
| 第7~8周 | 验收答辩 | 现场演示、答辩 |

**中期检查点（第3周末）**：演示任一 Agent 成功调用任一 Skill 并返回结果。

---

## 十二、依赖与环境

```txt
# requirements.txt
autogen-agentchat>=0.4
openai>=1.0
dashscope>=1.0
sympy>=1.12
Pillow>=10.0
pyyaml>=6.0
python-dotenv>=1.0
loguru>=0.7
```

**环境变量**（`.env`）：
```
QWEN_API_KEY=your_qwen_api_key
DEEPSEEK_API_KEY=your_deepseek_api_key
GLM_API_KEY=your_glm_api_key (可选)
```
