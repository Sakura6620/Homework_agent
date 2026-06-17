"""
基于 AutoGen 框架的多 Agent 协同调度器（优化版 v2）。

优化要点：
1. 进程级 _pipeline_state 共享判分中间结果，FeedbackAgent 不再重传巨大 JSON；
2. 单 Agent 团队 max_messages=3，调完工具立即停止；
3. 动态工具集：全对时 FeedbackAgent 跳过 classify_errors；
4. 精简 system_message 和阶段任务文本；
5. 严格三段式流水线，每阶段单独执行单轮；
6. 判分工具携带 question_id / student_answer 元数据，本地计算 correct，
   保证 generate_feedback 收到完整结构化数据；
7. 支持 cancel_event 取消，前端"停止批改"可中断流水线。
"""
import os
import re
import json
import asyncio
from datetime import datetime
from pathlib import Path

from loguru import logger
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.messages import MultiModalMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core import Image as AGImage
from PIL import Image as PILImage

from skills.image_skills import ImageSkills
from skills.math_skills import MathSkills
from skills.text_skills import TextSkills


# ===== 大模型客户端工厂 =====


def _get_deepseek_client():
    return OpenAIChatCompletionClient(
        model="deepseek-v4-pro",
        api_key=os.getenv("DEEPSEEK_API_KEY", ""),
        base_url="https://api.deepseek.com",
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "structured_output": False,
            "family": "unknown",
        },
    )


def _get_qwen_vl_client():
    return OpenAIChatCompletionClient(
        model="qwen3-vl-plus",
        api_key=os.getenv("QWEN_API_KEY", ""),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model_info={
            "vision": True,
            "function_calling": True,
            "json_output": True,
            "structured_output": False,
            "family": "unknown",
        },
    )


# ===== Skills 单例 =====

_image_skills = ImageSkills()
_math_skills = MathSkills()
_text_skills = TextSkills()

# 进程级共享状态
_pipeline_state: dict = {"grading_results": [], "ocr_questions": []}


# ===== 答案比较 / 提取辅助 =====


def _extract_last_answer(student_answer: str) -> str:
    """从学生多步解答中提取最终答案（最后一行的等号右侧）"""
    if not student_answer:
        return ""
    text = student_answer.replace("\\\\", "\n").replace("\\n", "\n")
    text = re.sub(r"\\[a-zA-Z]+", "", text)
    text = text.replace("{", "").replace("}", "")
    for line in reversed(text.strip().split("\n")):
        line = line.strip()
        if not line:
            continue
        m = re.search(r"[=＝]\s*([^=＝]+?)\s*$", line)
        if m:
            return m.group(1).strip()
        return line
    return ""


def _normalize_answer(s: str) -> str:
    """归一化答案串用于比较：去空格/标点/前后符号"""
    if s is None:
        return ""
    s = str(s)
    s = re.sub(r"[^0-9a-zA-Z/.\-+]", "", s)
    return s


def _answers_equal(a: str, b: str) -> bool:
    a_n = _normalize_answer(a)
    b_n = _normalize_answer(b)
    if not a_n or not b_n:
        return False
    if a_n == b_n:
        return True
    try:
        return abs(float(a_n) - float(b_n)) < 1e-6
    except (ValueError, TypeError):
        pass
    # 符号化比较：消除表达式顺序差异
    try:
        from sympy import simplify, sympify, Symbol
        from sympy.parsing.sympy_parser import (
            parse_expr, standard_transformations,
            implicit_multiplication_application, convert_xor,
        )
        transforms = standard_transformations + (
            implicit_multiplication_application, convert_xor,
        )
        local = {"pi": __import__("sympy").pi, "e": __import__("sympy").E,
                 "ln": __import__("sympy").log, "arcsin": __import__("sympy").asin,
                 "arccos": __import__("sympy").acos, "arctan": __import__("sympy").atan}
        sa = a.replace("+ C", "").replace("+C", "").strip()
        sb = b.replace("+ C", "").replace("+C", "").strip()
        expr_a = parse_expr(sa, local_dict=local, transformations=transforms)
        expr_b = parse_expr(sb, local_dict=local, transformations=transforms)
        diff = simplify(expr_a - expr_b)
        if diff == 0:
            return True
    except Exception:
        pass
    return False


def _is_question_graded(question_id: int) -> bool:
    """检查某题是否已经被判过分，防止重复执行"""
    return any(
        r.get("question_id") == question_id
        for r in _pipeline_state.get("grading_results", [])
    )


def _enrich_result(raw: dict, question_id, student_answer: str, method: str) -> dict:
    """把工具原始返回值统一封装为 feedback 可用结构"""
    if "solutions" in raw and raw["solutions"]:
        computed = str(raw["solutions"][0])
    elif "computed_solutions" in raw and raw["computed_solutions"]:
        computed = str(raw["computed_solutions"][0])
    elif "result" in raw:
        computed = str(raw["result"])
    elif "solution_set" in raw:
        computed = str(raw["solution_set"])
    elif "computed_answer" in raw:
        computed = str(raw["computed_answer"])
    else:
        computed = ""
    final_student = _extract_last_answer(student_answer) or student_answer

    if "correct" in raw and raw["correct"] is not None:
        correct = bool(raw["correct"])
    else:
        correct = _answers_equal(final_student, computed)

    # 从 OCR 结果中获取该题的可信度和复核标记
    ocr_questions = _pipeline_state.get("ocr_questions", [])
    ocr_q = next((q for q in ocr_questions
                  if q.get("question_id") == question_id), {})
    confidence = ocr_q.get("confidence", 1.0)
    needs_review = ocr_q.get("needs_review", False)
    ocr_note = ocr_q.get("ocr_note", "")

    result = {
        "question_id": question_id,
        "student_answer": final_student,
        "computed_answer": computed,
        "correct": correct,
        "method": method,
        "raw": raw,
        "confidence": confidence,
        "needs_review": needs_review,
    }
    if ocr_note:
        result["ocr_note"] = ocr_note
    return result


# ===== Tool 函数（供 Agent 通过 Function Calling 调用） =====


async def ocr_recognize(image_path: str) -> str:
    """对手写作业图片进行 OCR 识别，返回结构化 JSON 文本"""
    result = _image_skills.ocr_recognize(image_path)
    return json.dumps(result, ensure_ascii=False)


async def math_verify(expression: str, expected_answer: str,
                      question_id: int = 0, student_answer: str = "") -> str:
    """使用 SymPy 对数学表达式进行本地符号验算"""
    if _is_question_graded(question_id):
        return json.dumps({"skipped": True, "question_id": question_id, "reason": "already graded"})
    raw = _math_skills.math_verify(expression, expected_answer)
    enriched = _enrich_result(raw, question_id, student_answer or expected_answer, "symbolic")
    _pipeline_state["grading_results"].append(enriched)
    return json.dumps(enriched, ensure_ascii=False)


async def solve_equation(equation_str: str, variable: str = "x",
                          question_id: int = 0, student_answer: str = "") -> str:
    """求解数学方程"""
    if _is_question_graded(question_id):
        return json.dumps({"skipped": True, "question_id": question_id, "reason": "already graded"})
    raw = _math_skills.solve_equation(equation_str, variable)
    enriched = _enrich_result(raw, question_id, student_answer, "solve_equation")
    _pipeline_state["grading_results"].append(enriched)
    return json.dumps(enriched, ensure_ascii=False)


async def compute_derivative(expression: str, variable: str = "x", order: int = 1,
                              question_id: int = 0, student_answer: str = "") -> str:
    """求导数（支持高阶）"""
    if _is_question_graded(question_id):
        return json.dumps({"skipped": True, "question_id": question_id, "reason": "already graded"})
    raw = _math_skills.derivative(expression, variable, order)
    enriched = _enrich_result(raw, question_id, student_answer, "derivative")
    _pipeline_state["grading_results"].append(enriched)
    return json.dumps(enriched, ensure_ascii=False)


async def compute_integral(expression: str, variable: str = "x",
                           lower: str = None, upper: str = None,
                           question_id: int = 0, student_answer: str = "") -> str:
    """求积分（不定/定）"""
    if _is_question_graded(question_id):
        return json.dumps({"skipped": True, "question_id": question_id, "reason": "already graded"})
    raw = _math_skills.integral(expression, variable, lower, upper)
    enriched = _enrich_result(raw, question_id, student_answer, "integral")
    _pipeline_state["grading_results"].append(enriched)
    return json.dumps(enriched, ensure_ascii=False)


async def verify_integral(integrand: str, student_answer: str,
                          variable: str = "x",
                          question_id: int = 0) -> str:
    """通过求导验证不定积分答案（对学生答案求导看是否等于被积函数）"""
    if _is_question_graded(question_id):
        return json.dumps({"skipped": True, "question_id": question_id, "reason": "already graded"})
    raw = _math_skills.verify_integral(integrand, student_answer, variable)
    enriched = _enrich_result(raw, question_id, student_answer, "verify_integral")
    _pipeline_state["grading_results"].append(enriched)
    return json.dumps(enriched, ensure_ascii=False)


async def compute_limit(expression: str, variable: str = "x",
                        point: str = "oo", direction: str = "+",
                        question_id: int = 0, student_answer: str = "") -> str:
    """求极限"""
    if _is_question_graded(question_id):
        return json.dumps({"skipped": True, "question_id": question_id, "reason": "already graded"})
    raw = _math_skills.compute_limit(expression, variable, point, direction)
    enriched = _enrich_result(raw, question_id, student_answer, "limit")
    _pipeline_state["grading_results"].append(enriched)
    return json.dumps(enriched, ensure_ascii=False)


async def solve_inequality(inequality_str: str, variable: str = "x",
                            question_id: int = 0, student_answer: str = "") -> str:
    """求解不等式"""
    if _is_question_graded(question_id):
        return json.dumps({"skipped": True, "question_id": question_id, "reason": "already graded"})
    raw = _math_skills.solve_inequality(inequality_str, variable)
    enriched = _enrich_result(raw, question_id, student_answer, "inequality")
    _pipeline_state["grading_results"].append(enriched)
    return json.dumps(enriched, ensure_ascii=False)


async def solve_ode(equation_str: str, func_name: str = "y",
                    variable: str = "x", question_id: int = 0,
                    student_answer: str = "") -> str:
    """求解常微分方程(ODE)，支持 y', y'' 记法，返回通解"""
    if _is_question_graded(question_id):
        return json.dumps({"skipped": True, "question_id": question_id, "reason": "already graded"})
    raw = _math_skills.solve_ode(equation_str, func_name, variable)
    enriched = _enrich_result(raw, question_id, student_answer, "solve_ode")
    _pipeline_state["grading_results"].append(enriched)
    return json.dumps(enriched, ensure_ascii=False)


async def verify_ode_solution(equation_str: str, solution_str: str,
                              func_name: str = "y", variable: str = "x",
                              question_id: int = 0, student_answer: str = "") -> str:
    """验证学生给出的 ODE 解是否正确（代入检验）"""
    if _is_question_graded(question_id):
        return json.dumps({"skipped": True, "question_id": question_id, "reason": "already graded"})
    raw = _math_skills.verify_ode_solution(equation_str, solution_str, func_name, variable)
    enriched = _enrich_result(raw, question_id, student_answer, "verify_ode")
    _pipeline_state["grading_results"].append(enriched)
    return json.dumps(enriched, ensure_ascii=False)


async def generate_feedback() -> str:
    """根据流水线已收集的判分结果生成批改评语（无参，从共享 state 读取）"""
    grading_results = list(_pipeline_state.get("grading_results", []))
    if not grading_results:
        return json.dumps({"error": "no grading results"}, ensure_ascii=False)
    result = _text_skills.generate_feedback(grading_results)
    return json.dumps(result, ensure_ascii=False)


async def classify_errors() -> str:
    """对错题进行分类（仅在存在错题时由 FeedbackAgent 调用）"""
    grading_results = list(_pipeline_state.get("grading_results", []))
    result = _text_skills.classify_errors(grading_results)
    return json.dumps(result, ensure_ascii=False)


# ===== AutoGen 多 Agent 协同调度器 =====


class Orchestrator:
    """基于 AutoGen 的 Agent 协同调度器"""

    STAGE_LABELS = {
        "RecognitionAgent": "识别中 — OCR 提取作业内容",
        "GradingAgent": "判分中 — SymPy 验算每道题",
        "FeedbackAgent": "生成评语 — 汇总批改报告",
    }
    STAGE_ORDER = ["RecognitionAgent", "GradingAgent", "FeedbackAgent"]

    MAX_MESSAGES_PER_STAGE = 6

    def __init__(self):
        self.history_dir = Path(__file__).parent.parent / "logs" / "conversations"
        self.history_dir.mkdir(parents=True, exist_ok=True)
        self.chat_history = []
        self._cancel_event: asyncio.Event = None

    def cancel(self):
        """供外部调用：标记取消，使 _run_async_stream 在下一个事件后退出"""
        if self._cancel_event is not None:
            self._cancel_event.set()

    def _create_recognition_agent(self):
        # qwen3-vl-plus 直接看图输出 OCR JSON，不走 function calling
        return AssistantAgent(
            name="RecognitionAgent",
            model_client=_get_qwen_vl_client(),
            tools=[],
            system_message=(
                "你是一个专业的手写作业识别助手。请仔细识别图片中的手写作业，"
                "提取每道题的题号、题目内容和学生的手写解答。\n"
                "对每道题，你需要判断识别可信度(0~1)：\n"
                "- 1.0: 清晰可辨，非常确定\n"
                "- 0.7~0.9: 基本可辨，个别字符不确定\n"
                "- 0.5以下: 书写模糊/潦草，无法确认内容，标记 needs_review=true\n\n"
                "判断依据：字迹是否清晰、符号是否可辨、是否存在涂改/重叠。\n"
                "如果某题识别不确定，请在 ocr_note 中说明哪部分不确定。\n\n"
                "请严格按照以下JSON格式输出（不要输出其他内容）：\n"
                '```json\n'
                '{"questions": [\n'
                '  {"question_id": 1, "question_text": "题目内容", '
                '"student_answer": "学生解答", '
                '"confidence": 0.9, "needs_review": false, "ocr_note": ""}\n'
                ']}\n```'
            ),
        )

    def _create_grading_agent(self):
        return AssistantAgent(
            name="GradingAgent",
            model_client=_get_deepseek_client(),
            tools=[math_verify, solve_equation, compute_derivative,
                   compute_integral, verify_integral, compute_limit,
                   solve_inequality, solve_ode, verify_ode_solution],
            system_message=(
                "对每道题选一个合适工具求出正确答案，调用时必须传入 "
                "question_id（题号）和 student_answer（学生最终答案）。\n"
                "注意：如果题目标记了 needs_review=true（OCR不确定），"
                "该题仍需调用工具判分，但传入时保持原样。\n"
                "不定积分题优先用 verify_integral（求导检验法，更可靠）。"
                "微分方程题请用 solve_ode 或 verify_ode_solution。"
                "每题只调一次。禁止前置说明、二次验算、生成报告。"
            ),
        )

    def _create_feedback_agent(self, has_errors: bool):
        """动态裁剪工具集：全对时不暴露 classify_errors"""
        tools = [generate_feedback]
        if has_errors:
            tools.append(classify_errors)
            instruction = "并行调用 generate_feedback 和 classify_errors，禁止前置说明。"
        else:
            instruction = "立即调用 generate_feedback，禁止前置说明。"
        return AssistantAgent(
            name="FeedbackAgent",
            model_client=_get_deepseek_client(),
            tools=tools,
            system_message=instruction,
        )

    async def _run_async_stream(self, image_path: str):
        """异步流式执行三段式流水线"""
        logger.info(f"========== workflow START ========== image={image_path}")
        logger.info(
            f"env check: QWEN_API_KEY={'SET' if os.getenv('QWEN_API_KEY') else 'MISSING'} "
            f"DEEPSEEK_API_KEY={'SET' if os.getenv('DEEPSEEK_API_KEY') else 'MISSING'} "
            f"GLM_API_KEY={'SET' if os.getenv('GLM_API_KEY') else 'MISSING'}"
        )
        _pipeline_state["grading_results"] = []
        _pipeline_state["ocr_questions"] = []
        self._cancel_event = asyncio.Event()

        start_time = datetime.now()
        result_messages = []
        ocr_result_ref = {"value": None}
        feedback_result_ref = {"value": None}

        def _stage_progress(stage_name: str, finished: bool = False) -> float:
            idx = self.STAGE_ORDER.index(stage_name)
            if finished:
                return (idx + 1) / 3.0
            return min((idx + 0.5) / 3.0, 0.99)

        async def _run_single_agent(agent, task_text, stage_name: str,
                                    max_msgs: int = self.MAX_MESSAGES_PER_STAGE):
            task_preview = task_text[:80] if isinstance(task_text, str) else f"[MultiModal:{stage_name}]"
            logger.info(f"=== Stage [{stage_name}] START | task_preview={task_preview!r} ===")
            team = RoundRobinGroupChat(
                participants=[agent],
                termination_condition=MaxMessageTermination(max_messages=max_msgs),
            )
            event_count = 0
            async for event in team.run_stream(task=task_text):
                if self._cancel_event.is_set():
                    logger.info(f"[{stage_name}] cancel requested, breaking event loop")
                    break
                if not (hasattr(event, "source") and hasattr(event, "content")):
                    continue
                source = str(getattr(event, "source", "unknown"))
                content = event.content
                event_type = getattr(event, "type", type(event).__name__)
                event_count += 1

                # 按内容形状识别工具结果，不依赖 event.type 字符串
                # （autogen 不同版本 type 字段名可能变化）
                if isinstance(content, list) and content:
                    for func_result in content:
                        name = getattr(func_result, "name", None)
                        raw = getattr(func_result, "content", None)
                        is_error = getattr(func_result, "is_error", False)
                        if name is None or raw is None:
                            continue
                        logger.info(
                            f"[{stage_name}] tool_result name={name} "
                            f"is_error={is_error} content_len={len(str(raw))}"
                        )
                        if is_error:
                            logger.error(
                                f"[{stage_name}] tool {name} ERROR: {str(raw)[:500]}"
                            )
                            continue
                        try:
                            data = json.loads(raw) if isinstance(raw, str) else raw
                        except (json.JSONDecodeError, TypeError) as ex:
                            logger.warning(
                                f"[{stage_name}] tool {name} json parse failed: {ex} "
                                f"raw[:200]={str(raw)[:200]!r}"
                            )
                            continue
                        if name == "ocr_recognize":
                            ocr_result_ref["value"] = data
                            n_q = len(data.get("questions", [])) if isinstance(data, dict) else 0
                            logger.info(f"[{stage_name}] OCR captured: {n_q} questions")
                        elif name == "generate_feedback":
                            feedback_result_ref["value"] = data
                            logger.info(f"[{stage_name}] feedback captured")
                else:
                    # 普通文本消息 — 记录前 200 字便于调试
                    preview = str(content)[:200].replace("\n", " ")
                    logger.info(
                        f"[{stage_name}] event#{event_count} type={event_type} "
                        f"source={source} preview={preview!r}"
                    )
                    # RecognitionAgent 直接输出 OCR JSON（非 tool_call 模式）
                    if stage_name == "RecognitionAgent" and source == "RecognitionAgent":
                        parsed = self._try_parse_ocr_json(str(content))
                        if parsed and parsed.get("questions"):
                            ocr_result_ref["value"] = parsed
                            logger.info(f"[RecognitionAgent] OCR text parsed: {len(parsed['questions'])} questions")

                # 早停：已拿到本阶段关键结果，无需继续等待
                if stage_name == "RecognitionAgent" and ocr_result_ref["value"]:
                    logger.info(f"[{stage_name}] early stop: OCR result captured")
                    break
                if stage_name == "GradingAgent" and _pipeline_state["ocr_questions"]:
                    n_expected = len(_pipeline_state["ocr_questions"])
                    n_done = len(_pipeline_state["grading_results"])
                    if n_done >= n_expected:
                        logger.info(f"[{stage_name}] early stop: {n_done}/{n_expected} graded")
                        break
                if stage_name == "FeedbackAgent" and feedback_result_ref["value"]:
                    logger.info(f"[{stage_name}] early stop: feedback captured")
                    break

                content_str = str(content) if content else ""
                result_messages.append({
                    "source": source,
                    "type": event_type,
                    "content": content_str,
                    "timestamp": datetime.now().isoformat(),
                })

                elapsed = (datetime.now() - start_time).total_seconds()
                yield {
                    "type": "progress",
                    "stage_name": stage_name,
                    "label": self.STAGE_LABELS.get(stage_name, stage_name),
                    "progress": _stage_progress(stage_name),
                    "elapsed": elapsed,
                    "eta": self._estimate_eta(elapsed, _stage_progress(stage_name)),
                    "ocr_result": ocr_result_ref["value"],
                    "grading_results": list(_pipeline_state["grading_results"]),
                    "feedback_result": feedback_result_ref["value"],
                }

        # === 阶段 1：OCR 识别 ===
        recognition_agent = self._create_recognition_agent()
        pil_img = PILImage.open(image_path)
        rec_task = MultiModalMessage(
            source="user",
            content=["请识别这张手写作业图片，输出JSON。", AGImage(pil_img)],
        )
        async for evt in _run_single_agent(recognition_agent, rec_task, "RecognitionAgent"):
            yield evt
        if self._cancel_event.is_set():
            yield self._cancel_result(image_path, start_time, result_messages,
                                      ocr_result_ref["value"], feedback_result_ref["value"])
            return
        ocr_result = ocr_result_ref["value"]
        if not ocr_result or not ocr_result.get("questions"):
            logger.error(
                f"OCR 失败：ocr_result_ref={ocr_result!r}, "
                f"收到 {len(result_messages)} 条 agent 消息。保存历史用于诊断。"
            )
            failure = {
                "status": "failed",
                "error": "OCR 未识别到任何题目",
                "image_path": image_path,
                "messages": result_messages,
                "ocr_result": ocr_result,
                "duration_seconds": (datetime.now() - start_time).total_seconds(),
            }
            # 失败也保存历史 - 否则下次完全没法 debug
            self._save_history(image_path, failure)
            yield {"type": "result", "data": failure}
            return
        _pipeline_state["ocr_questions"] = ocr_result.get("questions", [])
        logger.info(f"OCR 阶段成功：{len(_pipeline_state['ocr_questions'])} 题")

        # === 阶段 2：判分 ===
        grading_agent = self._create_grading_agent()
        questions_brief_lines = []
        for i, q in enumerate(ocr_result.get("questions", [])):
            qid = q.get('question_id', i+1)
            line = (f"#{qid} 题={q.get('question_text','')} "
                    f"学生答={q.get('student_answer','')}")
            if q.get("needs_review"):
                line += " [OCR不确定，需人工复核]"
            questions_brief_lines.append(line)
        questions_brief = "\n".join(questions_brief_lines)
        grd_task = (
            "为每题调用合适工具并行验算，必须传 question_id 和 student_answer：\n"
            + questions_brief
        )
        async for evt in _run_single_agent(grading_agent, grd_task, "GradingAgent"):
            yield evt
        if self._cancel_event.is_set():
            yield self._cancel_result(image_path, start_time, result_messages,
                                      ocr_result, feedback_result_ref["value"])
            return

        # === 阶段 3：评语（动态裁剪工具集 + 极简 prompt）===
        has_errors = any(
            isinstance(r, dict) and r.get("correct") is False
            for r in _pipeline_state["grading_results"]
        )
        feedback_agent = self._create_feedback_agent(has_errors=has_errors)
        fb_task = "生成批改报告。"
        async for evt in _run_single_agent(feedback_agent, fb_task, "FeedbackAgent"):
            yield evt

        duration = (datetime.now() - start_time).total_seconds()
        self.chat_history = result_messages
        final_result = {
            "status": "cancelled" if self._cancel_event.is_set() else "success",
            "timestamp": datetime.now().isoformat(),
            "duration_seconds": duration,
            "image_path": image_path,
            "messages": result_messages,
            "final_output": result_messages[-1]["content"] if result_messages else "",
            "ocr_result": ocr_result,
            "grading_results": list(_pipeline_state["grading_results"]),
            "feedback_result": feedback_result_ref["value"],
            "progress": 1.0,
            "stage_name": "FeedbackAgent",
            "all_done": True,
        }
        self._save_history(image_path, final_result)
        yield {"type": "result", "data": final_result}

    def _cancel_result(self, image_path, start_time, messages, ocr_result, feedback_result):
        duration = (datetime.now() - start_time).total_seconds()
        return {"type": "result", "data": {
            "status": "cancelled",
            "duration_seconds": duration,
            "image_path": image_path,
            "messages": messages,
            "ocr_result": ocr_result,
            "grading_results": list(_pipeline_state.get("grading_results", [])),
            "feedback_result": feedback_result,
            "all_done": False,
        }}

    def _estimate_eta(self, elapsed: float, progress: float) -> float:
        if progress <= 0:
            return 300.0
        return max(0, (elapsed / progress) * (1 - progress))

    @staticmethod
    def _try_parse_ocr_json(text: str) -> dict | None:
        """尝试从模型文本输出中解析 OCR JSON"""
        text = text.strip()
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            text = text.split("```")[1].split("```")[0]
        try:
            data = json.loads(text.strip())
            if isinstance(data, dict) and "questions" in data:
                data.setdefault("confidence", 0.9)
                data.setdefault("ocr_warnings", [])
                return data
        except (json.JSONDecodeError, IndexError):
            pass
        return None

    async def _run_async(self, image_path: str) -> dict:
        logger.info(f"=== AutoGen 多Agent协同开始: {image_path} ===")
        final_result = None
        async for evt in self._run_async_stream(image_path):
            if evt.get("type") == "progress":
                src = evt.get("stage_name", "?")
                logger.info(f"[{src}] progress={evt.get('progress', 0):.2f}")
            elif evt.get("type") == "result":
                final_result = evt["data"]
        logger.info(f"=== 协同完成，耗时 {final_result.get('duration_seconds', 0):.1f}s ===")
        return final_result or {"status": "failed", "image_path": image_path}

    def run(self, image_path: str) -> dict:
        return asyncio.run(self._run_async(image_path))

    def run_stream(self, image_path: str):
        """流式入口：yield 进度事件，最后 yield 最终结果"""
        loop = asyncio.new_event_loop()
        try:
            agen = self._run_async_stream(image_path)
            while True:
                try:
                    event = loop.run_until_complete(agen.__anext__())
                    yield event
                except StopAsyncIteration:
                    break
        finally:
            loop.close()

    def _save_history(self, image_path: str, result: dict):
        filename = f"conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = self.history_dir / filename
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        logger.info(f"对话历史已保存: {filepath}")

    def export_history(self) -> list:
        return self.chat_history
