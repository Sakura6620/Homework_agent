from loguru import logger

from models.deepseek_client import DeepSeekClient


class TextSkills:
    """文本类技能：批改评语生成、错误类型归类"""

    def __init__(self):
        self._client = None

    @property
    def client(self):
        if self._client is None:
            self._client = DeepSeekClient()
        return self._client

    def generate_feedback(self, grading_results: list) -> dict:
        """根据判分结果生成批改评语和学习建议"""
        correct_count = sum(1 for r in grading_results if r.get("correct"))
        total_count = len(grading_results)
        needs_review_count = sum(1 for r in grading_results if r.get("needs_review"))

        prompt = (
            "你是一位严谨的教师。下面是学生作业的最终结果对照（已由本地 SymPy 验算给出正确答案）。\n"
            "**严格规则**：\n"
            "1. 只能基于「学生最终答案」与「正确答案」是否一致进行评价，绝对不要评价或推测解题过程、步骤、思路。\n"
            "3. error_details 的 detail 字段只描述「正确答案是 X，学生写成了 Y」这类结果差异，不要写「计算第二步出错」之类。\n"
            "4. error_details 必须包含 error_type（计算错误/概念错误/书写不清）和 reason（错因分析）。\n"
            "5. suggestions 只给针对性的知识点复习建议，不要点评学生的解题方式。\n"
            "6. 标记了 [OCR不确定] 的题目，在 error_details 中 error_type 填\"书写不清\"，"
            "reason 填\"等待人工复核\"。\n\n"
            f"批改结果（仅含最终答案对照）：\n{self._format_results(grading_results)}\n\n"
            "请严格按以下JSON格式输出（不要输出其他内容）：\n"
            "```json\n"
            '{"overall_score": "得分/总分", '
            '"error_categories": ["计算错误", "概念错误", "书写不清"], '
            '"feedback": "总体评语（只针对结果）", '
            '"suggestions": ["建议1", "建议2"], '
            '"needs_review_count": 0, '
            '"error_details": [{"question_id": 1, '
            '"error_type": "计算错误|概念错误|书写不清", '
            '"correct_answer": "正确答案", '
            '"student_answer": "学生答案", '
            '"reason": "错因简述", '
            '"detail": "正确答案为X，学生答案为Y"}]}\n'
            "```"
        )

        messages = [{"role": "user", "content": prompt}]
        result_text = self.client.chat(messages)
        result = self._parse_feedback(result_text, correct_count, total_count)
        result["needs_review_count"] = needs_review_count
        return result

    def classify_errors(self, grading_results: list) -> list:
        """对错误进行智能分类并分析错因，通过 LLM 判断错误类型"""
        errors = [r for r in grading_results if not r.get("correct")]
        if not errors:
            return []

        # 先处理 OCR 不确定的题目：直接标记书写不清
        classified = []
        llm_errors = []
        for error in errors:
            if error.get("needs_review") or error.get("confidence", 1.0) < 0.5:
                classified.append({
                    "question_id": error.get("question_id"),
                    "type": "书写不清",
                    "student_answer": error.get("student_answer", ""),
                    "correct_answer": error.get("computed_answer", ""),
                    "reason": error.get("ocr_note", "OCR识别不确定，需人工复核"),
                })
            else:
                llm_errors.append(error)

        if not llm_errors:
            return classified

        # 用 DeepSeek 分析剩余错误的错因和类型
        error_desc = "\n".join(
            f"第{e.get('question_id')}题: "
            f"学生答案=\"{e.get('student_answer', '')}\", "
            f"正确答案=\"{e.get('computed_answer', '')}\""
            for e in llm_errors
        )
        prompt = (
            "你是一位数学教师。请分析以下每道错题的错误原因，"
            "并将错误归类为以下三种之一：\n"
            "- 计算错误：方法正确但数值/系数/符号算错\n"
            "- 概念错误：公式/方法/定理运用错误\n"
            "- 书写不清：答案格式异常或无法理解\n\n"
            f"错题列表：\n{error_desc}\n\n"
            "请严格按以下JSON数组格式输出（不要输出其他内容）：\n"
            "```json\n"
            '[{"question_id": 1, "type": "计算错误|概念错误|书写不清", '
            '"reason": "简述错因（一句话）"}]\n'
            "```"
        )
        messages = [{"role": "user", "content": prompt}]
        try:
            result_text = self.client.chat(messages)
            llm_classified = self._parse_classification(result_text)
            # 合并 LLM 返回的分类结果
            for item in llm_classified:
                qid = item.get("question_id")
                err = next((e for e in llm_errors
                            if e.get("question_id") == qid), None)
                classified.append({
                    "question_id": qid,
                    "type": item.get("type", "概念错误"),
                    "student_answer": err.get("student_answer", "") if err else "",
                    "correct_answer": err.get("computed_answer", "") if err else "",
                    "reason": item.get("reason", ""),
                })
        except Exception:
            # LLM 调用失败时回退到规则分类
            for error in llm_errors:
                classified.append({
                    "question_id": error.get("question_id"),
                    "type": self._determine_error_type(error),
                    "student_answer": error.get("student_answer", ""),
                    "correct_answer": error.get("computed_answer", ""),
                    "reason": "",
                })
        return classified

    def _determine_error_type(self, error: dict) -> str:
        """规则兜底：判断错误类型"""
        if error.get("needs_review") or error.get("confidence", 1.0) < 0.5:
            return "书写不清"
        if error.get("method") in ("numerical", "symbolic", "verify_integral",
                                    "derivative", "integral", "limit"):
            return "计算错误"
        return "概念错误"

    def _parse_classification(self, text: str) -> list:
        """解析 LLM 返回的错误分类 JSON"""
        import json
        text = text.strip()
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            text = text.split("```")[1].split("```")[0]
        result = json.loads(text.strip())
        if isinstance(result, list):
            return result
        return []

    def _format_results(self, results: list) -> str:
        lines = []
        for r in results:
            status = "✓正确" if r.get("correct") else "✗错误"
            line = (
                f"第{r.get('question_id', '?')}题: {status}, "
                f"学生答案: {r.get('student_answer', '未知')}, "
                f"正确答案: {r.get('computed_answer', '未知')}"
            )
            if r.get("needs_review"):
                line += " [OCR不确定，等待人工复核]"
            lines.append(line)
        return "\n".join(lines)

    def _parse_feedback(self, text: str, correct: int, total: int) -> dict:
        """解析评语生成结果"""
        import json
        try:
            text = text.strip()
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]
            return json.loads(text.strip())
        except (json.JSONDecodeError, IndexError):
            return {
                "overall_score": f"{correct}/{total}",
                "error_categories": [],
                "feedback": text,
                "suggestions": [],
                "error_details": [],
            }
