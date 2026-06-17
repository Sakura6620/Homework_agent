import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import gradio as gr
from dotenv import load_dotenv

from orchestrator.workflow import Orchestrator
from utils.logger import setup_logger

load_dotenv()
setup_logger()


# ============================================================
# 格式化辅助函数
# ============================================================


def _format_progress(stage_label: str, progress: float,
                     elapsed: float, eta: float,
                     ocr_result=None, grading_results=None,
                     stage_name: str = None, all_done: bool = False) -> str:
    """格式化进度显示 — 垂直详细展示"""
    pct = int(progress * 100)
    elapsed_m, elapsed_s = divmod(int(elapsed), 60)
    eta_m, eta_s = divmod(int(eta), 60)

    stages = [
        ("OCR 识别", "RecognitionAgent"),
        ("数学验算", "GradingAgent"),
        ("生成报告", "FeedbackAgent"),
    ]
    current_idx = 0
    if stage_name:
        for i, (_, key) in enumerate(stages):
            if key == stage_name:
                current_idx = i
                break

    lines = ["### 批改进度\n"]
    for i, (name, _) in enumerate(stages):
        if all_done or i < current_idx:
            lines.append(f"✅ ~~{name}~~  **已完成**\n")
        elif i == current_idx:
            lines.append(f"🟢 **{name}**  进行中...\n")
        else:
            lines.append(f"⚪ {name}  等待中\n")

    lines.append(f"\n---\n")
    if all_done:
        lines.append(f"**🎉 全部完成**\n")
    else:
        lines.append(f"**进度: {pct}%**\n")
    lines.append(f"已用: {elapsed_m}:{elapsed_s:02d}\n")
    if not all_done:
        lines.append(f"预计剩余: {eta_m}:{eta_s:02d}\n")

    if ocr_result:
        n = len(ocr_result.get("questions", []))
        lines.append(f"\n---\n")
        lines.append(f"已识别 {n} 道题\n")
    if grading_results:
        n = len(grading_results)
        lines.append(f"已验算 {n} 道题\n")

    return "\n".join(lines)


def _clean_latex(text: str) -> str:
    """去除 LaTeX 符号，转为可读格式"""
    import re
    if text is None:
        return ""
    text = str(text)
    text = re.sub(r'\\frac\{([^}]*)\}\{([^}]*)\}', r'(\1)/(\2)', text)
    text = text.replace('\\\\', '\n').replace('\\n', '\n')
    text = re.sub(r'\\[a-zA-Z]+', '', text)
    text = text.replace('{', '').replace('}', '')
    return text.strip()


def _format_ocr(ocr_data: dict) -> str:
    """格式化 OCR 识别结果"""
    if not ocr_data:
        return ""
    lines = ["## 识别结果\n"]
    questions = ocr_data.get("questions", [])
    for q in questions:
        qid = q.get("question_id", "?")
        text = _clean_latex(q.get("question_text", ""))
        answer = _clean_latex(q.get("student_answer", ""))
        lines.append(f"**第{qid}题**  ")
        if text:
            lines.append(f"- 题目: {text}")
        lines.append(f"- 学生解答: {answer}\n")
    conf = ocr_data.get("confidence")
    if conf:
        lines.append(f"\n识别置信度: {conf}")
    return "\n".join(lines)


def _format_grading(results: list, ocr_data: dict = None) -> str:
    """格式化判分结果 — 卡片式垂直布局"""
    if not results:
        return ""

    questions = ocr_data.get("questions", []) if ocr_data else []
    ocr_conf = ocr_data.get("confidence", 1.0) if ocr_data else 1.0
    q_by_id = {q.get("question_id"): q for q in questions if q.get("question_id") is not None}

    correct_count = 0
    review_count = 0
    cards = []
    total = len(results)

    for i, r in enumerate(results):
        qid = r.get("question_id") if isinstance(r, dict) else None
        if not qid and i < len(questions):
            qid = questions[i].get("question_id", i + 1)
        qid = qid or (i + 1)

        student_ans = (r.get("student_answer") if isinstance(r, dict) else "") or ""
        computed_ans = (r.get("computed_answer") if isinstance(r, dict) else "") or ""

        # 题目原文（如果有 OCR）
        q_obj = q_by_id.get(qid) or (questions[i] if i < len(questions) else None)
        q_text = _clean_latex(q_obj.get("question_text", "")) if q_obj else ""

        needs_review = False
        review_reason = ""
        # 优先使用逐题级别的 needs_review（来自 OCR 模型判断）
        if isinstance(r, dict) and r.get("needs_review"):
            needs_review = True
            review_reason = r.get("ocr_note") or "OCR 识别不确定"
        elif isinstance(r, dict) and r.get("confidence", 1.0) < 0.5:
            needs_review = True
            review_reason = f"OCR 置信度低 ({r.get('confidence', 0):.2f})"
        elif ocr_conf < 0.5:
            needs_review = True
            review_reason = f"整页 OCR 置信度低 ({ocr_conf:.2f})"

        is_correct = r.get("correct") if isinstance(r, dict) else None

        if needs_review:
            review_count += 1
            badge = "⚠️ 待人工复核"
            note = review_reason
        elif is_correct is True:
            correct_count += 1
            badge = "✅ 正确"
            note = "学生答案与本地验算一致"
        elif is_correct is False:
            badge = "❌ 错误"
            note = "学生答案与本地验算不一致"
        else:
            review_count += 1
            badge = "⚠️ 待人工复核"
            note = "无法判定"

        card = [f"### 第 {qid} 题  {badge}"]
        if q_text:
            card.append(f"- **题目**：{q_text}")
        card.append(f"- **学生答案**：`{student_ans or '—'}`")
        card.append(f"- **本地验算**：`{computed_ans or '—'}`")
        card.append(f"- **判定说明**：{note}")
        cards.append("\n".join(card))

    emoji = "🎉" if correct_count == total else "📊"
    header = [f"## {emoji} 判分结果\n"]
    summary = f"**{correct_count}/{total} 正确**"
    if review_count:
        summary += f"，{review_count} 道待人工复核"
    header.append(summary + "\n")
    header.append("---\n")

    return "\n".join(header + cards) + "\n"


def _format_feedback(fb_data: dict) -> str:
    """格式化批改报告"""
    if not fb_data:
        return ""
    if isinstance(fb_data, dict) and fb_data.get("error"):
        return f"## 批改报告\n\n暂无评语数据：{fb_data['error']}"
    lines = ["## 📝 批改报告\n"]
    score = fb_data.get("overall_score", "")
    if score:
        lines.append(f"**总分: {score}**\n")
    feedback = fb_data.get("feedback", "")
    if feedback:
        lines.append("---\n")
        lines.append(f"{feedback}\n")
    suggestions = fb_data.get("suggestions", [])
    if suggestions:
        lines.append("\n### 📚 学习建议\n")
        for s in suggestions:
            lines.append(f"- {s}")
    errors = fb_data.get("error_details", [])
    if errors:
        lines.append("\n### ⚠️ 错误详情\n")
        for e in errors:
            qid = e.get("question_id", "?")
            etype = e.get("error_type") or e.get("type", "")
            detail = e.get("detail", "")
            reason = e.get("reason", "")
            correct_ans = e.get("correct_answer", "")
            student_ans = e.get("student_answer", "")
            line = f"- **第{qid}题** [{etype}]"
            if reason:
                line += f" — {reason}"
            if detail:
                line += f"\n  {detail}"
            elif correct_ans and student_ans:
                line += f"\n  正确答案: `{correct_ans}`, 学生答案: `{student_ans}`"
            lines.append(line)
    # 待人工复核提示
    review_n = fb_data.get("needs_review_count", 0)
    if review_n:
        lines.append(f"\n### ⚠️ 待人工复核: {review_n} 题")
        lines.append("以上标记题目的 OCR 识别结果不确定，建议人工核对原卷。")
    return "\n".join(lines)


# ============================================================
# 处理流程
# ============================================================


# 待机 / 运行中 / 完成 三种 UI 状态对应的按钮可见性
_BTN_IDLE = (gr.update(visible=True), gr.update(visible=False))
_BTN_RUNNING = (gr.update(visible=False), gr.update(visible=True))


def process_homework(image):
    """处理上传的作业图片（generator，流式更新进度）"""
    if image is None:
        yield "", "", "", "### 请上传作业图片", *_BTN_IDLE
        return

    try:
        orchestrator = Orchestrator()
        last_rec = last_grd = last_fdb = ""

        for event in orchestrator.run_stream(image):
            if event["type"] == "progress":
                ocr = event.get("ocr_result")
                grd_data = event.get("grading_results")
                fb_data = event.get("feedback_result")
                progress_text = _format_progress(
                    event["label"], event["progress"],
                    event["elapsed"], event["eta"],
                    ocr_result=ocr, grading_results=grd_data,
                    stage_name=event.get("stage_name"),
                )
                last_rec = _format_ocr(ocr)
                last_grd = _format_grading(grd_data, ocr)
                last_fdb = _format_feedback(fb_data)
                yield last_rec, last_grd, last_fdb, progress_text, *_BTN_RUNNING

            elif event["type"] == "result":
                result = event["data"]
                ocr = result.get("ocr_result")
                grd_data = result.get("grading_results")
                fb_data = result.get("feedback_result")
                # 用结果中的有效值，但回退到最后一帧进度数据，
                # 避免因某些字段缺失导致已渲染面板被清空（"回到 OCR" 错觉）。
                rec = _format_ocr(ocr) or last_rec
                grd = _format_grading(grd_data, ocr) or last_grd
                fdb = _format_feedback(fb_data) or last_fdb
                dur = result.get("duration_seconds", 0)
                m, s = divmod(int(dur), 60)
                status = result.get("status", "success")
                if status == "cancelled":
                    done_text = f"### 已停止\n\n已用时: {m}分{s:02d}秒"
                elif status == "failed":
                    err = result.get("error", "未知错误")
                    done_text = f"### 处理失败\n\n{err}"
                else:
                    done_text = _format_progress(
                        "批改完成", 1.0, dur, 0,
                        ocr_result=ocr, grading_results=grd_data,
                        stage_name="FeedbackAgent", all_done=True,
                    )
                yield rec, grd, fdb, done_text, *_BTN_IDLE

    except Exception as e:
        yield "", "", "", f"### 处理出错\n\n{str(e)}", *_BTN_IDLE


def stop_homework():
    """点击停止按钮后的 UI 复位 —— 实际取消由 gradio 的 cancels= 触发"""
    return (
        "### 已请求停止...",
        *_BTN_IDLE,
    )


# ============================================================
# UI
# ============================================================


CUSTOM_CSS = """
.btn-large button { font-size: 16px !important; padding: 12px 24px !important; }
.stop-btn button { background: #d9534f !important; color: #fff !important; }
"""


def build_ui():
    with gr.Blocks(title="智能作业初批系统") as demo:
        gr.Markdown("# 🎓 智能作业初批系统\n拍照交作业，AI 先过一遍")

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(type="filepath", label="上传手写作业照片")
                with gr.Row():
                    start_btn = gr.Button(
                        "▶ 开始批改", variant="primary",
                        elem_classes=["btn-large"], scale=1,
                    )
                    stop_btn = gr.Button(
                        "■ 停止批改", variant="stop", visible=False,
                        elem_classes=["btn-large", "stop-btn"], scale=1,
                    )

            with gr.Column(scale=2):
                with gr.Tab("识别结果"):
                    recognition_output = gr.Markdown(label="识别结果")
                with gr.Tab("判分结果"):
                    grading_output = gr.Markdown(label="判分结果")
                with gr.Tab("批改报告"):
                    feedback_output = gr.Markdown(label="批改报告")

            with gr.Column(scale=1):
                progress_display = gr.Markdown(
                    value="### 等待中\n\n上传图片后点击「开始批改」"
                )

        submit_event = start_btn.click(
            fn=process_homework,
            inputs=[image_input],
            outputs=[recognition_output, grading_output,
                     feedback_output, progress_display,
                     start_btn, stop_btn],
        )

        stop_btn.click(
            fn=stop_homework,
            inputs=None,
            outputs=[progress_display, start_btn, stop_btn],
            cancels=[submit_event],
        )

    return demo


_WORKSPACE = Path(__file__).parent
_PID_FILE = _WORKSPACE / ".app.pid"


def _print_startup_banner():
    """启动横幅 — 一眼分辨进程是否是最新代码"""
    import datetime
    import platform
    workflow_path = _WORKSPACE / "orchestrator" / "workflow.py"
    app_path = _WORKSPACE / "app.py"
    wf_mtime = datetime.datetime.fromtimestamp(workflow_path.stat().st_mtime)
    app_mtime = datetime.datetime.fromtimestamp(app_path.stat().st_mtime)
    now = datetime.datetime.now()
    banner = (
        "\n" + "=" * 62 + "\n"
        f"  AI 作业初批系统  |  进程 PID: {os.getpid()}\n"
        f"  Python : {platform.python_version()}\n"
        f"  启动时间    : {now.isoformat(sep=' ', timespec='seconds')}\n"
        f"  app.py      改动时间: {app_mtime.isoformat(sep=' ', timespec='seconds')}\n"
        f"  workflow.py 改动时间: {wf_mtime.isoformat(sep=' ', timespec='seconds')}\n"
        + "=" * 62 + "\n"
        "  如果上面的 'workflow.py 改动时间' 早于你最近一次保存，\n"
        "  说明命中的是旧进程，请关掉浏览器并重启 start.bat。\n"
        + "=" * 62 + "\n"
    )
    print(banner, flush=True)


def _write_pid_file():
    """写入 PID，方便下次 start.bat 精确杀掉本进程"""
    try:
        _PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        pass


def _cleanup_pid_file():
    """正常退出时清掉 PID 文件"""
    try:
        if _PID_FILE.exists():
            _PID_FILE.unlink()
    except OSError:
        pass


if __name__ == "__main__":
    import atexit
    _print_startup_banner()
    _write_pid_file()
    atexit.register(_cleanup_pid_file)
    demo = build_ui()
    try:
        demo.queue().launch(
            server_name="0.0.0.0",
            server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
            theme=gr.themes.Soft(),
            css=CUSTOM_CSS,
        )
    finally:
        _cleanup_pid_file()
