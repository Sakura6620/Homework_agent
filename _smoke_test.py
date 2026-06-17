"""Smoke test: 跑一次完整 OCR → 判分 → 评语 流水线，
验证 qwen-vl-plus 能否正常调工具。"""
import os
import sys
import json
import time
from pathlib import Path

# 清理可能影响 httpx 的环境变量
os.environ.pop("SSL_CERT_FILE", None)

WORKSPACE = Path(__file__).parent
sys.path.insert(0, str(WORKSPACE))

from dotenv import load_dotenv
load_dotenv(WORKSPACE / ".env")

from utils.logger import setup_logger
setup_logger()

from orchestrator.workflow import Orchestrator


def main():
    image_path = str(WORKSPACE / "samples" / "test1.png")
    print(f"\n===== Smoke Test =====")
    print(f"image: {image_path}")
    print(f"exists: {Path(image_path).exists()}")
    print(f"QWEN_API_KEY:     {'SET' if os.getenv('QWEN_API_KEY') else 'MISSING'}")
    print(f"DEEPSEEK_API_KEY: {'SET' if os.getenv('DEEPSEEK_API_KEY') else 'MISSING'}")
    print(f"GLM_API_KEY:      {'SET' if os.getenv('GLM_API_KEY') else 'MISSING'}")
    print()

    orchestrator = Orchestrator()
    t0 = time.time()
    events_seen = []
    final = None

    for ev in orchestrator.run_stream(image_path):
        t = time.time() - t0
        if ev["type"] == "progress":
            stage = ev.get("stage_name", "?")
            n_ocr = len(ev.get("ocr_result", {}).get("questions", [])) if ev.get("ocr_result") else 0
            n_grd = len(ev.get("grading_results", []) or [])
            print(f"  [{t:6.1f}s] progress stage={stage} ocr_q={n_ocr} grd={n_grd}")
            events_seen.append(("progress", stage))
        elif ev["type"] == "result":
            final = ev["data"]
            status = final.get("status", "?")
            print(f"  [{t:6.1f}s] RESULT status={status}")
            events_seen.append(("result", status))
            break

    print(f"\n===== Final =====")
    if final:
        print(f"status: {final.get('status')}")
        print(f"duration: {final.get('duration_seconds', 0):.1f}s")
        ocr = final.get("ocr_result")
        if ocr:
            qs = ocr.get("questions", [])
            print(f"OCR captured: {len(qs)} questions")
            for q in qs[:3]:
                print(f"  Q{q.get('question_id','?')}: "
                      f"{q.get('question_text','')[:50]!r} -> "
                      f"{q.get('student_answer','')[:50]!r}")
        else:
            print("OCR result: None")
            print(f"error: {final.get('error', 'N/A')}")
        gr = final.get("grading_results", []) or []
        print(f"Grading results: {len(gr)} items")
        for r in gr[:3]:
            print(f"  Q{r.get('question_id','?')}: "
                  f"student={r.get('student_answer','?')} "
                  f"computed={r.get('computed_answer','?')} "
                  f"correct={r.get('correct','?')}")
        fb = final.get("feedback_result")
        if fb:
            print(f"Feedback: overall_score={fb.get('overall_score','?')}")
            if fb.get("feedback"):
                print(f"  text[:200]: {fb['feedback'][:200]}")
    else:
        print("NO final result received")

    print()
    print("===== Pass/Fail =====")
    ok_ocr = bool(final and final.get("ocr_result") and final["ocr_result"].get("questions"))
    ok_grd = bool(final and final.get("grading_results"))
    ok_fb = bool(final and final.get("feedback_result"))
    print(f"OCR:      {'PASS' if ok_ocr else 'FAIL'}")
    print(f"Grading:  {'PASS' if ok_grd else 'FAIL'}")
    print(f"Feedback: {'PASS' if ok_fb else 'FAIL'}")
    return 0 if (ok_ocr and ok_grd and ok_fb) else 1


if __name__ == "__main__":
    sys.exit(main())
