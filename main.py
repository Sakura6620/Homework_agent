"""智能作业初批系统 - CLI 入口"""
import sys
import json
import argparse
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))
load_dotenv()

from utils.logger import setup_logger
from orchestrator.workflow import Orchestrator


def main():
    parser = argparse.ArgumentParser(description="智能作业初批系统")
    parser.add_argument("image", help="手写作业图片路径")
    parser.add_argument("--output", "-o", help="结果输出文件路径")
    args = parser.parse_args()

    setup_logger()

    image_path = args.image
    if not Path(image_path).exists():
        print(f"错误: 图片文件不存在: {image_path}")
        sys.exit(1)

    orchestrator = Orchestrator()
    result = orchestrator.run(image_path)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"结果已保存到: {args.output}")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
