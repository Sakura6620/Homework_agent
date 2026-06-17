"""测试 _parse_ode 对 DeepSeek 实际传来的 ODE 格式的解析"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from skills.math_skills import MathSkills
ms = MathSkills()

cases = [
    # DeepSeek 实际传来的格式 (含等号的 solution_str)
    ("verify Q4 隐式解: 2*x*log(y)-(log(y))**2=C", lambda: ms.verify_ode_solution(
        "y*log(y) + (x - log(y))*y' = 0",
        "2*x*log(y) - (log(y))**2 = C",
        func_name="y", variable="x")),
    ("verify Q5 显式解: y = x - sqrt((1+x**2)/2)", lambda: ms.verify_ode_solution(
        "(1 + x**2)*y' - (1 + x*y) = 0",
        "y = x - sqrt((1+x**2)/2)")),
    # solve_ode 格式
    ("solve_ode Q4 (x关于y)", lambda: ms.solve_ode(
        "x' + x/(y*log(y)) = 1/y",
        func_name="x", variable="y")),
    ("solve_ode Q5", lambda: ms.solve_ode(
        "(1+x**2)*y' = 1 + x*y")),
    # 基础测试
    ("solve_ode basic", lambda: ms.solve_ode("y' + 2*y = exp(-x)")),
    ("verify correct: y''+y=0", lambda: ms.verify_ode_solution(
        "y'' + y = 0", "C1*sin(x) + C2*cos(x)")),
    ("verify wrong: y''+y=0, exp(x)", lambda: ms.verify_ode_solution(
        "y'' + y = 0", "exp(x)")),
]

passed = failed = 0
for desc, func in cases:
    try:
        r = func()
        print(f"PASS {desc}")
        keys = ['correct', 'solutions', 'computed_solutions', 'classification', 'residual']
        info = {k: r[k] for k in keys if k in r}
        print(f"     {info}")
        passed += 1
    except Exception as e:
        print(f"FAIL {desc}")
        print(f"     {e}")
        failed += 1
    print()

print(f"Result: {passed} passed, {failed} failed")
