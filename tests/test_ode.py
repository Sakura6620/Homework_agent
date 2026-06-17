"""验证 MathSkills 对微分方程题目的处理能力"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from skills.math_skills import MathSkills

ms = MathSkills()
passed = 0
failed = 0

def check(desc, func, expect_pass=True):
    global passed, failed
    try:
        result = func()
        if expect_pass:
            print(f"PASS {desc}")
            print(f"     {result}")
            passed += 1
        else:
            print(f"UNEXPECTED PASS {desc}")
            failed += 1
    except Exception as e:
        if not expect_pass:
            print(f"EXPECTED FAIL {desc}: {e}")
            passed += 1
        else:
            print(f"FAIL {desc}")
            print(f"     {e}")
            failed += 1
    print()

print("=" * 60)
print("Test: solve_ode - 微分方程求解")
print("=" * 60)
print()

# 1) 一阶线性 ODE
check("一阶线性: y' + 2*y = exp(-x)",
      lambda: ms.solve_ode("y' + 2*y = exp(-x)"))

# 2) 可分离变量
check("可分离变量: y' = x*y",
      lambda: ms.solve_ode("y' = x*y"))

# 3) 二阶常系数齐次
check("二阶齐次: y'' - 3*y' + 2*y = 0",
      lambda: ms.solve_ode("y'' - 3*y' + 2*y = 0"))

# 4) 二阶非齐次
check("二阶非齐次: y'' + y = sin(x)",
      lambda: ms.solve_ode("y'' + y = sin(x)"))

# 5) 伯努利方程
check("伯努利: y' + y = y**2",
      lambda: ms.solve_ode("y' + y = y**2"))

# 6) 带初值条件
check("初值问题: y' + y = 0, y(0)=1",
      lambda: ms.solve_ode("y' + y = 0", ics={0: 1}))

print("=" * 60)
print("Test: verify_ode_solution - 验证学生解")
print("=" * 60)
print()

# 正确解
check("验证正确解: y''+y=0, 解=C1*sin(x)+C2*cos(x)",
      lambda: ms.verify_ode_solution(
          "y'' + y = 0", "C1*sin(x) + C2*cos(x)"))

# 错误解
check("验证错误解: y''+y=0, 解=exp(x)",
      lambda: ms.verify_ode_solution(
          "y'' + y = 0", "exp(x)"))

# 一阶线性正确解
check("验证正确解: y'+2y=exp(-x), 解=(C1+1)*exp(-x)",
      lambda: ms.verify_ode_solution(
          "y' + 2*y = exp(-x)", "(C1*exp(-x) + 1)*exp(-x)"))

print("=" * 60)
print("Test: LOCAL_DICT 修复 - C1/C2 不再冲突")
print("=" * 60)
print()

check("求导含C1/C2: d/dx(C1*exp(x) + C2*exp(2*x))",
      lambda: ms.derivative("C1*exp(x) + C2*exp(2*x)", "x"))

check("验算含C1/C2表达式",
      lambda: ms.evaluate_expression(
          "C1*exp(x) + 4*C2*exp(2*x) - 3*(C1*exp(x) + 2*C2*exp(2*x))"
          " + 2*(C1*exp(x) + C2*exp(2*x))"))

print("=" * 60)
print(f"Result: {passed} passed, {failed} failed")
print("=" * 60)
