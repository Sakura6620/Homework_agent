"""验证 MathSkills 的求导和积分计算准确性"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from skills.math_skills import MathSkills

ms = MathSkills()

# ========== 求导测试用例 ==========
derivative_cases = [
    # (描述, 表达式, 变量, 阶数, 期望结果)
    ("多项式求导", "x**3 - 2*x**2 + 5*x - 1", "x", 1, "3*x**2 - 4*x + 5"),
    ("三角函数求导", "sin(x)*cos(x)", "x", 1, "cos(2*x)"),
    ("指数函数求导", "exp(2*x)", "x", 1, "2*exp(2*x)"),
    ("对数函数求导", "ln(x**2 + 1)", "x", 1, "2*x/(x**2 + 1)"),
    ("链式法则", "sin(x**2)", "x", 1, "2*x*cos(x**2)"),
    ("商法则", "x/(x**2 + 1)", "x", 1, "(1 - x**2)/(x**2 + 1)**2"),
    ("高阶导数 (二阶)", "x**4 - 3*x**2", "x", 2, "12*x**2 - 6"),
    ("高阶导数 (三阶)", "sin(x)", "x", 3, "-cos(x)"),
    ("隐式多变量", "x**2*y + y**3", "x", 1, "2*x*y"),
    ("反三角函数", "atan(x)", "x", 1, "1/(x**2 + 1)"),
]

# ========== 积分测试用例 ==========
integral_cases = [
    # (描述, 表达式, 变量, 下限, 上限, 期望结果 or None)
    ("多项式不定积分", "3*x**2 + 2*x", "x", None, None, "x**3 + x**2"),
    ("三角不定积分", "cos(x)", "x", None, None, "sin(x)"),
    ("指数不定积分", "exp(x)", "x", None, None, "exp(x)"),
    ("1/x 不定积分", "1/x", "x", None, None, "log(x)"),
    ("定积分: ∫₀¹ x² dx", "x**2", "x", "0", "1", "1/3"),
    ("定积分: ∫₀^π sin(x) dx", "sin(x)", "x", "0", "pi", "2"),
    ("定积分: ∫₁^e 1/x dx", "1/x", "x", "1", "E", "1"),
    ("换元积分", "2*x*exp(x**2)", "x", None, None, "exp(x**2)"),
    ("分部积分", "x*exp(x)", "x", None, None, "x*exp(x) - exp(x)"),
    ("有理函数", "1/(x**2 - 1)", "x", None, None, "log(x - 1)/2 - log(x + 1)/2"),
    ("广义积分: ∫₁^∞ 1/x² dx", "1/x**2", "x", "1", "oo", "1"),
    ("三角定积分: ∫₀^π/2 cos(x)dx", "cos(x)", "x", "0", "pi/2", "1"),
]

# ========== 执行测试 ==========
from sympy import sympify, simplify, Symbol

print("=" * 60)
print("求导测试")
print("=" * 60)
d_pass = d_fail = 0
for desc, expr, var, order, expected in derivative_cases:
    try:
        result = ms.derivative(expr, var, order)
        computed = sympify(result["result"])
        expected_sym = sympify(expected)
        x = Symbol("x")
        y = Symbol("y")
        diff_val = simplify(computed - expected_sym)
        ok = diff_val == 0
        if ok:
            print(f"  PASS  {desc}: {result['result']}")
            d_pass += 1
        else:
            print(f"  FAIL  {desc}")
            print(f"        got:      {result['result']}")
            print(f"        expected: {expected}")
            print(f"        diff:     {diff_val}")
            d_fail += 1
    except Exception as e:
        print(f"  ERROR {desc}: {e}")
        d_fail += 1

print(f"\n求导: {d_pass} passed, {d_fail} failed\n")

print("=" * 60)
print("积分测试")
print("=" * 60)
i_pass = i_fail = 0
for desc, expr, var, lower, upper, expected in integral_cases:
    try:
        result = ms.integral(expr, var, lower, upper)
        computed_str = result["result"]
        if computed_str.endswith(" + C"):
            computed_str = computed_str[:-4]
        computed = sympify(computed_str)
        expected_sym = sympify(expected)
        diff_val = simplify(computed - expected_sym)
        ok = diff_val == 0
        if ok:
            print(f"  PASS  {desc}: {result['result']}")
            i_pass += 1
        else:
            print(f"  FAIL  {desc}")
            print(f"        got:      {result['result']}")
            print(f"        expected: {expected}")
            print(f"        diff:     {diff_val}")
            i_fail += 1
    except Exception as e:
        print(f"  ERROR {desc}: {e}")
        i_fail += 1

print(f"\n积分: {i_pass} passed, {i_fail} failed")
print(f"\n{'='*60}")
print(f"总计: {d_pass + i_pass} passed, {d_fail + i_fail} failed")
print(f"{'='*60}")
