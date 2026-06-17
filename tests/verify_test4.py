"""手动验证 test4 两道微分方程的判分准确性"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sympy import *

x, y, C1 = symbols('x y C1')

print("=" * 60)
print("Q4: y*ln(y)*dx + (x - ln(y))*dy = 0")
print("=" * 60)
# 整理为 dx/dy + x/(y*ln(y)) = 1/y
# 这是关于 x(y) 的一阶线性 ODE
# 积分因子: e^(∫1/(y*ln(y)) dy) = e^(ln(ln(y))) = ln(y)
# x*ln(y) = ∫(ln(y)/y) dy = (ln(y))^2/2 + C
# x = ln(y)/2 + C/ln(y)

f = Function('x')
ode = Eq(f(y).diff(y) + f(y)/(y*log(y)), 1/y)
sol = dsolve(ode, f(y))
print(f"SymPy dsolve: {sol}")
print(f"通解 x = {sol.rhs}")
print()

# 学生答案: x = (ln y)^2 + C 还是其他形式?
# 从 pipeline 看 student_answer = "(ln y)^2 + C"
# computed = "log(log(y)) + C"
# 验证哪个对:
student = log(y)**2
computed_pipeline = log(log(y))

print(f"Pipeline computed: log(log(y)) + C")
print(f"Student answer:    (ln y)^2 + C")
print(f"SymPy actual:      {sol.rhs}")
print()

# 代入验证 SymPy 解
lhs_check = sol.rhs.diff(y) + sol.rhs/(y*log(y)) - 1/y
print(f"代入验证 SymPy 解: {simplify(lhs_check)}")
print()

print("=" * 60)
print("Q5: (1+x^2)dy = (1+xy)dx, y(1) = 0")
print("=" * 60)
# 整理为 dy/dx - xy/(1+x^2) = 1/(1+x^2)

g = Function('y')
ode2 = Eq(g(x).diff(x) - x*g(x)/(1+x**2), 1/(1+x**2))
sol2 = dsolve(ode2, g(x))
print(f"SymPy dsolve (通解): {sol2}")
print(f"通解 y = {sol2.rhs}")

# 带初值 y(1) = 0
sol2_ics = dsolve(ode2, g(x), ics={g(1): 0})
print(f"SymPy dsolve (特解 y(1)=0): {sol2_ics}")
print(f"特解 y = {sol2_ics.rhs}")
print(f"特解 simplified = {simplify(sol2_ics.rhs)}")
print()

# Pipeline 说 computed = -sqrt(2)*x/(2*sqrt(x**2 + 1)) + 1
# 学生答案 = x - sqrt((1+x^2)/2)
# 验证
pipeline_ans = -sqrt(2)*x/(2*sqrt(x**2 + 1)) + 1
student_ans = x - sqrt((1 + x**2)/2)
sympy_ans = sol2_ics.rhs

print(f"验证 pipeline_ans at x=1: {pipeline_ans.subs(x, 1).evalf()}")
print(f"验证 student_ans at x=1: {student_ans.subs(x, 1).evalf()}")
print(f"验证 sympy_ans at x=1: {sympy_ans.subs(x, 1).evalf()}")
print()
print(f"检查初值 y(1)=0:")
print(f"  pipeline: {pipeline_ans.subs(x, 1).evalf()}")
print(f"  student:  {student_ans.subs(x, 1).evalf()}")
print(f"  sympy:    {sympy_ans.subs(x, 1).evalf()}")
