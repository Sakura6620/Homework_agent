import sympy
from sympy import (
    sympify, simplify, N, oo, pi, E, I,
    sin, cos, tan, log, ln, exp, sqrt, Abs,
    integrate, diff, limit, summation, product,
    Matrix, det, Rational, factorial, binomial,
    solve, solveset, S, Symbol, symbols,
    Eq, Lt, Gt, Le, Ge, Ne,
    Function, Derivative, dsolve, checkodesol, classify_ode,
)
from sympy.parsing.sympy_parser import (
    parse_expr, standard_transformations,
    implicit_multiplication_application,
    convert_xor, function_exponentiation,
)
from loguru import logger

from utils.exceptions import MathVerifyError


class MathSkills:
    """数值类技能：使用 SymPy 进行数学验算（本地执行）

    支持题型：四则运算、方程/方程组、不等式、求导、积分、
    极限、级数、矩阵运算、组合数等。
    """

    TRANSFORMATIONS = standard_transformations + (
        implicit_multiplication_application,
        convert_xor,
        function_exponentiation,
    )

    LOCAL_DICT = {
        "pi": pi, "e": E, "i": I, "oo": oo,
        "sin": sin, "cos": cos, "tan": tan,
        "log": log, "ln": ln, "exp": exp,
        "sqrt": sqrt, "abs": Abs,
        "asin": sympy.asin, "acos": sympy.acos, "atan": sympy.atan,
        "arcsin": sympy.asin, "arccos": sympy.acos, "arctan": sympy.atan,
        "sec": sympy.sec, "csc": sympy.csc, "cot": sympy.cot,
        "factorial": factorial, "nCr": binomial,
        "C1": Symbol("C1"), "C2": Symbol("C2"), "C3": Symbol("C3"),
        "C4": Symbol("C4"), "C5": Symbol("C5"),
    }

    def _parse(self, expr_str: str):
        """统一解析表达式，支持常见数学记法"""
        return parse_expr(
            expr_str,
            local_dict=self.LOCAL_DICT,
            transformations=self.TRANSFORMATIONS,
        )

    def math_verify(self, expression: str, expected_answer: str) -> dict:
        """
        对数学题答案进行符号或数值验算。
        本地 SymPy 执行，不依赖大模型。
        """
        logger.info(f"数学验算: expression={expression}, expected={expected_answer}")
        try:
            expr = self._parse(expression)
            expected = self._parse(expected_answer)
            diff_expr = simplify(expr - expected)
            is_correct = diff_expr == 0

            if not is_correct and not diff_expr.free_symbols:
                computed_num = complex(N(diff_expr))
                is_correct = abs(computed_num) < 1e-6

            if not is_correct and diff_expr.free_symbols:
                # 含变量的表达式，尝试判断是否恒等于 0
                from sympy import expand
                is_correct = expand(diff_expr) == 0

            computed = simplify(expr)
            return {
                "correct": is_correct,
                "computed_answer": str(computed),
                "student_answer": expected_answer,
                "verification_steps": f"simplify({expression}) = {computed}",
                "method": "symbolic",
            }
        except Exception as e:
            logger.warning(f"符号验算失败: {e}")
            return self._numerical_verify(expression, expected_answer)

    def _numerical_verify(self, expression: str, expected_answer: str) -> dict:
        """数值方法验算（符号方法失败时的降级）"""
        try:
            expr = self._parse(expression)
            expected = self._parse(expected_answer)
            diff_expr = expr - expected
            if diff_expr.free_symbols:
                return {
                    "correct": None,
                    "computed_answer": str(simplify(expr)),
                    "student_answer": expected_answer,
                    "verification_steps": "含变量，请改用 solve_equation 验证",
                    "method": "needs_solve",
                }
            computed_num = complex(N(expr))
            expected_num = complex(N(expected))
            is_correct = abs(computed_num - expected_num) < 1e-6
            return {
                "correct": is_correct,
                "computed_answer": str(N(expr)),
                "student_answer": expected_answer,
                "verification_steps": f"N({expression}) = {N(expr)}",
                "method": "numerical",
            }
        except Exception as e:
            raise MathVerifyError(f"数学验算失败: {e}")

    def solve_equation(self, equation_str: str, variable: str = "x") -> dict:
        """求解方程（支持多项式、三角、指数、对数方程）"""
        try:
            var = Symbol(variable)
            if "=" in equation_str:
                left, right = equation_str.split("=", 1)
                eq = self._parse(left) - self._parse(right)
            else:
                eq = self._parse(equation_str)

            solutions = sympy.solve(eq, var)
            return {
                "equation": equation_str,
                "variable": variable,
                "solutions": [str(s) for s in solutions],
            }
        except Exception as e:
            raise MathVerifyError(f"方程求解失败: {e}")

    def solve_system(self, equations: list, variables: list = None) -> dict:
        """求解方程组"""
        try:
            if variables is None:
                variables = ["x", "y"]
            syms = symbols(" ".join(variables))
            eqs = []
            for eq_str in equations:
                if "=" in eq_str:
                    left, right = eq_str.split("=", 1)
                    eqs.append(Eq(self._parse(left), self._parse(right)))
                else:
                    eqs.append(self._parse(eq_str))
            solutions = sympy.solve(eqs, syms)
            return {
                "equations": equations,
                "variables": variables,
                "solutions": str(solutions),
            }
        except Exception as e:
            raise MathVerifyError(f"方程组求解失败: {e}")

    def derivative(self, expression: str, variable: str = "x", order: int = 1) -> dict:
        """求导数"""
        try:
            var = Symbol(variable)
            expr = self._parse(expression)
            result = diff(expr, var, order)
            return {
                "expression": expression,
                "variable": variable,
                "order": order,
                "result": str(simplify(result)),
            }
        except Exception as e:
            raise MathVerifyError(f"求导失败: {e}")

    def integral(self, expression: str, variable: str = "x",
                 lower: str = None, upper: str = None) -> dict:
        """求积分（不定积分或定积分）"""
        try:
            var = Symbol(variable)
            expr = self._parse(expression)
            if lower is not None and upper is not None:
                a = self._parse(lower)
                b = self._parse(upper)
                result = integrate(expr, (var, a, b))
                return {
                    "expression": expression,
                    "type": "definite",
                    "bounds": [lower, upper],
                    "result": str(simplify(result)),
                    "numerical": str(float(N(result))) if result.is_number else None,
                }
            else:
                result = integrate(expr, var)
                return {
                    "expression": expression,
                    "type": "indefinite",
                    "result": str(simplify(result)) + " + C",
                }
        except Exception as e:
            raise MathVerifyError(f"积分计算失败: {e}")

    def verify_integral(self, integrand: str, student_answer: str,
                        variable: str = "x", lower: str = None,
                        upper: str = None) -> dict:
        """通过求导验证不定积分答案是否正确（求导检验法）"""
        try:
            var = Symbol(variable)
            f_expr = self._parse(integrand)
            ans_str = student_answer.strip()
            ans_str = ans_str.replace("+ C", "").replace("+C", "").strip()
            student_expr = self._parse(ans_str)
            deriv = diff(student_expr, var)
            residual = simplify(deriv - f_expr)
            is_correct = residual == 0
            if not is_correct:
                from sympy import expand, trigsimp, posify
                is_correct = expand(residual) == 0
                if not is_correct:
                    is_correct = trigsimp(residual) == 0
                if not is_correct:
                    res_pos, _ = posify(residual)
                    is_correct = simplify(res_pos) == 0
                if not is_correct:
                    # 数值验证：多点采样
                    try:
                        test_pts = [Rational(1, 5), Rational(1, 3),
                                    Rational(2, 5), Rational(1, 2)]
                        all_zero = True
                        for pt in test_pts:
                            val = complex(N(residual.subs(var, pt)))
                            if abs(val) > 1e-8:
                                all_zero = False
                                break
                        if all_zero:
                            is_correct = True
                    except Exception:
                        pass
            computed = integrate(f_expr, var)
            return {
                "correct": is_correct,
                "integrand": integrand,
                "student_answer": student_answer,
                "computed_answer": str(simplify(computed)) + " + C",
                "residual": "0" if is_correct else str(residual),
                "method": "derivative_check",
            }
        except Exception as e:
            raise MathVerifyError(f"积分验证失败: {e}")
        """计算表达式的值"""
        try:
            expr = self._parse(expression)
            result = simplify(expr)
            numerical = complex(N(result))
            num_str = str(numerical.real) if numerical.imag == 0 else str(numerical)
            return {
                "expression": expression,
                "symbolic_result": str(result),
                "numerical_result": num_str,
            }
        except Exception as e:
            raise MathVerifyError(f"表达式计算失败: {e}")

    def compute_limit(self, expression: str, variable: str = "x",
                      point: str = "oo", direction: str = "+") -> dict:
        """求极限"""
        try:
            var = Symbol(variable)
            expr = self._parse(expression)
            pt = self._parse(point)
            dir_map = {"+": "+", "-": "-", "+-": "+-"}
            result = limit(expr, var, pt, dir_map.get(direction, "+"))
            return {
                "expression": expression,
                "variable": variable,
                "point": point,
                "direction": direction,
                "result": str(result),
            }
        except Exception as e:
            raise MathVerifyError(f"极限计算失败: {e}")

    def compute_series_sum(self, expression: str, variable: str = "n",
                           start: str = "1", end: str = "oo") -> dict:
        """求级数/求和"""
        try:
            var = Symbol(variable)
            expr = self._parse(expression)
            a = self._parse(start)
            b = self._parse(end)
            result = summation(expr, (var, a, b))
            return {
                "expression": expression,
                "variable": variable,
                "range": [start, end],
                "result": str(simplify(result)),
            }
        except Exception as e:
            raise MathVerifyError(f"级数求和失败: {e}")

    def matrix_operation(self, matrix_data: list, operation: str,
                         matrix_b: list = None) -> dict:
        """矩阵运算：det(行列式), inv(逆), rank(秩), mul(乘法)"""
        try:
            A = Matrix(matrix_data)
            if operation == "det":
                result = det(A)
            elif operation == "inv":
                result = A.inv()
            elif operation == "rank":
                result = A.rank()
            elif operation == "eigenvalues":
                result = A.eigenvals()
            elif operation == "mul" and matrix_b:
                B = Matrix(matrix_b)
                result = A * B
            elif operation == "transpose":
                result = A.T
            else:
                raise MathVerifyError(f"不支持的矩阵运算: {operation}")
            return {
                "matrix": matrix_data,
                "operation": operation,
                "result": str(result),
            }
        except MathVerifyError:
            raise
        except Exception as e:
            raise MathVerifyError(f"矩阵运算失败: {e}")

    def solve_inequality(self, inequality_str: str, variable: str = "x") -> dict:
        """求解不等式"""
        try:
            var = Symbol(variable, real=True)
            op_map = {">=": ">=", "<=": "<=", ">": ">", "<": "<", "!=": "!="}
            op_str_found = None
            for op_str in sorted(op_map.keys(), key=lambda x: -len(x)):
                if op_str in inequality_str:
                    op_str_found = op_str
                    break
            if op_str_found is None:
                raise MathVerifyError("无法识别不等式符号")
            left_str, right_str = inequality_str.split(op_str_found, 1)
            left_expr = self._parse(left_str.strip())
            right_expr = self._parse(right_str.strip())
            diff_expr = left_expr - right_expr
            from sympy.core.relational import Relational
            rel_expr = Relational(diff_expr, 0, op_str_found)
            result = solve(rel_expr, var)
            return {
                "inequality": inequality_str,
                "variable": variable,
                "solution_set": str(result),
            }
        except MathVerifyError:
            raise
        except Exception as e:
            raise MathVerifyError(f"不等式求解失败: {e}")

    def solve_ode(self, equation_str: str, func_name: str = "y",
                  variable: str = "x", order: int = None,
                  ics: dict = None) -> dict:
        """求解常微分方程 (ODE)

        参数:
            equation_str: ODE 字符串, 用 y'', y' 或 dy/dx 表示导数
                         例: "y'' - 3*y' + 2*y = 0"
                             "y' + 2*y = exp(-x)"
            func_name: 未知函数名, 默认 "y"
            variable: 自变量名, 默认 "x"
            order: ODE 阶数(可选, 自动推断)
            ics: 初值条件 dict, 例 {0: 1, "y'(0)": 2} 表示 y(0)=1, y'(0)=2
        """
        try:
            var = Symbol(variable)
            func = Function(func_name)
            f = func(var)

            eq_sympy, func, var = self._parse_ode(equation_str, func, var)
            f = func(var)

            if ics:
                ic_dict = self._build_ics(ics, func, var)
                sol = dsolve(eq_sympy, f, ics=ic_dict)
            else:
                sol = dsolve(eq_sympy, f)

            sol_list = sol if isinstance(sol, list) else [sol]
            classification = classify_ode(eq_sympy, f)

            return {
                "equation": equation_str,
                "function": func_name,
                "variable": variable,
                "classification": classification[0] if classification else "unknown",
                "solutions": [str(s.rhs) for s in sol_list],
                "solutions_full": [str(s) for s in sol_list],
            }
        except Exception as e:
            raise MathVerifyError(f"微分方程求解失败: {e}")

    def _parse_ode(self, equation_str: str, func, var):
        """将 ODE 字符串转为 SymPy Eq 对象
        支持 y'', y', dy/dx 等记法
        自动检测方程中实际的函数/变量关系
        返回 (Eq, func, var) 三元组"""
        import re
        fname = str(func).replace(f"({var})", "")
        fvar = str(var)
        s = equation_str

        # 自动检测: 如果方程中出现 z' 但 fname != z，以方程中的为准
        deriv_match = re.search(r"(\w)'''|(\w)''|(\w)'", s)
        if deriv_match:
            actual_fname = deriv_match.group(1) or deriv_match.group(2) or deriv_match.group(3)
            if actual_fname != fname:
                fname = actual_fname
                for candidate in [str(var), "x", "y", "t"]:
                    if candidate != fname:
                        fvar = candidate
                        break
                func = Function(fname)
                var = Symbol(fvar)

        # 用占位符避免替换冲突（从高阶到低阶）
        s = re.sub(rf"(?<!\w){fname}'''", f"__D3__", s)
        s = re.sub(rf"(?<!\w){fname}''", f"__D2__", s)
        s = re.sub(rf"(?<!\w){fname}'", f"__D1__", s)
        # 独立的 fname (不在函数调用里，不紧跟字母数字或引号)
        s = re.sub(rf"(?<!\w){fname}(?!['\w(])", f"{fname}({fvar})", s)
        # 还原占位符
        s = s.replace("__D3__", f"Derivative({fname}({fvar}), {fvar}, 3)")
        s = s.replace("__D2__", f"Derivative({fname}({fvar}), {fvar}, 2)")
        s = s.replace("__D1__", f"Derivative({fname}({fvar}), {fvar})")

        local = dict(self.LOCAL_DICT)
        local[fname] = func
        local["Derivative"] = Derivative

        if "=" in s and "==" not in s:
            left_str, right_str = s.split("=", 1)
            left = parse_expr(left_str.strip(), local_dict=local,
                              transformations=self.TRANSFORMATIONS)
            right = parse_expr(right_str.strip(), local_dict=local,
                               transformations=self.TRANSFORMATIONS)
            eq = Eq(left, right)
        else:
            expr = parse_expr(s, local_dict=local,
                              transformations=self.TRANSFORMATIONS)
            eq = Eq(expr, 0)
        return eq, func, var

    def _build_ics(self, ics: dict, func, var):
        """将初值条件 dict 转为 SymPy 格式"""
        f = func(var)
        result = {}
        for key, val in ics.items():
            if isinstance(key, (int, float)):
                result[f.subs(var, key)] = val
            elif "'" in str(key):
                import re
                m = re.match(r"(\w+)('+)\((\d+)\)", str(key))
                if m:
                    order = len(m.group(2))
                    point = int(m.group(3))
                    result[f.diff(var, order).subs(var, point)] = val
        return result

    def verify_ode_solution(self, equation_str: str, solution_str: str,
                            func_name: str = "y", variable: str = "x") -> dict:
        """验证给定函数是否为 ODE 的解

        参数:
            equation_str: ODE 字符串
            solution_str: 学生给出的解, 例 "C1*exp(x) + C2*exp(2*x)"
            func_name: 未知函数名
            variable: 自变量名
        """
        try:
            var = Symbol(variable)
            func = Function(func_name)
            f = func(var)

            eq_sympy, func, var = self._parse_ode(equation_str, func, var)
            f = func(var)
            fname = str(func).replace(f"({var})", "")

            local = dict(self.LOCAL_DICT)
            local.update({f"C{i}": Symbol(f"C{i}") for i in range(1, 10)})
            local["C"] = Symbol("C")

            # solution_str 可能是 "y = expr" 或 "expr = C" 等形式
            sol_str = solution_str.strip()
            if "=" in sol_str:
                left_s, right_s = sol_str.split("=", 1)
                left_s, right_s = left_s.strip(), right_s.strip()
                if left_s == fname or left_s == f"{fname}({var})":
                    sol_str = right_s
                else:
                    # 隐式形式如 "2*x*log(y) - log(y)**2 = C"
                    # 转为 lhs - rhs = 0 检验
                    lhs = parse_expr(left_s, local_dict=local,
                                     transformations=self.TRANSFORMATIONS)
                    rhs = parse_expr(right_s, local_dict=local,
                                     transformations=self.TRANSFORMATIONS)
                    implicit_eq = Eq(lhs - rhs, 0)
                    correct_sol = dsolve(eq_sympy, f)
                    correct_list = correct_sol if isinstance(correct_sol, list) else [correct_sol]
                    # 隐式解验证：F(x,y) = lhs - rhs = 0 应满足 dF 与原 ODE 一致
                    # 即 Fx/Fy = -M/N (若原 ODE 为 M*dx + N*dy = 0)
                    is_correct = False
                    residual_str = "unable to verify implicit solution"
                    F = lhs - rhs
                    # 尝试全微分验证：dF = Fx*dx + Fy*dy
                    # 原 ODE: M*dx + N*dy = 0 隐含 dy/dx = -M/N
                    # 如果 F 是解，dF/dx = Fx + Fy*dy/dx = 0 => Fx - Fy*M/N = 0
                    # 等价于 Fx*N - Fy*M = 0
                    all_free = F.free_symbols
                    vars_in_F = [s for s in all_free if str(s) != "C"]
                    if len(vars_in_F) == 2:
                        # 从原 ODE 的 Eq 形式提取 M,N 或直接代入验证
                        try:
                            xv = Symbol(str(var))
                            yv = [s for s in vars_in_F if s != xv][0] if xv in vars_in_F else vars_in_F[0]
                            if xv not in vars_in_F:
                                xv, yv = vars_in_F[0], vars_in_F[1]
                            Fx = diff(F, xv)
                            Fy = diff(F, yv)
                            # 如果 dF/dx + dF/dy * y'(满足原ODE) = 0 则是解
                            # 原 ODE: eq_sympy 是 Eq(lhs_ode, rhs_ode)
                            # 解出 y' = (rhs_ode - ...) 太复杂
                            # 更简单: 检验 F 是否为原 ODE 的首次积分
                            # M*dx + N*dy = 0 中 F_x = lambda*M, F_y = lambda*N
                            # 从解析后的 eq 提取 M,N
                            from sympy import fraction
                            ode_expr = eq_sympy.lhs - eq_sympy.rhs
                            # 提取关于 Derivative 的系数
                            deriv_term = Derivative(func(var), var)
                            N_coeff = ode_expr.coeff(deriv_term)
                            M_coeff = ode_expr - N_coeff * deriv_term
                            # M*dx + N*dy = 0 对应 M + N*y' = 0
                            # 所以 M = M_coeff, N = N_coeff
                            # 验证 Fx*N - Fy*M = 0 (比例条件)
                            # 替换 y(x) -> yv
                            M_sub = M_coeff.subs(func(var), yv)
                            N_sub = N_coeff.subs(func(var), yv)
                            test = simplify(Fx * N_sub - Fy * M_sub)
                            if test == 0:
                                is_correct = True
                                residual_str = "0"
                        except Exception:
                            pass
                    # fallback: 代入 dsolve 解
                    if not is_correct and correct_list:
                        for csol in correct_list:
                            r = simplify(F.subs(func(var), csol.rhs))
                            if r.is_constant() or simplify(diff(r, var)) == 0:
                                is_correct = True
                                residual_str = "0"
                                break
                    return {
                        "equation": equation_str,
                        "student_solution": solution_str,
                        "correct": bool(is_correct),
                        "residual": residual_str,
                        "computed_solutions": [str(s.rhs) for s in correct_list],
                        "method": "checkodesol_implicit",
                    }

            student_sol = parse_expr(sol_str, local_dict=local,
                                     transformations=self.TRANSFORMATIONS)
            sol_eq = Eq(f, student_sol)

            check = checkodesol(eq_sympy, sol_eq)
            is_correct = check[0]

            correct_sol = dsolve(eq_sympy, f)
            correct_list = correct_sol if isinstance(correct_sol, list) else [correct_sol]

            return {
                "equation": equation_str,
                "student_solution": solution_str,
                "correct": bool(is_correct),
                "residual": str(simplify(check[1])) if not is_correct else "0",
                "computed_solutions": [str(s.rhs) for s in correct_list],
                "method": "checkodesol",
            }
        except Exception as e:
            raise MathVerifyError(f"ODE 解验证失败: {e}")

