import ast
from collections.abc import Callable
import math
import operator
import re
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)


class SafeCalculatorEngine:
    """Evaluates and compiles arithmetic/scientific expressions safely via AST whitelisting."""

    OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    CONSTANTS = {
        "pi": math.pi,
        "π": math.pi,
        "e": math.e,
        "tau": math.tau,
    }

    FUNC_NAMES = (
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
        "sin",
        "cos",
        "tan",
        "log",
        "ln",
        "sqrt",
        "cbrt",
        "abs",
        "fact",
        "exp",
    )

    @classmethod
    def evaluate(
        cls,
        expression: str,
        deg_mode: bool = True,
        variables: dict[str, float] | None = None,
    ) -> float | int:
        sanitized = cls._preprocess(expression)
        tree = ast.parse(sanitized, mode="eval")
        functions = cls._get_functions(deg_mode)
        return cls._eval_node(tree.body, functions, variables or {})

    @classmethod
    def compile_function(
        cls,
        expression: str,
        deg_mode: bool = True,
        var_name: str = "x",
    ) -> Callable[[float], float]:
        sanitized = cls._preprocess(expression)
        tree = ast.parse(sanitized, mode="eval")
        functions = cls._get_functions(deg_mode)
        cls._validate_node(tree.body, functions, {var_name})

        def _compiled(val: float) -> float:
            return float(cls._eval_node(tree.body, functions, {var_name: val}))

        return _compiled

    @classmethod
    def _preprocess(cls, expression: str) -> str:
        expr = expression.strip()
        open_count = expr.count("(")
        close_count = expr.count(")")
        if open_count > close_count:
            expr += ")" * (open_count - close_count)

        expr = (
            expr.replace("×", "*")
            .replace("÷", "/")
            .replace("−", "-")
            .replace("^", "**")
            .replace("∛(", "cbrt(")
            .replace("∛", "cbrt")
            .replace("√(", "sqrt(")
            .replace("√", "sqrt")
        )

        expr = cls._rewrite_factorials(expr)

        sci_literals: list[str] = []

        def _stash_sci(match: re.Match) -> str:
            sci_literals.append(match.group(0))
            return f"__SCI_{len(sci_literals) - 1}__"

        expr = re.sub(r"\b\d+(?:\.\d+)?[eE][+-]?\d+\b", _stash_sci, expr)

        func_pattern = "|".join(cls.FUNC_NAMES)
        expr = re.sub(
            rf"(\d|\)|π|pi|tau|\be|\bx)(?=\(|π|pi|tau|\be\b|\bx\b|{func_pattern})",
            r"\1*",
            expr,
        )
        expr = re.sub(r"(\)|π|pi|tau|\be|\bx)(?=\d)", r"\1*", expr)

        for idx, literal in enumerate(sci_literals):
            expr = expr.replace(f"__SCI_{idx}__", literal)

        return expr

    @staticmethod
    def _rewrite_factorials(expr: str) -> str:
        while True:
            updated = re.sub(r"(\d+(?:\.\d+)?|π|pi|tau|\be|\bx)!", r"fact(\1)", expr)
            if updated == expr:
                break
            expr = updated

        while ")!" in expr:
            bang_idx = expr.index(")!")
            depth = 0
            start_idx = -1
            for i in range(bang_idx, -1, -1):
                if expr[i] == ")":
                    depth += 1
                elif expr[i] == "(":
                    depth -= 1
                    if depth == 0:
                        start_idx = i
                        break
            if start_idx == -1:
                break
            inner = expr[start_idx : bang_idx + 1]
            expr = expr[:start_idx] + f"fact{inner}" + expr[bang_idx + 2 :]
        return expr

    @classmethod
    def _get_functions(cls, deg_mode: bool) -> dict[str, Callable]:
        def _trig(fn):
            return (lambda x: fn(math.radians(x))) if deg_mode else fn

        def _inv_trig(fn):
            def _wrapped(x: float) -> float:
                if x < -1.0 or x > 1.0:
                    raise ValueError("Inverse sin/cos input must be within [-1, 1]")
                res = fn(x)
                return math.degrees(res) if deg_mode else res

            return _wrapped

        def _atan(x: float) -> float:
            res = math.atan(x)
            return math.degrees(res) if deg_mode else res

        def _tan(x: float) -> float:
            rad = math.radians(x) if deg_mode else x
            if abs(math.cos(rad)) < 1e-12:
                raise ValueError("Tangent is undefined at odd multiples of 90° (π/2)")
            return math.tan(rad)

        def _log10(x: float) -> float:
            if x <= 0:
                raise ValueError("Logarithm is undefined for zero or negative values")
            return math.log10(x)

        def _ln(x: float) -> float:
            if x <= 0:
                raise ValueError("Natural log is undefined for zero or negative values")
            return math.log(x)

        def _sqrt(x: float) -> float:
            if x < 0:
                raise ValueError("Square root of a negative number is not real")
            return math.sqrt(x)

        def _cbrt(x: float) -> float:
            return math.copysign(abs(x) ** (1.0 / 3.0), x)

        def _factorial(x: float | int) -> int:
            if isinstance(x, float):
                if not x.is_integer():
                    raise ValueError("Factorial requires a non-negative integer")
                x = int(x)
            if not isinstance(x, int) or x < 0:
                raise ValueError("Factorial requires a non-negative integer")
            if x > 170:
                raise ValueError("Factorial input exceeds 170 (floating-point limit)")
            return math.factorial(x)

        return {
            "sin": _trig(math.sin),
            "cos": _trig(math.cos),
            "tan": _tan,
            "asin": _inv_trig(math.asin),
            "acos": _inv_trig(math.acos),
            "atan": _atan,
            "sinh": math.sinh,
            "cosh": math.cosh,
            "tanh": math.tanh,
            "log": _log10,
            "ln": _ln,
            "sqrt": _sqrt,
            "cbrt": _cbrt,
            "abs": abs,
            "fact": _factorial,
            "exp": math.exp,
        }

    @classmethod
    def _validate_node(
        cls,
        node: ast.AST,
        functions: dict[str, Callable],
        allowed_vars: set[str],
    ) -> None:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return
        if isinstance(node, ast.Name):
            if node.id in cls.CONSTANTS or node.id in allowed_vars:
                return
            raise ValueError(f"Unknown symbol: '{node.id}'")
        if isinstance(node, ast.BinOp) and type(node.op) in cls.OPERATORS:
            cls._validate_node(node.left, functions, allowed_vars)
            cls._validate_node(node.right, functions, allowed_vars)
            return
        if isinstance(node, ast.UnaryOp) and type(node.op) in cls.OPERATORS:
            cls._validate_node(node.operand, functions, allowed_vars)
            return
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise ValueError("Invalid function call syntax")
            if node.func.id not in functions:
                raise ValueError(f"Unsupported function: '{node.func.id}'")
            if len(node.args) != 1:
                raise ValueError(f"'{node.func.id}' expects 1 argument")
            cls._validate_node(node.args[0], functions, allowed_vars)
            return
        raise ValueError("Invalid mathematical expression")

    @classmethod
    def _eval_node(
        cls,
        node: ast.AST,
        functions: dict[str, Callable],
        variables: dict[str, float],
    ) -> float | int:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in variables:
                return variables[node.id]
            if node.id in cls.CONSTANTS:
                return cls.CONSTANTS[node.id]
            raise ValueError(f"Unknown symbol: '{node.id}'")
        if isinstance(node, ast.BinOp) and type(node.op) in cls.OPERATORS:
            left = cls._eval_node(node.left, functions, variables)
            right = cls._eval_node(node.right, functions, variables)
            return cls.OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in cls.OPERATORS:
            operand = cls._eval_node(node.operand, functions, variables)
            return cls.OPERATORS[type(node.op)](operand)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise ValueError("Invalid function call syntax")
            func_name = node.func.id
            if func_name not in functions:
                raise ValueError(f"Unsupported function: '{func_name}'")
            if len(node.args) != 1:
                raise ValueError(f"'{func_name}' expects exactly 1 argument")
            arg_val = cls._eval_node(node.args[0], functions, variables)
            return functions[func_name](arg_val)
        raise ValueError("Invalid mathematical expression")


class EngineeringUnitConverter:
    """High-precision physical unit converter across six core engineering domains."""

    CATEGORIES = ("Length", "Mass", "Temperature", "Pressure", "Energy", "Power")

    LINEAR_UNITS: dict[str, dict[str, tuple[str, float]]] = {
        "Length": {
            "Meter (m)": ("m", 1.0),
            "Kilometer (km)": ("km", 1_000.0),
            "Centimeter (cm)": ("cm", 0.01),
            "Millimeter (mm)": ("mm", 0.001),
            "Micrometer (µm)": ("µm", 1e-6),
            "Nanometer (nm)": ("nm", 1e-9),
            "Inch (in)": ("in", 0.0254),
            "Foot (ft)": ("ft", 0.3048),
            "Yard (yd)": ("yd", 0.9144),
            "Mile (mi)": ("mi", 1_609.344),
            "Nautical Mile (nmi)": ("nmi", 1_852.0),
        },
        "Mass": {
            "Kilogram (kg)": ("kg", 1.0),
            "Gram (g)": ("g", 0.001),
            "Milligram (mg)": ("mg", 1e-6),
            "Microgram (µg)": ("µg", 1e-9),
            "Metric Ton (t)": ("t", 1_000.0),
            "Pound (lb)": ("lb", 0.45359237),
            "Ounce (oz)": ("oz", 0.45359237 / 16.0),
            "Short Ton US (ton)": ("ton", 907.18474),
            "Slug (slug)": ("slug", 0.45359237 * 9.80665 / 0.3048),
        },
        "Pressure": {
            "Pascal (Pa)": ("Pa", 1.0),
            "Kilopascal (kPa)": ("kPa", 1e3),
            "Megapascal (MPa)": ("MPa", 1e6),
            "Gigapascal (GPa)": ("GPa", 1e9),
            "Bar (bar)": ("bar", 1e5),
            "Millibar (mbar)": ("mbar", 100.0),
            "Atmosphere (atm)": ("atm", 101_325.0),
            "Pound / sq in (psi)": ("psi", 0.45359237 * 9.80665 / (0.0254**2)),
            "Kip / sq in (ksi)": ("ksi", 1_000.0 * 0.45359237 * 9.80665 / (0.0254**2)),
            "Torr / mmHg (mmHg)": ("mmHg", 101_325.0 / 760.0),
            "Inch of Mercury (inHg)": ("inHg", 3_386.389),
        },
        "Energy": {
            "Joule (J)": ("J", 1.0),
            "Kilojoule (kJ)": ("kJ", 1e3),
            "Megajoule (MJ)": ("MJ", 1e6),
            "Calorie (cal)": ("cal", 4.184),
            "Kilocalorie (kcal)": ("kcal", 4_184.0),
            "Watt-hour (Wh)": ("Wh", 3_600.0),
            "Kilowatt-hour (kWh)": ("kWh", 3.6e6),
            "British Thermal Unit (BTU)": ("BTU", 1_055.05585262),
            "Foot-pound (ft·lbf)": ("ft·lbf", 0.45359237 * 9.80665 * 0.3048),
            "Electronvolt (eV)": ("eV", 1.602176634e-19),
        },
        "Power": {
            "Watt (W)": ("W", 1.0),
            "Kilowatt (kW)": ("kW", 1e3),
            "Megawatt (MW)": ("MW", 1e6),
            "Horsepower Mech (hp)": ("hp", 550.0 * 0.45359237 * 9.80665 * 0.3048),
            "Horsepower Metric (PS)": ("PS", 75.0 * 9.80665),
            "BTU per hour (BTU/h)": ("BTU/h", 1_055.05585262 / 3_600.0),
            "Foot-pound / sec (ft·lbf/s)": ("ft·lbf/s", 0.45359237 * 9.80665 * 0.3048),
            "Ton of Refrigeration (TR)": ("TR", 12_000.0 * 1_055.05585262 / 3_600.0),
        },
    }

    TEMP_UNITS: dict[str, str] = {
        "Celsius (°C)": "°C",
        "Fahrenheit (°F)": "°F",
        "Kelvin (K)": "K",
        "Rankine (°R)": "°R",
    }

    DEFAULT_PAIRS: dict[str, tuple[str, str]] = {
        "Length": ("Millimeter (mm)", "Inch (in)"),
        "Mass": ("Kilogram (kg)", "Pound (lb)"),
        "Temperature": ("Celsius (°C)", "Fahrenheit (°F)"),
        "Pressure": ("Megapascal (MPa)", "Pound / sq in (psi)"),
        "Energy": ("Kilojoule (kJ)", "British Thermal Unit (BTU)"),
        "Power": ("Kilowatt (kW)", "Horsepower Mech (hp)"),
    }

    @classmethod
    def get_unit_names(cls, category: str) -> list[str]:
        if category == "Temperature":
            return list(cls.TEMP_UNITS.keys())
        return list(cls.LINEAR_UNITS[category].keys())

    @classmethod
    def get_symbol(cls, category: str, unit_name: str) -> str:
        if category == "Temperature":
            return cls.TEMP_UNITS[unit_name]
        return cls.LINEAR_UNITS[category][unit_name][0]

    @classmethod
    def to_kelvin(cls, value: float, unit_name: str) -> float:
        if unit_name == "Celsius (°C)":
            return value + 273.15
        if unit_name == "Fahrenheit (°F)":
            return (value - 32.0) * (5.0 / 9.0) + 273.15
        if unit_name == "Kelvin (K)":
            return value
        if unit_name == "Rankine (°R)":
            return value * (5.0 / 9.0)
        raise ValueError(f"Unknown temperature unit: {unit_name}")

    @classmethod
    def from_kelvin(cls, kelvin: float, unit_name: str) -> float:
        if unit_name == "Celsius (°C)":
            return kelvin - 273.15
        if unit_name == "Fahrenheit (°F)":
            return (kelvin - 273.15) * (9.0 / 5.0) + 32.0
        if unit_name == "Kelvin (K)":
            return kelvin
        if unit_name == "Rankine (°R)":
            return kelvin * (9.0 / 5.0)
        raise ValueError(f"Unknown temperature unit: {unit_name}")

    @classmethod
    def convert(cls, category: str, value: float, from_unit: str, to_unit: str) -> float:
        if from_unit == to_unit:
            return value
        if category == "Temperature":
            return cls.from_kelvin(cls.to_kelvin(value, from_unit), to_unit)
        units = cls.LINEAR_UNITS[category]
        return (value * units[from_unit][1]) / units[to_unit][1]

    @classmethod
    def convert_all(cls, category: str, value: float, from_unit: str) -> list[dict]:
        return [
            {
                "name": target,
                "symbol": cls.get_symbol(category, target),
                "value": cls.convert(category, value, from_unit, target),
            }
            for target in cls.get_unit_names(category)
        ]

    @classmethod
    def describe_relation(cls, category: str, from_unit: str, to_unit: str) -> str:
        s_from = cls.get_symbol(category, from_unit)
        s_to = cls.get_symbol(category, to_unit)
        if from_unit == to_unit:
            return f"Identity: 1 {s_from} = 1 {s_to}"
        if category == "Temperature":
            formulas = {
                ("Celsius (°C)", "Fahrenheit (°F)"): "T(°F) = T(°C) × 9/5 + 32",
                ("Fahrenheit (°F)", "Celsius (°C)"): "T(°C) = (T(°F) − 32) × 5/9",
                ("Celsius (°C)", "Kelvin (K)"): "T(K) = T(°C) + 273.15",
                ("Kelvin (K)", "Celsius (°C)"): "T(°C) = T(K) − 273.15",
                ("Fahrenheit (°F)", "Kelvin (K)"): "T(K) = (T(°F) − 32) × 5/9 + 273.15",
                ("Kelvin (K)", "Fahrenheit (°F)"): "T(°F) = (T(K) − 273.15) × 9/5 + 32",
                ("Kelvin (K)", "Rankine (°R)"): "T(°R) = T(K) × 9/5",
                ("Rankine (°R)", "Kelvin (K)"): "T(K) = T(°R) × 5/9",
            }
            return formulas.get((from_unit, to_unit), f"{s_from} → {s_to}")
        factor = cls.convert(category, 1.0, from_unit, to_unit)
        return f"1 {s_from} = {factor:.8g} {s_to}"


def format_number(val: float | int, force_scientific: bool = False) -> str:
    if isinstance(val, float) and abs(val) < 1e-13:
        return "0"
    if force_scientific:
        return f"{float(val):.8e}".replace("e+0", "e").replace("e-0", "e-")
    if isinstance(val, float) and val.is_integer() and abs(val) < 1e15:
        return str(int(val))
    if isinstance(val, float):
        if abs(val) >= 1e13 or (0 < abs(val) < 1e-6):
            return f"{val:.8e}".replace("e+0", "e").replace("e-0", "e-")
        return f"{val:.10f}".rstrip("0").rstrip(".")
    return str(val)


@app.get("/")
def index():
    unit_catalog = {
        cat: {
            "units": EngineeringUnitConverter.get_unit_names(cat),
            "defaults": list(EngineeringUnitConverter.DEFAULT_PAIRS[cat]),
        }
        for cat in EngineeringUnitConverter.CATEGORIES
    }
    return render_template_string(HTML_TEMPLATE, unit_catalog=unit_catalog)


@app.post("/api/calculate")
def api_calculate():
    data = request.get_json(silent=True) or {}
    expr = str(data.get("expression", "")).strip()
    deg_mode = bool(data.get("deg_mode", True))
    if not expr:
        return jsonify({"ok": True, "result": 0, "formatted": ""})
    try:
        val = SafeCalculatorEngine.evaluate(expr, deg_mode=deg_mode)
        return jsonify({"ok": True, "result": float(val), "formatted": format_number(val)})
    except ZeroDivisionError:
        return jsonify({"ok": False, "error": "Division by zero is undefined"}), 400
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception:
        return jsonify({"ok": False, "error": "Syntax error"}), 400


@app.post("/api/convert")
def api_convert():
    data = request.get_json(silent=True) or {}
    category = str(data.get("category", "Length"))
    raw_expr = str(data.get("expression", "")).strip()
    from_unit = str(data.get("from_unit", ""))
    to_unit = str(data.get("to_unit", ""))
    deg_mode = bool(data.get("deg_mode", True))
    sci_mode = bool(data.get("sci_mode", False))

    if category not in EngineeringUnitConverter.CATEGORIES:
        return jsonify({"ok": False, "error": "Invalid category"}), 400

    formula = EngineeringUnitConverter.describe_relation(category, from_unit, to_unit)
    if not raw_expr:
        return jsonify({"ok": True, "formatted": "", "formula": formula, "equivalents": []})

    try:
        val = float(SafeCalculatorEngine.evaluate(raw_expr, deg_mode=deg_mode))
        if math.isnan(val) or math.isinf(val):
            raise ValueError("Out of range")

        warning = ""
        if category == "Temperature" and EngineeringUnitConverter.to_kelvin(val, from_unit) < 0:
            warning = "Warning: Temperature is below absolute zero (0 K)."

        converted = EngineeringUnitConverter.convert(category, val, from_unit, to_unit)
        eq_list = EngineeringUnitConverter.convert_all(category, val, from_unit)
        for item in eq_list:
            item["formatted"] = format_number(item["value"], force_scientific=sci_mode)

        return jsonify(
            {
                "ok": True,
                "formatted": format_number(converted, force_scientific=sci_mode),
                "symbol": EngineeringUnitConverter.get_symbol(category, to_unit),
                "formula": formula,
                "warning": warning,
                "equivalents": eq_list,
            }
        )
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc), "formula": formula}), 400


@app.post("/api/plot")
def api_plot():
    data = request.get_json(silent=True) or {}
    curves = data.get("curves", [])
    x_min = float(data.get("x_min", -10.0))
    x_max = float(data.get("x_max", 10.0))
    samples = max(200, min(1200, int(data.get("samples", 650))))
    deg_mode = bool(data.get("deg_mode", False))

    if x_max <= x_min:
        return jsonify({"ok": False, "error": "x_max must exceed x_min"}), 400

    xs = [x_min + (i / samples) * (x_max - x_min) for i in range(samples + 1)]
    output_curves = []

    for item in curves:
        expr = str(item.get("expr", "")).strip()
        enabled = bool(item.get("enabled", True))
        if not expr:
            output_curves.append({"valid": True, "empty": True, "ys": []})
            continue
        try:
            fn = SafeCalculatorEngine.compile_function(expr, deg_mode=deg_mode, var_name="x")
            if not enabled:
                output_curves.append({"valid": True, "empty": False, "ys": []})
                continue
            ys: list[float | None] = []
            for x in xs:
                try:
                    y = fn(x)
                    if math.isnan(y) or math.isinf(y) or abs(y) > 1e8:
                        ys.append(None)
                    else:
                        ys.append(y)
                except Exception:
                    ys.append(None)
            output_curves.append({"valid": True, "empty": False, "ys": ys})
        except Exception as exc:
            output_curves.append({"valid": False, "error": str(exc), "ys": []})

    return jsonify({"ok": True, "xs": xs, "curves": output_curves})


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Python Utility Suite</title>
  <style>
    :root {
      --bg-dark: #181825;
      --bg-card: #1e1e2e;
      --bg-panel: #11111b;
      --bg-btn: #313244;
      --bg-btn-alt: #282a36;
      --text: #cdd6f4;
      --muted: #a6adc8;
      --blue: #89b4fa;
      --green: #a6e3a1;
      --red: #f38ba8;
      --peach: #fab387;
      --yellow: #f9e2af;
      --mauve: #cba6f7;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg-dark);
      color: var(--text);
      font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      display: flex;
      justify-content: center;
      padding: 16px;
    }
    .shell {
      width: 100%;
      max-width: 720px;
      background: var(--bg-card);
      border-radius: 12px;
      border: 1px solid #313244;
      overflow: hidden;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
    }
    .tabs {
      display: flex;
      background: #14141f;
      border-bottom: 1px solid #313244;
      overflow-x: auto;
    }
    .tab-btn {
      flex: 1;
      padding: 12px 10px;
      background: transparent;
      border: none;
      color: var(--muted);
      font-weight: 700;
      font-size: 0.92rem;
      cursor: pointer;
      border-bottom: 3px solid transparent;
      white-space: nowrap;
    }
    .tab-btn.active {
      color: #fff;
      background: var(--bg-card);
      border-bottom-color: var(--blue);
    }
    .panel { display: none; padding: 16px; }
    .panel.active { display: block; }
    .card-box {
      background: var(--bg-panel);
      border-radius: 8px;
      padding: 12px 14px;
      margin-bottom: 12px;
    }
    .mono { font-family: ui-monospace, "DejaVu Sans Mono", Consolas, monospace; }
    button {
      border: none;
      border-radius: 6px;
      font-weight: 700;
      cursor: pointer;
      transition: filter 0.12s ease;
    }
    button:hover:not(:disabled) { filter: brightness(1.12); }
    button:disabled { opacity: 0.45; cursor: not-allowed; }
    input[type="text"], input[type="number"], select {
      background: var(--bg-card);
      color: var(--text);
      border: 1px solid #313244;
      border-radius: 6px;
      padding: 8px 10px;
      font-size: 0.98rem;
      outline: none;
    }
    input:focus, select:focus { border-color: var(--blue); }

    /* Calculator */
    .badge-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
    .badge {
      background: var(--bg-btn);
      color: var(--mauve);
      padding: 2px 8px;
      border-radius: 4px;
      font-size: 0.78rem;
      font-weight: 700;
    }
    .calc-input {
      width: 100%;
      background: transparent !important;
      border: none !important;
      color: var(--green) !important;
      font-size: 1.65rem !important;
      font-weight: 700;
      text-align: right;
      padding: 4px 0 !important;
    }
    .calc-preview {
      text-align: right;
      color: var(--blue);
      min-height: 1.3em;
      font-size: 1rem;
    }
    .mem-strip { display: grid; grid-template-columns: repeat(6, 1fr); gap: 6px; margin-bottom: 8px; }
    .mem-strip button { padding: 7px; background: var(--bg-btn); color: var(--yellow); font-size: 0.85rem; }
    .keypad { display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; margin-bottom: 12px; }
    .keypad button { padding: 12px 6px; font-size: 1rem; background: var(--bg-btn-alt); color: var(--text); }
    .keypad button.sci { background: #262738; color: var(--peach); }
    .keypad button.op { background: var(--bg-btn); color: var(--blue); }
    .keypad button.danger { background: var(--red); color: var(--bg-panel); }
    .keypad button.eq { background: var(--green); color: var(--bg-panel); grid-column: span 2; }
    .keypad button.zero { grid-column: span 2; }
    .listbox {
      background: var(--bg-panel);
      border-radius: 6px;
      max-height: 145px;
      overflow-y: auto;
      padding: 6px;
      font-size: 0.88rem;
    }
    .list-row {
      padding: 6px 8px;
      border-radius: 4px;
      cursor: pointer;
      display: flex;
      justify-content: space-between;
    }
    .list-row:hover { background: #262738; }

    /* Stopwatch & Timer */
    .big-readout {
      font-size: 2.5rem;
      font-weight: 700;
      text-align: center;
      padding: 10px 0;
    }
    .btn-row { display: flex; gap: 8px; margin-bottom: 12px; }
    .btn-row button { flex: 1; padding: 10px; font-size: 0.95rem; }
    .progress-track {
      width: 100%;
      height: 10px;
      background: #282a36;
      border-radius: 999px;
      overflow: hidden;
      margin-top: 8px;
    }
    .progress-fill {
      height: 100%;
      width: 100%;
      background: var(--mauve);
      transition: width 0.1s linear, background-color 0.2s ease;
    }
    .spin-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 12px; text-align: center; }
    .spin-grid input { width: 100%; text-align: center; font-size: 1.2rem; font-weight: 700; }

    /* Converter */
    .cat-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-bottom: 12px; }
    .cat-grid button { padding: 8px; background: var(--bg-btn); color: var(--text); }
    .cat-grid button.active { background: var(--blue); color: var(--bg-panel); }
    .conv-row { display: grid; grid-template-columns: 3fr 2fr; gap: 8px; align-items: center; }

    /* Plotter */
    .plot-toolbar { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 10px; }
    .plot-toolbar button, .plot-toolbar select { padding: 6px 9px; font-size: 0.84rem; background: var(--bg-btn); color: var(--text); }
    .slots-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
    .slot-item { display: flex; align-items: center; gap: 6px; }
    .slot-item input[type="text"] { flex: 1; padding: 6px 8px; font-size: 0.9rem; width: 100%; }
    canvas#plotCanvas {
      width: 100%;
      height: 330px;
      background: var(--bg-panel);
      border-radius: 8px;
      border: 1px solid #313244;
      cursor: crosshair;
      display: block;
    }
    .status-bar {
      background: #14141f;
      color: #7f849c;
      font-size: 0.8rem;
      padding: 8px 14px;
      border-top: 1px solid #313244;
    }
    @media (max-width: 560px) {
      .slots-grid, .conv-row { grid-template-columns: 1fr; }
      .big-readout { font-size: 2rem; }
    }
  </style>
</head>
<body>
  <div class="shell">
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab(0)">Calculator</button>
      <button class="tab-btn" onclick="switchTab(1)">Stopwatch</button>
      <button class="tab-btn" onclick="switchTab(2)">Timer</button>
      <button class="tab-btn" onclick="switchTab(3)">Converter</button>
      <button class="tab-btn" onclick="switchTab(4)">Plotter</button>
    </div>

    <!-- 1. CALCULATOR -->
    <div id="tab-0" class="panel active">
      <div class="card-box">
        <div class="badge-row">
          <div>
            <span id="degBadge" class="badge">DEG</span>
            <span id="memBadge" style="color:var(--yellow);font-size:0.8rem;margin-left:8px;" class="mono"></span>
          </div>
          <div style="display:flex;gap:6px;">
            <button style="background:var(--bg-btn);color:var(--text);padding:4px 9px;font-size:0.8rem;" onclick="copyCalc()">Copy</button>
            <button style="background:var(--bg-btn);color:var(--blue);padding:4px 9px;font-size:0.8rem;" onclick="sendCalcToPlot()">Plot f(x)</button>
          </div>
        </div>
        <input id="calcInput" class="calc-input mono" type="text" placeholder="0" autocomplete="off" />
        <div id="calcPreview" class="calc-preview mono"></div>
      </div>

      <div class="mem-strip">
        <button id="degBtn" style="color:var(--mauve);" onclick="toggleDegMode()">DEG</button>
        <button id="invBtn" style="color:var(--mauve);" onclick="toggleInvMode()">INV</button>
        <button onclick="memAction('MC')">MC</button>
        <button onclick="memAction('MR')">MR</button>
        <button onclick="memAction('M+')">M+</button>
        <button onclick="memAction('M-')">M-</button>
      </div>

      <div class="keypad">
        <button class="sci" data-base="sin" onclick="pressCalc(this)">sin</button>
        <button class="sci" data-base="cos" onclick="pressCalc(this)">cos</button>
        <button class="sci" data-base="tan" onclick="pressCalc(this)">tan</button>
        <button class="sci" data-base="√" onclick="pressCalc(this)">√</button>
        <button class="sci" onclick="insertCalc('^')">^</button>

        <button class="sci" data-base="ln" onclick="pressCalc(this)">ln</button>
        <button class="sci" data-base="log" onclick="pressCalc(this)">log</button>
        <button class="sci" onclick="insertCalc('!')">!</button>
        <button class="sci" onclick="insertCalc('π')">π</button>
        <button class="sci" onclick="insertCalc('e')">e</button>

        <button class="danger" onclick="clearCalc()">C</button>
        <button class="op" onclick="insertCalc('(')">(</button>
        <button class="op" onclick="insertCalc(')')">)</button>
        <button class="danger" onclick="backspaceCalc()">⌫</button>
        <button class="op" onclick="insertCalc('÷')">÷</button>

        <button onclick="insertCalc('7')">7</button>
        <button onclick="insertCalc('8')">8</button>
        <button onclick="insertCalc('9')">9</button>
        <button class="op" onclick="insertCalc('e')">EE</button>
        <button class="op" onclick="insertCalc('×')">×</button>

        <button onclick="insertCalc('4')">4</button>
        <button onclick="insertCalc('5')">5</button>
        <button onclick="insertCalc('6')">6</button>
        <button class="op" onclick="insertAns()">Ans</button>
        <button class="op" onclick="insertCalc('-')">-</button>

        <button onclick="insertCalc('1')">1</button>
        <button onclick="insertCalc('2')">2</button>
        <button onclick="insertCalc('3')">3</button>
        <button class="op" onclick="insertCalc('%')">%</button>
        <button class="op" onclick="insertCalc('+')">+</button>

        <button class="zero" onclick="insertCalc('0')">0</button>
        <button onclick="insertCalc('.')">.</button>
        <button class="eq" onclick="evaluateCalc()">=</button>
      </div>

      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
        <span style="font-size:0.82rem;color:var(--muted);font-weight:700;">History Tape (click to reuse)</span>
        <button style="background:var(--bg-btn);color:var(--text);padding:3px 8px;font-size:0.78rem;" onclick="clearHistory()">Clear</button>
      </div>
      <div id="calcHistory" class="listbox mono"></div>
    </div>

    <!-- 2. STOPWATCH -->
    <div id="tab-1" class="panel">
      <div class="card-box">
        <div id="swDisplay" class="big-readout mono" style="color:var(--blue);">00:00:00.00</div>
        <div id="swCurrentLap" class="mono" style="text-align:center;color:var(--muted);font-size:0.9rem;">Current Lap: 00:00:00.00</div>
      </div>
      <div class="btn-row">
        <button id="swStartBtn" style="background:var(--green);color:var(--bg-panel);" onclick="swToggle()">Start</button>
        <button id="swLapBtn" style="background:var(--bg-btn);color:var(--text);" disabled onclick="swRecordLap()">Lap</button>
        <button style="background:var(--red);color:var(--bg-panel);" onclick="swReset()">Reset</button>
        <button id="swExportBtn" style="background:var(--bg-btn);color:var(--yellow);" disabled onclick="swExportCSV()">Export CSV</button>
      </div>
      <div id="swStats" class="card-box mono" style="text-align:center;font-size:0.88rem;padding:8px;">
        Laps: 0 &nbsp;|&nbsp; Best: --:--.-- &nbsp;|&nbsp; Avg: --:--.--
      </div>
      <div id="swLapList" class="listbox mono" style="max-height:260px;"></div>
    </div>

    <!-- 3. TIMER -->
    <div id="tab-2" class="panel">
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:10px;">
        <label style="font-size:0.9rem;color:var(--muted);">Label:</label>
        <input id="tmLabel" type="text" value="Focus / Process Timer" style="flex:1;" />
      </div>
      <div class="card-box">
        <div id="tmDisplay" class="big-readout mono" style="color:var(--mauve);">00:01:00</div>
        <div class="progress-track"><div id="tmProgress" class="progress-fill"></div></div>
      </div>
      <div class="spin-grid">
        <div><div style="font-size:0.82rem;color:var(--muted);margin-bottom:4px;">Hours</div><input id="tmHrs" type="number" min="0" max="99" value="0" onchange="tmSyncPreview()" /></div>
        <div><div style="font-size:0.82rem;color:var(--muted);margin-bottom:4px;">Minutes</div><input id="tmMins" type="number" min="0" max="59" value="1" onchange="tmSyncPreview()" /></div>
        <div><div style="font-size:0.82rem;color:var(--muted);margin-bottom:4px;">Seconds</div><input id="tmSecs" type="number" min="0" max="59" value="0" onchange="tmSyncPreview()" /></div>
      </div>
      <div class="btn-row">
        <button style="background:var(--bg-btn);color:var(--text);" onclick="tmApplyPreset(60)">1m</button>
        <button style="background:var(--bg-btn);color:var(--text);" onclick="tmApplyPreset(300)">5m</button>
        <button style="background:var(--bg-btn);color:var(--text);" onclick="tmApplyPreset(900)">15m</button>
        <button style="background:var(--bg-btn);color:var(--text);" onclick="tmApplyPreset(1500)">25m</button>
        <button style="background:#262738;color:var(--blue);" onclick="tmAddSeconds(30)">+30s</button>
        <button style="background:#262738;color:var(--blue);" onclick="tmAddSeconds(60)">+1m</button>
      </div>
      <label style="display:flex;align-items:center;gap:8px;margin-bottom:12px;font-size:0.9rem;cursor:pointer;">
        <input id="tmRepeat" type="checkbox" /> Auto-repeat interval when countdown finishes
      </label>
      <div class="btn-row">
        <button id="tmStartBtn" style="background:var(--green);color:var(--bg-panel);" onclick="tmToggle()">Start</button>
        <button style="background:var(--red);color:var(--bg-panel);" onclick="tmReset()">Reset</button>
      </div>
    </div>

    <!-- 4. UNIT CONVERTER -->
    <div id="tab-3" class="panel">
      <div id="catGrid" class="cat-grid"></div>
      <div class="card-box">
        <div style="font-size:0.8rem;color:var(--muted);margin-bottom:4px;">From (supports math expressions, e.g. 25.4*3):</div>
        <div class="conv-row" style="margin-bottom:10px;">
          <input id="convInput" class="mono" type="text" value="100" style="color:var(--blue);font-weight:700;font-size:1.15rem;" />
          <select id="convFrom" onchange="convRecalc()"></select>
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
          <span id="convFormula" class="mono" style="color:var(--yellow);font-size:0.86rem;"></span>
          <button style="background:var(--bg-btn);color:var(--mauve);padding:5px 10px;font-size:0.84rem;" onclick="convSwap()">⇄ Swap</button>
        </div>
        <div style="font-size:0.8rem;color:var(--muted);margin-bottom:4px;">Converted Result:</div>
        <div class="conv-row">
          <input id="convOutput" class="mono" type="text" readonly style="color:var(--green);font-weight:700;font-size:1.15rem;" />
          <select id="convTo" onchange="convRecalc()"></select>
        </div>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;flex-wrap:wrap;gap:8px;">
        <div style="display:flex;gap:6px;">
          <button style="background:var(--bg-btn);color:var(--green);padding:6px 10px;font-size:0.85rem;" onclick="convCopy()">Copy Result</button>
          <button style="background:var(--bg-btn);color:var(--blue);padding:6px 10px;font-size:0.85rem;" onclick="convSendToCalc()">Send to Calculator</button>
        </div>
        <label style="font-size:0.86rem;cursor:pointer;"><input id="convSci" type="checkbox" onchange="convRecalc()" /> Scientific Notation</label>
      </div>
      <div style="font-size:0.82rem;color:var(--muted);font-weight:700;margin-bottom:4px;">All Equivalents in Category (click row to select & copy)</div>
      <div id="convAllList" class="listbox mono" style="max-height:210px;"></div>
    </div>

    <!-- 5. 2D FUNCTION PLOTTER -->
    <div id="tab-4" class="panel">
      <div class="plot-toolbar">
        <select id="plotPreset" onchange="applyPlotPreset()">
          <option value="trig">Trig & Linear</option>
          <option value="damped">Damped Wave</option>
          <option value="poly">Polynomial</option>
          <option value="asym">Asymptotes</option>
          <option value="gauss">Gaussian Bell</option>
        </select>
        <button id="plotDegBtn" style="color:var(--blue);" onclick="toggleDegMode()">RAD</button>
        <button onclick="plotZoomCenter(0.75)">Zoom +</button>
        <button onclick="plotZoomCenter(1/0.75)">Zoom −</button>
        <button onclick="plotFitY()">Fit Y</button>
        <button onclick="plotResetView()">Reset</button>
        <button style="color:var(--green);" onclick="plotSavePNG()">Save PNG</button>
      </div>
      <div class="card-box">
        <div id="plotSlots" class="slots-grid"></div>
      </div>
      <canvas id="plotCanvas" width="680" height="330"></canvas>
      <div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;flex-wrap:wrap;gap:6px;">
        <div style="display:flex;gap:4px;align-items:center;font-size:0.8rem;">
          X:[<input id="xMinIn" type="text" value="-10" style="width:52px;padding:3px 5px;" />,<input id="xMaxIn" type="text" value="10" style="width:52px;padding:3px 5px;" />]
          Y:[<input id="yMinIn" type="text" value="-6" style="width:52px;padding:3px 5px;" />,<input id="yMaxIn" type="text" value="6" style="width:52px;padding:3px 5px;" />]
          <button style="background:var(--bg-btn);color:var(--green);padding:4px 8px;" onclick="applyManualBounds()">Apply</button>
        </div>
        <div id="plotReadout" class="mono" style="color:var(--blue);font-size:0.82rem;">Drag to pan • Scroll to zoom • Click point to copy</div>
      </div>
    </div>

    <div id="statusBar" class="status-bar">Ready — Powered by Flask & SafeCalculatorEngine</div>
  </div>

  <script>
    const UNIT_CATALOG = {{ unit_catalog | tojson }};
    let degMode = true;
    let invMode = false;
    let lastAnswer = "0";
    let memoryValue = 0;
    let calcHistory = [];

    function setStatus(msg) {
      document.getElementById("statusBar").textContent = msg;
    }

    function switchTab(idx) {
      document.querySelectorAll(".tab-btn").forEach((b, i) => b.classList.toggle("active", i === idx));
      document.querySelectorAll(".panel").forEach((p, i) => p.classList.toggle("active", i === idx));
      if (idx === 4) {
        if (degMode) toggleDegMode(); // Default plotter to RAD for trig clarity
        else fetchAndDrawPlot();
      }
    }

    // ==================== 1. CALCULATOR ====================
    const calcInput = document.getElementById("calcInput");
    const calcPreview = document.getElementById("calcPreview");

    calcInput.addEventListener("input", updateCalcPreview);
    calcInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); evaluateCalc(); }
      if (e.key === "Escape") { clearCalc(); }
    });

    function toggleDegMode() {
      degMode = !degMode;
      const lbl = degMode ? "DEG" : "RAD";
      const col = degMode ? "var(--mauve)" : "var(--blue)";
      ["degBadge", "degBtn", "plotDegBtn"].forEach(id => {
        const el = document.getElementById(id);
        el.textContent = lbl;
        el.style.color = col;
      });
      updateCalcPreview();
      if (document.getElementById("tab-4").classList.contains("active")) fetchAndDrawPlot();
    }

    function toggleInvMode() {
      invMode = !invMode;
      const btn = document.getElementById("invBtn");
      btn.style.background = invMode ? "var(--peach)" : "var(--bg-btn)";
      btn.style.color = invMode ? "var(--bg-panel)" : "var(--mauve)";
      const map = invMode
        ? { sin: "asin", cos: "acos", tan: "atan", "√": "∛", ln: "e^", log: "10^" }
        : { sin: "sin", cos: "cos", tan: "tan", "√": "√", ln: "ln", log: "log" };
      document.querySelectorAll("[data-base]").forEach(b => {
        b.textContent = map[b.dataset.base];
      });
    }

    function pressCalc(btn) {
      const tok = btn.textContent;
      if (["sin", "cos", "tan", "asin", "acos", "atan", "log", "ln", "√", "∛"].includes(tok)) {
        insertCalc(tok + "(");
      } else {
        insertCalc(tok);
      }
    }

    function insertCalc(str) {
      if (calcInput.value === "Error") calcInput.value = "";
      calcInput.value += str;
      calcInput.focus();
      updateCalcPreview();
    }

    function insertAns() { insertCalc(lastAnswer); }
    function clearCalc() { calcInput.value = ""; calcPreview.textContent = ""; calcInput.focus(); }
    function backspaceCalc() { calcInput.value = calcInput.value.slice(0, -1); updateCalcPreview(); }

    async function updateCalcPreview() {
      const expr = calcInput.value.trim();
      if (!expr || expr === "Error") { calcPreview.textContent = ""; return; }
      const res = await fetch("/api/calculate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ expression: expr, deg_mode: degMode })
      });
      const data = await res.json();
      calcPreview.textContent = (data.ok && data.formatted !== expr) ? `= ${data.formatted}` : "";
    }

    async function evaluateCalc() {
      const expr = calcInput.value.trim();
      if (!expr) return;
      const res = await fetch("/api/calculate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ expression: expr, deg_mode: degMode })
      });
      const data = await res.json();
      if (!data.ok) {
        calcPreview.textContent = data.error;
        calcInput.value = "Error";
        return;
      }
      lastAnswer = data.formatted;
      if (expr !== data.formatted) {
        calcHistory.unshift({ expr, res: data.formatted });
        renderCalcHistory();
      }
      calcInput.value = data.formatted;
      calcPreview.textContent = "";
    }

    function renderCalcHistory() {
      const box = document.getElementById("calcHistory");
      box.innerHTML = calcHistory.map((item, i) =>
        `<div class="list-row" onclick="reuseHistory(${i})"><span>${item.expr}</span><span style="color:var(--green);">= ${item.res}</span></div>`
      ).join("");
    }

    function reuseHistory(i) {
      insertCalc(calcHistory[i].res);
    }

    function clearHistory() { calcHistory = []; renderCalcHistory(); }

    async function memAction(op) {
      const badge = document.getElementById("memBadge");
      if (op === "MC") { memoryValue = 0; badge.textContent = ""; return; }
      if (op === "MR") { insertCalc(String(memoryValue)); return; }
      const expr = calcInput.value.trim() || lastAnswer;
      const res = await fetch("/api/calculate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ expression: expr, deg_mode: degMode })
      });
      const data = await res.json();
      if (data.ok) {
        memoryValue += (op === "M+") ? data.result : -data.result;
        badge.textContent = Math.abs(memoryValue) < 1e-12 ? "" : `M = ${Number(memoryValue.toPrecision(10))}`;
      }
    }

    function copyCalc() {
      if (!calcInput.value) return;
      navigator.clipboard.writeText(calcInput.value);
      setStatus(`Copied '${calcInput.value}' to clipboard.`);
    }

    function sendCalcToPlot() {
      const expr = calcInput.value.trim();
      if (!expr || expr === "Error") return;
      plotCurves[0].expr = expr;
      plotCurves[0].enabled = true;
      renderPlotSlots();
      switchTab(4);
      setStatus(`Plotted '${expr}' as f₁(x).`);
    }

    // ==================== 2. STOPWATCH ====================
    let swRunning = false, swStart = 0, swAccum = 0, swLastLap = 0, swRaf = null, swLaps = [];

    function fmtSw(sec) {
      const h = String(Math.floor(sec / 3600)).padStart(2, "0");
      const m = String(Math.floor((sec % 3600) / 60)).padStart(2, "0");
      const s = String(Math.floor(sec % 60)).padStart(2, "0");
      const cs = String(Math.floor((sec - Math.floor(sec)) * 100)).padStart(2, "0");
      return `${h}:${m}:${s}.${cs}`;
    }

    function swTick() {
      if (!swRunning) return;
      const total = swAccum + (performance.now() - swStart) / 1000;
      document.getElementById("swDisplay").textContent = fmtSw(total);
      document.getElementById("swCurrentLap").textContent = `Current Lap: ${fmtSw(total - swLastLap)}`;
      swRaf = requestAnimationFrame(swTick);
    }

    function swToggle() {
      const btn = document.getElementById("swStartBtn");
      const lapBtn = document.getElementById("swLapBtn");
      if (!swRunning) {
        swRunning = true;
        swStart = performance.now();
        btn.textContent = "Pause";
        btn.style.background = "var(--peach)";
        lapBtn.disabled = false;
        swTick();
      } else {
        swRunning = false;
        cancelAnimationFrame(swRaf);
        swAccum += (performance.now() - swStart) / 1000;
        btn.textContent = "Resume";
        btn.style.background = "var(--green)";
        lapBtn.disabled = true;
      }
    }

    function swRecordLap() {
      if (!swRunning) return;
      const total = swAccum + (performance.now() - swStart) / 1000;
      const split = total - swLastLap;
      swLastLap = total;
      swLaps.push({ num: swLaps.length + 1, split, total, ts: new Date().toISOString() });
      document.getElementById("swExportBtn").disabled = false;
      renderSwLaps();
    }

    function renderSwLaps() {
      const stats = document.getElementById("swStats");
      const list = document.getElementById("swLapList");
      if (!swLaps.length) {
        stats.textContent = "Laps: 0  |  Best: --:--.--  |  Avg: --:--.--";
        list.innerHTML = "";
        return;
      }
      const splits = swLaps.map(l => l.split);
      const best = Math.min(...splits);
      const worst = Math.max(...splits);
      const avg = splits.reduce((a, b) => a + b, 0) / splits.length;
      stats.textContent = `Laps: ${swLaps.length}  |  Best: ${fmtSw(best).slice(3)}  |  Avg: ${fmtSw(avg).slice(3)}`;

      list.innerHTML = [...swLaps].reverse().map(l => {
        let tag = "", color = "var(--text)";
        if (swLaps.length >= 2) {
          if (Math.abs(l.split - best) < 1e-9) { tag = " [FASTEST]"; color = "var(--green)"; }
          else if (Math.abs(l.split - worst) < 1e-9) { tag = " [SLOWEST]"; color = "var(--red)"; }
        }
        return `<div class="list-row" style="color:${color};"><span>Lap ${String(l.num).padStart(2, "0")} | Split: ${fmtSw(l.split)}</span><span>Total: ${fmtSw(l.total)}${tag}</span></div>`;
      }).join("");
    }

    function swReset() {
      swRunning = false;
      cancelAnimationFrame(swRaf);
      swAccum = 0; swLastLap = 0; swLaps = [];
      document.getElementById("swDisplay").textContent = "00:00:00.00";
      document.getElementById("swCurrentLap").textContent = "Current Lap: 00:00:00.00";
      const btn = document.getElementById("swStartBtn");
      btn.textContent = "Start"; btn.style.background = "var(--green)";
      document.getElementById("swLapBtn").disabled = true;
      document.getElementById("swExportBtn").disabled = true;
      renderSwLaps();
    }

    function swExportCSV() {
      if (!swLaps.length) return;
      const rows = [["Lap", "Split Formatted", "Split Seconds", "Total Formatted", "Total Seconds", "Timestamp"]];
      swLaps.forEach(l => rows.push([l.num, fmtSw(l.split), l.split.toFixed(4), fmtSw(l.total), l.total.toFixed(4), l.ts]));
      const blob = new Blob([rows.map(r => r.join(",")).join("\n")], { type: "text/csv" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `stopwatch_laps_${Date.now()}.csv`;
      a.click();
      setStatus(`Exported ${swLaps.length} laps to CSV.`);
    }

    // ==================== 3. TIMER ====================
    let tmRunning = false, tmTotal = 60, tmRem = 0, tmEnd = 0, tmInterval = null;

    function fmtTm(sec) {
      const s = Math.max(0, Math.ceil(sec));
      return [Math.floor(s / 3600), Math.floor((s % 3600) / 60), s % 60]
        .map(v => String(v).padStart(2, "0")).join(":");
    }

    function tmReadInputs() {
      const h = Math.max(0, parseInt(document.getElementById("tmHrs").value || "0", 10));
      const m = Math.max(0, parseInt(document.getElementById("tmMins").value || "0", 10));
      const s = Math.max(0, parseInt(document.getElementById("tmSecs").value || "0", 10));
      return h * 3600 + m * 60 + s;
    }

    function tmSyncPreview() {
      if (!tmRunning && tmRem === 0) {
        const tot = tmReadInputs();
        tmTotal = Math.max(1, tot);
        const disp = document.getElementById("tmDisplay");
        const bar = document.getElementById("tmProgress");
        disp.textContent = fmtTm(tot);
        disp.style.color = "var(--mauve)";
        bar.style.width = "100%";
        bar.style.backgroundColor = "var(--mauve)";
      }
    }

    function tmApplyPreset(secs) {
      tmReset();
      document.getElementById("tmHrs").value = Math.floor(secs / 3600);
      document.getElementById("tmMins").value = Math.floor((secs % 3600) / 60);
      document.getElementById("tmSecs").value = secs % 60;
      tmSyncPreview();
    }

    function tmAddSeconds(extra) {
      if (tmRunning) { tmEnd += extra * 1000; tmTotal += extra; }
      else if (tmRem > 0) { tmRem += extra; tmTotal += extra; document.getElementById("tmDisplay").textContent = fmtTm(tmRem); }
      else { tmApplyPreset(tmReadInputs() + extra); }
    }

    function playChime() {
      try {
        const ctx = new (window.AudioContext || window.webkitAudioContext)();
        [0, 0.25, 0.5].forEach((offset, idx) => {
          const osc = ctx.createOscillator();
          const gain = ctx.createGain();
          osc.frequency.value = idx === 2 ? 880 : 660;
          gain.gain.setValueAtTime(0.18, ctx.currentTime + offset);
          gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + offset + 0.22);
          osc.connect(gain); gain.connect(ctx.destination);
          osc.start(ctx.currentTime + offset);
          osc.stop(ctx.currentTime + offset + 0.23);
        });
      } catch (e) {}
    }

    function tmToggle() {
      const btn = document.getElementById("tmStartBtn");
      if (!tmRunning) {
        if (tmRem <= 0) {
          const tot = tmReadInputs();
          if (tot <= 0) { setStatus("Set a duration greater than zero."); return; }
          tmTotal = tot; tmRem = tot;
        }
        tmRunning = true;
        tmEnd = performance.now() + tmRem * 1000;
        btn.textContent = "Pause"; btn.style.background = "var(--peach)";
        tmInterval = setInterval(() => {
          const rem = (tmEnd - performance.now()) / 1000;
          if (rem <= 0) {
            clearInterval(tmInterval);
            tmRunning = false; tmRem = 0;
            playChime();
            document.title = "Python Utility Suite";
            const label = document.getElementById("tmLabel").value;
            if (document.getElementById("tmRepeat").checked) {
              setStatus(`Completed '${label}' — auto-restarting.`);
              tmToggle();
            } else {
              btn.textContent = "Start"; btn.style.background = "var(--green)";
              setStatus(`Timer complete: '${label}' finished!`);
              tmSyncPreview();
            }
            return;
          }
          const formatted = fmtTm(rem);
          document.title = `[${formatted}] Python Utility Suite`;
          const disp = document.getElementById("tmDisplay");
          const bar = document.getElementById("tmProgress");
          const ratio = Math.max(0, Math.min(1, rem / tmTotal));
          disp.textContent = formatted;
          bar.style.width = `${ratio * 100}%`;
          const color = rem <= 10 ? "var(--red)" : (ratio <= 0.25 ? "var(--peach)" : "var(--mauve)");
          disp.style.color = color;
          bar.style.backgroundColor = color;
        }, 100);
      } else {
        tmRunning = false;
        clearInterval(tmInterval);
        tmRem = Math.max(0, (tmEnd - performance.now()) / 1000);
        btn.textContent = "Resume"; btn.style.background = "var(--green)";
        document.title = "Python Utility Suite";
      }
    }

    function tmReset() {
      tmRunning = false; clearInterval(tmInterval); tmRem = 0;
      const btn = document.getElementById("tmStartBtn");
      btn.textContent = "Start"; btn.style.background = "var(--green)";
      document.title = "Python Utility Suite";
      tmSyncPreview();
    }

    // ==================== 4. CONVERTER ====================
    let convCategory = "Length";

    function initConverter() {
      const grid = document.getElementById("catGrid");
      grid.innerHTML = Object.keys(UNIT_CATALOG).map(cat =>
        `<button id="cat-${cat}" onclick="selectConvCategory('${cat}')">${cat}</button>`
      ).join("");
      document.getElementById("convInput").addEventListener("input", convRecalc);
      selectConvCategory("Length");
    }

    function selectConvCategory(cat) {
      convCategory = cat;
      document.querySelectorAll("#catGrid button").forEach(b => b.classList.toggle("active", b.id === `cat-${cat}`));
      const { units, defaults } = UNIT_CATALOG[cat];
      const fromSel = document.getElementById("convFrom");
      const toSel = document.getElementById("convTo");
      fromSel.innerHTML = units.map(u => `<option value="${u}">${u}</option>`).join("");
      toSel.innerHTML = fromSel.innerHTML;
      fromSel.value = defaults[0];
      toSel.value = defaults[1];
      convRecalc();
    }

    function convSwap() {
      const f = document.getElementById("convFrom");
      const t = document.getElementById("convTo");
      [f.value, t.value] = [t.value, f.value];
      convRecalc();
    }

    async function convRecalc() {
      const res = await fetch("/api/convert", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          category: convCategory,
          expression: document.getElementById("convInput").value,
          from_unit: document.getElementById("convFrom").value,
          to_unit: document.getElementById("convTo").value,
          deg_mode: degMode,
          sci_mode: document.getElementById("convSci").checked
        })
      });
      const data = await res.json();
      document.getElementById("convFormula").textContent = data.formula || "";
      if (!data.ok) {
        document.getElementById("convOutput").value = "Invalid input";
        return;
      }
      if (data.warning) setStatus(data.warning);
      document.getElementById("convOutput").value = data.formatted;
      const toUnit = document.getElementById("convTo").value;
      document.getElementById("convAllList").innerHTML = (data.equivalents || []).map(eq => {
        const active = eq.name === toUnit;
        return `<div class="list-row" style="color:${active ? 'var(--green)' : 'var(--text)'};" onclick="pickConvTarget('${eq.name}', '${eq.formatted}')"><span>${active ? '▶ ' : ''}${eq.name}</span><span>${eq.formatted} ${eq.symbol}</span></div>`;
      }).join("");
    }

    function pickConvTarget(unitName, formattedVal) {
      document.getElementById("convTo").value = unitName;
      convRecalc();
      navigator.clipboard.writeText(formattedVal);
      setStatus(`Set target to ${unitName} and copied '${formattedVal}'.`);
    }

    function convCopy() {
      const val = document.getElementById("convOutput").value;
      if (val && val !== "Invalid input") {
        navigator.clipboard.writeText(val);
        setStatus(`Copied '${val}' to clipboard.`);
      }
    }

    function convSendToCalc() {
      const val = document.getElementById("convOutput").value;
      if (val && val !== "Invalid input") { insertCalc(val); switchTab(0); }
    }

    // ==================== 5. 2D FUNCTION PLOTTER ====================
    let xMin = -10, xMax = 10, yMin = -6, yMax = 6;
    let plotData = { xs: [], curves: [] };
    let hoverPx = null, panStart = null, panBounds = null, snappedPt = null;

    const plotCurves = [
      { name: "f₁(x)", color: "#89b4fa", expr: "sin(x)", enabled: true },
      { name: "f₂(x)", color: "#a6e3a1", expr: "0.25*x", enabled: true },
      { name: "f₃(x)", color: "#fab387", expr: "", enabled: true },
      { name: "f₄(x)", color: "#f38ba8", expr: "", enabled: true },
    ];

    const PLOT_PRESETS = {
      trig: ["sin(x)", "0.25*x", "", ""],
      damped: ["4*e^(-0.25*x)*cos(2*x)", "4*e^(-0.25*x)", "-4*e^(-0.25*x)", ""],
      poly: ["0.2*x^3 - 1.5*x", "0.6*x^2 - 1.5", "", ""],
      asym: ["tan(x)", "1/x", "", ""],
      gauss: ["4*e^(-x^2 / 2)", "ln(abs(x) + 1)", "", ""],
    };

    function renderPlotSlots() {
      const container = document.getElementById("plotSlots");
      container.innerHTML = plotCurves.map((c, idx) => `
        <div class="slot-item">
          <input type="checkbox" ${c.enabled ? "checked" : ""} onchange="plotCurves[${idx}].enabled=this.checked;fetchAndDrawPlot();" />
          <span class="mono" style="color:${c.color};font-weight:700;font-size:0.88rem;">${c.name}=</span>
          <input type="text" class="mono" value="${c.expr}" oninput="plotCurves[${idx}].expr=this.value;debouncedPlot();" />
        </div>
      `).join("");
    }

    let plotTimer = null;
    function debouncedPlot() {
      clearTimeout(plotTimer);
      plotTimer = setTimeout(fetchAndDrawPlot, 180);
    }

    function applyPlotPreset() {
      const list = PLOT_PRESETS[document.getElementById("plotPreset").value] || [];
      plotCurves.forEach((c, i) => { c.expr = list[i] || ""; c.enabled = Boolean(c.expr); });
      renderPlotSlots();
      plotResetView();
    }

    function syncBoundInputs() {
      document.getElementById("xMinIn").value = Number(xMin.toPrecision(5));
      document.getElementById("xMaxIn").value = Number(xMax.toPrecision(5));
      document.getElementById("yMinIn").value = Number(yMin.toPrecision(5));
      document.getElementById("yMaxIn").value = Number(yMax.toPrecision(5));
    }

    function applyManualBounds() {
      const a = parseFloat(document.getElementById("xMinIn").value);
      const b = parseFloat(document.getElementById("xMaxIn").value);
      const c = parseFloat(document.getElementById("yMinIn").value);
      const d = parseFloat(document.getElementById("yMaxIn").value);
      if ([a, b, c, d].some(Number.isNaN) || b <= a || d <= c) {
        setStatus("Invalid axis bounds.");
        return;
      }
      xMin = a; xMax = b; yMin = c; yMax = d;
      fetchAndDrawPlot();
    }

    function plotResetView() {
      xMin = -10; xMax = 10; yMin = -6; yMax = 6;
      syncBoundInputs();
      fetchAndDrawPlot();
    }

    function plotZoomAt(px, py, factor) {
      const canvas = document.getElementById("plotCanvas");
      const w = canvas.width, h = canvas.height;
      const xSpan = xMax - xMin, ySpan = yMax - yMin;
      const nx = xSpan * factor, ny = ySpan * factor;
      if (nx < 1e-8 || nx > 1e8 || ny < 1e-8 || ny > 1e8) return;
      const wx = xMin + (px / w) * xSpan;
      const wy = yMin + ((h - py) / h) * ySpan;
      xMin = wx - (px / w) * nx; xMax = xMin + nx;
      yMin = wy - ((h - py) / h) * ny; yMax = yMin + ny;
      syncBoundInputs();
      fetchAndDrawPlot();
    }

    function plotZoomCenter(factor) {
      const canvas = document.getElementById("plotCanvas");
      plotZoomAt(canvas.width / 2, canvas.height / 2, factor);
    }

    function plotFitY() {
      let vals = [];
      (plotData.curves || []).forEach((c, idx) => {
        if (plotCurves[idx].enabled && c.ys) {
          c.ys.forEach(y => { if (y !== null && Math.abs(y) < 1e6) vals.push(y); });
        }
      });
      if (!vals.length) return;
      let lo = Math.min(...vals), hi = Math.max(...vals);
      if (Math.abs(hi - lo) < 1e-9) { lo -= 1; hi += 1; }
      const pad = (hi - lo) * 0.12;
      yMin = lo - pad; yMax = hi + pad;
      syncBoundInputs();
      drawCanvas();
    }

    function plotSavePNG() {
      const canvas = document.getElementById("plotCanvas");
      const a = document.createElement("a");
      a.href = canvas.toDataURL("image/png");
      a.download = `function_plot_${Date.now()}.png`;
      a.click();
    }

    async function fetchAndDrawPlot() {
      const res = await fetch("/api/plot", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          curves: plotCurves.map(c => ({ expr: c.expr, enabled: c.enabled })),
          x_min: xMin,
          x_max: xMax,
          samples: 650,
          deg_mode: degMode
        })
      });
      const data = await res.json();
      if (data.ok) {
        plotData = data;
        drawCanvas();
      }
    }

    function niceStep(span) {
      const raw = span / 8;
      const mag = Math.pow(10, Math.floor(Math.log10(raw)));
      const norm = raw / mag;
      return (norm <= 1.5 ? 1 : norm <= 3.5 ? 2 : norm <= 7.5 ? 5 : 10) * mag;
    }

    function drawCanvas() {
      const canvas = document.getElementById("plotCanvas");
      const ctx = canvas.getContext("2d");
      const w = canvas.width, h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      const toPx = (wx, wy) => [
        ((wx - xMin) / (xMax - xMin)) * w,
        h - ((wy - yMin) / (yMax - yMin)) * h
      ];

      // Grid & Axes
      const xStep = niceStep(xMax - xMin);
      const yStep = niceStep(yMax - yMin);
      ctx.font = "11px monospace";

      for (let x = Math.floor(xMin / xStep) * xStep; x <= xMax; x += xStep) {
        const [px] = toPx(x, 0);
        const isZero = Math.abs(x) < xStep * 1e-6;
        ctx.strokeStyle = isZero ? "#585b70" : "#1e1e2e";
        ctx.lineWidth = isZero ? 2 : 1;
        ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, h); ctx.stroke();
        if (!isZero && px > 15 && px < w - 15) {
          const [, ay] = toPx(0, 0);
          ctx.fillStyle = "#7f849c";
          ctx.fillText(Number(x.toPrecision(4)), px - 10, Math.min(Math.max(ay + 14, 14), h - 6));
        }
      }

      for (let y = Math.floor(yMin / yStep) * yStep; y <= yMax; y += yStep) {
        const [, py] = toPx(0, y);
        const isZero = Math.abs(y) < yStep * 1e-6;
        ctx.strokeStyle = isZero ? "#585b70" : "#1e1e2e";
        ctx.lineWidth = isZero ? 2 : 1;
        ctx.beginPath(); ctx.moveTo(0, py); ctx.lineTo(w, py); ctx.stroke();
        if (!isZero && py > 12 && py < h - 10) {
          const [ax] = toPx(0, 0);
          ctx.fillStyle = "#7f849c";
          ctx.fillText(Number(y.toPrecision(4)), Math.min(Math.max(ax + 6, 6), w - 42), py + 4);
        }
      }

      // Curves with asymptote discontinuity guard
      const xs = plotData.xs || [];
      const ySpan = yMax - yMin;
      (plotData.curves || []).forEach((c, idx) => {
        if (!plotCurves[idx].enabled || !c.ys || !c.ys.length) return;
        ctx.strokeStyle = plotCurves[idx].color;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        let penDown = false, prevY = null;

        for (let i = 0; i < xs.length; i++) {
          const wy = c.ys[i];
          if (wy === null) { penDown = false; prevY = null; continue; }
          if (prevY !== null && (prevY * wy < 0) && Math.abs(wy - prevY) > 2.2 * ySpan) {
            penDown = false;
          }
          const [px, py] = toPx(xs[i], wy);
          const clampedY = Math.max(-h * 2, Math.min(h * 3, py));
          if (!penDown) { ctx.moveTo(px, clampedY); penDown = true; }
          else { ctx.lineTo(px, clampedY); }
          prevY = wy;
        }
        ctx.stroke();
      });

      // Crosshair & curve snap
      if (hoverPx && xs.length) {
        const [hx, hy] = hoverPx;
        ctx.strokeStyle = "#585b70";
        ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.moveTo(hx, 0); ctx.lineTo(hx, h); ctx.moveTo(0, hy); ctx.lineTo(w, hy); ctx.stroke();
        ctx.setLineDash([]);

        const wx = xMin + (hx / w) * (xMax - xMin);
        const wyCur = yMin + ((h - hy) / h) * (yMax - yMin);
        const sIdx = Math.max(0, Math.min(xs.length - 1, Math.round((hx / w) * (xs.length - 1))));

        let best = null, bestDist = 36;
        (plotData.curves || []).forEach((c, idx) => {
          if (!plotCurves[idx].enabled || !c.ys || c.ys[sIdx] === null) return;
          const sy = c.ys[sIdx];
          const [, spy] = toPx(xs[sIdx], sy);
          const d = Math.abs(spy - hy);
          if (d < bestDist) { bestDist = d; best = { name: plotCurves[idx].name, color: plotCurves[idx].color, x: xs[sIdx], y: sy, py: spy }; }
        });

        const readout = document.getElementById("plotReadout");
        if (best) {
          snappedPt = best;
          ctx.fillStyle = best.color;
          ctx.beginPath(); ctx.arc(hx, best.py, 5, 0, Math.PI * 2); ctx.fill();
          readout.textContent = `${best.name}: x = ${Number(best.x.toPrecision(6))}, y = ${Number(best.y.toPrecision(6))}`;
        } else {
          snappedPt = null;
          readout.textContent = `Cursor: x = ${Number(wx.toPrecision(5))}, y = ${Number(wyCur.toPrecision(5))}`;
        }
      }
    }

    const canvasEl = document.getElementById("plotCanvas");
    canvasEl.addEventListener("wheel", (e) => {
      e.preventDefault();
      const rect = canvasEl.getBoundingClientRect();
      const px = (e.clientX - rect.left) * (canvasEl.width / rect.width);
      const py = (e.clientY - rect.top) * (canvasEl.height / rect.height);
      plotZoomAt(px, py, e.deltaY < 0 ? 0.85 : 1 / 0.85);
    }, { passive: false });

    canvasEl.addEventListener("mousedown", (e) => {
      panStart = [e.clientX, e.clientY];
      panBounds = [xMin, xMax, yMin, yMax];
    });

    window.addEventListener("mousemove", (e) => {
      const rect = canvasEl.getBoundingClientRect();
      const px = (e.clientX - rect.left) * (canvasEl.width / rect.width);
      const py = (e.clientY - rect.top) * (canvasEl.height / rect.height);
      if (panStart) {
        const dx = ((e.clientX - panStart[0]) / rect.width) * (panBounds[1] - panBounds[0]);
        const dy = ((e.clientY - panStart[1]) / rect.height) * (panBounds[3] - panBounds[2]);
        xMin = panBounds[0] - dx; xMax = panBounds[1] - dx;
        yMin = panBounds[2] + dy; yMax = panBounds[3] + dy;
        syncBoundInputs();
        drawCanvas();
      } else if (px >= 0 && px <= canvasEl.width && py >= 0 && py <= canvasEl.height) {
        hoverPx = [px, py];
        drawCanvas();
      }
    });

    window.addEventListener("mouseup", () => {
      if (panStart) { panStart = null; fetchAndDrawPlot(); }
    });

    canvasEl.addEventListener("click", () => {
      if (snappedPt) {
        const txt = `(${Number(snappedPt.x.toPrecision(6))}, ${Number(snappedPt.y.toPrecision(6))})`;
        navigator.clipboard.writeText(txt);
        setStatus(`Copied ${snappedPt.name} point ${txt} to clipboard.`);
      }
    });

    // Boot
    initConverter();
    renderPlotSlots();
  </script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)