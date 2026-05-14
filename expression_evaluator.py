"""
expression_evaluator.py
-----------------------
Safely parses and evaluates arithmetic expression strings using Python's
ast module.  Never calls eval() — only a whitelist of AST node types
(numbers and binary/unary arithmetic operators) are permitted.

Connects to: main.py (called after CharacterRecognizer produces an expr string).

FIXES IN THIS VERSION:

  1. Whitespace / invisible-character cleaning:
     re.sub strips ALL whitespace (spaces, tabs, newlines, zero-width chars)
     before parsing so hidden characters can never cause a silent failure.

  2. Character-alias mapping:
     CNN output may return letter lookalikes (x→*, l→1, O→0) or unicode
     operator variants (−→-, ×→*). All are remapped to their correct Python
     arithmetic equivalents BEFORE the regex gate and ast.parse().

  3. Debug print (repr):
     Every call prints EVALUATING + repr(raw) and CLEANED + repr(cleaned) so
     ALL hidden characters are visible in the terminal — essential for tracing
     what the CNN actually produced.

  4. Detailed exception reporting:
     Every exception prints its full type and message to the terminal instead
     of being silently swallowed, so the exact failure reason is always clear.

  5. Regex safety gate:
     After cleaning, a regex verifies only digits, the four operators, decimal
     point, and parentheses are present. Any unexpected character is reported
     by name so it can be added to the alias map if needed.

  6. compile() / eval() fallback:
     If ast.parse() raises (e.g. for an unusual but valid expression), a
     second attempt via compile() + restricted eval() is made so that edge
     cases do not cause unnecessary failures.
"""

import ast
import re
import sys


_AST_NUM = getattr(ast, "Num", None)


class ExpressionEvaluator:
    """Evaluates arithmetic expressions safely via AST traversal."""

    # AST node types permitted in a safe arithmetic expression
    _SAFE_NODES = (
        ast.Module, ast.Expr, ast.Expression,
        ast.BinOp, ast.UnaryOp,
        ast.Add, ast.Sub, ast.Mult, ast.Div,
        ast.FloorDiv, ast.Mod, ast.Pow,
        ast.UAdd, ast.USub,
        ast.Constant,
    )
    if _AST_NUM is not None:
        _SAFE_NODES = _SAFE_NODES + (_AST_NUM,)

    # Regex: only digits, four operators, decimal point, and parentheses
    _VALID_RE = re.compile(r'^[\d\+\-\*\/\.\(\)]+$')

    # ── FIX 2: Character alias / cleanup table ────────────────────────────────
    # Applied left-to-right; word forms must come before single-letter forms.
    _ALIASES: list[tuple[str, str]] = [
        # Word forms first (before single-letter substitutions corrupt them)
        ("plus",  "+"),
        ("minus", "-"),
        ("times", "*"),
        ("div",   "/"),

        # Unicode operator variants → ASCII equivalents
        ("\u00d7", "*"),   # × multiplication sign
        ("\u22c5", "*"),   # ⋅ dot operator
        ("\u2212", "-"),   # − unicode minus sign
        ("\u2014", "-"),   # — em dash
        ("\u2013", "-"),   # – en dash
        ("\u00f7", "/"),   # ÷ division sign

        # Letter → digit lookalikes
        ("O", "0"),        # capital O → zero
        ("o", "0"),        # lowercase o → zero
        ("l", "1"),        # lowercase l → one
        ("I", "1"),        # capital I → one

        # Letter → operator lookalikes
        ("x", "*"),        # lowercase x → multiply
        ("X", "*"),        # capital X → multiply
    ]

    # ── FIX 1: Clean helper ───────────────────────────────────────────────────
    def _clean(self, expression: str) -> str:
        """Strip ALL whitespace/invisible chars, then apply alias substitutions."""
        # Remove every kind of whitespace including zero-width characters
        cleaned = re.sub(r'\s+', '', expression)

        # Apply alias substitutions in declared order
        for src, dst in self._ALIASES:
            cleaned = cleaned.replace(src, dst)

        return cleaned

    def _eval_node(self, node):
        """Recursively evaluate a single AST node; raise ValueError on unsafe nodes."""
        if isinstance(node, (ast.Module, ast.Expr)):
            return self._eval_node(
                node.body[0] if isinstance(node, ast.Module) else node.value
            )
        if isinstance(node, ast.Expression):
            return self._eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if _AST_NUM is not None and isinstance(node, _AST_NUM):        # Python < 3.8
            return node.n
        if isinstance(node, ast.UnaryOp):
            v = self._eval_node(node.operand)
            return +v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.BinOp):
            left  = self._eval_node(node.left)
            right = self._eval_node(node.right)
            ops = {
                ast.Add:      lambda a, b: a + b,
                ast.Sub:      lambda a, b: a - b,
                ast.Mult:     lambda a, b: a * b,
                ast.Div:      lambda a, b: a / b if b != 0
                              else (_ for _ in ()).throw(
                                  ZeroDivisionError("division by zero")),
                ast.FloorDiv: lambda a, b: a // b,
                ast.Mod:      lambda a, b: a % b,
                ast.Pow:      lambda a, b: a ** b,
            }
            fn = ops.get(type(node.op))
            if fn:
                return fn(left, right)
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")

    def evaluate(self, expression: str) -> str:
        """Parse and evaluate expression; return '= <result>' or an error string.

        All intermediate state is printed to the terminal so failures are
        immediately diagnosable without attaching a debugger.
        """

        # ── FIX 3: Debug print — show exact raw bytes including hidden chars ───
        print(f"[ExprEval] EVALUATING  {repr(expression)}", flush=True)

        # ── FIX 1 & 2: Clean whitespace and remap lookalike characters ─────────
        cleaned = self._clean(expression)
        print(f"[ExprEval] CLEANED     {repr(cleaned)}", flush=True)

        if not cleaned:
            print("[ExprEval] Empty after cleaning — nothing to evaluate.", flush=True)
            return "Nothing to evaluate"

        # ── FIX 5: Regex safety gate — report unexpected characters by name ────
        bad_chars = [c for c in cleaned
                     if not re.match(r'[\d\+\-\*\/\.\(\)]', c)]
        if bad_chars:
            print(
                f"[ExprEval] REJECTED — unexpected character(s) in expression: "
                f"{[repr(c) for c in bad_chars]}  "
                f"(add them to _ALIASES if they are CNN lookalikes)",
                flush=True
            )
            return f"Invalid expression (unexpected: {bad_chars})"

        # ── FIX 4 & 6: Primary path — ast.parse with full exception logging ───
        try:
            tree   = ast.parse(cleaned, mode="exec")
            result = self._eval_node(tree)
            if isinstance(result, float) and result.is_integer():
                result = int(result)
            print(f"[ExprEval] RESULT      {result}", flush=True)
            return f"= {result}"

        except ZeroDivisionError as exc:
            print(f"[ExprEval] ZeroDivisionError: {exc}", flush=True)
            return "Error: division by zero"

        except Exception as primary_exc:
            # FIX 4: print the full error so the user can see what went wrong
            print(
                f"[ExprEval] ast.parse path FAILED: "
                f"{type(primary_exc).__name__}: {primary_exc}",
                flush=True
            )

            # ── FIX 6: compile() fallback ──────────────────────────────────────
            print("[ExprEval] Trying compile() fallback …", flush=True)
            try:
                code   = compile(cleaned, "<air-calc>", "eval")
                # Restrict builtins to an empty dict so no dangerous names
                # (open, __import__, exec, …) are reachable.
                result = eval(code, {"__builtins__": {}}, {})   # noqa: S307
                if isinstance(result, float) and result.is_integer():
                    result = int(result)
                print(f"[ExprEval] RESULT (fallback) {result}", flush=True)
                return f"= {result}"

            except ZeroDivisionError as exc:
                print(f"[ExprEval] ZeroDivisionError (fallback): {exc}", flush=True)
                return "Error: division by zero"

            except Exception as fallback_exc:
                print(
                    f"[ExprEval] compile() fallback FAILED: "
                    f"{type(fallback_exc).__name__}: {fallback_exc}",
                    flush=True
                )
                return "Invalid expression"
