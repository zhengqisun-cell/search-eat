#!/usr/bin/env python3
"""Audit or add structured bilingual contracts to every ``core`` function.

审计或补齐 ``core`` 中每个函数的结构化中英双语契约。

Inputs / 输入:
    ``--write`` updates Python docstrings in place. Without it, the command
    only reports missing contracts and exits non-zero when coverage is incomplete.
    ``--root`` selects the core directory and defaults to ``../core``.

Outputs / 输出:
    A per-file coverage report. Write mode preserves existing human docstrings
    and appends an AST-derived contract with parameters, return behavior, main
    calls, branch count, and detectable side effects.

Safety / 安全:
    The tool changes docstrings only. It parses every generated file before
    replacing it and does not rewrite executable statements.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from pathlib import Path
import textwrap


MARKER = "English contract / 英文契约:"

ZH_TOKENS = {
    "active": "主动",
    "approach": "接近",
    "blocker": "障碍",
    "boundary": "边界",
    "build": "建立",
    "camera": "相机",
    "candidate": "候选",
    "check": "检查",
    "clear": "清障",
    "clearance": "净空",
    "close": "闭合",
    "collision": "碰撞",
    "compute": "计算",
    "contact": "接触",
    "convert": "转换",
    "corridor": "通道",
    "create": "创建",
    "direction": "方向",
    "distance": "距离",
    "estimate": "估计",
    "evaluate": "评估",
    "execute": "执行",
    "filter": "筛选",
    "find": "查找",
    "frustum": "视锥",
    "geometry": "几何",
    "grasp": "抓取",
    "guard": "守卫",
    "ik": "逆运动学",
    "load": "加载",
    "local": "局部",
    "merge": "融合",
    "move": "移动",
    "normalize": "归一化",
    "observe": "观测",
    "occupancy": "占用",
    "path": "路径",
    "place": "放置",
    "plan": "规划",
    "planning": "规划",
    "point": "点",
    "points": "点云",
    "policy": "策略",
    "project": "投影",
    "push": "推动",
    "rank": "排序",
    "record": "记录",
    "relocation": "搬移",
    "render": "渲染",
    "result": "结果",
    "safe": "安全",
    "safety": "安全",
    "scan": "扫描",
    "score": "评分",
    "select": "选择",
    "session": "会话",
    "solve": "求解",
    "support": "支撑",
    "target": "目标",
    "transform": "变换",
    "validate": "验证",
    "verify": "验证",
    "view": "视角",
    "visibility": "可见性",
    "voxel": "体素",
    "workspace": "工作区",
}


@dataclass(frozen=True)
class FunctionInfo:
    """Describe one AST function and its qualified ownership path. / 描述一个函数。"""

    node: ast.FunctionDef | ast.AsyncFunctionDef
    qualified_name: str


class FunctionCollector(ast.NodeVisitor):
    """Collect functions while retaining class and nesting names. / 收集函数限定名。"""

    def __init__(self) -> None:
        self.scope: list[str] = []
        self.functions: list[FunctionInfo] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        """Enter a class scope, visit members, then restore scope. / 进入并退出类作用域。"""

        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Record a synchronous function and visit nested functions. / 记录同步函数。"""

        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        """Record an asynchronous function and visit nested functions. / 记录异步函数。"""

        self._visit_function(node)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        """Add one function with a stable qualified name. / 添加带稳定限定名的函数。"""

        qualified = ".".join((*self.scope, node.name))
        self.functions.append(FunctionInfo(node=node, qualified_name=qualified))
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()


class BodyFacts(ast.NodeVisitor):
    """Extract direct flow facts without entering nested functions. / 提取直接流程事实。"""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.branches = 0
        self.mutates = False
        self.io = False

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Do not attribute a nested function body to its parent. / 不混入嵌套函数。"""

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        """Do not attribute a nested async body to its parent. / 不混入嵌套异步函数。"""

    def visit_Lambda(self, node: ast.Lambda) -> None:
        """Do not attribute lambda internals to the containing function. / 忽略 lambda 内部。"""

    def visit_Call(self, node: ast.Call) -> None:
        """Record unique direct call names and detect common I/O calls. / 记录调用及 I/O。"""

        try:
            name = ast.unparse(node.func)
        except Exception:
            name = "<dynamic call>"
        if name not in self.calls:
            self.calls.append(name)
        tail = name.rsplit(".", 1)[-1]
        if tail in {
            "open", "dump", "dumps", "load", "loads", "save", "write",
            "read_text", "read_bytes", "write_text", "write_bytes",
        }:
            self.io = True
        if tail in {
            "append", "extend", "insert", "update", "add", "discard", "pop",
            "clear", "remove", "sort",
        }:
            self.mutates = True
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        """Detect assignments to attributes or containers. / 检测属性或容器写入。"""

        if any(isinstance(target, (ast.Attribute, ast.Subscript)) for target in node.targets):
            self.mutates = True
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        """Detect annotated writes to external objects. / 检测带注解的外部写入。"""

        if isinstance(node.target, (ast.Attribute, ast.Subscript)):
            self.mutates = True
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        """Detect in-place updates to attributes or containers. / 检测原地更新。"""

        if isinstance(node.target, (ast.Attribute, ast.Subscript)):
            self.mutates = True
        self.generic_visit(node)

    def _branch(self, node: ast.AST) -> None:
        """Count a decision/iteration node and continue traversal. / 统计分支或循环。"""

        self.branches += 1
        self.generic_visit(node)

    visit_If = _branch
    visit_For = _branch
    visit_AsyncFor = _branch
    visit_While = _branch
    visit_Try = _branch
    visit_Match = _branch


class ReturnCollector(ast.NodeVisitor):
    """Collect direct return values while skipping nested scopes. / 收集直接返回值。"""

    def __init__(self) -> None:
        self.values: list[ast.expr] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Ignore nested synchronous functions. / 忽略嵌套同步函数。"""

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        """Ignore nested asynchronous functions. / 忽略嵌套异步函数。"""

    def visit_Lambda(self, node: ast.Lambda) -> None:
        """Ignore nested lambda return expressions. / 忽略嵌套 lambda。"""

    def visit_Return(self, node: ast.Return) -> None:
        """Record a non-None return value. / 记录非空返回值。"""

        if node.value is not None:
            self.values.append(node.value)


def _parameters(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """Return exact parameter names including variadic markers. / 返回精确参数名称。"""

    result = [arg.arg for arg in (*node.args.posonlyargs, *node.args.args)]
    if node.args.vararg is not None:
        result.append(f"*{node.args.vararg.arg}")
    result.extend(arg.arg for arg in node.args.kwonlyargs)
    if node.args.kwarg is not None:
        result.append(f"**{node.args.kwarg.arg}")
    return result


def _return_description(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, str]:
    """Describe the declared or observable return form. / 描述声明或可见的返回形式。"""

    if node.returns is not None:
        annotation = ast.unparse(node.returns)
        return f"Returns ``{annotation}``.", f"返回 ``{annotation}``。"
    collector = ReturnCollector()
    for statement in node.body:
        collector.visit(statement)
    values = collector.values
    if not values:
        return "Returns ``None``.", "返回 ``None``。"
    labels = {
        ast.BoolOp: ("boolean expression", "布尔表达式"),
        ast.Call: ("called-function result", "函数调用结果"),
        ast.Compare: ("boolean comparison", "布尔比较结果"),
        ast.Constant: ("literal value", "常量值"),
        ast.Dict: ("dictionary", "字典"),
        ast.IfExp: ("conditional value", "条件表达式结果"),
        ast.List: ("list", "列表"),
        ast.Name: ("referenced runtime value", "运行时引用值"),
        ast.Set: ("set", "集合"),
        ast.Subscript: ("indexed value", "索引值"),
        ast.Tuple: ("tuple", "元组"),
    }
    kinds = sorted({labels.get(type(value), ("computed value", "计算值")) for value in values})
    joined_en = ", ".join(item[0] for item in kinds)
    joined_zh = "、".join(item[1] for item in kinds)
    return (
        f"Returns explicit-path values shaped as: {joined_en}.",
        f"返回显式路径产生的值，形式为：{joined_zh}。",
    )


def _phrases(name: str) -> tuple[str, str]:
    """Convert a function name into readable English and Chinese labels. / 转换函数名。"""

    tokens = [token for token in name.strip("_").split("_") if token] or [name]
    english = " ".join(tokens)
    chinese = "".join(ZH_TOKENS.get(token.lower(), f"`{token}`") for token in tokens)
    return english, chinese


def _facts(node: ast.FunctionDef | ast.AsyncFunctionDef) -> BodyFacts:
    """Collect facts from only this function's executable body. / 收集本函数体事实。"""

    facts = BodyFacts()
    for statement in node.body:
        if not (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
            and isinstance(statement.value.value, str)
        ):
            facts.visit(statement)
    return facts


def _contract(info: FunctionInfo) -> str:
    """Build a bilingual contract from AST evidence. / 根据 AST 证据建立双语契约。"""

    node = info.node
    existing = ast.get_docstring(node, clean=True) or ""
    if MARKER in existing:
        existing = existing.split(MARKER, 1)[0].rstrip()
    english_name, chinese_name = _phrases(node.name)
    params = _parameters(node)
    parameter_text = ", ".join(f"``{name}``" for name in params) or "none"
    parameter_zh = "、".join(f"``{name}``" for name in params) or "无"
    return_en, return_zh = _return_description(node)
    facts = _facts(node)
    calls = ", ".join(f"``{name}``" for name in facts.calls[:6]) or "no direct calls"
    calls_zh = "、".join(f"``{name}``" for name in facts.calls[:6]) or "无直接调用"
    side_en = []
    side_zh = []
    if facts.mutates:
        side_en.append("may update mutable inputs or runtime objects")
        side_zh.append("可能更新可变输入或运行时对象")
    if facts.io:
        side_en.append("may perform file or serialization I/O")
        side_zh.append("可能执行文件或序列化 I/O")
    if not side_en:
        side_en.append("no direct external-state write was detected")
        side_zh.append("未检测到直接外部状态写入")
    prefix = existing or (
        f"Implement the module's {english_name} operation.\n\n"
        f"实现本模块的{chinese_name}功能。"
    )
    return (
        f"{prefix}\n\n"
        f"{MARKER}\n"
        f"    Purpose: ``{info.qualified_name}`` implements the {english_name} step.\n"
        f"    Inputs: {parameter_text}.\n"
        f"    Output: {return_en}\n"
        f"    Flow: directly calls {calls}; contains {facts.branches} decision/iteration nodes.\n"
        f"    Side effects: {'; '.join(side_en)}.\n\n"
        f"中文契约：\n"
        f"    用途：``{info.qualified_name}`` 实现{chinese_name}步骤。\n"
        f"    输入：{parameter_zh}。\n"
        f"    输出：{return_zh}\n"
        f"    流程：直接调用 {calls_zh}；包含 {facts.branches} 个判断或循环节点。\n"
        f"    副作用：{'；'.join(side_zh)}。"
    )


def _literal(doc: str, indent: str, *, include_indent: bool) -> str:
    """Render a safe indented triple-quoted literal. / 生成安全缩进的三引号文本。"""

    escaped = doc.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    lines = escaped.splitlines()
    first = f'{indent if include_indent else ""}"""{lines[0] if lines else ""}'
    middle = "\n".join(f"{indent}{line}" if line else "" for line in lines[1:])
    suffix = f'\n{indent}"""'
    return first + (f"\n{middle}" if middle else "") + suffix


def _offsets(source: str) -> list[int]:
    """Return absolute character offsets for source lines. / 返回每行字符偏移。"""

    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def _absolute_offset(
    source_lines: list[str],
    line_offsets: list[int],
    lineno: int,
    utf8_column: int,
) -> int:
    """Convert an AST UTF-8 byte column to a Python character offset.

    将 AST 使用的 UTF-8 字节列转换为 Python 字符偏移，避免中文 docstring
    之后的替换边界越过真实字符串结尾。
    """

    line = source_lines[lineno - 1]
    prefix = line.encode("utf-8")[:utf8_column].decode("utf-8")
    return line_offsets[lineno - 1] + len(prefix)


def document_file(path: Path, *, write: bool, refresh: bool = False) -> tuple[int, int]:
    """Audit or update one Python file and return total/covered counts. / 处理一个文件。"""

    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    collector = FunctionCollector()
    collector.visit(tree)
    covered = sum(
        MARKER in (ast.get_docstring(info.node, clean=False) or "")
        for info in collector.functions
    )
    if not write or (covered == len(collector.functions) and not refresh):
        return len(collector.functions), covered

    source_lines = source.splitlines(keepends=True)
    offsets = _offsets(source)
    edits: list[tuple[int, int, str]] = []
    for info in collector.functions:
        node = info.node
        current = ast.get_docstring(node, clean=False) or ""
        if MARKER in current and not refresh:
            continue
        first = node.body[0]
        indent = " " * first.col_offset
        doc = _contract(info)
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            start = _absolute_offset(
                source_lines, offsets, first.lineno, first.col_offset,
            )
            end = _absolute_offset(
                source_lines, offsets, first.end_lineno, first.end_col_offset,
            )
            replacement = _literal(doc, indent, include_indent=False)
        else:
            start = offsets[first.lineno - 1]
            end = start
            replacement = _literal(doc, indent, include_indent=True) + "\n"
        edits.append((start, end, replacement))
    for start, end, replacement in sorted(edits, reverse=True):
        source = source[:start] + replacement + source[end:]
    try:
        ast.parse(source, filename=str(path))
    except SyntaxError:
        debug_path = Path("/tmp") / f"{path.stem}_bilingual_doc_debug.py"
        debug_path.write_text(source, encoding="utf-8")
        print(f"invalid generated source saved to {debug_path}")
        raise
    path.write_text(source, encoding="utf-8")
    return len(collector.functions), len(collector.functions)


def main() -> int:
    """Run the repository documentation audit/update command. / 运行注释审计或更新。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "core",
    )
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="rewrite existing generated contracts while preserving human text",
    )
    args = parser.parse_args()
    total = covered = 0
    for path in sorted(args.root.glob("*.py")):
        file_total, file_covered = document_file(
            path,
            write=args.write,
            refresh=args.refresh,
        )
        total += file_total
        covered += file_covered
        print(f"{path.name}: {file_covered}/{file_total}")
    print(f"core bilingual contracts: {covered}/{total}")
    return 0 if covered == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
