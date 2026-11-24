"""Generate simfhe/multigpu/_cerium_digit_tables.py from Cerium's keyswitch_digits.cc.

Cerium picks the key-switching digits from two hand-written tables,
``get_keyswitch_dnum_aggregation_28bit`` and ``get_keyswitch_dnum_broadcast_28bit``
(``cerium/compiler/backend/keyswitch_digits.cc``). Each returns a pair
``(dnum_glo, dnum_loc)`` for a (level, mod_partitions, current_partition_size) triple.

This script translates the two C++ functions mechanically into Python (only ``if`` /
``else if`` / ``else`` on integer comparisons, ``return std::pair(a, b)`` and the throw
helper are accepted; anything else is an error), evaluates them on every level 1-63 and
every (P, group size) pair, and writes the results as run-length tables.

Usage (Cerium is read-only reference code; this script only reads the file):

    python scripts/gen_cerium_digits.py \
        /path/to/Cerium/cerium/compiler/backend/keyswitch_digits.cc \
        [--commit 6b48704] [--out simfhe/multigpu/_cerium_digit_tables.py]
"""

import argparse
import re
from pathlib import Path

FUNCTIONS = {
    "aggregation": "get_keyswitch_dnum_aggregation_28bit",
    "broadcast": "get_keyswitch_dnum_broadcast_28bit",
}
LEVELS = range(1, 64)
PARTITIONS = (1, 2, 4, 8, 12, 16)

_COND = re.compile(
    r"^(level|mod_partitions|current_partition_size) (<=|==) \d+"
    r"( \|\| (level|mod_partitions|current_partition_size) (<=|==) \d+)*$"
)


def _function_body(src: str, name: str) -> str:
    start = src.index(name + "(")
    brace = src.index("{", start)
    depth, i = 0, brace
    while True:
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[brace + 1 : i]
        i += 1


def _preprocess(body: str) -> str:
    """Drop comments and resolve ``#if 1`` / ``#if 0`` / ``#else`` / ``#endif``."""
    out, stack = [], []  # stack of "keep this branch" flags
    for line in body.splitlines():
        line = line.split("//", 1)[0]
        s = line.strip()
        if s.startswith("#if"):
            arg = s[3:].strip()
            if arg not in ("0", "1"):
                raise ValueError(f"unsupported preprocessor line: {s}")
            stack.append(arg == "1")
            continue
        if s.startswith("#else"):
            stack[-1] = not stack[-1]
            continue
        if s.startswith("#endif"):
            stack.pop()
            continue
        if s.startswith("#"):
            raise ValueError(f"unsupported preprocessor line: {s}")
        if all(stack):
            out.append(line)
    return "\n".join(out)


_TOKEN = re.compile(
    r"\s*(?:"
    r"(?P<elif>\}\s*else\s+if\s*\((?P<c1>[^()]*)\)\s*\{)"
    r"|(?P<else>\}\s*else\s*\{)"
    r"|(?P<if>if\s*\((?P<c2>[^()]*)\)\s*\{)"
    r"|(?P<close>\})"
    r"|(?P<ret>return\s+std::pair<uint16_t,\s*uint16_t>\((?P<a>\d+),\s*(?P<b>\d+)\);)"
    r"|(?P<ret0>return\s+std::pair\(0,\s*0\);)"
    r"|(?P<throw>throwInvalidKeyswitchConfig\([^;]*\);)"
    r")",
    re.S,
)


def _translate(body: str, pyname: str) -> str:
    """Translate the restricted C++ subset into a Python function's source."""
    lines = [f"def {pyname}(level, mod_partitions, current_partition_size):"]
    depth, pos, empty = 1, 0, []
    body = body.strip()

    def emit(text):
        lines.append("    " * depth + text)
        if empty:
            empty[-1] = False

    while pos < len(body):
        m = _TOKEN.match(body, pos)
        if not m or m.end() == pos:
            raise ValueError(f"cannot parse near: {body[pos : pos + 80]!r}")
        pos = m.end()
        if m.group("if") or m.group("elif") or m.group("else"):
            if not m.group("if"):  # closes the previous block first
                if empty.pop():
                    lines.append("    " * depth + "pass")
                depth -= 1
            cond = (m.group("c1") or m.group("c2") or "").strip()
            if cond and not _COND.match(cond):
                raise ValueError(f"unsupported condition: {cond}")
            cond = cond.replace("||", "or")
            if m.group("if"):
                emit(f"if {cond}:")
            elif m.group("elif"):
                lines.append("    " * depth + f"elif {cond}:")
            else:
                lines.append("    " * depth + "else:")
            depth += 1
            empty.append(True)
        elif m.group("close"):
            if empty.pop():
                lines.append("    " * depth + "pass")
            depth -= 1
        elif m.group("ret"):
            emit(f"return ({int(m.group('a'))}, {int(m.group('b'))})")
        elif m.group("ret0") or m.group("throw"):
            emit("return None")
    if depth != 1:
        raise ValueError("unbalanced braces")
    return "\n".join(lines) + "\n"


def build_tables(src: str):
    """{kind: {(P, group): [(max_level, dnum_glo, dnum_loc), ...]}} (run-length)."""
    tables = {}
    for kind, cname in FUNCTIONS.items():
        code = _translate(_preprocess(_function_body(src, cname)), "f")
        namespace = {}
        exec(compile(code, f"<{cname}>", "exec"), {"__builtins__": {}}, namespace)
        fn = namespace["f"]
        table = {}
        for P in PARTITIONS:
            for g in PARTITIONS:
                if g > P or P % g:
                    continue
                runs = []
                for level in LEVELS:
                    val = fn(level, P, g)
                    if val is None:
                        continue
                    # Defined levels must be contiguous from level 1 on.
                    if (runs[-1][0] if runs else 0) != level - 1:
                        raise ValueError(f"gap in table {kind} P={P} g={g}")
                    if runs and runs[-1][1:] == val:
                        runs[-1] = (level, *val)
                    else:
                        runs.append((level, *val))
                if runs:
                    table[(P, g)] = runs
        tables[kind] = table
    return tables


HEADER = '''"""Cerium's key-switching digit tables, generated; do not edit.

Derived from Cerium (https://github.com/CMU-CAOS/Cerium, Apache-2.0), file
cerium/compiler/backend/keyswitch_digits.cc at commit {commit}, functions
get_keyswitch_dnum_aggregation_28bit and get_keyswitch_dnum_broadcast_28bit.
Regenerate with scripts/gen_cerium_digits.py.

DIGIT_TABLES[kind][(P, group_size)] is a list of runs (max_level, dnum_glo, dnum_loc),
in increasing max_level: the first run with level <= max_level applies. P is Cerium's
mod_partitions (GPUs in the function) and group_size its current_partition_size (GPUs
in the current stream partition). Missing levels or (P, group_size) pairs raise in
Cerium. Levels run from 1 to 63.
"""

'''


def render(tables, commit: str) -> str:
    out = [HEADER.format(commit=commit), "DIGIT_TABLES = {\n"]
    for kind, table in tables.items():
        out.append(f"    {kind!r}: {{\n")
        for key in sorted(table):
            runs = ", ".join(f"({a}, {b}, {c})" for a, b, c in table[key])
            out.append(f"        {key!r}: [{runs}],\n")
        out.append("    },\n")
    out.append("}\n")
    return "".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", help="path to Cerium's keyswitch_digits.cc")
    ap.add_argument("--commit", default="6b48704")
    ap.add_argument(
        "--out",
        default=str(
            Path(__file__).resolve().parent.parent
            / "simfhe"
            / "multigpu"
            / "_cerium_digit_tables.py"
        ),
    )
    args = ap.parse_args(argv)
    src = Path(args.source).read_text()
    Path(args.out).write_text(render(build_tables(src), args.commit))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
