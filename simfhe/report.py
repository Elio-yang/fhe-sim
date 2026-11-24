"""Aggregate profiler call trees and turn them into tables and flame graphs."""

import operator
import os
import subprocess

from simfhe.profiler import Frame


def accumulate(frame: Frame) -> Frame:
    """Return a copy of the tree where each node's stats include all its descendants."""
    acc_frame = Frame(name=frame.name, stats=frame.stats)
    acc_frame.children = [accumulate(child) for child in frame.children]
    for child in acc_frame.children:
        acc_frame.stats += child.stats
    return acc_frame


def walk_tree(frame: Frame, visit, attr=None, depth=0, ancestors=()):
    """Visit frames in pre-order and return the list of ``visit`` results.

    ``visit(frame, ancestors, attr)`` gets the tuple of ancestor frames, root first.
    With ``depth > 0`` only the top ``depth`` levels are visited.
    """
    if depth and len(ancestors) >= depth:
        return []
    out = [visit(frame, ancestors, attr)]
    for child in frame.children:
        out += walk_tree(child, visit, attr, depth, ancestors + (frame,))
    return out


def _value(frame, attr):
    return operator.attrgetter(attr)(frame.stats)


def prettyprint(data: Frame, attr: str, depth=0) -> str:
    """Indented tree of ``attr`` values, in units of 1e9."""

    def visit(frame, ancestors, attr):
        leading_space = "  " * len(ancestors)
        leaf_node = (depth and len(ancestors) == depth - 1) or not frame.children
        colon = "" if leaf_node else ":"
        return f"{_value(frame, attr) / 1e9:.5g} G  {leading_space}{frame.name}{colon}"

    return "\n".join(walk_tree(data, visit, attr, depth))


def get_table(data: Frame, attr_list, depth):
    """Columns of a table: indented function names, then one column per attribute.

    Values are in units of 1e9.
    """

    def label(frame, ancestors, attr):
        return "  " * len(ancestors) + frame.name

    def value(frame, ancestors, attr):
        return _value(frame, attr) / 1e9

    return [walk_tree(data, label, depth=depth)] + [
        walk_tree(data, value, attr, depth=depth) for attr in attr_list
    ]


def get_attr(data: Frame, attr: str) -> float:
    """Root value of ``attr`` in units of 1e9, rounded to 5 significant digits."""
    return float(f"{_value(data, attr) / 1e9:.5g}")


def flamegraph(name, data: Frame, attr, dir="data", gen_svg=True):
    """Write ``<dir>/<name>.log`` in folded-stack format; optionally render an SVG.

    Rendering needs Brendan Gregg's ``flamegraph.pl`` on the PATH.
    """

    def visit(frame, ancestors, attr):
        path = ";".join([parent.name for parent in ancestors] + [frame.name])
        return f"{path} {_value(frame, attr)}"

    os.makedirs(dir, exist_ok=True)
    flame_txt = f"{dir}/{name}.log"
    with open(flame_txt, "w") as txt_file:
        txt_file.write("\n".join(walk_tree(data, visit, attr)))

    if gen_svg:
        chart_units = attr.split(".")[-1]
        with open(f"{dir}/{name}.svg", "w") as svg_file:
            subprocess.call(
                [
                    "flamegraph.pl",
                    "--title",
                    name,
                    "--countname",
                    chart_units,
                    flame_txt,
                ],
                stdout=svg_file,
            )


def stack_trace(data: Frame) -> str:
    """Indented list of function names in the call tree."""

    def visit(frame, ancestors, attr):
        return "  " * len(ancestors) + frame.name + ":"

    return "\n".join(walk_tree(data, visit))
