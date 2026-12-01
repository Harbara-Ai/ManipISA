"""Extract a task's static control-step limit without importing simulator code.

Launchers verify the pinned official checkout before calling this reader. The
limit and source identity stay in host audit records and are not sent to the agent.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path
import re

from .adapter import ROBODOJO_REVISION


POLICY_PROMPT_VERSION = "common-execution-preflight-fixed2300-v31"


def validate_task_budget(value):
    if value is None:
        return None
    keys = {"task_name", "control_step_limit", "source", "source_line", "source_sha256",
            "robodojo_revision"}
    if type(value) is not dict or set(value) != keys:
        raise ValueError("Task budget must contain only the static limit and its source identity")
    task = value["task_name"]
    if type(task) is not str or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", task):
        raise ValueError("Invalid task name for static step budget")
    for key in ("control_step_limit", "source_line"):
        if type(value[key]) is not int or value[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if value["source"] != f"task/RoboDojo/tasks/{task}.py":
        raise ValueError("Task budget source must match the selected task")
    if (type(value["source_sha256"]) is not str
            or not re.fullmatch(r"[0-9a-f]{64}", value["source_sha256"])):
        raise ValueError("Task budget requires a source SHA-256")
    if value["robodojo_revision"] != ROBODOJO_REVISION:
        raise ValueError("Task budget must refer to the pinned RoboDojo revision")
    return dict(value)


def read_task_budget(root, task_name):
    """Read the selected task's single, unconditional literal self.step_lim.

    Unsupported or ambiguous definitions fail explicitly; no generic fallback
    limit is inferred from another task, task language, or live observations.
    """
    if type(task_name) is not str or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", task_name):
        raise ValueError("Select an explicit official task name for the step budget")
    root = Path(root)
    if not (root / f"task/RoboDojo/config/{task_name}.yml").is_file():
        raise ValueError(f"Official task configuration missing: {task_name}")
    source = f"task/RoboDojo/tasks/{task_name}.py"
    raw = (root / source).read_bytes()
    tree = ast.parse(raw.decode("utf-8"), filename=source)
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    if task_name not in classes:
        raise ValueError(f"Official task class missing: {task_name}")
    ancestors, pending = set(), [task_name]
    while pending:
        name = pending.pop()
        if name in ancestors or name not in classes:
            continue
        ancestors.add(name)
        pending.extend(base.id for base in classes[name].bases if isinstance(base, ast.Name))
    writes = [node for node in ast.walk(tree) if isinstance(node, ast.Attribute)
              and isinstance(node.ctx, ast.Store) and node.attr == "step_lim"
              and isinstance(node.value, ast.Name) and node.value.id == "self"]
    if len(writes) != 1:
        raise ValueError(f"Expected one unambiguous static step limit for {task_name}")
    for name in ancestors:
        for method in classes[name].body:
            if not isinstance(method, ast.FunctionDef) or method.name != "__init__":
                continue
            # Only direct constructor assignments, not conditional/loop bodies.
            for statement in method.body:
                targets = (statement.targets if isinstance(statement, ast.Assign) else
                           [statement.target] if isinstance(statement, ast.AnnAssign) else [])
                if writes[0] not in targets:
                    continue
                if not isinstance(statement.value, ast.Constant):
                    raise ValueError(f"Step limit is not a literal for {task_name}")
                return validate_task_budget({
                    "task_name": task_name, "control_step_limit": statement.value.value,
                    "source": source, "source_line": statement.lineno,
                    "source_sha256": hashlib.sha256(raw).hexdigest(),
                    "robodojo_revision": ROBODOJO_REVISION,
                })
    raise ValueError(f"No unconditional literal step limit on the selected task class: {task_name}")
