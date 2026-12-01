"""Bind official language placeholders to appearance metadata, without expert actions."""

import ast
import hashlib
import json
import random
import re
from pathlib import Path


def metadata_value(node, env):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == 'self':
        value = getattr(env, node.attr)
        if isinstance(value, (str, int, float, list, tuple)) or getattr(value, 'ndim', -1) == 0:
            return value
    if isinstance(node, ast.Subscript):
        return metadata_value(node.value, env)[ast.literal_eval(node.slice)]
    if isinstance(node, ast.JoinedStr):
        return ''.join(str(metadata_value(value.value, env)) if isinstance(value, ast.FormattedValue)
                       else value.value for value in node.values)
    raise ValueError('Instruction metadata must be a constant or a primitive scene label')


def build_public_instruction(root, task_name, env, seed):
    root = Path(root)
    source = root / 'envs' / f'{task_name}.py'
    task = json.loads((root / 'description' / 'task_instruction' / f'{task_name}.json').read_text())
    labels = {}
    evidence_files = [source, root / 'description' / 'task_instruction' / f'{task_name}.json']
    for node in ast.walk(ast.parse(source.read_text())):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Dict):
            continue
        if not any(isinstance(target, ast.Subscript) and isinstance(target.value, ast.Attribute)
                   and target.value.attr == 'info' for target in node.targets):
            continue
        for key, value in zip(node.value.keys, node.value.values):
            token = ast.literal_eval(key)
            # Object identity, color and appearance are official language inputs.
            # Arm choices derived by the expert from object poses are excluded.
            if not re.fullmatch(r'\{[A-Z]\}', token):
                continue
            label = str(metadata_value(value, env))
            description_file = root / 'description' / 'objects_description' / f'{label}.json'
            if '/' in label:
                description = json.loads(description_file.read_text())
                label = random.Random(f'{seed}:{token}').choice(description['seen'])
                evidence_files.append(description_file)
            labels[token] = label
    candidates = [line for line in task.get('seen', []) if all(
        '{' + token + '}' in labels for token in re.findall(r'\{([^}]+)\}', line))]
    instruction = random.Random(f'{seed}:select').choice(candidates) if candidates else task['full_description']
    for token, description in labels.items():
        instruction = instruction.replace(token, description)
    if not candidates:
        # Some official full descriptions use plain A/B instead of braces.
        for token, description in labels.items():
            instruction = re.sub(r'\bobject ' + token.strip('{}') + r'\b', description, instruction)
    return {'instruction': instruction, 'labels': labels,
            'source': 'official seen template with appearance metadata' if candidates else 'official full_description',
            'source_sha256': {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in evidence_files}}
