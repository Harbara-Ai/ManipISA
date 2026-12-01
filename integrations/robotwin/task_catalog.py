"""The task IDs and action limits come from the pinned RoboTwin checkout."""

from pathlib import Path
import os

import yaml


ROOT = Path(__file__).resolve().parent
SIMULATOR = Path(os.environ.get('MANIPISA_ROBOTWIN_ROOT', str(ROOT/'RoboTwin'))).resolve()
BOWL_COUNTS = {'stack_bowls_two': 2, 'stack_bowls_three': 3}


def task_limits():
    path = SIMULATOR / 'env_cfg' / 'task_config' / '_eval_step_limit.yml'
    return yaml.safe_load(path.read_text(encoding='utf-8'))
