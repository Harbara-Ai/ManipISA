"""Explicit factory for the public robot; no global monkeypatching."""
from manipisa_control.robot import RoboDojoRobot
GROUP = 'G'

def install():
    class ManipISARobot(RoboDojoRobot):
        def __init__(self, backend, **kwargs):
            kwargs.setdefault('group', GROUP)
            super().__init__(backend, **kwargs)
    return ManipISARobot

POLICY_NOTE = 'One physical action per Python cell; inspect measured feedback and fresh RGB.'
