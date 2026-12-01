"""Shared contracts; names, dimensions and frames are resolved by an adapter."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
import math
import numbers
from typing import Any


class Opcode(StrEnum):
    SHAPE_HAND = "SHAPE_HAND"
    MAKE_CONTACT = "MAKE_CONTACT"
    BREAK_CONTACT = "BREAK_CONTACT"
    MOVE = "MOVE"
    CONTROL_GRASP = "CONTROL_GRASP"
    APPLY_WRENCH = "APPLY_WRENCH"


class Mode(StrEnum):
    REACH = "REACH"
    SUSTAIN = "SUSTAIN"


class Status(StrEnum):
    RUNNING = "RUNNING"
    ACTIVE = "ACTIVE"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    REJECTED = "REJECTED"
    CANCELED = "CANCELED"


TERMINAL = frozenset((Status.SUCCEEDED, Status.FAILED, Status.REJECTED, Status.CANCELED))


class Truth(StrEnum):
    SATISFIED = "SATISFIED"
    VIOLATED = "VIOLATED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class Evidence:
    truth: Truth
    timestamp: float
    source: str
    detail: str = ""
    failure_reason: str = "CONSTRAINT_VIOLATED"

    def fresh(self, now: float, max_age: float | None) -> bool:
        age = now - self.timestamp
        return math.isfinite(self.timestamp) and age >= -1e-9 and (max_age is None or age <= max_age + 1e-9)


@dataclass(frozen=True)
class JointState:
    position: tuple[float, ...]
    velocity: tuple[float, ...]
    timestamp: float
    valid: bool = True
    source: str = "simulator_joint_state"
    coordinate_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class Pose:
    position: tuple[float, float, float]
    orientation_wxyz: tuple[float, float, float, float]
    linear_velocity: tuple[float, float, float]
    angular_velocity: tuple[float, float, float]
    timestamp: float
    valid: bool = True
    source: str = "simulator_body_state"


@dataclass(frozen=True)
class StateSnapshot:
    timestamp: float
    env_id: int
    joints: dict[str, JointState] = field(default_factory=dict)
    frames: dict[str, Pose] = field(default_factory=dict)
    predicates: dict[str, Evidence] = field(default_factory=dict)
    # Explicitly identify privileged observations; no evaluator fields are accepted.
    state_source: str = "simulation_privileged"
    contacts: dict[str, ContactState] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return json_safe(asdict(self))


@dataclass(frozen=True)
class PoseGoal:
    controlled_target: str
    position: tuple[float, float, float]
    orientation_wxyz: tuple[float, float, float, float]
    reference_frame: str = "world"
    target_type: str = "ACTOR_FRAME"
    position_tolerance: float = 0.005
    orientation_tolerance: float = 0.05
    linear_speed_tolerance: float | None = 0.04
    angular_speed_tolerance: float | None = 0.15


@dataclass(frozen=True)
class JointGoal:
    """MOVE endpoint in one actor's named joint coordinates, in radians.

    Requires an explicitly supporting adapter. This is measured joint arrival,
    never evidence of contact, object retention or task completion.
    """
    configuration: tuple[float, ...]
    coordinate_names: tuple[str, ...]
    tolerance: float = 0.01
    speed_tolerance: float | None = None


@dataclass(frozen=True)
class ShapeGoal:
    # Configuration coordinates are defined by the actor binding, not a fixed hand model.
    configuration: tuple[float, ...]
    tolerance: float = 0.015
    speed_tolerance: float = 0.10


@dataclass(frozen=True)
class GraspHoldGoal:
    """Install an indefinite hand drive target via CONTROL_GRASP.

    Coordinates use the adapter's hand binding. Completion confirms control
    delivery, not finger arrival, contact, force or an object being held.
    Release and ownership transfer are explicit; ordinary ShapeGoal is unchanged.
    """
    configuration: tuple[float, ...]


@dataclass(frozen=True)
class ContactPoint:
    position_w: tuple[float, float, float]
    # Unit normal pointing in the direction the actor pushes the target.
    normal_on_target_w: tuple[float, float, float]
    normal_force: float


@dataclass(frozen=True)
class ContactState:
    actor: str
    target: str
    timestamp: float
    present: bool
    normal_force: float
    # Complete normal + friction resultant ON TARGET, world origin moment.
    force_on_target_w: tuple[float, float, float]
    torque_on_target_world_origin_w: tuple[float, float, float]
    points: tuple[ContactPoint, ...] = ()
    separation_m: float | None = None
    valid: bool = True
    wrench_valid: bool = False
    source: str = "physics_contact"
    detail: str = ""


@dataclass(frozen=True)
class ContactRequirement:
    contact: str
    min_force: float = 0.05
    max_force: float = 50.0
    separation_m: float = 0.002


@dataclass(frozen=True)
class BoundedMotion:
    actor: str
    target: PoseGoal | ShapeGoal
    # Bounds measured from the accepted initial ACTUAL state, not new commands.
    max_translation: float = 0.05
    max_rotation: float = 0.20
    max_configuration_delta: float = 0.20


@dataclass(frozen=True)
class ContactGoal:
    contacts: tuple[ContactRequirement, ...]
    motions: tuple[BoundedMotion, ...]
    protected_contacts: tuple[ContactRequirement, ...] = ()
    forbidden_contacts: tuple[str, ...] = ()


@dataclass(frozen=True)
class GraspGoal:
    contacts: tuple[ContactRequirement, ...]
    motions: tuple[BoundedMotion, ...]
    object_frame: str
    reference_frame: str
    # Explicit finite external-wrench load cases at the object origin, world axes.
    # Capacity is certified ONLY under the declared quasi-static point-contact model.
    load_cases: tuple[tuple[float, float, float, float, float, float], ...]
    friction_coefficient: float
    max_relative_translation: float = 0.005
    max_relative_rotation: float = 0.10
    linear_speed_tolerance: float = 0.02
    angular_speed_tolerance: float = 0.10
    require_valid_at_entry: bool = False
    protected_contacts: tuple[ContactRequirement, ...] = ()
    forbidden_contacts: tuple[str, ...] = ()


@dataclass(frozen=True)
class WrenchGoal:
    contacts: tuple[ContactRequirement, ...]
    controlled_target: str
    wrench: tuple[float, float, float, float, float, float]
    reference_frame: str
    reference_point: tuple[float, float, float]
    controlled_axes: tuple[bool, bool, bool, bool, bool, bool] = (True, True, True, True, True, True)
    tolerances: tuple[float, float, float, float, float, float] = (0.5, 0.5, 0.5, 0.05, 0.05, 0.05)
    admittance: tuple[float, float, float, float, float, float] = (0.001, 0.001, 0.001, 0.01, 0.01, 0.01)
    max_translation: float = 0.02
    max_rotation: float = 0.10
    max_linear_speed: float = 0.02
    max_angular_speed: float = 0.10
    protected_contacts: tuple[ContactRequirement, ...] = ()
    forbidden_contacts: tuple[str, ...] = ()


@dataclass(frozen=True)
class CartesianLinePath:
    """Fixed observed-start to goal path for an explicitly named TCP frame.

    Speeds bound reference motion and define observed overspeed. Recoverable
    overspeed slows the reference without erasing the observed violation.
    Acceleration and jerk bound the generated reference, not unobserved physics.
    Path tolerances bound deviation from the original line/orientation curve;
    tracking tolerances limit reference lead and never re-anchor that curve.
    Endpoint tolerances remain in PoseGoal. Angles are radians, lengths meters.
    """
    tcp_frame: str
    reference_frame: str = "world"
    orientation_policy: str = "slerp"  # shortest arc, or hold the initial orientation
    max_linear_speed: float = 0.10
    max_angular_speed: float = 0.50
    max_linear_acceleration: float = 0.50
    max_angular_acceleration: float = 2.50
    max_linear_jerk: float = 5.0
    max_angular_jerk: float = 25.0
    cruise_speed_fraction: float = 0.80
    recovery_speed_fraction: float = 0.35
    severe_overspeed_ratio: float = 1.50
    overspeed_timeout_s: float = 0.24
    recovery_timeout_s: float = 2.0
    recovery_stable_s: float = 0.20
    recovery_tracking_fraction: float = 0.50
    position_tolerance: float = 0.02
    orientation_tolerance: float = 0.15
    tracking_position_tolerance: float = 0.01
    tracking_orientation_tolerance: float = 0.08
    stall_timeout_s: float = 2.0
    # None preserves the existing fraction-of-tracking-room recovery gate.
    # An explicit absolute gate decouples recovery qualification from lead room.
    recovery_position_tolerance: float | None = None

    @classmethod
    def unloaded_transfer(cls, tcp_frame: str):
        """Explicit caller-declared empty, fixed-orientation, clear-space transfer.

        This does not detect payload or certify collision clearance. Ordinary
        MOVE defaults remain unchanged. The 12 mm normal / 15 mm hard reference
        stop envelope trades a larger possible catch-up for faster transfer;
        recovery still needs 5 mm tracking. This is not a substep-speed guarantee.
        """
        return cls(tcp_frame=tcp_frame, orientation_policy='hold',
                   tracking_position_tolerance=.015, recovery_position_tolerance=.005)


@dataclass(frozen=True)
class Instruction:
    operation: Opcode
    actors: tuple[str, ...]
    goal: PoseGoal | JointGoal | ShapeGoal | ContactGoal | GraspGoal | GraspHoldGoal | WrenchGoal | None
    mode: Mode = Mode.REACH
    env_id: int = 0
    dwell_s: float = 0.10
    timeout_s: float | None = 5.0
    activation_timeout_s: float | None = 3.0
    sustain_s: float | None = None
    max_observation_age_s: float | None = 0.10
    max_joint_speed: float | None = 0.30
    entry_guard: tuple[str, ...] = ()
    invariants: tuple[str, ...] = ()
    active_invariants: tuple[str, ...] = ()
    # MVP retains position control on every terminal outcome; handoff is explicit.
    continuation: str = "HOLD_POSITION"
    hold_for_s: float | None = 2.0
    # On expiry, the lease is faulted and remains reserved with position hold.
    # This is an explicit fallback, not a claim that the old task remains satisfied.
    hold_expiry: str = "FAULT_AND_HOLD"
    execution_domain: str = "free_space"
    path: CartesianLinePath | None = None


@dataclass(frozen=True)
class PreparedTask:
    resources: frozenset[str]
    coupling_keys: frozenset[str]
    mandatory_invariants: tuple[str, ...] = ()
    binding: Any = None


@dataclass(frozen=True)
class GoalCheck:
    evidence: Evidence
    errors: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionReport:
    call_id: str
    operation: Opcode
    status: Status
    timestamp: float
    reason: str | None = None
    detail: str = ""
    goal: GoalCheck | None = None
    evidence: dict[str, Evidence] = field(default_factory=dict)
    active_since: float | None = None
    control_handle: str | None = None
    relation: dict | None = None
    path: dict | None = None

    def to_dict(self) -> dict:
        return json_safe(asdict(self))


class AdapterError(Exception):
    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason = reason


def json_safe(value):
    """Strict JSON: unknown numeric observations serialize as null, never NaN."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    if isinstance(value, numbers.Real) and not isinstance(value, (bool, int)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return int(value)
    return value


def validate_instruction(command: Instruction) -> None:
    if not isinstance(command.operation, Opcode) or not isinstance(command.mode, Mode):
        raise AdapterError("INVALID_ARGUMENT", "Use an Opcode and Mode value")
    if not command.actors or len(set(command.actors)) != len(command.actors):
        raise AdapterError("INVALID_ARGUMENT", "Actors must be nonempty and unique")
    for name in ("timeout_s", "activation_timeout_s", "max_observation_age_s", "max_joint_speed", "hold_for_s"):
        value = getattr(command, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise AdapterError("INVALID_ARGUMENT", f"{name} must be null or finite and positive")
    if not math.isfinite(command.dwell_s) or command.dwell_s < 0:
        raise AdapterError("INVALID_ARGUMENT", "dwell_s must be finite and nonnegative")
    if command.sustain_s is not None and (not math.isfinite(command.sustain_s) or command.sustain_s < 0):
        raise AdapterError("INVALID_ARGUMENT", "sustain_s must be finite and nonnegative")
    if command.mode == Mode.REACH and command.sustain_s is not None:
        raise AdapterError("INVALID_ARGUMENT", "sustain_s requires SUSTAIN")
    if command.continuation != "HOLD_POSITION" or command.hold_expiry != "FAULT_AND_HOLD":
        raise AdapterError("UNSUPPORTED_CAPABILITY", "Only explicit position-hold continuation is implemented")
    if command.operation == Opcode.SHAPE_HAND and command.mode != Mode.REACH:
        raise AdapterError("UNSUPPORTED_CAPABILITY", "SHAPE_HAND supports REACH only")
    if command.operation == Opcode.MOVE and not isinstance(command.goal, (PoseGoal, JointGoal)):
        raise AdapterError("INVALID_ARGUMENT", "MOVE requires PoseGoal or JointGoal")
    if command.operation == Opcode.SHAPE_HAND and not isinstance(command.goal, ShapeGoal):
        raise AdapterError("INVALID_ARGUMENT", "SHAPE_HAND requires ShapeGoal")
    goal = command.goal
    if isinstance(goal, JointGoal):
        if command.operation != Opcode.MOVE or len(command.actors) != 1 or command.path is not None:
            raise AdapterError("INVALID_ARGUMENT", "JointGoal requires single-actor MOVE without a Cartesian path")
        if (type(goal.configuration) is not tuple or not goal.configuration
                or type(goal.coordinate_names) is not tuple
                or len(goal.coordinate_names) != len(goal.configuration)
                or any(type(n) is not str or not n for n in goal.coordinate_names)
                or len(set(goal.coordinate_names)) != len(goal.coordinate_names)
                or any(isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(v)
                       for v in goal.configuration)):
            raise AdapterError("INVALID_ARGUMENT", "JointGoal needs immutable finite coordinates and unique names")
        for name in ('tolerance', 'speed_tolerance'):
            value = getattr(goal, name)
            if name == 'speed_tolerance' and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value) or value <= 0:
                raise AdapterError("INVALID_ARGUMENT", "Joint tolerances must be finite and positive")
    if isinstance(goal, GraspHoldGoal):
        if command.operation != Opcode.CONTROL_GRASP or len(command.actors) != 1 or command.mode != Mode.REACH:
            raise AdapterError("INVALID_ARGUMENT", "GraspHoldGoal requires single-hand CONTROL_GRASP/REACH")
        if command.hold_for_s is not None:
            raise AdapterError("INVALID_ARGUMENT", "Persistent grasp control requires hold_for_s=None; release explicitly")
        if not goal.configuration or any(isinstance(v, bool) or not isinstance(v, numbers.Real)
                or not math.isfinite(v) for v in goal.configuration):
            raise AdapterError("INVALID_ARGUMENT", "Grasp hold configuration must be nonempty and finite real coordinates")
    if isinstance(goal, PoseGoal):
        if len(goal.position) != 3 or len(goal.orientation_wxyz) != 4:
            raise AdapterError("INVALID_ARGUMENT", "Pose needs 3 position and 4 wxyz components")
        if not all(math.isfinite(v) for v in (*goal.position, *goal.orientation_wxyz)):
            raise AdapterError("INVALID_ARGUMENT", "Pose must be finite")
        if abs(sum(v*v for v in goal.orientation_wxyz) - 1.0) > 1e-3:
            raise AdapterError("INVALID_ARGUMENT", "Quaternion must be normalized (wxyz)")
        tolerances = (goal.position_tolerance, goal.orientation_tolerance)
        optional_tolerances = (goal.linear_speed_tolerance, goal.angular_speed_tolerance)
        if any(v is not None and (not math.isfinite(v) or v <= 0) for v in optional_tolerances):
            raise AdapterError("INVALID_ARGUMENT", "Speed tolerances must be null or finite and positive")
    elif isinstance(goal, ShapeGoal):
        if not goal.configuration or not all(math.isfinite(v) for v in goal.configuration):
            raise AdapterError("INVALID_ARGUMENT", "Configuration must be nonempty and finite")
        tolerances = (goal.tolerance, goal.speed_tolerance)
    else:
        tolerances = ()
    if any(not math.isfinite(v) or v <= 0 for v in tolerances):
        raise AdapterError("INVALID_ARGUMENT", "Goal tolerances must be finite and positive")
    if command.path is not None:
        path = command.path
        if (not isinstance(path, CartesianLinePath) or command.operation != Opcode.MOVE
                or len(command.actors) != 1):
            raise AdapterError("INVALID_ARGUMENT", "Cartesian line requires a single-actor MOVE")
        if (path.reference_frame != "world" or path.reference_frame != goal.reference_frame
                or path.tcp_frame != goal.controlled_target or goal.target_type != "ACTOR_FRAME"):
            raise AdapterError("UNSUPPORTED_CAPABILITY", "Path requires matching world reference and observed ACTOR_FRAME TCP")
        if path.orientation_policy not in ("slerp", "hold"):
            raise AdapterError("INVALID_ARGUMENT", "Path orientation_policy must be slerp or hold")
        for name in ("max_linear_speed", "max_angular_speed", "position_tolerance",
                     "orientation_tolerance", "tracking_position_tolerance",
                     "tracking_orientation_tolerance", "stall_timeout_s",
                     "max_linear_acceleration", "max_angular_acceleration",
                     "max_linear_jerk", "max_angular_jerk", "cruise_speed_fraction",
                     "recovery_speed_fraction", "severe_overspeed_ratio", "overspeed_timeout_s",
                     "recovery_timeout_s", "recovery_stable_s", "recovery_tracking_fraction"):
            value = getattr(path, name)
            if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                    or not math.isfinite(value) or value <= 0):
                raise AdapterError("INVALID_ARGUMENT", f"Path {name} must be finite and positive")
        if not 0 < path.recovery_speed_fraction < path.cruise_speed_fraction < 1:
            raise AdapterError('INVALID_ARGUMENT', 'Require 0 < recovery_speed_fraction < cruise_speed_fraction < 1')
        if path.severe_overspeed_ratio <= 1 or path.recovery_tracking_fraction > 1:
            raise AdapterError('INVALID_ARGUMENT', 'Require severe_overspeed_ratio > 1 and recovery_tracking_fraction <= 1')
        if path.recovery_timeout_s <= path.recovery_stable_s:
            raise AdapterError('INVALID_ARGUMENT', 'Recovery timeout must exceed its stability interval')
        value = path.recovery_position_tolerance
        if value is not None and (isinstance(value, bool) or not isinstance(value, numbers.Real)
                or not math.isfinite(value) or not 0 < value <= path.tracking_position_tolerance):
            raise AdapterError('INVALID_ARGUMENT', 'Recovery position tolerance must be positive and within the tracking envelope')
    from .interaction import validate_interaction
    if not isinstance(goal, GraspHoldGoal):
        validate_interaction(command)
    if isinstance(goal, (ContactGoal, GraspGoal)):
        from dataclasses import replace
        for motion in goal.motions:
            validate_instruction(replace(command, operation=Opcode.MOVE if isinstance(motion.target, PoseGoal) else Opcode.SHAPE_HAND,
                                         actors=(motion.actor,), goal=motion.target, mode=Mode.REACH, sustain_s=None))
