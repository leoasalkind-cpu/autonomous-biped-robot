"""The Pi's action/state contract for the spoken-task agent.

The model may choose exactly one of these per step. The Pi validates every reply against this
contract and against the walker's live state before anything is sent to the walker.
"""

ACTIONS = {
    "walk_forward": {"walker_command": "Walk_Forward", "motion": True,
                     "doc": "Walk straight ahead on the current heading for `seconds` (you choose only the time; the walker "
                            "model sets the speed and you cannot change it), then the Pi sends Stop_and_Stand and waits for "
                            "the controller's confirmed standing hold. Plan the time with walk_planning: seconds = wanted "
                            "distance / speed. Distance is not measured during the walk; after standing, the Pi measures the "
                            "displacement between stops by LiDAR scan matching (it may be unknown)."},
    "turn_left": {"walker_command": "Turn_Left", "motion": True,
                  "doc": "Turn about 90 degrees left from the standing hold; the walker finishes, brakes and stands by itself."},
    "turn_right": {"walker_command": "Turn_Right", "motion": True,
                   "doc": "Turn about 90 degrees right from the standing hold; the walker finishes, brakes and stands by itself."},
    "take_picture": {"walker_command": None, "motion": False,
                     "doc": "Take one full-resolution photo with Take_Image() while standing. Complete when it returns a saved "
                            "photo ID (capture_id)."},
    "observe": {"walker_command": None, "motion": False,
                "doc": "Do not move; take another observation next step (sensor-only)."},
    "need_help": {"walker_command": None, "motion": False,
                  "doc": "Blocked, unsure or unsafe, or the adjustment needed is finer than the moves available (turns are "
                         "about 90 degrees; walks have a minimum time, see walk_planning.seconds_allowed): stop and ask the operator for help."},
    "goal_complete": {"walker_command": None, "motion": False,
                      "doc": "The goal is achieved; `evidence` must cite what in the observations shows it."},
}
PROGRESS = ("yes", "no", "unknown")


class ContractError(ValueError):
    pass


def contract(cfg):
    lo, hi = cfg["walk_seconds"]
    allowed = [a for a in ACTIONS if a in cfg["allowed_actions"]]
    return {
        "actions": {a: {**ACTIONS[a], **({"params": {"seconds": {"min": lo, "max": hi, "units": "s"}}} if a == "walk_forward" else {})}
                    for a in allowed},
        "walker_bundle": cfg["walker_bundle"],
        "walker_states": ["walk", "braking", "standing", "turn", "finish", "ended"],
        "step_states": ["received", "accepted", "rejected", "acting", "braking", "standing", "aborted"],
        "notes": [
            "A new motion starts only from the controller-confirmed standing hold.",
            "Stop_and_Stand cannot take effect before 3 s of walking (V19).",
            "Turns stop by themselves; the Pi waits for standing.",
            "A safety stop ends the task; it is never retried automatically.",
        ],
    }


PROPOSAL_ONLY = (" PROPOSAL ONLY in this observation test: shown to the operator, never executed; the operator may move "
                 "the robot by hand instead.")


def available_actions(cfg, walker, camera_ok=True, propose=False):
    """Actions permitted in the robot's CURRENT state -> ({action: doc}, {action: why not}). Sent to the model each step
    and enforced again when the reply arrives. propose=True (observation-only test): nothing is executed, so motion
    actions are offered as proposals whatever the walker's state."""
    lo, _ = cfg["walk_seconds"]
    ok, no = {}, {}
    remaining = walker.get("session_remaining_s")
    for a in ACTIONS:
        if a not in cfg["allowed_actions"]:
            no[a] = "not permitted by the Pi configuration"
        elif ACTIONS[a]["motion"] and not propose:
            need = lo + 3 + 5 if a == "walk_forward" else 20.0
            if not walker.get("available"):
                no[a] = f"walker dispatch unavailable: {walker.get('why')}"
            elif walker.get("phase") != "standing" or walker.get("pending"):
                no[a] = f"walker not in the standing hold (phase {walker.get('phase')})"
            elif remaining is not None and remaining < need:
                no[a] = f"walker session ends in {remaining:.0f} s (needs about {need:.0f} s)"
        elif a == "take_picture" and not camera_ok:
            no[a] = "camera unavailable"
        if a not in no:
            ok[a] = ACTIONS[a]["doc"] + (f" seconds {lo:g}-{cfg['walk_seconds'][1]:g}." if a == "walk_forward" else "") \
                + (PROPOSAL_ONLY if propose and a not in ("need_help", "observe") else "")
    return ok, no


def response_schema(cfg):
    allowed = [a for a in ACTIONS if a in cfg["allowed_actions"]]
    return {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": allowed},
            "seconds": {"type": "number", "description": "walk_forward only: walking time in seconds; otherwise 0"},
            "reason": {"type": "string", "description": "Short, observable reason (max 25 words)."},
            "evidence": {"type": "string", "description": "goal_complete: what in the observations shows the goal is met; else empty"},
            "progress": {"type": "string", "enum": list(PROGRESS),
                         "description": "Did the previous action make observable progress toward the goal?"},
            "goal_part": {"type": "string", "description": "The words of the spoken goal this action carries out (empty for "
                                                           "observe / need_help / goal_complete). The Pi marks it complete only "
                                                           "after confirming the action's result."},
        },
        "required": ["action", "seconds", "reason", "evidence", "progress", "goal_part"],
    }


def validate(reply, cfg, available=None):
    """Return a normalized decision or raise ContractError. Never clamps an out-of-range value silently.
    `available`: the actions offered for the current state (from available_actions)."""
    if not isinstance(reply, dict):
        raise ContractError("reply is not a JSON object")
    action = reply.get("action")
    if action not in ACTIONS:
        raise ContractError(f"unknown action {action!r}")
    if action not in cfg["allowed_actions"]:
        raise ContractError(f"action {action!r} is not permitted by the Pi configuration")
    if available is not None and action not in available:
        raise ContractError(f"action {action!r} was not available in the robot's current state")
    reason = str(reply.get("reason") or "").strip()
    if not reason:
        raise ContractError("missing reason")
    progress = reply.get("progress", "unknown")
    if progress not in PROGRESS:
        raise ContractError(f"progress must be one of {PROGRESS}")
    out = {"action": action, "reason": reason[:300], "progress": progress, "evidence": str(reply.get("evidence") or "").strip()[:400],
           "walker_command": ACTIONS[action]["walker_command"], "motion": ACTIONS[action]["motion"],
           "goal_part": str(reply.get("goal_part") or "").strip()[:120]}
    if action == "walk_forward":
        seconds = reply.get("seconds")
        if type(seconds) not in (int, float) or seconds != seconds:
            raise ContractError("walk_forward needs a numeric `seconds`")
        lo, hi = cfg["walk_seconds"]
        if not lo <= seconds <= hi:
            raise ContractError(f"walk_forward seconds {seconds} outside the permitted {lo}-{hi} s")
        out["seconds"] = round(float(seconds), 2)
    if action == "goal_complete" and not out["evidence"]:
        raise ContractError("goal_complete needs evidence from the observations")
    return out


def describe(decision):
    if decision["action"] == "walk_forward":
        return f"walk_forward(seconds={decision['seconds']:g})"
    return decision["action"] + "()"
