INFRA_STATUSES = ("infra_error", "backpressure")
EXECUTED_STATUSES = ("ok", "code_error", "timeout", "oom")


def is_trajectory_valid(tool_calls, mode="strict"):
    """Check whether a trajectory should participate in GRPO group statistics and policy updates.

    Modes:
      - ``"strict"`` (default, legacy compatible): invalid if any tool call ended in
        ``infra_error`` or ``backpressure``.
      - ``"unrecovered"``: invalid only when an environment fault occurred AND no subsequent
        tool call after the last ``infra_error`` / ``backpressure`` reached sandbox execution
        (``ok``, ``code_error``, ``timeout``, or ``oom``).
    """
    calls = list(tool_calls)
    if mode == "strict":
        return all(call["status"] not in INFRA_STATUSES for call in calls)
    if mode == "unrecovered":
        infra_indices = [i for i, call in enumerate(calls) if call["status"] in INFRA_STATUSES]
        if not infra_indices:
            return True
        after_last_infra = calls[infra_indices[-1] + 1 :]
        return any(call["status"] in EXECUTED_STATUSES for call in after_last_infra)
    raise ValueError(f"Unknown trajectory validity mode: {mode!r}")
