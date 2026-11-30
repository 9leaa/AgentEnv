from collections import defaultdict
import numpy as np
import torch

from agentenv_adv.estimators import compute_grpo_valid_only
from agentenv_adv.validity import is_trajectory_valid


def _merge_session_calls(ordered_call_lists):
    """Merge per-output call lists in chronological output_number order without duplicating cumulative prefixes."""
    merged = []
    for calls in ordered_call_lists:
        seq = list(calls)
        if merged and len(seq) >= len(merged) and seq[: len(merged)] == merged:
            merged.extend(seq[len(merged) :])
        else:
            merged.extend(seq)
    return merged


def compute_session_advantages(
    rewards, response_mask, index, batch_keys, extra_fields, *, config=None, metrics=None, return_training_mask=False
):
    """Run GRPO once per session and broadcast its advantage to the session's rows."""
    validity_mode = "strict" if config is None else config.get("grpo_validity_mode", "strict")
    final_rows = {}
    calls_by_session = defaultdict(list)
    row_sessions = []
    for row, (key, payload) in enumerate(zip(batch_keys, extra_fields, strict=True)):
        session_key, output_number = key.rsplit("_", 1)
        output_number = int(output_number)
        row_sessions.append(session_key)
        if session_key not in final_rows or output_number > final_rows[session_key][0]:
            final_rows[session_key] = (output_number, row)

        fields = getattr(payload, "data", payload)
        calls = fields.get("agentenv_tool_calls", ()) if fields is not None else ()
        calls_by_session[session_key].append((output_number, calls))

    valid_by_session = {
        session: is_trajectory_valid(
            _merge_session_calls([c for _, c in sorted(entries, key=lambda item: item[0])]),
            mode=validity_mode,
        )
        for session, entries in calls_by_session.items()
    }

    selected = [row for _, row in final_rows.values()]
    selected_mask = response_mask[selected]
    advantages, _, training_rows = compute_grpo_valid_only(
        rewards[selected],
        selected_mask,
        np.asarray(index)[selected],
        config=config,
        trajectory_valid=[valid_by_session[session] for session in final_rows],
        metrics=metrics,
        return_training_rows=True,
    )
    first_valid_token = selected_mask.ne(0).long().argmax(dim=1, keepdim=True)
    session_scores = advantages.gather(1, first_valid_token).squeeze(1)
    session_indices = {session: row for row, session in enumerate(final_rows)}
    row_indices = [session_indices[session] for session in row_sessions]
    row_scores = session_scores[row_indices]
    scores = row_scores.unsqueeze(1) * response_mask
    if return_training_mask:
        keep = torch.as_tensor(training_rows[row_indices], device=response_mask.device)
        return scores, scores, response_mask.masked_fill(~keep[:, None], 0)
    return scores, scores
