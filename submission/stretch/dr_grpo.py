"""Dr. GRPO aggregation with a fixed maximum completion length."""

from math import fsum

from rlvr.objectives import _is_finite_number


def aggregate_dr_grpo(per_token, mask, max_completion_length):
    """Sum active token losses and divide by batch size times the length budget."""
    if type(max_completion_length) is not int or max_completion_length < 1:
        raise ValueError("Giới hạn completion phải là số nguyên dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("Batch token loss và mask phải có cùng số completion.")
    active = []
    for losses, flags in zip(per_token, mask, strict=True):
        if (
            not isinstance(losses, list) or not isinstance(flags, list)
            or len(losses) != len(flags) or len(losses) > max_completion_length
            or not all(map(_is_finite_number, losses))
            or any(type(flag) is not int or flag not in (0, 1) for flag in flags)
        ):
            raise ValueError("Token loss hoặc mask không hợp lệ.")
        active.extend(loss for loss, flag in zip(losses, flags, strict=True) if flag)
    return fsum(active) / (len(per_token) * max_completion_length) if per_token else 0.0
