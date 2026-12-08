"""Verify an inventory answer with a strict JSON object contract."""

import json


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Khóa JSON trùng: {key}")
        result[key] = value
    return result


def verify_json_quantity(text: str, expected: int) -> float:
    """Award one point for exactly one integer net_quantity field matching expected."""
    if not isinstance(text, str) or type(expected) is not int:
        return 0.0
    try:
        value = json.loads(text, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return 0.0
    if not isinstance(value, dict) or value.keys() != {"net_quantity"}:
        return 0.0
    quantity = value["net_quantity"]
    return float(type(quantity) is int and quantity == expected)
