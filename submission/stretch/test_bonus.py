import pytest

from rlvr.objectives import aggregate_loss
from submission.stretch.dr_grpo import aggregate_dr_grpo
from submission.stretch.json_verifier import verify_json_quantity


@pytest.mark.parametrize(("text", "answer", "score"), [
    ('{"net_quantity": 1}', 1, 1.0),
    ('{"net_quantity": -12}', -12, 1.0),
    ('{"net_quantity": 9, "net_quantity": 1}', 1, 0.0),
    (r'{"net_quantity": 9, "net_\u0071uantity": 1}', 1, 0.0),
    ('{"net_quantity": true}', 1, 0.0),
    ('{"net_quantity": 2}', 1, 0.0),
    ('{"net_quantity": 1.0}', 1, 0.0),
    ('{"net_quantity": 1, "extra": 2}', 1, 0.0),
    ('{"net_quantity": "1"}', 1, 0.0),
    ('[{"net_quantity": 1}]', 1, 0.0),
])
def test_json_contract(text, answer, score):
    assert verify_json_quantity(text, answer) == score


def test_dr_grpo_uses_fixed_denominator():
    losses = [[-1, 99], [1, 1, 1]]
    mask = [[1, 0], [1, 1, 1]]
    assert aggregate_loss(losses, mask, "grpo") == 0.0
    assert aggregate_loss(losses, mask, "dapo") == 0.5
    assert aggregate_dr_grpo(losses, mask, max_completion_length=4) == 0.25
    assert aggregate_dr_grpo(losses, mask, max_completion_length=8) == 0.125


def test_dr_grpo_all_masked():
    assert aggregate_dr_grpo([[99], []], [[0], []], max_completion_length=4) == 0.0
