from types import SimpleNamespace

import torch

from piper.tutel_grouped_expert import TutelPrimusGroupedExperts


def reference_grouped_gemm(
    a, b, group_lens, group_offs, *, trans_b, num_cu, schedule
):
    del num_cu, schedule
    outputs = []
    for expert, rows in enumerate(group_lens.tolist()):
        start = int(group_offs[expert])
        end = start + rows
        weight = b[expert].transpose(0, 1) if trans_b else b[expert]
        outputs.append(a[start:end] @ weight)
    return torch.cat(outputs, dim=0)


def test_grouped_expert_matches_batched_reference_and_gradients():
    torch.manual_seed(7)
    module = TutelPrimusGroupedExperts(
        model_dim=8,
        hidden_size_per_expert=12,
        num_experts_per_device=3,
        sharded_count=1,
        activation_fn=torch.nn.functional.gelu,
        grouped_gemm=reference_grouped_gemm,
    )
    ctx = SimpleNamespace(
        megablocks_size=0,
        sharded_count=1,
        adaptive_degree=1,
    )
    x = torch.randn(3, 5, 8, requires_grad=True)
    expected_x = x.detach().clone().requires_grad_(True)

    actual = module(x, ctx)
    expected = torch.matmul(
        expected_x, module.batched_fc1_w.transpose(1, 2)
    )
    expected = expected + module.batched_fc1_bias.unsqueeze(1)
    expected = torch.nn.functional.gelu(expected)
    expected = torch.matmul(expected, module.batched_fc2_w)
    expected = expected + module.batched_fc2_bias.unsqueeze(1)

    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    actual_grads = (
        x.grad.clone(),
        module.batched_fc1_w.grad.clone(),
        module.batched_fc2_w.grad.clone(),
    )
    module.zero_grad(set_to_none=True)
    expected.square().sum().backward()
    expected_grads = (
        expected_x.grad,
        module.batched_fc1_w.grad,
        module.batched_fc2_w.grad,
    )
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)


def test_group_metadata_is_cached_per_row_count():
    module = TutelPrimusGroupedExperts(
        model_dim=4,
        hidden_size_per_expert=6,
        num_experts_per_device=2,
        sharded_count=1,
        grouped_gemm=reference_grouped_gemm,
    )
    first = module._metadata(torch.empty(2, 3, 4))
    second = module._metadata(torch.empty(2, 3, 4))
    third = module._metadata(torch.empty(2, 5, 4))
    assert first[0] is second[0]
    assert first[1] is second[1]
    assert first[0] is not third[0]
