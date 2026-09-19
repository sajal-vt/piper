import os
from pathlib import Path
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from piper.primus_uneven import (
    PrimusUnevenMoE,
    TutelPrimusUnevenMoE,
    build_expert_permutation,
)


def reference_grouped_gemm(a, b, group_lens):
    outputs = []
    offset = 0
    for expert, rows in enumerate(group_lens.tolist()):
        outputs.append(a[offset : offset + rows] @ b[expert])
        offset += rows
    return torch.cat(outputs, dim=0)


def _distributed_reference_worker(rank, world_size, init_path, overlap_degree=1):
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_path}",
        rank=rank,
        world_size=world_size,
    )
    try:
        model_class = (
            TutelPrimusUnevenMoE if overlap_degree > 1 else PrimusUnevenMoE
        )
        model = model_class(
            model_dim=4,
            hidden_size=7,
            num_local_experts=2,
            top_k=2,
            group=dist.group.WORLD,
            gate_seed=31,
            expert_seed=100 + rank,
            overlap_degree=overlap_degree,
            grouped_gemm=reference_grouped_gemm,
        )
        generator = torch.Generator().manual_seed(200 + rank)
        inputs = torch.randn(6, 4, generator=generator, requires_grad=True)
        actual = model(inputs)

        all_w1 = [torch.empty_like(model.w1) for _ in range(world_size)]
        all_w2 = [torch.empty_like(model.w2) for _ in range(world_size)]
        dist.all_gather(all_w1, model.w1.detach())
        dist.all_gather(all_w2, model.w2.detach())

        probabilities = F.softmax(
            F.linear(inputs.detach().float(), model.gate.weight.detach().float()),
            dim=-1,
        )
        weights, experts = torch.topk(probabilities, k=2, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        expected = torch.zeros_like(inputs)
        for token in range(inputs.shape[0]):
            for choice in range(2):
                expert = int(experts[token, choice])
                destination = expert // 2
                local_expert = expert % 2
                hidden = F.relu(
                    inputs[token].detach() @ all_w1[destination][local_expert]
                )
                expert_output = hidden @ all_w2[destination][local_expert]
                expected[token] += weights[token, choice] * expert_output

        torch.testing.assert_close(actual.detach(), expected, rtol=1e-5, atol=1e-6)
        actual.square().mean().backward()
        assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
        assert model.w1.grad is not None and torch.isfinite(model.w1.grad).all()
        assert model.w2.grad is not None and torch.isfinite(model.w2.grad).all()
    finally:
        dist.destroy_process_group()


class PrimusUnevenTests(unittest.TestCase):
    def test_fp32_gate_parameter_ignores_fp16_default_dtype(self):
        original_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float16)
            moe = PrimusUnevenMoE(
                model_dim=4,
                hidden_size=7,
                num_local_experts=3,
                top_k=2,
                grouped_gemm=reference_grouped_gemm,
            )
        finally:
            torch.set_default_dtype(original_dtype)

        self.assertEqual(moe.gate.weight.dtype, torch.float32)
        self.assertEqual(moe.w1.dtype, torch.float16)
        self.assertEqual(moe.w2.dtype, torch.float16)

    def test_source_major_permutation_and_inverse(self):
        counts = torch.tensor([[2, 1, 0], [1, 0, 2]])
        order, inverse, group_lens = build_expert_permutation(counts)
        self.assertEqual(order.tolist(), [0, 1, 3, 2, 4, 5])
        self.assertEqual(group_lens.tolist(), [3, 1, 2])
        source_major = torch.arange(6)
        expert_major = source_major.index_select(0, order)
        restored = expert_major.index_select(0, inverse)
        torch.testing.assert_close(restored, source_major)

    def test_single_rank_forward_and_backward_are_dropless(self):
        moe = PrimusUnevenMoE(
            model_dim=4,
            hidden_size=7,
            num_local_experts=3,
            top_k=2,
            gate_seed=11,
            expert_seed=12,
            grouped_gemm=reference_grouped_gemm,
        )
        inputs = torch.randn(2, 5, 4, requires_grad=True)
        output = moe(inputs)
        self.assertEqual(output.shape, inputs.shape)
        self.assertEqual(int(moe.dispatch_count.sum()), 2 * 5 * 2)
        output.square().mean().backward()
        self.assertIsNotNone(inputs.grad)
        self.assertIsNotNone(moe.gate.weight.grad)
        self.assertIsNotNone(moe.w1.grad)
        self.assertIsNotNone(moe.w2.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all())

    def test_positive_capacity_factor_truncates_overflow_routes(self):
        moe = PrimusUnevenMoE(
            model_dim=4,
            hidden_size=7,
            num_local_experts=4,
            top_k=2,
            capacity_factor=1.0,
            grouped_gemm=reference_grouped_gemm,
        )
        with torch.no_grad():
            moe.gate.weight.zero_()
        inputs = torch.randn(8, 4)
        output = moe(inputs)
        self.assertEqual(output.shape, inputs.shape)
        self.assertEqual(int(moe.dispatch_count.sum()), 16)
        # ceil(8 / 4) * top_k = 4 slots for each selected expert.
        self.assertEqual(int(moe.admitted_dispatch_count.sum()), 8)

    def test_tutel_router_uses_first_choice_gshard_loss(self):
        moe = TutelPrimusUnevenMoE(
            model_dim=4,
            hidden_size=7,
            num_local_experts=3,
            top_k=2,
            grouped_gemm=reference_grouped_gemm,
        )
        inputs = torch.randn(9, 4)
        output = moe(inputs)

        probabilities = F.softmax(
            F.linear(inputs.float(), moe.gate.weight.float()), dim=-1
        )
        top_experts = torch.topk(probabilities, k=2, dim=-1).indices
        top1_density = F.one_hot(top_experts[:, 0], num_classes=3).float().mean(0)
        expected_aux = 3 * torch.sum(probabilities.mean(0) * top1_density)

        self.assertEqual(moe.routing_policy, "tutel")
        self.assertEqual(output.shape, inputs.shape)
        torch.testing.assert_close(moe.l_aux, expected_aux)

    def test_tutel_router_is_packed_when_capacity_is_underfilled(self):
        recorded_group_lens = []

        def recording_grouped_gemm(a, b, group_lens):
            recorded_group_lens.append(group_lens.clone())
            return reference_grouped_gemm(a, b, group_lens)

        moe = TutelPrimusUnevenMoE(
            model_dim=4,
            hidden_size=7,
            num_local_experts=4,
            top_k=2,
            capacity_factor=1.25,
            grouped_gemm=recording_grouped_gemm,
        )
        with torch.no_grad():
            moe.gate.weight.zero_()
        inputs = torch.randn(8, 4)
        moe(inputs)

        self.assertEqual(len(recorded_group_lens), 2)
        admitted = int(moe.admitted_dispatch_count.sum())
        self.assertEqual(int(recorded_group_lens[0].sum()), admitted)
        self.assertEqual(int(recorded_group_lens[1].sum()), admitted)
        # A padded Tutel tensor would execute capacity rows for every expert.
        padded_rows = 4 * (2 * int(1.25 * 2))
        self.assertLess(admitted, padded_rows)

    def test_packed_overlap_matches_od1_output_and_gradients(self):
        baseline = TutelPrimusUnevenMoE(
            model_dim=4,
            hidden_size=7,
            num_local_experts=4,
            top_k=2,
            capacity_factor=1.25,
            overlap_degree=1,
            grouped_gemm=reference_grouped_gemm,
        )
        overlapped = TutelPrimusUnevenMoE(
            model_dim=4,
            hidden_size=7,
            num_local_experts=4,
            top_k=2,
            capacity_factor=1.25,
            overlap_degree=2,
            grouped_gemm=reference_grouped_gemm,
        )
        overlapped.load_state_dict(baseline.state_dict())
        baseline_input = torch.randn(3, 5, 4, requires_grad=True)
        overlap_input = baseline_input.detach().clone().requires_grad_(True)

        baseline_output = baseline(baseline_input)
        overlap_output = overlapped(overlap_input)
        torch.testing.assert_close(overlap_output, baseline_output)

        baseline_output.square().mean().backward()
        overlap_output.square().mean().backward()
        torch.testing.assert_close(overlap_input.grad, baseline_input.grad)
        torch.testing.assert_close(overlapped.gate.weight.grad, baseline.gate.weight.grad)
        torch.testing.assert_close(overlapped.w1.grad, baseline.w1.grad)
        torch.testing.assert_close(overlapped.w2.grad, baseline.w2.grad)

    def test_two_rank_dispatch_matches_central_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            init_path = str(Path(tmp) / "gloo-init")
            mp.spawn(
                _distributed_reference_worker,
                args=(2, init_path),
                nprocs=2,
                join=True,
            )
    def test_two_rank_overlapped_dispatch_matches_central_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            init_path = str(Path(tmp) / "gloo-overlap-init")
            mp.spawn(
                _distributed_reference_worker,
                args=(2, init_path, 2),
                nprocs=2,
                join=True,
            )
