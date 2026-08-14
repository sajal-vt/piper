#!/usr/bin/env python3

import os
import time
import json
import torch
import torch.nn.functional as F
from torch import nn
import argparse
import torch.distributed as dist
from datetime import timedelta
from torch.distributed.pipelining import PipelineStage
from torch.distributed.pipelining import ScheduleGPipe, Schedule1F1B
from torch.distributed.device_mesh import init_device_mesh
from torch.utils.checkpoint import checkpoint
from torch.profiler import profile, ProfilerActivity, record_function
import gc
import sys
from count_true_parameters import count_true_model_parameters
from checkpointing import (
    CheckpointTopology,
    load_sharded_checkpoint,
    save_sharded_checkpoint,
)
from expert_migration import (
    build_contiguous_groups,
    max_to_mean_imbalance,
    plan_minimal_rebalance,
)
from expert_state_migration import (
    SwapInstruction,
    broadcast_instructions,
    migrate_expert_state,
)
from migration_scheduler import MigrationSchedulerState
from migratable_gate import MigratableTopKGate

# ---------------------------------------------------------------------------
# Argument parsing  (all original args preserved; pipeline args added)
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()

parser.add_argument('--local_rank', type=int, default=-1)
parser.add_argument('--batch_size', type=int, default=16)
parser.add_argument('--pp_size', type=int, default=2)
parser.add_argument('--ep_size', type=int, default=8)
parser.add_argument('--num_tokens', type=int, default=512)
parser.add_argument('--model_dim', type=int, default=4096)
parser.add_argument('--hidden_size', type=int, default=4096)
parser.add_argument('--num_global_experts', type=int, default=-1)
parser.add_argument('--num_local_experts', type=int, default=2)
parser.add_argument('--dtype', type=str, default='float16')
parser.add_argument('--fp32_gate', default=True, action='store_true')
parser.add_argument('--top', type=int, default=2)
parser.add_argument('--l_aux_wt', type=float, default=0.0)
parser.add_argument('--a2a_ffn_overlap_degree', type=int, default=1)
parser.add_argument('--allreduce_degree', type=int, default=1)
parser.add_argument('--num_steps', type=int, default=5)
parser.add_argument('--parallel_type', type=str, default='adaptive:1')
parser.add_argument('--checkpoint_path', '--checkpoint-path', type=str, default='')
parser.add_argument('--resume-from-checkpoint', type=str, default='')
parser.add_argument('--checkpoint-save-interval-steps', type=int, default=0)
parser.add_argument('--checkpoint-save-at-end', action='store_true')
parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
parser.add_argument('--use_2dh', default=False, action='store_true')
parser.add_argument('--eval', default=False, action='store_true')
parser.add_argument('--capacity_factor', type=float, default=1.0)
parser.add_argument('--megablocks_size', type=int, default=0)
parser.add_argument('--use_tensorcore', default=False, action='store_true')
parser.add_argument('--expert_type', type=str, default='ffn')
parser.add_argument('--num_layers', type=int, default=4,
                    help='Total number of FullMoELayers in SMOREModel')
parser.add_argument('--checkpoint_activation', default=False, action='store_true')

# Dynamic expert migration. Dry-run and live execution are mutually exclusive.
parser.add_argument('--migration-dry-run', action='store_true')
parser.add_argument('--expert-migration', action='store_true')
parser.add_argument('--migration-interval-steps', type=int, default=10)
parser.add_argument('--migration-warmup-steps', type=int, default=0)
parser.add_argument('--migration-imbalance-threshold', type=float, default=0.1)
parser.add_argument('--migration-max-iterations', type=int, default=100)
parser.add_argument('--migration-max-swaps', type=int, default=8)
parser.add_argument('--migration-hysteresis-ratio', type=float, default=0.8)
parser.add_argument('--migration-min-steps-between-events', type=int, default=10)

# Attention related
parser.add_argument('--num_attention_heads', type=int, default=16)
parser.add_argument('--attention_dropout', type=float, default=0.0)
parser.add_argument('--use_rotary_pos_emb', default=False, action='store_true')

# Pipeline parallelism
parser.add_argument('--num_pipeline_stages', type=int, default=2,
                    help='Number of 1F1B pipeline stages. Must divide world_size.')
parser.add_argument('--num_microbatches', type=int, default=4,
                    help='Micro-batches per step. Must be >= num_pipeline_stages '
                         'and divide batch_size.')

# Profiling
parser.add_argument('--profile_location', type=str,default="profile-1N")

args = parser.parse_args()

if args.migration_interval_steps <= 0:
    parser.error('--migration-interval-steps must be positive')
if args.migration_warmup_steps < 0:
    parser.error('--migration-warmup-steps must be non-negative')
if args.migration_imbalance_threshold < 0:
    parser.error('--migration-imbalance-threshold must be non-negative')
if args.migration_max_iterations < 0:
    parser.error('--migration-max-iterations must be non-negative')
if args.migration_max_swaps < 0:
    parser.error('--migration-max-swaps must be non-negative')
if not 0 <= args.migration_hysteresis_ratio <= 1:
    parser.error('--migration-hysteresis-ratio must be in [0, 1]')
if args.migration_min_steps_between_events < 0:
    parser.error('--migration-min-steps-between-events must be non-negative')
if args.migration_dry_run and args.expert_migration:
    parser.error('--migration-dry-run and --expert-migration are exclusive')
if args.checkpoint_save_interval_steps < 0:
    parser.error('--checkpoint-save-interval-steps must be non-negative')
if (
    (args.checkpoint_save_interval_steps or args.checkpoint_save_at_end)
    and not args.checkpoint_path
):
    parser.error('checkpoint saving requires --checkpoint-path')

migration_enabled = args.migration_dry_run or args.expert_migration

print(f"Running with these ARGUMENTS {args}", flush=True)
if args.use_tensorcore:
    torch.backends.cuda.matmul.allow_tf32 = True

# ---------------------------------------------------------------------------
# Distributed environment  (mirrors original SLURM-aware setup, but also
# calls init_process_group so the pipeline library can create sub-groups)
# ---------------------------------------------------------------------------
default_pg_timeout = timedelta(minutes=15)

import resource

def log_memory(step, rank):
    if rank == 0:
        cpu_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KB
        gpu_alloc = torch.cuda.memory_allocated() / 1024**3
        gpu_reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"[Rank {rank}] CPU RSS: {cpu_rss/1024**2:.2f} GB | "
            f"GPU alloc: {gpu_alloc:.2f} GB | reserved: {gpu_reserved:.2f} GB",
            flush=True)

def safe_exit(): 
    dist.destroy_process_group()
    sys.exit()


def setup_distributed_env():

    world_size = int(os.environ.get('SLURM_NPROCS',
                     os.environ.get('WORLD_SIZE', '1')))
    world_rank = int(os.environ.get('SLURM_PROCID',
                     os.environ.get('RANK', '0')))
    local_rank = int(os.environ.get('SLURM_LOCALID',
                     world_rank % 8))

    print(f"SD: world_size = {world_size}, world_rank = {world_rank}", flush=True)

    os.environ['WORLD_SIZE']  = str(world_size)
    os.environ['RANK']        = str(world_rank)
    os.environ['LOCAL_RANK']  = str(local_rank)
    os.environ.setdefault('MASTER_PORT', '29500')
    
    torch.cuda.set_device(0)

    backend = 'nccl' if args.device == 'cuda' else 'gloo'
    print(f"init_process_group: backend={backend} rank={world_rank}/{world_size}",
          flush=True)
    
    dist.init_process_group(
        backend=backend,
        timeout=default_pg_timeout,
        rank=world_rank,
        world_size=world_size,
    )
    


setup_distributed_env()
print(f"Rank - {dist.get_rank()} completed setup_disributed_env", flush=True)
dist.barrier()

# ---------------------------------------------------------------------------
# Tutel parallel environment
# ---------------------------------------------------------------------------
from tutel import system
from tutel import moe as tutel_moe
from tutel import net
from tutel.impls import communicate as tutel_communicate
from attentions import AttentionSDPA


def _init_tutel_overlap_for_subgroup(group, num_split, split_dim):
    """Initialize overlap streams from rank zero of the EP subgroup.

    The released Tutel implementation passes ``src=0`` to ``broadcast``.
    Modern PyTorch interprets that as global rank zero, which is not a member
    of EP groups on pipeline stages after stage zero.  ``group_src=0`` keeps
    the intended subgroup-rank semantics.
    """
    status = tutel_communicate.AllToAllStatus
    world_size = tutel_communicate.get_world_size(group)
    if world_size <= 1:
        return

    status.num_split = num_split
    status.split_dim = split_dim
    if not status.initialized:
        world_rank = tutel_communicate.get_world_rank(group)
        kernel = tutel_communicate.tutel_custom_kernel
        unique_id_size = kernel.get_nccl_unique_id_size()
        unique_id = torch.zeros([unique_id_size], dtype=torch.int8).cpu()
        if world_rank == 0:
            kernel.get_nccl_unique_id(unique_id)
        unique_id = unique_id.cuda()
        dist.broadcast(unique_id, group=group, group_src=0)
        kernel.init_nccl(unique_id.cpu(), world_size, world_rank,
                         status.max_num_split)
        status.initialized = True


tutel_communicate.AllToAllStatus.init = staticmethod(
    _init_tutel_overlap_for_subgroup
)

dist_rank       = dist.get_rank() #parallel_env.global_rank
dist_world_size = dist.get_world_size() #parallel_env.global_size

# ---------------------------------------------------------------------------
# Convenience aliases
# ---------------------------------------------------------------------------
batch_size             = args.batch_size
num_tokens             = args.num_tokens
model_dim              = args.model_dim
hidden_size            = args.hidden_size
num_local_experts      = args.num_local_experts
top_value              = args.top
a2a_ffn_overlap_degree = args.a2a_ffn_overlap_degree
device                 = torch.device(f"cuda:0")#parallel_env.local_device
num_layers             = args.num_layers
num_stages             = args.num_pipeline_stages
num_microbatches       = args.num_microbatches
micro_batch_size       = batch_size // num_microbatches

if num_local_experts < 1:
    num_local_experts = num_global_experts / ep_size
# ---------------------------------------------------------------------------
# Default dtype
# ---------------------------------------------------------------------------
_dtype_map = {
    'float32':  torch.float32,
    'float64':  torch.float64,
    'float16':  torch.float16,
    'bfloat16': torch.bfloat16,
}
if args.dtype not in _dtype_map:
    raise Exception(f'Unrecognized data type: {args.dtype}')
torch.set_default_dtype(_dtype_map[args.dtype])

# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------
assert num_layers >= num_stages, \
    f"num_layers ({num_layers}) must be >= num_pipeline_stages ({num_stages})"
assert num_microbatches >= num_stages, \
    f"num_microbatches ({num_microbatches}) must be >= num_pipeline_stages ({num_stages})"
assert batch_size % num_microbatches == 0, \
    f"batch_size ({batch_size}) must be divisible by num_microbatches ({num_microbatches})"
assert dist_world_size % num_stages == 0, \
    f"world_size ({dist_world_size}) must be divisible by num_pipeline_stages ({num_stages})"

# ---------------------------------------------------------------------------
# Layer definitions
# ---------------------------------------------------------------------------

class FullMoELayer(torch.nn.Module):
    """Attention + MoE block — the building block of SMOREModel."""

    def __init__(self, layer_seed: int, layer_id: int, group=None):
        super().__init__()
        self.layer_id = layer_id
        self.attn = AttentionSDPA(
            model_dim,
            args.num_attention_heads,
            attention_dropout=args.attention_dropout,
            use_rotary_pos_emb=args.use_rotary_pos_emb,
        )
        if migration_enabled:
            gate_type = {
                'type': 'custom',
                'module': MigratableTopKGate,
                'k': top_value,
                'fp32_gate': args.fp32_gate,
                'capacity_factor': args.capacity_factor,
            }
        else:
            gate_type = {
                'type': 'top',
                'k': top_value,
                'fp32_gate': args.fp32_gate,
                'capacity_factor': args.capacity_factor,
            }
        self.moe = tutel_moe.moe_layer(
            gate_type=gate_type,
            experts={
                'type': 'ffn',
                'count_per_node': num_local_experts,
                'hidden_size_per_expert': hidden_size,
                'activation_fn': lambda x: F.relu(x),
            },
            model_dim=model_dim,
            scan_expert_func=lambda name, param: setattr(param, 'skip_allreduce', True),
            seeds=(1, layer_seed, 1),
            a2a_ffn_overlap_degree=a2a_ffn_overlap_degree,
            parallel_type=args.parallel_type,
            use_2dh=args.use_2dh,
            group=group,
        )
        self.register_buffer(
            '_migration_routed_load',
            torch.zeros(self.moe.num_global_experts, dtype=torch.int64),
            persistent=False,
        )
        self.migration_scheduler = MigrationSchedulerState(
            threshold=args.migration_imbalance_threshold,
            hysteresis_ratio=args.migration_hysteresis_ratio,
            min_steps_between_events=(
                args.migration_min_steps_between_events
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if args.checkpoint_activation:
            attn_out, _ = checkpoint(self.attn, x, use_reentrant=False)
        else:
            attn_out, _ = self.attn(x)
        if args.checkpoint_activation:
            if args.megablocks_size > 0:
                result = checkpoint(
                    self.moe,
                    attn_out,
                    megablocks_size=args.megablocks_size,
                    use_reentrant=False,
                )
            else:
                result = checkpoint(self.moe, attn_out, use_reentrant=False)
        else:
            if args.megablocks_size > 0:
                result = self.moe(
                    attn_out, megablocks_size=args.megablocks_size
                )
            else:
                result = self.moe(attn_out)
        if migration_enabled:
            dispatch_count = self.moe.dispatch_count.detach().to(
                device=self._migration_routed_load.device,
                dtype=torch.int64,
            )
            self._migration_routed_load.add_(dispatch_count)
        return result

    def migration_load_snapshot(self):
        return self._migration_routed_load.clone()

    def reset_migration_load(self):
        self._migration_routed_load.zero_()

    def migration_gate(self):
        gate = self.moe.gates[0]
        if not isinstance(gate, MigratableTopKGate):
            raise TypeError('migration requires MigratableTopKGate')
        return gate

class OutputHead(nn.Module):
    """Pools token dimension and projects to num_classes for CrossEntropyLoss.

    num_classes defaults to model_dim (vocabulary-sized head).
    Adjust as needed for your downstream task.
    """

    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.proj = nn.Linear(in_features, num_classes, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]  →  mean-pool tokens  →  [B, D]  →  [B, num_classes]
        return self.proj(x.mean(dim=1))


# ---------------------------------------------------------------------------
# Pipeline stage assignment
# ---------------------------------------------------------------------------
# Ranks within the same pipeline form a contiguous block of num_stages ranks.
# E.g. world_size=8, num_stages=4:
#   pipeline 0 → ranks [0,1,2,3]  (stage_rank 0,1,2,3)
#   pipeline 1 → ranks [4,5,6,7]  (stage_rank 0,1,2,3)
#
# Layers are distributed as evenly as possible; earlier stages absorb the
# remainder when num_layers % num_stages != 0.
# ---------------------------------------------------------------------------

pp_size, ep_size = args.pp_size, args.ep_size

stage_rank   = dist_rank // ep_size
is_first     = (stage_rank == 0)
is_last      = (stage_rank == num_stages - 1)

layers_per_stage = num_layers // num_stages
extra            = num_layers % num_stages   # first `extra` stages get +1 layer

layer_start = sum(layers_per_stage + (1 if s < extra else 0) for s in range(stage_rank))
layer_count = layers_per_stage + (1 if stage_rank < extra else 0)
layer_end   = layer_start + layer_count

print(f"[Stage {stage_rank}] FullMoELayers [{layer_start}, {layer_end})  "
           f"is_first={is_first}  is_last={is_last}", flush=True)


# ---------------------------------------------------------------------------
# Pipeline stage module
# ---------------------------------------------------------------------------
vocab_size=65536
class PipelineStageModule(nn.Module):
    """Holds the subset of FullMoELayers (+ optional OutputHead) for one stage."""

    def __init__(self, layer_start: int, layer_end: int, is_first_stage: bool, is_last_stage: bool, ep_group=None):
        super().__init__()
        # layer_seed mirrors the original per-rank seed convention
        self.embedding = nn.Embedding(vocab_size, model_dim) if is_first_stage else None
        self.layers = nn.ModuleList([
            FullMoELayer(
                layer_seed=dist_rank + idx + 1,
                layer_id=idx,
                group=ep_group,
            )
            for idx in range(layer_start, layer_end)
        ])
        # OutputHead only on the last stage; enables CrossEntropyLoss on logits
        self.head = OutputHead(model_dim, model_dim) if is_last_stage else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.embedding is not None:
            x = self.embedding(x)
        for layer in self.layers:
            x = layer(x)
        if self.head is not None:
            x = self.head(x)   # [B, T, D] → [B, num_classes]
        return x

    def get_l_aux(self):
        """Sum auxiliary load-balancing losses across all local MoE layers."""
        total = None
        for layer in self.layers:
            l = getattr(layer.moe, 'l_aux', None)
            if l is not None:
                total = l if total is None else total + l
        return total


def rebalance_experts(stage_module, optimizer, ep_group, step):
    """Plan and optionally execute Algorithm 2 at a safe step boundary."""

    if step <= args.migration_warmup_steps:
        return
    if step % args.migration_interval_steps:
        return

    ep_rank = dist.get_rank(ep_group)
    for layer in stage_module.layers:
        routed_load = layer.migration_load_snapshot()
        dist.all_reduce(routed_load, op=dist.ReduceOp.SUM, group=ep_group)
        record = None
        instructions = None
        scheduler_control = None
        if ep_rank == 0:
            loads = [int(value) for value in routed_load.cpu().tolist()]
            gate = layer.migration_gate()
            placement = [
                int(value)
                for value in gate.physical_to_logical.cpu().tolist()
            ]
            groups = build_contiguous_groups(
                loads,
                experts_per_rank=layer.moe.num_local_experts,
                physical_to_logical=placement,
            )
            initial_group_loads = tuple(
                sum(expert.load for expert in group) for group in groups
            )
            imbalance = max_to_mean_imbalance(initial_group_loads)
            scheduler_decision = layer.migration_scheduler.evaluate(
                step=step,
                imbalance=imbalance,
            )
            plan = None
            if scheduler_decision.should_plan:
                plan = plan_minimal_rebalance(
                    groups,
                    max_iterations=args.migration_max_iterations,
                    max_swaps=args.migration_max_swaps,
                )
            selected_swaps = plan.swaps if plan else ()
            skip_reason = scheduler_decision.reason
            if scheduler_decision.should_plan and not selected_swaps:
                skip_reason = 'no_improving_swap'
            instructions = tuple(
                SwapInstruction(
                    first_rank=swap.high_rank,
                    first_slot=swap.high_slot,
                    first_logical_expert=swap.high_logical_expert_id,
                    second_rank=swap.low_rank,
                    second_slot=swap.low_slot,
                    second_logical_expert=swap.low_logical_expert_id,
                )
                for swap in selected_swaps
            )
            scheduler_control = torch.tensor(
                [
                    int(scheduler_decision.armed_after),
                    int(bool(selected_swaps)),
                ],
                dtype=torch.int64,
                device=layer._migration_routed_load.device,
            )
            record = {
                'step': step,
                'stage': stage_rank,
                'layer': layer.layer_id,
                'mode': 'live' if args.expert_migration else 'dry-run',
                'expert_loads': loads,
                'group_loads_before': list(initial_group_loads),
                'group_loads_after': list(
                    plan.final_group_loads if plan else initial_group_loads
                ),
                'imbalance': imbalance,
                'threshold': args.migration_imbalance_threshold,
                'low_watermark': layer.migration_scheduler.low_watermark,
                'skip_reason': skip_reason,
                'scheduler_armed_before': scheduler_decision.armed_before,
                'scheduler_armed_after': scheduler_decision.armed_after,
                'last_event_step_before': int(
                    layer.migration_scheduler.last_event_step.item()
                ),
                'swap_count': plan.swap_count if plan else 0,
                'swaps': [
                    {
                        'high_rank': swap.high_rank,
                        'high_slot': swap.high_slot,
                        'high_logical_expert': swap.high_logical_expert_id,
                        'low_rank': swap.low_rank,
                        'low_slot': swap.low_slot,
                        'low_logical_expert': swap.low_logical_expert_id,
                        'improvement': swap.improvement,
                    }
                    for swap in selected_swaps
                ],
            }

        instructions = broadcast_instructions(
            instructions,
            group=ep_group,
            device=layer._migration_routed_load.device,
        )
        if scheduler_control is None:
            scheduler_control = torch.zeros(
                2,
                dtype=torch.int64,
                device=layer._migration_routed_load.device,
            )
        dist.broadcast(scheduler_control, group=ep_group, group_src=0)
        armed_after = bool(scheduler_control[0].item())
        event_happened = bool(scheduler_control[1].item())
        bytes_transferred = 0
        migration_ms = 0.0
        if args.expert_migration and instructions:
            dist.barrier(ep_group)
            torch.cuda.synchronize()
            migration_start = time.monotonic()
            migration_result = migrate_expert_state(
                experts=layer.moe.experts,
                optimizer=optimizer,
                physical_to_logical=(
                    layer.migration_gate().physical_to_logical
                ),
                instructions=instructions,
                group=ep_group,
            )
            torch.cuda.synchronize()
            elapsed_ms = torch.tensor(
                [(time.monotonic() - migration_start) * 1000.0],
                dtype=torch.float64,
                device=layer._migration_routed_load.device,
            )
            dist.all_reduce(elapsed_ms, op=dist.ReduceOp.MAX, group=ep_group)
            bytes_transferred = migration_result.bytes_transferred
            migration_ms = float(elapsed_ms.item())
            if ep_rank == 0:
                record['physical_to_logical_after'] = [
                    int(value)
                    for value in (
                        layer.migration_gate().physical_to_logical.cpu().tolist()
                    )
                ]
        layer.migration_scheduler.apply_decision(
            step=step,
            armed_after=armed_after,
            event_happened=event_happened,
            bytes_transferred=bytes_transferred,
            migration_ms=migration_ms,
        )

        if ep_rank == 0:
            record['bytes_transferred'] = bytes_transferred
            record['migration_ms'] = migration_ms
            record['event_count'] = int(
                layer.migration_scheduler.event_count.item()
            )
            record['cumulative_bytes'] = int(
                layer.migration_scheduler.cumulative_bytes.item()
            )
            record['cumulative_ms'] = float(
                layer.migration_scheduler.cumulative_ms.item()
            )
            prefix = (
                'MIGRATION-EVENT '
                if args.expert_migration
                else 'MIGRATION-DRY-RUN '
            )
            print(
                prefix + json.dumps(record, sort_keys=True),
                flush=True,
            )
        layer.reset_migration_load()


# ---------------------------------------------------------------------------
# Pipeline process group
# ---------------------------------------------------------------------------

def create_groups(pp_size=1, ep_size=1):
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    stage_index = rank // ep_size
    num_stages = pp_size
    local_rank = os.environ["LOCAL_RANK"]
    device = torch.device(f'cuda:0')
    #print(f"Inspecting world. {rank}, {world_size}, {stage_index}")
    mesh_2d = init_device_mesh("cuda", (pp_size, ep_size), mesh_dim_names=("pp", "ep"))

    #print(f"SD: device_mesh -- {vars(mesh_2d)}")
    #print(f"Inspecting device mesh. {pp_size}, {ep_size}, {mesh_2d}")
    ep_group = mesh_2d.get_group(mesh_dim="ep")
    pp_group = mesh_2d.get_group(mesh_dim="pp")
    #print(f"SD: rank = {rank}, ep_group_ranks = {torch.distributed.get_process_group_ranks(ep_group)}")    
    #print(f"SD: rank = {rank}, pp_group_ranks = {torch.distributed.get_process_group_ranks(pp_group)}")    
    return ep_group, pp_group, stage_index

ep_group, pp_group, stage_index = create_groups(args.pp_size, args.ep_size)
pipeline_group = pp_group

try:
    stage_module = PipelineStageModule(
        layer_start=layer_start,
        layer_end=layer_end,
        is_first_stage=is_first,
        is_last_stage=is_last,
        ep_group=ep_group
    ).to(device)
    print("Created model", flush=True)
    log_memory(0, dist.get_rank())

except Exception as e:
    print(f"Model creation failed because {e}", flush=True)
    safe_exit()

true_total_params = count_true_model_parameters(
    stage_module,
    pp_group,
    ep_group,
) / 1E9

if dist_rank == 0:
    #print(f"Total Model Parameter count = {total_params} Billion")

    print(f"True Total Parameter count = {true_total_params} Billion")


# ---------------------------------------------------------------------------
# torch.distributed.pipelining  (PyTorch >= 2.2)
# ---------------------------------------------------------------------------
try:
    from torch.distributed.pipelining import PipelineStage, Schedule1F1B
    HAS_PIPE = True
except ImportError:
    HAS_PIPE = False
    print(
        "WARNING: torch.distributed.pipelining not available (needs PyTorch >= 2.2). "
        "Falling back to sequential micro-batch execution.",
        flush=True
    )

from torch.distributed.pipelining import Schedule1F1B
import torch.distributed as dist

class Schedule1F1BWithEPSync(Schedule1F1B):
    def __init__(self, *args, ep_group: dist.ProcessGroup, **kwargs):
        super().__init__(*args, **kwargs)
        self.ep_group = ep_group

    def _step_microbatches(self, arg_mbs=None, kwarg_mbs=None,
                            target_mbs=None, losses=None,
                            return_outputs=True, loss_kwargs=None):
        # Patch forward_one_chunk and backward_one_chunk on the stage
        # to inject barriers transparently, so the rest of the schedule
        # body doesn't need to change at all.
        original_fwd = self._stage.forward_one_chunk
        original_bwd = self._stage.backward_one_chunk

        def fwd_with_barrier(*args, **kwargs):
            out = original_fwd(*args, **kwargs)
            dist.barrier(self.ep_group)
            return out

        def bwd_with_barrier(*args, **kwargs):
            out = original_bwd(*args, **kwargs)
            dist.barrier(self.ep_group)
            return out

        self._stage.forward_one_chunk  = fwd_with_barrier
        self._stage.backward_one_chunk = bwd_with_barrier
        try:
            return super()._step_microbatches(
                arg_mbs=arg_mbs,
                kwarg_mbs=kwarg_mbs,
                target_mbs=target_mbs,
                losses=losses,
                return_outputs=return_outputs,
                loss_kwargs=loss_kwargs,
            )
        finally:
            # Always restore, even if an exception is raised
            self._stage.forward_one_chunk  = original_fwd
            self._stage.backward_one_chunk = original_bwd

# Loss function — CrossEntropyLoss applied at the last stage
criterion = nn.CrossEntropyLoss()

if HAS_PIPE:
    # Example input used by PipelineStage to trace inter-stage tensor shapes
    if is_first:
        _example_input = torch.zeros(
            micro_batch_size, num_tokens,
            dtype=torch.long, device=device,
        )
    else:
        _example_input = torch.zeros(
            micro_batch_size, args.num_tokens, model_dim,          # [1, 4096] int64
            dtype=torch.get_default_dtype(), device=device,
        ).requires_grad_(True)
    if is_last:
        _example_output = torch.zeros(
            micro_batch_size, model_dim,
            dtype=torch.get_default_dtype(), device=device,
        ).requires_grad_(True)
    else: 
        _example_output = torch.zeros(
            micro_batch_size, args.num_tokens, model_dim,
            dtype=torch.get_default_dtype(), device=device,
        ).requires_grad_(True)

    dist.barrier()
    
    try:
        pipe_stage = PipelineStage(
            stage_module,
            stage_rank,
            num_stages,
            device,
            input_args=_example_input,
            output_args=_example_output,
            group=pipeline_group,
        )
        print("Created pipe_stage", flush=True)
        #log_memory(0, dist.get_rank())
    
    except Exception as e:
        print(f"Stage creation failed because of {e}", flush=True)
        safe_exit()
    
    print(f"Rank - {dist_rank}, created stage", flush=True)
    
    # loss_fn is only invoked on the last stage; ignored by other stages.
    dist.barrier()
    print(f"Rank {dist_rank}: entering Schedule1F1B init", flush=True)
    schedule = Schedule1F1BWithEPSync(
        stage=pipe_stage,
        n_microbatches=num_microbatches,
        loss_fn=criterion,
        ep_group=ep_group,
    )
    print(f"Rank - {dist_rank}, created schedule", flush=True)
    schedule.ep_group = ep_group
    dist.barrier()
# ---------------------------------------------------------------------------
# Optimizer  (only this stage's local parameters)
# ---------------------------------------------------------------------------
optimizer = torch.optim.SGD(stage_module.parameters(), lr=1e-4)

# ---------------------------------------------------------------------------
# Parameters that need an explicit all-reduce (shared / gate params)
# ---------------------------------------------------------------------------
if args.allreduce_degree == -1:
    params_for_all_reduce = []
else:
    params_for_all_reduce = [
        p for p in stage_module.parameters()
        if not hasattr(p, 'skip_allreduce') and p.requires_grad
    ]

# ---------------------------------------------------------------------------
# Synthetic data  (replace with a real DataLoader in production)
# ---------------------------------------------------------------------------

torch.manual_seed(0)
'''
x = torch.randn(
    batch_size, num_tokens, model_dim,
    dtype=torch.get_default_dtype(), device=device,
).detach()
# Integer labels in [0, model_dim) matching OutputHead's num_classes
y = torch.randint(0, model_dim, (batch_size,), device=device)
'''

x, y = None, None
if is_first:
    x = torch.randint(0, vocab_size, (batch_size, num_tokens), device="cpu").pin_memory()
if is_last:
    y = torch.randint(0, model_dim, (batch_size,), device="cpu").pin_memory()

checkpoint_topology = CheckpointTopology(
    world_size=dist_world_size,
    pipeline_parallel_size=pp_size,
    expert_parallel_size=ep_size,
    num_layers=num_layers,
    model_dim=model_dim,
    hidden_size=hidden_size,
    num_local_experts=num_local_experts,
    dtype=args.dtype,
    migration_enabled=migration_enabled,
    global_rank=dist_rank,
    stage_rank=stage_rank,
    layer_start=layer_start,
    layer_end=layer_end,
)


def validate_restored_migration_state():
    if not migration_enabled:
        return
    for layer in stage_module.layers:
        gate = layer.migration_gate()
        gate.validate_placement()
        scheduler = layer.migration_scheduler
        state = torch.cat(
            (
                gate.physical_to_logical,
                torch.stack(
                    (
                        scheduler.armed.to(torch.int64),
                        scheduler.last_event_step,
                        scheduler.event_count,
                        scheduler.cumulative_bytes,
                    )
                ),
            )
        )
        gathered = [torch.empty_like(state) for _ in range(ep_size)]
        dist.all_gather(gathered, state, group=ep_group)
        if any(not torch.equal(state, peer) for peer in gathered):
            raise RuntimeError(
                f'restored migration state differs in layer {layer.layer_id}'
            )


start_step = 0
if args.resume_from_checkpoint:
    start_step, restored_checkpoint = load_sharded_checkpoint(
        args.resume_from_checkpoint,
        model=stage_module,
        optimizer=optimizer,
        topology=checkpoint_topology,
        device=device,
    )
    validate_restored_migration_state()
    if dist_rank == 0:
        print(
            'CHECKPOINT-RESUME '
            + json.dumps(
                {
                    'path': str(restored_checkpoint),
                    'step': start_step,
                },
                sort_keys=True,
            ),
            flush=True,
        )

'''
print(f"SD: shapes of x and y = {x.shape}, {y.shape}", flush=True)
print(f"SD: dtypes of x and y = {x.dtype}, {y.dtype}", flush=True)
# Pre-split into micro-batches along the batch dimension
x_mbs = x.chunk(num_microbatches, dim=0)   # tuple of [micro_bs, T, D]
y_mbs = y.chunk(num_microbatches, dim=0)   # tuple of [micro_bs]
'''

#print(f"Shapes of x_mbs: {len(x_mbs)}, {x_mbs[0].shape}, {x_mbs[1].shape}, {x_mbs[2].shape}")
# ---------------------------------------------------------------------------
# Benchmark header
# ---------------------------------------------------------------------------
tuples = (dist_world_size, num_stages, args.dtype, model_dim, hidden_size,
          batch_size, num_local_experts, top_value,
          a2a_ffn_overlap_degree, args.parallel_type, device)
print(
    '[Benchmark] world_size=%s, pipeline_stages=%s, dtype=%s, '
    'model_dim=%s, hidden_size=%s, batch_size=%s, '
    'num_local_experts=%s, topK=%s, a2a_ffn_overlap_degree=%s, '
    'parallel_type=`%s`, device=`%s`' % tuples,
    flush=True
)

# ---------------------------------------------------------------------------
# Training loop
#
# 1F1B pipeline schedule — step contract per stage role:
#
#   FIRST stage  — owns the input data; injects micro-batches into the pipeline:
#       schedule.step(arg=x_mbs)
#
#   MIDDLE stages — receive activations from the upstream stage and relay
#                   results downstream; no extra arguments:
#       schedule.step()
#
#   LAST stage   — receives activations, applies loss_fn against targets, and
#                  accumulates per-micro-batch losses in `losses`:
#       schedule.step(target=y_mbs, losses=losses)
#
# `losses` is populated in-place by Schedule1F1B on the last stage only.
# ---------------------------------------------------------------------------
average_time = 0.0
average_steps = 0
num_steps    = args.num_steps
dist.barrier()
#safe_exit()
for local_step in range(num_steps):
    i = start_step + local_step
    t_start = time.time() #system.record_time()
    print(f"Inside the loop for the {i}th iteration", flush=True)
    losses = []   # filled in-place by the last stage; empty on all other stages

    if not args.eval:
        # ------------------------------------------------------------------
        # Training: forward + 1F1B backward
        # ------------------------------------------------------------------
        optimizer.zero_grad()
        rank = dist.get_rank()
        losses = []
        if HAS_PIPE:
            print(f"Rank={rank}, First = {is_first}, Last = {is_last}", flush=True)
            if is_first and is_last:
                # Single-stage qualification: the same rank owns both input
                # and target sides of the pipeline schedule.
                x_gpu = x.to("cuda")
                y_gpu = y.to("cuda")
                schedule.step(
                    x_gpu,
                    target=y_gpu.long(),
                    losses=losses,
                )
                del x_gpu, y_gpu
                print(f"Rank={rank} completed single-stage pass", flush=True)
            elif is_first:
                # First stage: provide input micro-batches to the pipeline
                x_gpu = x.to("cuda")
                schedule.step(x_gpu)
                del x_gpu
                print(f"Rank={rank} completed stage-0 pass", flush=True)
            elif is_last:
                # Last stage: provide targets; Schedule1F1B applies criterion
                # and populates `losses` with per-micro-batch loss scalars
                print(f"Rank={rank} attempting last-stage pass", flush=True)
                y_gpu = y.to("cuda")
                schedule.step(target=y_gpu.long(), losses=losses)  
                #print(f"Rank={rank}, dtypes of logits and y = {logits.dtype}, {y.dtype}")
                #print(f"Rank={rank}, shapes of logits and y = {logits.shape}, {y.shape}")
                #losses_exp = criterion(logits, y.long())
                del y_gpu
                print(f"Rank={rank} completed last-stage pass", flush=True)# with losses = {losses}, exp_losses = {losses_exp}")
            else:
                # Middle stages: just run the schedule — receive, compute, send
                schedule.step()
                print(f"Rank={rank} completed stage {stage_rank} ", flush=True)
            log_memory(i, rank)

        else:
            # Sequential fallback (no pipelining library available)
            for mb_x, mb_y in zip(x_mbs, y_mbs):
                out  = stage_module(mb_x)
                loss = criterion(out, mb_y)
                if args.l_aux_wt:
                    l_aux = stage_module.get_l_aux()
                    if l_aux is not None:
                        loss = loss + args.l_aux_wt * l_aux
                loss.backward()
                losses.append(loss.detach())

        print("Completed step", flush=True) 
        # All-reduce gradients for shared (non-expert / gate) parameters
        if migration_enabled and dist_world_size > 1:
            for p in params_for_all_reduce:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=ep_group)
                    p.grad.div_(args.ep_size)
        optimizer.step()
        if args.expert_migration:
            # Live migration occurs post-step, when gradients are no longer
            # part of the state transaction.
            optimizer.zero_grad(set_to_none=True)
        if migration_enabled:
            rebalance_experts(stage_module, optimizer, ep_group, i + 1)

    else:
        # ------------------------------------------------------------------
        # Eval: forward only, no gradient
        # ------------------------------------------------------------------
        with torch.no_grad():
            if HAS_PIPE:
                rank = dist.get_rank() 
                if is_first:
                    schedule.step(arg=x)
                    print(f"Rank = {rank}, recovered from step", flush=True)
                elif is_last:
                    schedule.step(target=y, losses=losses)
                    print(f"Rank = {rank}, recovered from step", flush=True)
                else:
                    schedule.step()
                    print(f"Rank = {rank}, recovered from step", flush=True)
            else:
                for mb_x, mb_y in zip(x_mbs, y_mbs):
                    out  = stage_module(mb_x)
                    loss = criterion(out, mb_y)
                    losses.append(loss.detach())
   
    
    print("Freeing up memory", flush=True)
    torch.cuda.empty_cache()        # free GPU cache
    gc.collect()         # force Python GC
    dist.barrier()
    t_stop = time.time() #system.record_time()
    mean_loss = (sum(float(l.detach()) for l in losses) / len(losses)
             if (is_last and losses) else float('nan'))
    # Rank zero belongs to the first pipeline stage and therefore has no local
    # loss.  Emit the loss from the first rank of the final stage as a separate
    # record. Avoid adding a global NCCL collective outside the pipeline
    # schedule, since that is unsafe relative to Tutel's subgroup streams.
    if rank == (pp_size - 1) * ep_size:
        print('LOSS-%s [stage %d]: loss = %.5f' %
              (i, stage_rank, mean_loss), flush=True)
    
    mm_coef = 1 if args.eval else 3
    tflops_ffn = (batch_size * num_tokens * model_dim * hidden_size
                  * 4 * mm_coef * top_value * layer_count * 1e-12)

    tflops_attn = ((8 * batch_size * num_tokens * model_dim * model_dim
                    + 4 * batch_size * num_tokens * num_tokens * model_dim)
                   * mm_coef * layer_count * 1e-12)
    tflops = (tflops_ffn + tflops_attn) / (t_stop - t_start) 
    
    rank = dist.get_rank()
    if rank == 0:
        print(
            'STEP-%s [BS-%d, EP-%d, PP-%d] [stage %d]: loss = %.5f, step_time = %.6f sec, perf = %.2f tflops.'
            % (i, batch_size, ep_size, pp_size, stage_rank, mean_loss, t_stop - t_start, tflops),
            flush=True
        )

    if local_step + 10 >= num_steps:
        average_time += t_stop - t_start
        average_steps += 1
    completed_step = i + 1
    save_for_interval = (
        args.checkpoint_save_interval_steps > 0
        and completed_step % args.checkpoint_save_interval_steps == 0
    )
    save_for_end = args.checkpoint_save_at_end and local_step + 1 == num_steps
    if save_for_interval or save_for_end:
        checkpoint_start = time.monotonic()
        saved_checkpoint = save_sharded_checkpoint(
            args.checkpoint_path,
            step=completed_step,
            model=stage_module,
            optimizer=optimizer,
            topology=checkpoint_topology,
        )
        if dist_rank == 0:
            print(
                'CHECKPOINT-SAVE '
                + json.dumps(
                    {
                        'path': str(saved_checkpoint),
                        'step': completed_step,
                        'save_ms': (
                            time.monotonic() - checkpoint_start
                        ) * 1000.0,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    #break

print("Got out of the loop", flush=True)
average_time /= average_steps
print(f'\n[Summary] Average synchronized step_time = {average_time:.6f} sec.', flush=True)
dist.destroy_process_group()
