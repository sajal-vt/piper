#!/usr/bin/env python3

import os
import inspect
import json
import math
import time
import torch
import torch.nn.functional as F
from torch import nn
import argparse
import torch.distributed as dist
from torch.profiler import profile, ProfilerActivity
from datetime import timedelta
from torch.distributed.pipelining import PipelineStage
from torch.distributed.pipelining import ScheduleGPipe, Schedule1F1B
from torch.distributed.device_mesh import init_device_mesh
from torch.utils.checkpoint import checkpoint
if __package__:
    from .piper_data import MegatronTokenStream
    from .piper_optim import scheduled_learning_rate
    from .telemetry import RankTelemetry, tensor_inventory
    from .piper_blocks import AttentionMoEBlock, GPTPreNormMoEBlock
    from .primus_uneven import PrimusUnevenMoE, TutelPrimusUnevenMoE
    from .tutel_grouped_expert import TutelPrimusGroupedExperts
else:
    # Preserve direct execution with ``python piper/piper_train.py``.
    from piper_data import MegatronTokenStream
    from piper_optim import scheduled_learning_rate
    from telemetry import RankTelemetry, tensor_inventory
    from piper_blocks import AttentionMoEBlock, GPTPreNormMoEBlock
    from primus_uneven import PrimusUnevenMoE, TutelPrimusUnevenMoE
    from tutel_grouped_expert import TutelPrimusGroupedExperts
import gc
import sys
if __package__:
    from .count_true_parameters import count_true_model_parameters
else:
    from count_true_parameters import count_true_model_parameters

# ---------------------------------------------------------------------------
# Argument parsing  (all original args preserved; pipeline args added)
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()

parser.add_argument('--local_rank', type=int, default=-1)
parser.add_argument('--batch_size', type=int, default=16)
parser.add_argument('--pp_size', type=int, default=2)
parser.add_argument('--ep_size', type=int, default=8)
parser.add_argument('--dp_size', type=int, default=1)
parser.add_argument('--num_tokens', type=int, default=512)
parser.add_argument('--model_dim', type=int, default=4096)
parser.add_argument('--hidden_size', type=int, default=4096)
parser.add_argument('--num_global_experts', type=int, default=-1)
parser.add_argument('--num_local_experts', type=int, default=2)
parser.add_argument('--num_shared_experts', type=int, default=0)
parser.add_argument('--dtype', type=str, default='float16')
parser.add_argument('--fp32_gate', default=True, action='store_true')
parser.add_argument('--top', type=int, default=2)
parser.add_argument('--l_aux_wt', type=float, default=0.0)
parser.add_argument('--optimizer', choices=('sgd', 'adamw'), default='sgd')
parser.add_argument('--learning_rate', type=float, default=1e-4)
parser.add_argument('--adamw_eps', type=float, default=1e-4)
parser.add_argument('--adamw_beta1', type=float, default=0.9)
parser.add_argument('--adamw_beta2', type=float, default=0.95)
parser.add_argument('--weight_decay', type=float, default=0.01)
parser.add_argument('--lr_warmup_steps', type=int, default=0)
parser.add_argument('--lr_decay_style', choices=('constant', 'cosine'),
                    default='constant')
parser.add_argument('--min_learning_rate', type=float, default=None)
parser.add_argument('--grad_clip', type=float, default=0.0)
parser.add_argument('--sync_shared_gradients', type=int, choices=(0, 1),
                    default=1)
parser.add_argument('--loss_log_interval', type=int, default=1)
parser.add_argument('--a2a_ffn_overlap_degree', type=int, default=1)
parser.add_argument('--allreduce_degree', type=int, default=1)
parser.add_argument('--num_steps', type=int, default=5)
parser.add_argument('--parallel_type', type=str, default='adaptive:1')
parser.add_argument('--checkpoint_path', type=str, default='')
parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
parser.add_argument('--use_2dh', default=False, action='store_true')
parser.add_argument('--eval', default=False, action='store_true')
parser.add_argument('--capacity_factor', type=float, default=1.0)
parser.add_argument('--router_bias_update_rate', type=float, default=0.0)
parser.add_argument('--megablocks_size', type=int, default=0)
parser.add_argument('--moe_backend', choices=('tutel', 'primus_uneven'),
                    default='tutel')
parser.add_argument('--primus_schedule', choices=('static', 'work_steal'),
                    default='static')
parser.add_argument('--tutel_expert_kernel',
                    choices=('torch', 'primus_grouped', 'primus_uneven'),
                    default='torch')
parser.add_argument('--tutel_grouped_gemm_num_cu', type=int, default=0)
parser.add_argument('--use_tensorcore', default=False, action='store_true')
parser.add_argument('--expert_type', type=str, default='ffn')
parser.add_argument('--num_layers', type=int, default=4,
                    help='Total number of FullMoELayers in SMOREModel')
parser.add_argument('--checkpoint_activation', default=False, action='store_true')
parser.add_argument('--data_mode', choices=('synthetic', 'mmap'), default='synthetic')
parser.add_argument('--data_path', type=str, default='')
parser.add_argument('--data_seed', type=int, default=0)
parser.add_argument('--data_objective',
                    choices=('next-token-after-window', 'causal-token'),
                    default='next-token-after-window')
parser.add_argument('--vocab_size', type=int, default=65536)

# Attention related
parser.add_argument('--num_attention_heads', type=int, default=16)
parser.add_argument('--attention_dropout', type=float, default=0.0)
parser.add_argument('--hidden_dropout', type=float, default=0.0)
parser.add_argument('--layernorm_epsilon', type=float, default=1.0e-5)
parser.add_argument('--gpt_block', default=False, action='store_true')
parser.add_argument('--use_rotary_pos_emb', default=False, action='store_true')

# Pipeline parallelism
parser.add_argument('--num_pipeline_stages', type=int, default=2,
                    help='Number of 1F1B pipeline stages. Must divide world_size.')
parser.add_argument('--num_microbatches', type=int, default=4,
                    help='Micro-batches per step. Must be >= num_pipeline_stages '
                         'and divide batch_size.')
parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                    help='Number of base pipeline waves fused into one optimizer step.')

# Profiling
parser.add_argument('--profile_location', type=str,default="profile-1N")

args = parser.parse_args()

print(f"Running with these ARGUMENTS {args}", flush=True)
if args.use_tensorcore:
    torch.backends.cuda.matmul.allow_tf32 = True

# ---------------------------------------------------------------------------
# Distributed environment  (mirrors original SLURM-aware setup, but also
# calls init_process_group so the pipeline library can create sub-groups)
# ---------------------------------------------------------------------------
default_pg_timeout = timedelta(
    minutes=int(os.environ.get('PIPER_PG_TIMEOUT_MINUTES', '15'))
)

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
    
    device_index = local_rank if os.environ.get(
        'PIPER_EXPOSE_ALL_GPUS', '0'
    ) == '1' else 0
    torch.cuda.set_device(device_index)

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
if __package__:
    from . import attentions as piper_attentions
    from .piper_rotary import apply_rotary_pos_emb
else:
    import attentions as piper_attentions
    from piper_rotary import apply_rotary_pos_emb

if os.environ.get('PIPER_TUTEL_COLLECTIVE_DEBUG', '0') == '1':
    _tutel_simple_all_to_all = tutel_communicate.simple_all_to_all
    _tutel_a2a_sequence = 0

    def _debug_tutel_simple_all_to_all(input, group=None, background=False):
        global _tutel_a2a_sequence
        sequence = _tutel_a2a_sequence
        _tutel_a2a_sequence += 1
        group_ranks = dist.get_process_group_ranks(
            group if group is not None else dist.group.WORLD
        )
        print(
            'TUTEL-A2A-ENTER rank=%d seq=%d group=%s shape=%s background=%d'
            % (dist.get_rank(), sequence, group_ranks, tuple(input.shape),
               int(background)),
            flush=True,
        )
        output = _tutel_simple_all_to_all(
            input, group=group, background=background
        )
        print(
            'TUTEL-A2A-RETURN rank=%d seq=%d'
            % (dist.get_rank(), sequence),
            flush=True,
        )
        return output

    tutel_communicate.simple_all_to_all = _debug_tutel_simple_all_to_all

# Tutel's asynchronous PrimAllToAll path constructs RestoreBackward without
# forwarding the process group.  Its backward collective consequently falls
# back to WORLD, which deadlocks when pipeline and expert parallelism are both
# greater than one.  Apply the workaround automatically to that topology until
# the installed Tutel is patched.  The environment variable accepts auto, 1,
# or 0 so a diagnostic run can explicitly override the default.
_tutel_restore_group_setting = os.environ.get(
    'PIPER_TUTEL_FIX_RESTORE_GROUP', 'auto'
).lower()
if _tutel_restore_group_setting not in ('auto', '0', '1'):
    raise ValueError(
        'PIPER_TUTEL_FIX_RESTORE_GROUP must be auto, 0, or 1'
    )
_tutel_restore_group_fix = (
    _tutel_restore_group_setting == '1'
    or (
        _tutel_restore_group_setting == 'auto'
        and args.moe_backend == 'tutel'
        and args.pp_size > 1
        and args.ep_size > 1
    )
)
_tutel_group_patch = (
    _tutel_restore_group_fix
    or (args.moe_backend == 'tutel' and args.use_2dh)
)
_piper_tutel_2dh_groups = {}

if _tutel_group_patch:
    _tutel_prim_a2a_transform = tutel_communicate.PrimAllToAll.transform

    class _PiperRestoreBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, input, output, group=None):
            ctx.group = group
            return input

        @staticmethod
        def backward(ctx, grad_output):
            grad_output = tutel_communicate.simple_all_to_all(
                grad_output, group=ctx.group
            )
            return None, grad_output, None

    tutel_communicate.RestoreBackward = _PiperRestoreBackward

    class _PiperPrimAllToAll2D(torch.autograd.Function):
        """Tutel 2DH constrained to the MoE layer's expert group.

        Released Tutel drops ``group`` in its 2DH path and constructs the
        hierarchy from WORLD.  That mixes pipeline stages in Piper.  The
        hierarchy registry below is created collectively before model
        construction so this autograd function can use the correct EP-local
        and EP-cross-node groups without creating process groups lazily.
        """

        @staticmethod
        def forward(ctx, input, input_dim, output_dim, group):
            ctx.input_dim = input_dim
            ctx.output_dim = output_dim
            ctx.group = group
            group_ranks = tuple(dist.get_process_group_ranks(group))
            hierarchy = _piper_tutel_2dh_groups.get(group_ranks)
            if hierarchy is None:
                # An EP group contained in one node has no inter-node tier;
                # the mathematically equivalent hierarchy is one ordinary A2A.
                return _tutel_prim_a2a_transform(
                    input, input_dim, output_dim, group=group,
                    background=False, use_2dh=False
                )

            local_group, cross_group = hierarchy
            output = _tutel_prim_a2a_transform(
                input, input_dim, output_dim, group=cross_group,
                background=False, use_2dh=False
            )
            output = _tutel_prim_a2a_transform(
                output, input_dim, output_dim, group=local_group,
                background=False, use_2dh=False
            )
            local_width = dist.get_world_size(local_group)
            cross_width = dist.get_world_size(cross_group)
            shape = (
                list(output.shape[:input_dim])
                + [local_width, cross_width, -1]
                + list(output.shape[input_dim + 1:])
            )
            return (
                output.view(shape)
                .swapaxes(input_dim, input_dim + 1)
                .contiguous()
                .view(output.shape)
            )

        @staticmethod
        def backward(ctx, grad_output):
            grad_input = _PiperPrimAllToAll2D.apply(
                grad_output, ctx.output_dim, ctx.input_dim, ctx.group
            )
            return grad_input, None, None, None

    def _piper_prim_a2a_transform(input, input_dim, output_dim, group=None,
                                  background=False, use_2dh=False):
        if use_2dh:
            if background:
                raise AssertionError(
                    'Background mode for AllToAll 2DH is not implemented.'
                )
            return _PiperPrimAllToAll2D.apply(
                input, input_dim, output_dim, group
            )

        # Only replace Tutel's affected asynchronous path. Delegate ordinary
        # synchronous behavior to the installed implementation.
        if not background:
            return _tutel_prim_a2a_transform(
                input, input_dim, output_dim, group=group,
                background=False, use_2dh=False
            )

        world_size = dist.get_world_size(group)
        if input_dim == output_dim or world_size == 1:
            return lambda *unused: input

        if input_dim == 0:
            reshaped_input = input.view(
                list(input.shape[:output_dim])
                + [world_size, -1]
                + list(input.shape[output_dim + 1:])
            )
            reshaped_input = reshaped_input.permute(
                [output_dim]
                + list(range(output_dim))
                + list(range(output_dim + 1, reshaped_input.dim()))
            )
            output, wait = tutel_communicate.simple_all_to_all(
                reshaped_input, group=group, background=True
            )

            def finish_input_dim_zero():
                wait()
                local_input = _PiperRestoreBackward.apply(
                    output, reshaped_input, group
                )
                return local_input.view([-1] + list(local_input.shape[2:]))

            return finish_input_dim_zero

        if output_dim == 0:
            reshaped_input = input
            output, wait = tutel_communicate.simple_all_to_all(
                reshaped_input, group=group, background=True
            )

            def finish_output_dim_zero():
                wait()
                local_input = _PiperRestoreBackward.apply(
                    output, reshaped_input, group
                )
                local_input = local_input.view(
                    [world_size, -1] + list(local_input.shape[1:])
                )
                local_input = local_input.permute(
                    list(range(1, input_dim + 1))
                    + [0]
                    + list(range(input_dim + 1, local_input.dim()))
                )
                return local_input.contiguous().view(
                    list(local_input.shape[:input_dim])
                    + [-1]
                    + list(local_input.shape[input_dim + 2:])
                )

            return finish_output_dim_zero

        raise RuntimeError(
            'Unhandled async Tutel all-to-all axis transformation'
        )

    tutel_communicate.PrimAllToAll.transform = staticmethod(
        _piper_prim_a2a_transform
    )
    # communicate.py caches this class method in a module-level alias, which
    # is what moe_layer.py calls through its ``C`` module reference.
    tutel_communicate.all_to_all = _piper_prim_a2a_transform
    if dist.get_rank() == 0:
        print('Applied local Tutel EP-group collective fixes', flush=True)


def _init_piper_tutel_2dh_groups(pp_size, ep_size, local_size):
    """Create deterministic, EP-scoped 2DH process groups on every rank."""
    if not (args.moe_backend == 'tutel' and args.use_2dh):
        return
    if local_size < 1:
        raise ValueError('LOCAL_SIZE must be positive for Tutel 2DH')

    world_rank = dist.get_rank()
    active_hierarchies = 0
    for stage in range(pp_size):
        ep_ranks = tuple(range(stage * ep_size, (stage + 1) * ep_size))
        node_buckets = []
        for rank in ep_ranks:
            if not node_buckets or rank // local_size != node_buckets[-1][0] // local_size:
                node_buckets.append([])
            node_buckets[-1].append(rank)

        widths = {len(bucket) for bucket in node_buckets}
        if len(node_buckets) == 1 or len(widths) != 1:
            # A single-node EP group degenerates to regular A2A. A ragged
            # physical layout cannot form Tutel's rectangular 2D hierarchy.
            _piper_tutel_2dh_groups[ep_ranks] = None
            continue

        local_groups = []
        for bucket in node_buckets:
            local_groups.append(dist.new_group(
                ranks=bucket, timeout=default_pg_timeout
            ))
        cross_groups = []
        for column in range(len(node_buckets[0])):
            ranks = [bucket[column] for bucket in node_buckets]
            cross_groups.append(dist.new_group(
                ranks=ranks, timeout=default_pg_timeout
            ))

        if world_rank in ep_ranks:
            bucket_index = next(
                index for index, bucket in enumerate(node_buckets)
                if world_rank in bucket
            )
            column_index = node_buckets[bucket_index].index(world_rank)
            _piper_tutel_2dh_groups[ep_ranks] = (
                local_groups[bucket_index], cross_groups[column_index]
            )
        active_hierarchies += 1

    if world_rank == 0:
        if active_hierarchies:
            print(
                'Initialized EP-scoped Tutel 2DH: '
                f'{active_hierarchies} hierarchy/hierarchies, '
                f'LOCAL_SIZE={local_size}',
                flush=True,
            )
        else:
            print(
                'Tutel 2DH requested, but each EP group is node-local; '
                'using the equivalent single-tier EP all-to-all',
                flush=True,
            )

# The borrowed Piper helper duplicates already full-width RoPE tables, making
# their final dimension twice the attention head width. Patch the module-level
# function used by AttentionSDPA while retaining the rest of its implementation.
piper_attentions.apply_rotary_pos_emb = apply_rotary_pos_emb
AttentionSDPA = piper_attentions.AttentionSDPA


def _init_tutel_overlap_for_subgroup(group, num_split, split_dim):
    """Initialize Tutel's overlap streams using the EP subgroup's rank zero.

    Tutel's released overlap implementation passes ``src=0`` to
    ``dist.broadcast``.  Current PyTorch interprets that as global rank zero,
    which is not a member of EP groups belonging to pipeline stages 1..N.
    ``group_src=0`` preserves Tutel's intended subgroup-rank-zero semantics.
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
        kernel.init_nccl(unique_id.cpu(), world_size, world_rank, status.max_num_split)
        status.initialized = True


tutel_communicate.AllToAllStatus.init = staticmethod(_init_tutel_overlap_for_subgroup)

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
device                 = torch.device(
    f"cuda:{torch.cuda.current_device()}"
)  # parallel_env.local_device
num_layers             = args.num_layers
num_stages             = args.num_pipeline_stages
num_microbatches       = args.num_microbatches
micro_batch_size       = batch_size // num_microbatches
gradient_accumulation_steps = args.gradient_accumulation_steps
if num_microbatches % gradient_accumulation_steps != 0:
    raise ValueError(
        'num_microbatches (%d) must be divisible by '
        'gradient_accumulation_steps (%d)'
        % (num_microbatches, gradient_accumulation_steps)
    )
schedule_num_microbatches = (
    num_microbatches // gradient_accumulation_steps
)
accumulation_batch_size = batch_size // gradient_accumulation_steps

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
assert schedule_num_microbatches >= num_stages, \
    (f"microbatches per accumulation ({schedule_num_microbatches}) must be "
     f">= num_pipeline_stages ({num_stages})")
assert batch_size % num_microbatches == 0, \
    f"batch_size ({batch_size}) must be divisible by num_microbatches ({num_microbatches})"
assert args.dp_size >= 1, f"dp_size ({args.dp_size}) must be positive"
assert dist_world_size == args.dp_size * args.pp_size * args.ep_size, \
    (f"world_size ({dist_world_size}) must equal DP*PP*EP "
     f"({args.dp_size}*{args.pp_size}*{args.ep_size})")
if args.moe_backend == 'primus_uneven':
    if a2a_ffn_overlap_degree != 1:
        raise ValueError(
            'primus_uneven currently requires --a2a_ffn_overlap_degree=1'
        )
    if args.megablocks_size != 0:
        raise ValueError('primus_uneven does not use Tutel megablocks')
    if dist_rank == 0 and args.use_2dh:
        print('primus_uneven: --use_2dh applies only to Tutel and is ignored',
              flush=True)
if args.tutel_expert_kernel in ('primus_grouped', 'primus_uneven'):
    if args.moe_backend != 'tutel':
        raise ValueError(
            '--tutel_expert_kernel=%s requires Tutel' % args.tutel_expert_kernel
        )
    if args.megablocks_size != 0:
        raise ValueError(
            'Tutel %s is incompatible with megablocks'
            % args.tutel_expert_kernel
        )
    if args.tutel_grouped_gemm_num_cu < 0:
        raise ValueError('--tutel_grouped_gemm_num_cu must be non-negative')
    if args.tutel_expert_kernel == 'primus_uneven':
        if dist_rank == 0 and args.use_2dh:
            print(
                'Tutel primus_uneven: --use_2dh applies only to native Tutel '
                'dispatch and is ignored',
                flush=True,
            )
    if args.primus_schedule == 'work_steal' and args.tutel_grouped_gemm_num_cu:
        raise ValueError(
            'Primus work_steal requires --tutel_grouped_gemm_num_cu=0'
        )
    if args.primus_schedule == 'work_steal' and a2a_ffn_overlap_degree > 1:
        raise ValueError(
            'Primus work_steal is not stream-safe with Tutel overlap degree > 1'
        )
if args.loss_log_interval < 1:
    raise ValueError('--loss_log_interval must be positive')
if args.gradient_accumulation_steps < 1:
    raise ValueError('--gradient_accumulation_steps must be positive')
if args.num_shared_experts < 0:
    raise ValueError('--num_shared_experts must be non-negative')
if args.router_bias_update_rate < 0.0:
    raise ValueError('--router_bias_update_rate must be non-negative')
if (
    args.router_bias_update_rate > 0.0
    and args.moe_backend != 'primus_uneven'
    and args.tutel_expert_kernel != 'primus_uneven'
):
    raise ValueError(
        '--router_bias_update_rate requires a primus_uneven router'
    )
if not 0 <= args.lr_warmup_steps <= args.num_steps:
    raise ValueError('--lr_warmup_steps must be within [0, num_steps]')
if args.min_learning_rate is None:
    args.min_learning_rate = args.learning_rate
if not 0.0 <= args.min_learning_rate <= args.learning_rate:
    raise ValueError('--min_learning_rate must be within [0, learning_rate]')
if args.grad_clip < 0.0:
    raise ValueError('--grad_clip must be non-negative')
if not 0.0 <= args.adamw_beta1 < 1.0 or not 0.0 <= args.adamw_beta2 < 1.0:
    raise ValueError('AdamW beta values must be within [0, 1)')

# ---------------------------------------------------------------------------
# Layer definitions  (FullMoELayer unchanged from original SMOREModel)
# ---------------------------------------------------------------------------

class SharedExpertFFN(torch.nn.Module):
    """Replicated always-on FFN added alongside the routed expert mixture."""

    def __init__(self, seed: int):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.w1 = nn.Linear(model_dim, hidden_size, bias=False)
            self.w2 = nn.Linear(hidden_size, model_dim, bias=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        activation = F.gelu if args.gpt_block else F.relu
        return self.w2(activation(self.w1(value)))


class FullMoELayer(torch.nn.Module):
    """Attention + MoE block — the building block of SMOREModel."""

    def __init__(self, layer_seed: int, gate_seed: int, group=None):
        super().__init__()
        attention = AttentionSDPA(
            model_dim,
            args.num_attention_heads,
            attention_dropout=args.attention_dropout,
            use_rotary_pos_emb=args.use_rotary_pos_emb,
            max_position_embeddings=num_tokens,
        )
        if args.moe_backend == 'primus_uneven':
            moe = PrimusUnevenMoE(
                model_dim=model_dim,
                hidden_size=hidden_size,
                num_local_experts=num_local_experts,
                top_k=top_value,
                group=group,
                fp32_gate=args.fp32_gate,
                gate_seed=gate_seed,
                expert_seed=layer_seed,
                schedule=args.primus_schedule,
                activation='gelu' if args.gpt_block else 'relu',
                capacity_factor=args.capacity_factor,
                router_bias_update_rate=args.router_bias_update_rate,
                overlap_degree=a2a_ffn_overlap_degree,
                overlap_first_chunk_fraction=float(os.environ.get(
                    'PIPER_OVERLAP_FIRST_CHUNK_FRACTION', '0.5'
                )),
                coalesce_overlap_backward=os.environ.get(
                    'PIPER_COALESCE_OVERLAP_BACKWARD', '0'
                ) == '1',
                coalesce_overlap_communication=os.environ.get(
                    'PIPER_COALESCE_OVERLAP_COMMUNICATION', '0'
                ) == '1',
                overlap_partition_experts=os.environ.get(
                    'PIPER_OVERLAP_PARTITION_EXPERTS', '0'
                ) == '1',
                fuse_overlap_merge=os.environ.get(
                    'PIPER_FUSE_OVERLAP_MERGE', '0'
                ) == '1',
                grouped_gemm_num_cu=args.tutel_grouped_gemm_num_cu,
            )
        elif args.tutel_expert_kernel == 'primus_uneven':
            moe = TutelPrimusUnevenMoE(
                model_dim=model_dim,
                hidden_size=hidden_size,
                num_local_experts=num_local_experts,
                top_k=top_value,
                group=group,
                fp32_gate=args.fp32_gate,
                # Native Tutel receives seeds=(1, layer_seed, 1), so all
                # layers use gate seed 1 while experts retain layer_seed.
                gate_seed=1,
                expert_seed=layer_seed,
                schedule=args.primus_schedule,
                activation='gelu' if args.gpt_block else 'relu',
                capacity_factor=args.capacity_factor,
                router_bias_update_rate=args.router_bias_update_rate,
                overlap_degree=a2a_ffn_overlap_degree,
                overlap_first_chunk_fraction=float(os.environ.get(
                    'PIPER_OVERLAP_FIRST_CHUNK_FRACTION', '0.5'
                )),
                coalesce_overlap_backward=os.environ.get(
                    'PIPER_COALESCE_OVERLAP_BACKWARD', '0'
                ) == '1',
                coalesce_overlap_communication=os.environ.get(
                    'PIPER_COALESCE_OVERLAP_COMMUNICATION', '0'
                ) == '1',
                overlap_partition_experts=os.environ.get(
                    'PIPER_OVERLAP_PARTITION_EXPERTS', '0'
                ) == '1',
                fuse_overlap_merge=os.environ.get(
                    'PIPER_FUSE_OVERLAP_MERGE', '0'
                ) == '1',
                grouped_gemm_num_cu=args.tutel_grouped_gemm_num_cu,
            )
        else:
            if args.tutel_expert_kernel == 'primus_grouped':
                experts = {
                    'type': 'custom',
                    'module': TutelPrimusGroupedExperts,
                    'count_per_node': num_local_experts,
                    'hidden_size_per_expert': hidden_size,
                    'activation_fn': F.gelu if args.gpt_block else F.relu,
                    'primus_schedule': args.primus_schedule,
                    'primus_num_cu': args.tutel_grouped_gemm_num_cu,
                }
            else:
                experts = {
                    'type': 'ffn',
                    'count_per_node': num_local_experts,
                    'hidden_size_per_expert': hidden_size,
                    'activation_fn': F.gelu if args.gpt_block else F.relu,
                }
            moe = tutel_moe.moe_layer(
                gate_type={
                    'type': 'top',
                    'k': top_value,
                    'fp32_gate': args.fp32_gate,
                    'capacity_factor': args.capacity_factor,
                },
                experts=experts,
                model_dim=model_dim,
                scan_expert_func=lambda name, param: setattr(param, 'skip_allreduce', True),
                seeds=(1, layer_seed, 1),
                a2a_ffn_overlap_degree=a2a_ffn_overlap_degree,
                parallel_type=args.parallel_type,
                use_2dh=args.use_2dh,
                group=group,
            )
        moe_forward = (
            (lambda value: moe(value, megablocks_size=args.megablocks_size))
            if args.megablocks_size > 0 else None
        )
        shared_experts = [
            SharedExpertFFN(seed=1_000_000 + gate_seed * 100 + shared_index)
            for shared_index in range(args.num_shared_experts)
        ]
        if args.gpt_block:
            self.block = GPTPreNormMoEBlock(
                attention,
                moe,
                model_dim,
                layernorm_epsilon=args.layernorm_epsilon,
                hidden_dropout=args.hidden_dropout,
                checkpoint_activation=args.checkpoint_activation,
                moe_forward=moe_forward,
                shared_experts=shared_experts,
            )
        else:
            self.block = AttentionMoEBlock(
                attention,
                moe,
                checkpoint_activation=args.checkpoint_activation,
                moe_forward=moe_forward,
                shared_experts=shared_experts,
            )

    @property
    def moe(self):
        return self.block.moe

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class OutputHead(nn.Module):
    """Project either pooled sequences or every token to vocabulary logits."""

    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.proj = nn.Linear(in_features, num_classes, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if args.data_mode == 'mmap' and args.data_objective == 'causal-token':
            return self.proj(x)  # [B, T, D] -> [B, T, V]
        return self.proj(x.mean(dim=1))  # [B, T, D] -> [B, V]


class AttachLoadBalancingLoss(torch.autograd.Function):
    """Pass activations unchanged while adding an exact local aux gradient.

    Pipeline stages other than the last do not execute the schedule's loss
    function.  Returning a constant gradient for the scalar auxiliary-loss
    input makes every stage optimize ``lm_loss + weight * l_aux`` without
    changing the activation value or pipeline tensor shape.
    """

    @staticmethod
    def forward(ctx, activations, l_aux, weight):
        ctx.weight = weight
        ctx.aux_dtype = l_aux.dtype
        return activations

    @staticmethod
    def backward(ctx, grad_activations):
        return (
            grad_activations,
            grad_activations.new_tensor(ctx.weight, dtype=ctx.aux_dtype),
            None,
        )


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

replica_width = pp_size * ep_size
dp_size = args.dp_size
dp_rank = dist_rank // replica_width
replica_rank = dist_rank % replica_width
stage_rank   = replica_rank // ep_size
is_first     = (stage_rank == 0)
is_last      = (stage_rank == num_stages - 1)

layers_per_stage = num_layers // num_stages
extra            = num_layers % num_stages   # first `extra` stages get +1 layer

layer_start = sum(layers_per_stage + (1 if s < extra else 0) for s in range(stage_rank))
layer_count = layers_per_stage + (1 if stage_rank < extra else 0)
layer_end   = layer_start + layer_count

print(f"[DP {dp_rank}, stage {stage_rank}] FullMoELayers "
      f"[{layer_start}, {layer_end}) is_first={is_first} "
      f"is_last={is_last}", flush=True)


# ---------------------------------------------------------------------------
# Pipeline stage module
# ---------------------------------------------------------------------------
vocab_size = args.vocab_size
output_classes = vocab_size if args.data_mode == 'mmap' else model_dim
class PipelineStageModule(nn.Module):
    """Holds the subset of FullMoELayers (+ optional OutputHead) for one stage."""

    def __init__(self, layer_start: int, layer_end: int, is_first_stage: bool, is_last_stage: bool, ep_group=None):
        super().__init__()
        # Use the rank within a model replica so corresponding DP shards have
        # identical expert initialization before the explicit DP broadcast.
        self.embedding = nn.Embedding(vocab_size, model_dim) if is_first_stage else None
        self.layers = nn.ModuleList([
            FullMoELayer(
                layer_seed=replica_rank + idx + 1,
                gate_seed=idx + 1,
                group=ep_group,
            )
            for idx in range(layer_start, layer_end)
        ])
        # OutputHead only on the last stage; enables CrossEntropyLoss on logits
        self.head = OutputHead(model_dim, output_classes) if is_last_stage else None
        self.final_layernorm = (
            nn.LayerNorm(model_dim, eps=args.layernorm_epsilon)
            if is_last_stage and args.gpt_block else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.embedding is not None:
            x = self.embedding(x)
        for layer in self.layers:
            x = layer(x)
        if self.training and not args.eval and args.l_aux_wt:
            l_aux = self.get_l_aux()
            if l_aux is not None:
                x = AttachLoadBalancingLoss.apply(
                x,
                l_aux,
                args.l_aux_wt / num_microbatches,
                )
        if self.final_layernorm is not None:
            x = self.final_layernorm(x)
        if self.head is not None:
            x = self.head(x)
        return x

    def get_l_aux(self):
        """Sum auxiliary load-balancing losses across all local MoE layers."""
        total = None
        for layer in self.layers:
            l = getattr(layer.moe, 'l_aux', None)
            if l is not None:
                total = l if total is None else total + l
        return total

    @torch.no_grad()
    def update_router_expert_bias(self, ep_group):
        """Update every local layer's selection bias from global EP loads."""
        moes = [
            layer.moe for layer in self.layers
            if getattr(layer.moe, 'expert_bias', None) is not None
        ]
        if not moes:
            return None
        tokens_per_expert = torch.stack([
            moe.local_tokens_per_expert for moe in moes
        ])
        if dist.is_initialized() and dist.get_world_size(ep_group) > 1:
            dist.all_reduce(tokens_per_expert, group=ep_group)
        for moe, counts in zip(moes, tokens_per_expert):
            moe.update_expert_bias(counts)
        return tokens_per_expert


# ---------------------------------------------------------------------------
# Pipeline process group
# ---------------------------------------------------------------------------

def create_groups(dp_size=1, pp_size=1, ep_size=1):
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    expected_world_size = dp_size * pp_size * ep_size
    if world_size != expected_world_size:
        raise ValueError(
            f'world_size={world_size} must equal DP*PP*EP='
            f'{dp_size}*{pp_size}*{ep_size}={expected_world_size}'
        )
    replica_width = pp_size * ep_size
    dp_index = rank // replica_width
    stage_index = (rank % replica_width) // ep_size
    mesh_3d = init_device_mesh(
        "cuda", (dp_size, pp_size, ep_size),
        mesh_dim_names=("dp", "pp", "ep"),
    )

    dp_group = mesh_3d.get_group(mesh_dim="dp")
    ep_group = mesh_3d.get_group(mesh_dim="ep")
    pp_group = mesh_3d.get_group(mesh_dim="pp")
    # DeviceMesh creates its subgroups with PyTorch's default NCCL timeout
    # (10 minutes), independently of the timeout passed to the world group.
    # Cold Triton compilation can legitimately exceed that on large models.
    from torch.distributed.distributed_c10d import _set_pg_timeout
    _set_pg_timeout(default_pg_timeout, ep_group)
    _set_pg_timeout(default_pg_timeout, pp_group)
    _set_pg_timeout(default_pg_timeout, dp_group)
    return dp_group, ep_group, pp_group, dp_index, stage_index

dp_group, ep_group, pp_group, dp_index, stage_index = create_groups(
    args.dp_size, args.pp_size, args.ep_size
)
pipeline_group = pp_group
_init_piper_tutel_2dh_groups(
    args.pp_size,
    args.ep_size,
    int(os.environ.get('LOCAL_SIZE', '1')),
)

resource_telemetry = None
resource_telemetry_dir = os.environ.get('PIPER_RESOURCE_TELEMETRY_DIR')
if resource_telemetry_dir:
    resource_telemetry = RankTelemetry(
        resource_telemetry_dir,
        rank=dist_rank,
        local_rank=int(os.environ.get('SLURM_LOCALID', dist_rank % 8)),
        stage=stage_rank,
        ep_rank=dist.get_rank(ep_group),
    )
    resource_telemetry.memory_snapshot('groups_initialized')

try:
    stage_module = PipelineStageModule(
        layer_start=layer_start,
        layer_end=layer_end,
        is_first_stage=is_first,
        is_last_stage=is_last,
        ep_group=ep_group
    ).to(device)
    if args.tutel_expert_kernel == 'primus_uneven':
        effective_overlap_degrees = {
            layer.moe.overlap_degree for layer in stage_module.layers
        }
        effective_first_chunk_fractions = {
            layer.moe.overlap_first_chunk_fraction
            for layer in stage_module.layers
        }
        effective_coalesced_backwards = {
            layer.moe.coalesce_overlap_backward
            for layer in stage_module.layers
        }
        effective_coalesced_communications = {
            layer.moe.coalesce_overlap_communication
            for layer in stage_module.layers
        }
        effective_fused_overlap_merges = {
            layer.moe.fuse_overlap_merge for layer in stage_module.layers
        }
        effective_expert_partitions = {
            layer.moe.overlap_partition_experts
            for layer in stage_module.layers
        }
        if effective_overlap_degrees != {a2a_ffn_overlap_degree}:
            raise RuntimeError(
                'Tutel Primus uneven overlap mismatch: requested=%d, '
                'effective=%s'
                % (a2a_ffn_overlap_degree, sorted(effective_overlap_degrees))
            )
        requested_coalesced_backward = os.environ.get(
            'PIPER_COALESCE_OVERLAP_BACKWARD', '0'
        ) == '1'
        if effective_coalesced_backwards != {requested_coalesced_backward}:
            raise RuntimeError(
                'Tutel Primus uneven coalesced-backward mismatch: '
                'requested=%s, effective=%s'
                % (
                    requested_coalesced_backward,
                    sorted(effective_coalesced_backwards),
                )
            )
        requested_coalesced_communication = os.environ.get(
            'PIPER_COALESCE_OVERLAP_COMMUNICATION', '0'
        ) == '1'
        if effective_coalesced_communications != {
            requested_coalesced_communication
        }:
            raise RuntimeError(
                'Tutel Primus uneven coalesced-communication mismatch: '
                'requested=%s, effective=%s'
                % (
                    requested_coalesced_communication,
                    sorted(effective_coalesced_communications),
                )
            )
        requested_fused_overlap_merge = os.environ.get(
            'PIPER_FUSE_OVERLAP_MERGE', '0'
        ) == '1'
        if effective_fused_overlap_merges != {requested_fused_overlap_merge}:
            raise RuntimeError(
                'Tutel Primus uneven fused-merge mismatch: '
                'requested=%s, effective=%s'
                % (
                    requested_fused_overlap_merge,
                    sorted(effective_fused_overlap_merges),
                )
            )
        requested_expert_partition = os.environ.get(
            'PIPER_OVERLAP_PARTITION_EXPERTS', '0'
        ) == '1'
        if effective_expert_partitions != {requested_expert_partition}:
            raise RuntimeError(
                'Tutel Primus uneven expert-partition mismatch: '
                'requested=%s, effective=%s'
                % (
                    requested_expert_partition,
                    sorted(effective_expert_partitions),
                )
            )
        if dist_rank == 0:
            print(
                'TUTEL-PRIMUS-UNEVEN-OVERLAP requested=%d effective=%d '
                'first_chunk_fraction=%s coalesced_backward=%s '
                'coalesced_communication=%s expert_partition=%s '
                'fused_merge=%s'
                % (
                    a2a_ffn_overlap_degree,
                    next(iter(effective_overlap_degrees)),
                    sorted(effective_first_chunk_fractions),
                    next(iter(effective_coalesced_backwards)),
                    next(iter(effective_coalesced_communications)),
                    next(iter(effective_expert_partitions)),
                    next(iter(effective_fused_overlap_merges)),
                ),
                flush=True,
            )
    # Every DP replica must start from identical parameters. Broadcast from
    # replica zero within each matching [pipeline stage, expert lane] group.
    if dp_size > 1:
        for parameter in stage_module.parameters():
            dist.broadcast(parameter.data, group=dp_group, group_src=0)
    print("Created model", flush=True)
    log_memory(0, dist.get_rank())
    if resource_telemetry is not None:
        resource_telemetry.emit(
            'tensor_inventory', label='model_materialized',
            inventory=tensor_inventory(stage_module),
        )
        resource_telemetry.memory_snapshot('model_materialized')

except Exception as e:
    print(f"Model creation failed because {e}", flush=True)
    safe_exit()

true_total_params = count_true_model_parameters(
    stage_module,
    pp_group,
    ep_group,
    dp_group,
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
    def __init__(self, *args, ep_group: dist.ProcessGroup,
                 enable_ep_sync: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.ep_group = ep_group
        self.enable_ep_sync = enable_ep_sync

    def _step_microbatches(self, arg_mbs=None, kwarg_mbs=None,
                            target_mbs=None, losses=None,
                            return_outputs=True, loss_kwargs=None):
        # Patch forward_one_chunk and backward_one_chunk on the stage
        # to inject barriers transparently, so the rest of the schedule
        # body doesn't need to change at all.
        original_fwd = self._stage.forward_one_chunk
        original_bwd = self._stage.backward_one_chunk
        trace_schedule_memory = (
            resource_telemetry is not None
            and os.environ.get('PIPER_SCHEDULE_MEMORY_TRACE', '0') == '1'
        )

        def fwd_with_barrier(*args, **kwargs):
            chunk = int(args[0])
            if trace_schedule_memory:
                resource_telemetry.reset_peak()
                resource_telemetry.memory_snapshot(
                    'schedule_forward_begin', step=i,
                    action='forward', microbatch=chunk,
                    synchronize=False,
                )
            out = original_fwd(*args, **kwargs)
            if trace_schedule_memory:
                resource_telemetry.memory_snapshot(
                    'schedule_forward_end', step=i,
                    action='forward', microbatch=chunk,
                )
            if self.enable_ep_sync:
                dist.barrier(self.ep_group)
            return out

        def bwd_with_barrier(*args, **kwargs):
            chunk = int(args[0])
            if trace_schedule_memory:
                resource_telemetry.reset_peak()
                resource_telemetry.memory_snapshot(
                    'schedule_backward_begin', step=i,
                    action='backward', microbatch=chunk,
                    synchronize=False,
                )
            out = original_bwd(*args, **kwargs)
            if trace_schedule_memory:
                resource_telemetry.memory_snapshot(
                    'schedule_backward_end', step=i,
                    action='backward', microbatch=chunk,
                )
            if self.enable_ep_sync:
                dist.barrier(self.ep_group)
            return out

        self._stage.forward_one_chunk  = fwd_with_barrier
        self._stage.backward_one_chunk = bwd_with_barrier
        try:
            base_step = super()._step_microbatches
            base_kwargs = {
                'arg_mbs': arg_mbs,
                'kwarg_mbs': kwarg_mbs,
                'target_mbs': target_mbs,
                'losses': losses,
                'return_outputs': return_outputs,
                'loss_kwargs': loss_kwargs,
            }
            supported = inspect.signature(base_step).parameters
            return base_step(**{
                name: value for name, value in base_kwargs.items()
                if name in supported
            })
        finally:
            # Always restore, even if an exception is raised
            self._stage.forward_one_chunk  = original_fwd
            self._stage.backward_one_chunk = original_bwd

# The stage output injects the auxiliary gradient above, including on stages
# that do not own the language-model criterion.  This closure records both
# terms for diagnostics while returning only the LM value; adding the aux
# value here as well would double its gradient on the last stage.
criterion = nn.CrossEntropyLoss()
loss_components = []

def criterion_with_load_balance(logits, targets):
    if logits.ndim == 3:
        lm_loss = criterion(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
    else:
        lm_loss = criterion(logits, targets)
    l_aux = stage_module.get_l_aux() if args.l_aux_wt else None
    if l_aux is None:
        l_aux = lm_loss.new_zeros(())
    weighted_aux = args.l_aux_wt * l_aux
    loss_components.append((
        lm_loss.detach(), l_aux.detach(), weighted_aux.detach()
    ))
    # Schedule1F1B backpropagates one criterion result per microbatch. Scale
    # by the full optimizer-step microbatch count so changing the split between
    # pipeline fill (factor) and gradient accumulation does not change the
    # mathematical gradient.
    return lm_loss / num_microbatches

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
        output_shape = (
            (micro_batch_size, args.num_tokens, output_classes)
            if args.data_mode == 'mmap' and args.data_objective == 'causal-token'
            else (micro_batch_size, output_classes)
        )
        _example_output = torch.zeros(
            *output_shape, dtype=torch.get_default_dtype(), device=device,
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
    enable_ep_sync = os.environ.get('PIPER_EP_SYNC_BARRIERS', '1') == '1'
    schedule = Schedule1F1BWithEPSync(
        stage=pipe_stage,
        n_microbatches=schedule_num_microbatches,
        loss_fn=criterion_with_load_balance,
        ep_group=ep_group,
        enable_ep_sync=enable_ep_sync,
    )
    if dist_rank == 0:
        print(f'PIPER_EP_SYNC_BARRIERS={int(enable_ep_sync)}', flush=True)
    print(f"Rank - {dist_rank}, created schedule", flush=True)
    schedule.ep_group = ep_group
    dist.barrier()
    if resource_telemetry is not None:
        resource_telemetry.memory_snapshot('schedule_materialized')
# ---------------------------------------------------------------------------
# Optimizer  (only this stage's local parameters)
# ---------------------------------------------------------------------------
if args.optimizer == 'adamw':
    optimizer = torch.optim.AdamW(
        stage_module.parameters(),
        lr=args.learning_rate,
        betas=(args.adamw_beta1, args.adamw_beta2),
        eps=args.adamw_eps,
        weight_decay=args.weight_decay,
    )
else:
    optimizer = torch.optim.SGD(
        stage_module.parameters(), lr=args.learning_rate
    )
if resource_telemetry is not None:
    resource_telemetry.emit(
        'tensor_inventory', label='optimizer_constructed',
        inventory=tensor_inventory(stage_module, optimizer),
    )
    resource_telemetry.memory_snapshot('optimizer_constructed')
if dist_rank == 0:
    print(
        'PIPER_OPTIMIZER name=%s peak_lr=%g min_lr=%g warmup_steps=%d '
        'decay=%s beta1=%g beta2=%g adamw_eps=%g weight_decay=%g '
        'grad_clip=%g sync_shared_gradients=%d'
        % (
            args.optimizer, args.learning_rate, args.min_learning_rate,
            args.lr_warmup_steps, args.lr_decay_style,
            args.adamw_beta1, args.adamw_beta2, args.adamw_eps,
            args.weight_decay, args.grad_clip, args.sync_shared_gradients,
        ),
        flush=True,
    )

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


def synchronize_shared_gradients():
    """Average replicated non-expert gradients within this stage's EP group."""

    if not args.sync_shared_gradients or ep_size == 1:
        return
    for parameter in params_for_all_reduce:
        if parameter.grad is not None:
            dist.all_reduce(parameter.grad, group=ep_group)
            parameter.grad.mul_(1.0 / ep_size)


def synchronize_data_parallel_gradients():
    """Average every model shard across matching DP replicas."""

    if dp_size == 1:
        return
    for parameter in stage_module.parameters():
        if parameter.grad is not None:
            dist.all_reduce(parameter.grad, group=dp_group)
            parameter.grad.mul_(1.0 / dp_size)


def clip_distributed_gradient_norm(max_norm):
    """Clip one logical PP/EP model with replicated shared params counted once."""

    if max_norm <= 0.0:
        return float('nan')
    squared_norm = torch.zeros((), dtype=torch.float64, device=device)
    for parameter in stage_module.parameters():
        if parameter.grad is None:
            continue
        parameter_norm = torch.linalg.vector_norm(
            parameter.grad.detach(), ord=2, dtype=torch.float32
        )
        contribution = parameter_norm.double().square()
        contribution = contribution / dp_size
        if not hasattr(parameter, 'skip_allreduce'):
            contribution = contribution / ep_size
        squared_norm.add_(contribution)
    dist.all_reduce(squared_norm)
    global_norm = squared_norm.sqrt()
    clip_coefficient = torch.clamp(
        global_norm.new_tensor(max_norm) / (global_norm + 1.0e-6),
        max=1.0,
    )
    for parameter in stage_module.parameters():
        if parameter.grad is not None:
            parameter.grad.mul_(clip_coefficient.to(parameter.grad.dtype))
    return float(global_norm)

# ---------------------------------------------------------------------------
# Training data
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
token_stream = None
if args.data_mode == 'mmap':
    if not args.data_path:
        raise ValueError('--data_path is required when --data_mode=mmap')
    if is_first or is_last:
        token_stream = MegatronTokenStream(args.data_path, seed=args.data_seed)
    if dist_rank == 0:
        print(
            'PIPER_DATA mode=mmap path=%s tokens=%d items=%d documents=%d '
            'vocab_size=%d target=%s'
            % (
                args.data_path,
                token_stream.token_count,
                token_stream.item_count,
                token_stream.document_count,
                vocab_size,
                args.data_objective,
            ),
            flush=True,
        )
else:
    if is_first:
        x = torch.randint(
            0, vocab_size, (batch_size, num_tokens), device='cpu'
        ).pin_memory()
    if is_last:
        y = torch.randint(0, output_classes, (batch_size,), device='cpu').pin_memory()
    if dist_rank == 0:
        print('PIPER_DATA mode=synthetic advancing=0', flush=True)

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
tuples = (dist_world_size, dp_size, num_stages, args.dtype, model_dim, hidden_size,
          batch_size, num_local_experts, top_value,
          a2a_ffn_overlap_degree, args.parallel_type, device)
print(
    '[Benchmark] world_size=%s, data_parallel_size=%s, pipeline_stages=%s, dtype=%s, '
    'model_dim=%s, hidden_size=%s, batch_size=%s, '
    'num_local_experts=%s, topK=%s, a2a_ffn_overlap_degree=%s, '
    'parallel_type=`%s`, device=`%s`, moe_backend=`%s`, '
    'primus_schedule=`%s`, tutel_expert_kernel=`%s`, grouped_num_cu=%s, '
    'gradient_accumulation_steps=%s, num_shared_experts=%s'
    % (tuples + (
        args.moe_backend, args.primus_schedule,
        args.tutel_expert_kernel, args.tutel_grouped_gemm_num_cu,
        args.gradient_accumulation_steps, args.num_shared_experts,
    )),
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
num_steps    = args.num_steps
dist.barrier()

torch_profile = None
profile_rank_spec = os.environ.get(
    'PIPER_TORCH_PROFILE_RANKS',
    os.environ.get('PIPER_TORCH_PROFILE_RANK', ''),
)
profile_ranks = {
    int(rank.strip())
    for rank in profile_rank_spec.replace(':', ',').split(',')
    if rank.strip()
}
if dist_rank in profile_ranks:
    profile_dir = os.environ.get('PIPER_TORCH_PROFILE_DIR', 'piper-torch-profile')
    export_profile_trace = os.environ.get('PIPER_TORCH_PROFILE_TRACE', '0') == '1'
    profile_wait = int(os.environ.get('PIPER_TORCH_PROFILE_WAIT', '1'))
    profile_warmup = int(os.environ.get('PIPER_TORCH_PROFILE_WARMUP', '1'))
    profile_active = int(os.environ.get('PIPER_TORCH_PROFILE_ACTIVE', '3'))
    profile_record_shapes = os.environ.get(
        'PIPER_TORCH_PROFILE_RECORD_SHAPES', '0'
    ) == '1'
    profile_memory = os.environ.get(
        'PIPER_TORCH_PROFILE_MEMORY', '0'
    ) == '1'
    profile_with_stack = os.environ.get(
        'PIPER_TORCH_PROFILE_WITH_STACK', '0'
    ) == '1'
    profile_with_flops = os.environ.get(
        'PIPER_TORCH_PROFILE_WITH_FLOPS', '0'
    ) == '1'
    if profile_wait < 0 or profile_warmup < 0 or profile_active < 1:
        raise ValueError(
            'PIPER_TORCH_PROFILE_WAIT/WARMUP must be nonnegative and '
            'PIPER_TORCH_PROFILE_ACTIVE must be positive'
        )
    os.makedirs(profile_dir, exist_ok=True)

    def save_profile(prof):
        trace_path = os.path.join(profile_dir, f'rank-{dist_rank}-trace.json')
        gpu_table_path = os.path.join(profile_dir, f'rank-{dist_rank}-gpu-table.txt')
        cpu_table_path = os.path.join(profile_dir, f'rank-{dist_rank}-cpu-table.txt')
        if export_profile_trace:
            prof.export_chrome_trace(trace_path)
        averages = prof.key_averages()
        with open(gpu_table_path, 'w') as handle:
            handle.write(averages.table(
                sort_by='self_cuda_time_total', row_limit=250))
            handle.write('\n')
        with open(cpu_table_path, 'w') as handle:
            handle.write(averages.table(
                sort_by='self_cpu_time_total', row_limit=250))
            handle.write('\n')

    torch_profile = profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=torch.profiler.schedule(
            wait=profile_wait,
            warmup=profile_warmup,
            active=profile_active,
            repeat=1,
        ),
        on_trace_ready=save_profile,
        record_shapes=profile_record_shapes,
        profile_memory=profile_memory,
        with_stack=profile_with_stack,
        with_flops=profile_with_flops,
    )
    torch_profile.start()

clear_cache_each_step = os.environ.get('PIPER_CLEAR_CACHE_EACH_STEP', '1') == '1'
router_profile_enabled = os.environ.get('PIPER_ROUTER_PROFILE', '0') == '1'
router_profile_interval = int(
    os.environ.get('PIPER_ROUTER_PROFILE_INTERVAL', '1')
)
if router_profile_interval < 1:
    raise ValueError('PIPER_ROUTER_PROFILE_INTERVAL must be positive')
router_dispatch_history = []
router_bias_history = []
router_profile_steps = []
phase_timing_trace = os.environ.get('PIPER_PHASE_TIMING_TRACE', '0') == '1'
if dist_rank == 0:
    print(f'PIPER_CLEAR_CACHE_EACH_STEP={int(clear_cache_each_step)}', flush=True)

loss_window_lm_sum = 0.0
loss_window_aux_sum = 0.0
loss_window_weighted_aux_sum = 0.0
loss_window_count = 0
last_gradient_norm = float('nan')

#safe_exit()
for i in range(num_steps):
    capture_resource_step = (
        resource_telemetry is not None
        and i >= int(os.environ.get('PIPER_WARMUP_ITERS', '0'))
    )
    if capture_resource_step:
        resource_telemetry.reset_peak()
        resource_telemetry.memory_snapshot(
            'steady_step_begin', step=i, synchronize=False
        )
    if token_stream is not None:
        input_tokens, target_tokens = token_stream.batch(
            step=i,
            ep_rank=dp_rank * ep_size + dist.get_rank(ep_group),
            ep_size=dp_size * ep_size,
            batch_size=batch_size,
            sequence_length=num_tokens,
            objective=args.data_objective,
        )
        if is_first:
            x = torch.from_numpy(input_tokens).pin_memory()
            if dist_rank == 0:
                print(
                    'DATA-STEP-%d [ep-lane 0]: first_token=%d target_token=%d'
                    % (i, int(input_tokens[0, 0]), int(target_tokens.reshape(-1)[0])),
                    flush=True,
                )
        if is_last:
            y = torch.from_numpy(target_tokens).pin_memory()
    t_start = time.time() #system.record_time()
    print(f"Inside the loop for the {i}th iteration", flush=True)
    losses = []   # filled in-place by the last stage; empty on all other stages
    loss_components.clear()
    current_learning_rate = args.learning_rate

    if not args.eval:
        # ------------------------------------------------------------------
        # Training: forward + 1F1B backward
        # ------------------------------------------------------------------
        current_learning_rate = scheduled_learning_rate(
            i,
            num_steps,
            args.learning_rate,
            args.lr_warmup_steps,
            args.min_learning_rate,
            args.lr_decay_style,
        )
        for parameter_group in optimizer.param_groups:
            parameter_group['lr'] = current_learning_rate
        optimizer.zero_grad()
        rank = dist.get_rank()
        losses = []
        time_runtime_phases = capture_resource_step and phase_timing_trace
        if time_runtime_phases:
            torch.cuda.synchronize()
            schedule_phase_start = time.perf_counter()
        if HAS_PIPE:
            print(f"Rank={rank}, First = {is_first}, Last = {is_last}", flush=True)
            # True gradient accumulation: run one bounded-size 1F1B schedule
            # per accumulation slice and retain gradients, not activations,
            # between calls. Previously GA was folded into one enormous
            # schedule, causing memory to scale with the full accumulated
            # batch and OOM at large fixed-global-batch scaling points.
            for accumulation_step in range(gradient_accumulation_steps):
                accumulation_start = (
                    accumulation_step * accumulation_batch_size
                )
                if is_first and is_last:
                    # PP=1: this rank owns both ends of the pipeline and must
                    # provide inputs and targets in the same schedule call.
                    x_gpu = x.narrow(
                        0, accumulation_start, accumulation_batch_size
                    ).to("cuda", non_blocking=True)
                    y_gpu = y.narrow(
                        0, accumulation_start, accumulation_batch_size
                    ).to("cuda", non_blocking=True)
                    schedule.step(x_gpu, target=y_gpu.long(), losses=losses)
                    del x_gpu, y_gpu
                elif is_first:
                    # First stage: provide this accumulation slice.
                    x_gpu = x.narrow(
                        0, accumulation_start, accumulation_batch_size
                    ).to("cuda", non_blocking=True)
                    schedule.step(x_gpu)
                    del x_gpu
                elif is_last:
                    # Last stage: provide this slice's targets; the schedule
                    # applies the criterion and appends microbatch losses.
                    y_gpu = y.narrow(
                        0, accumulation_start, accumulation_batch_size
                    ).to("cuda", non_blocking=True)
                    schedule.step(target=y_gpu.long(), losses=losses)
                    del y_gpu
                else:
                    # Middle stages receive, compute, and send each slice.
                    schedule.step()
            print(
                f"Rank={rank} completed {gradient_accumulation_steps} "
                "accumulation schedules",
                flush=True,
            )
            log_memory(i, rank)

        else:
            # Sequential fallback (no pipelining library available)
            for mb_x, mb_y in zip(x_mbs, y_mbs):
                out  = stage_module(mb_x)
                loss = criterion_with_load_balance(out, mb_y)
                loss.backward()
                losses.append(loss.detach())

        print("Completed step", flush=True)
        if time_runtime_phases:
            torch.cuda.synchronize()
            resource_telemetry.emit(
                'phase_timing', label='schedule_forward_backward', step=i,
                duration_ms=(time.perf_counter() - schedule_phase_start) * 1000.0,
            )
            shared_gradient_start = time.perf_counter()
        synchronize_shared_gradients()
        synchronize_data_parallel_gradients()
        if time_runtime_phases:
            torch.cuda.synchronize()
            resource_telemetry.emit(
                'phase_timing', label='shared_gradient_sync', step=i,
                duration_ms=(time.perf_counter() - shared_gradient_start) * 1000.0,
            )
            gradient_norm_start = time.perf_counter()
        last_gradient_norm = clip_distributed_gradient_norm(args.grad_clip)
        if time_runtime_phases:
            torch.cuda.synchronize()
            resource_telemetry.emit(
                'phase_timing', label='gradient_norm_and_scale', step=i,
                duration_ms=(time.perf_counter() - gradient_norm_start) * 1000.0,
            )
        if resource_telemetry is not None and i == 0:
            resource_telemetry.emit(
                'tensor_inventory', label='first_backward', step=i,
                inventory=tensor_inventory(stage_module, optimizer),
            )
            resource_telemetry.memory_snapshot('first_backward', step=i)
        if (
            resource_telemetry is not None
            and os.environ.get('PIPER_SCHEDULE_MEMORY_TRACE', '0') == '1'
        ):
            resource_telemetry.reset_peak()
            resource_telemetry.memory_snapshot(
                'schedule_optimizer_begin', step=i,
                action='optimizer', microbatch=None,
                synchronize=False,
            )
        if time_runtime_phases:
            torch.cuda.synchronize()
            optimizer_phase_start = time.perf_counter()
        optimizer.step()
        router_bias_counts = stage_module.update_router_expert_bias(ep_group)
        if (
            router_bias_counts is not None
            and ((i + 1) % router_profile_interval == 0 or i == num_steps - 1)
            and dist.get_rank(ep_group) == 0
        ):
            biases = torch.stack([
                layer.moe.expert_bias for layer in stage_module.layers
            ])
            mean_counts = router_bias_counts.mean(dim=1)
            count_cv = (
                router_bias_counts.std(dim=1, unbiased=False) / mean_counts
            ).mean()
            print(
                'ROUTER-BIAS-STEP-%d [stage %d]: rate=%.6g, '
                'load_cv=%.6f, bias_min=%.6f, bias_max=%.6f'
                % (
                    i, stage_rank, args.router_bias_update_rate,
                    float(count_cv), float(biases.min()), float(biases.max()),
                ),
                flush=True,
            )
        if time_runtime_phases:
            torch.cuda.synchronize()
            resource_telemetry.emit(
                'phase_timing', label='optimizer', step=i,
                duration_ms=(time.perf_counter() - optimizer_phase_start) * 1000.0,
            )
        if (
            resource_telemetry is not None
            and os.environ.get('PIPER_SCHEDULE_MEMORY_TRACE', '0') == '1'
        ):
            resource_telemetry.memory_snapshot(
                'schedule_optimizer_end', step=i,
                action='optimizer', microbatch=None,
            )
        if resource_telemetry is not None and i == 0:
            resource_telemetry.emit(
                'tensor_inventory', label='first_optimizer_step', step=i,
                inventory=tensor_inventory(stage_module, optimizer),
            )
            resource_telemetry.memory_snapshot('first_optimizer_step', step=i)
        #optimizer.zero_grad()

    else:
        # ------------------------------------------------------------------
        # Eval: forward only, no gradient
        # ------------------------------------------------------------------
        with torch.no_grad():
            if HAS_PIPE:
                rank = dist.get_rank() 
                if is_first and is_last:
                    schedule.step(arg=x, target=y, losses=losses)
                    print(f"Rank = {rank}, recovered from single-stage step", flush=True)
                elif is_first:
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
   
    
    capture_router_step = (
        (i + 1) % router_profile_interval == 0 or i == num_steps - 1
    )
    if router_profile_enabled and capture_router_step:
        # Keep each source GPU's routing decisions on-device until the timed
        # loop has completed.  This preserves every step without adding an EP
        # collective or a device-to-host synchronization to the measurement.
        router_dispatch_history.append(torch.stack([
            layer.moe.dispatch_count.detach().to(torch.int64)
            for layer in stage_module.layers
        ]).clone())
        if args.router_bias_update_rate > 0.0:
            router_bias_history.append(torch.stack([
                layer.moe.expert_bias.detach().to(torch.float32)
                for layer in stage_module.layers
            ]).clone())
        router_profile_steps.append(i)

    print("Freeing up memory", flush=True)
    if clear_cache_each_step:
        torch.cuda.empty_cache()
        gc.collect()
    dist.barrier()
    t_stop = time.time() #system.record_time()
    if capture_resource_step:
        resource_telemetry.memory_snapshot('steady_step_end', step=i)
    mean_loss = (sum(float(l.detach()) for l in losses) / len(losses)
             if (is_last and losses) else float('nan'))
    mean_lm_loss = (
        sum(float(item[0]) for item in loss_components) / len(loss_components)
        if (is_last and loss_components) else float('nan')
    )
    mean_l_aux = (
        sum(float(item[1]) for item in loss_components) / len(loss_components)
        if (is_last and loss_components) else float('nan')
    )
    mean_weighted_aux = (
        sum(float(item[2]) for item in loss_components) / len(loss_components)
        if (is_last and loss_components) else float('nan')
    )
    if is_last and loss_components:
        # Report the mathematical objective even though the local auxiliary
        # gradient is attached at the stage output rather than added to the
        # schedule's final-stage loss tensor.
        mean_loss = mean_lm_loss + mean_weighted_aux

    if is_last and loss_components:
        loss_window_lm_sum += mean_lm_loss
        loss_window_aux_sum += mean_l_aux
        loss_window_weighted_aux_sum += mean_weighted_aux
        loss_window_count += 1

    # Losses are produced only on the last pipeline stage.  Rank 0 belongs to
    # stage 0, so its local ``losses`` list is necessarily empty and the
    # historical STEP line reported ``nan`` even when the real loss was
    # finite.  Log one representative last-stage EP rank without introducing
    # an extra collective into the timed benchmark path.
    loss_report_rank = (num_stages - 1) * ep_size
    report_loss_step = (
        (i + 1) % args.loss_log_interval == 0 or i == num_steps - 1
    )
    if is_last and report_loss_step and loss_window_count:
        instantaneous = torch.tensor(
            [mean_loss, mean_lm_loss, mean_l_aux, mean_weighted_aux],
            dtype=torch.float64,
            device=device,
        )
        window = torch.tensor(
            [
                loss_window_lm_sum,
                loss_window_aux_sum,
                loss_window_weighted_aux_sum,
                loss_window_count,
            ],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(instantaneous, group=ep_group)
        dist.all_reduce(window, group=ep_group)
        instantaneous /= ep_size
        if dp_size > 1:
            dist.all_reduce(instantaneous, group=dp_group)
            dist.all_reduce(window, group=dp_group)
            instantaneous /= dp_size
        window_count = int(window[3].item())
        window_lm = float(window[0] / window[3])
        window_aux = float(window[1] / window[3])
        window_weighted_aux = float(window[2] / window[3])
        window_loss = window_lm + window_weighted_aux
        if rank == loss_report_rank:
            print(
                'LOSS-STEP-%s [rank %d, stage %d, ep_avg=%d]: loss = %.8f'
                % (i, rank, stage_rank, ep_size, float(instantaneous[0])),
                flush=True,
            )
            print(
                'AUX-STEP-%s [rank %d, stage %d, ep_avg=%d]: lm_loss = %.8f, '
                'l_aux = %.8f, weight = %.8f, weighted_aux = %.8f'
                % (
                    i, rank, stage_rank, ep_size,
                    float(instantaneous[1]), float(instantaneous[2]),
                    args.l_aux_wt, float(instantaneous[3]),
                ),
                flush=True,
            )
            print(
                'LOSS-WINDOW-STEP-%s [rank %d, stage %d, ep_avg=%d]: '
                'steps = %d, lm_loss = %.8f, l_aux = %.8f, loss = %.8f'
                % (
                    i, rank, stage_rank, ep_size, window_count,
                    window_lm, window_aux, window_loss,
                ),
                flush=True,
            )
            print(
                'OPT-STEP-%s [rank %d, stage %d]: lr = %.10g, grad_norm = %.8f'
                % (i, rank, stage_rank, current_learning_rate, last_gradient_norm),
                flush=True,
            )
        loss_window_lm_sum = 0.0
        loss_window_aux_sum = 0.0
        loss_window_weighted_aux_sum = 0.0
        loss_window_count = 0
    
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
            'STEP-%s [BS-%d, EP-%d, PP-%d] [DP-%d] [stage %d]: loss = unavailable-on-stage-0, step_time = %.6f sec, perf = %.2f tflops.'
            % (i, batch_size, ep_size, pp_size, dp_size, stage_rank,
               t_stop - t_start, tflops),
            flush=True
        )

    measurement_steps = int(os.environ.get('PIPER_MEASUREMENT_ITERS', '10'))
    measurement_steps = max(1, min(measurement_steps, num_steps))
    if i + measurement_steps >= num_steps:
        average_time += t_stop - t_start
    if torch_profile is not None:
        torch_profile.step()
    #break

if torch_profile is not None:
    torch_profile.stop()

if router_profile_enabled:
    # Gather the complete routing history after timing.  The source dimension
    # is retained so the archive can answer both source-GPU and destination-
    # GPU/expert workload questions without rerunning training.
    local_dispatch = torch.stack(router_dispatch_history, dim=0)
    bias_by_step = (
        torch.stack(router_bias_history, dim=0)
        if router_bias_history else None
    )
    num_profiled_steps, num_profiled_layers, num_global_experts = (
        local_dispatch.shape
    )
    source_histories = [torch.empty_like(local_dispatch) for _ in range(ep_size)]
    dist.all_gather(source_histories, local_dispatch, group=ep_group)
    source_dispatch = torch.stack(source_histories, dim=2)
    global_raw = source_dispatch.sum(dim=2)
    if (
        args.moe_backend == 'primus_uneven'
        or args.tutel_expert_kernel == 'primus_uneven'
    ):
        if args.capacity_factor > 0:
            assignments_per_source = int(local_dispatch[0, 0].sum().item())
            samples_per_source = assignments_per_source // top_value
            samples_per_expert = (
                samples_per_source + num_global_experts - 1
            ) // num_global_experts
            configured_capacity = top_value * int(
                args.capacity_factor * samples_per_expert
            )
            capacity_by_layer = torch.full(
                (num_profiled_steps, num_profiled_layers), configured_capacity,
                device=local_dispatch.device, dtype=torch.int64,
            )
            source_admitted = torch.minimum(
                source_dispatch, capacity_by_layer.unsqueeze(2).unsqueeze(3)
            )
            global_admitted = source_admitted.sum(dim=2)
        else:
            capacity_by_layer = None
            source_admitted = source_dispatch
            global_admitted = global_raw
    else:
        assignments_per_source = int(local_dispatch[0, 0].sum().item())
        samples_per_source = assignments_per_source // top_value
        samples_per_expert = (
            samples_per_source + num_global_experts - 1
        ) // num_global_experts
        alignment = args.ep_size * a2a_ffn_overlap_degree
        if args.capacity_factor > 0:
            configured_capacity = top_value * int(
                args.capacity_factor * samples_per_expert
            )
            capacity_by_layer = torch.full(
                (num_profiled_steps, num_profiled_layers), configured_capacity,
                device=local_dispatch.device, dtype=torch.int64,
            )
        else:
            # Tutel's dropless rule is the maximum per-source expert count
            # across the EP group, followed by its dispatch alignment.
            capacity_by_layer = source_dispatch.amax(dim=(2, 3))
            if args.capacity_factor < 0:
                configured_limit = top_value * int(
                    -args.capacity_factor * samples_per_expert
                )
                capacity_by_layer.clamp_(max=configured_limit)
        capacity_by_layer = (
            (capacity_by_layer + alignment - 1) // alignment * alignment
        )
        source_admitted = torch.minimum(
            source_dispatch, capacity_by_layer.unsqueeze(2).unsqueeze(3)
        )
        global_admitted = source_admitted.sum(dim=2)

    if dist_rank % ep_size == 0:
        raw_gpu = global_raw.view(
            num_profiled_steps, num_profiled_layers,
            ep_size, num_local_experts
        ).sum(dim=3).to(torch.float64)
        admitted_gpu = global_admitted.view(
            num_profiled_steps, num_profiled_layers,
            ep_size, num_local_experts
        ).sum(dim=3).to(torch.float64)
        raw_gpu_mean = raw_gpu.mean(dim=2)
        admitted_gpu_mean = admitted_gpu.mean(dim=2)
        raw_expert = global_raw.to(torch.float64)
        admitted_expert = global_admitted.to(torch.float64)
        raw_expert_mean = raw_expert.mean(dim=2)
        admitted_expert_mean = admitted_expert.mean(dim=2)
        total_slots_by_layer = (
            capacity_by_layer * num_global_experts * ep_size
            if capacity_by_layer is not None else None
        )
        step_profiles = []
        layer_profiles = []
        for step in range(num_profiled_steps):
            step_layers = []
            for local_layer in range(num_profiled_layers):
                raw_total = int(global_raw[step, local_layer].sum().item())
                admitted_total = int(
                    global_admitted[step, local_layer].sum().item()
                )
                layer_capacity = (
                    int(capacity_by_layer[step, local_layer].item())
                    if capacity_by_layer is not None else None
                )
                total_slots = (
                    int(total_slots_by_layer[step, local_layer].item())
                    if total_slots_by_layer is not None else None
                )
                step_layers.append({
                    'global_layer': layer_start + local_layer,
                    'expert_bias': (
                        [
                            float(value) for value in bias_by_step[
                                step, local_layer
                            ].to(device='cpu').tolist()
                        ]
                        if bias_by_step is not None else None
                    ),
                    'expert_bias_min': (
                        float(bias_by_step[step, local_layer].min())
                        if bias_by_step is not None else None
                    ),
                    'expert_bias_max': (
                        float(bias_by_step[step, local_layer].max())
                        if bias_by_step is not None else None
                    ),
                    'expert_bias_std': (
                        float(
                            bias_by_step[step, local_layer].std(unbiased=False)
                        )
                        if bias_by_step is not None else None
                    ),
                    'per_source_expert_capacity': layer_capacity,
                    'padded_compute_slots_per_expert': (
                        layer_capacity * ep_size
                        if layer_capacity is not None else None
                    ),
                    'raw_source_expert_tokens': [
                        [int(value) for value in source.tolist()]
                        for source in source_dispatch[
                            step, local_layer
                        ].to(device='cpu')
                    ],
                    'raw_expert_tokens': [
                        int(value) for value in global_raw[
                            step, local_layer
                        ].tolist()
                    ],
                    'admitted_expert_tokens': [
                        int(value) for value in global_admitted[
                            step, local_layer
                        ].tolist()
                    ],
                    'raw_gpu_tokens': [
                        int(value) for value in raw_gpu[step, local_layer].tolist()
                    ],
                    'admitted_gpu_tokens': [
                        int(value)
                        for value in admitted_gpu[step, local_layer].tolist()
                    ],
                    'raw_gpu_max_over_mean': float(
                        raw_gpu[step, local_layer].max()
                        / raw_gpu_mean[step, local_layer]
                    ),
                    'raw_gpu_cv': float(
                        raw_gpu[step, local_layer].std(unbiased=False)
                        / raw_gpu_mean[step, local_layer]
                    ),
                    'raw_expert_max_over_mean': float(
                        raw_expert[step, local_layer].max()
                        / raw_expert_mean[step, local_layer]
                    ),
                    'raw_expert_cv': float(
                        raw_expert[step, local_layer].std(unbiased=False)
                        / raw_expert_mean[step, local_layer]
                    ),
                    'admitted_gpu_max_over_mean': float(
                        admitted_gpu[step, local_layer].max()
                        / admitted_gpu_mean[step, local_layer]
                    ),
                    'admitted_expert_max_over_mean': float(
                        admitted_expert[step, local_layer].max()
                        / admitted_expert_mean[step, local_layer]
                    ),
                    'drop_percent': (
                        100.0 * (raw_total - admitted_total) / raw_total
                    ),
                    'slot_utilization_percent': (
                        100.0 * admitted_total / total_slots
                        if total_slots is not None else None
                    ),
                })
            step_profiles.append({
                'step': router_profile_steps[step],
                'iteration': router_profile_steps[step] + 1,
                'layers': step_layers,
            })

        for local_layer in range(num_profiled_layers):
            layer_steps = [
                item['layers'][local_layer] for item in step_profiles
            ]
            raw_gpu_total = raw_gpu[:, local_layer].sum(dim=0)
            admitted_gpu_total = admitted_gpu[:, local_layer].sum(dim=0)
            raw_expert_total = global_raw[:, local_layer].sum(dim=0)
            admitted_expert_total = global_admitted[:, local_layer].sum(dim=0)
            layer_profile = {
                'global_layer': layer_start + local_layer,
                'profiled_steps': num_profiled_steps,
                'per_source_expert_capacity_mean': (
                    float(capacity_by_layer[:, local_layer].float().mean())
                    if capacity_by_layer is not None else None
                ),
                'fixed_compute_slots_per_gpu': (
                    float(
                        num_local_experts * ep_size
                        * capacity_by_layer[:, local_layer].float().mean()
                    ) if capacity_by_layer is not None else None
                ),
                'raw_gpu_tokens_total': [
                    int(value) for value in raw_gpu_total.tolist()
                ],
                'raw_gpu_tokens_mean_per_step': [
                    float(value)
                    for value in raw_gpu[:, local_layer].mean(dim=0).tolist()
                ],
                'admitted_gpu_tokens_total': [
                    int(value) for value in admitted_gpu_total.tolist()
                ],
                'raw_expert_tokens_total': [
                    int(value) for value in raw_expert_total.tolist()
                ],
                'raw_expert_tokens_mean_per_step': [
                    float(value)
                    for value in raw_expert[:, local_layer].mean(dim=0).tolist()
                ],
                'admitted_expert_tokens_total': [
                    int(value) for value in admitted_expert_total.tolist()
                ],
                'mean_raw_gpu_max_over_mean': sum(
                    item['raw_gpu_max_over_mean'] for item in layer_steps
                ) / num_profiled_steps,
                'max_raw_gpu_max_over_mean': max(
                    item['raw_gpu_max_over_mean'] for item in layer_steps
                ),
                'mean_raw_gpu_cv': sum(
                    item['raw_gpu_cv'] for item in layer_steps
                ) / num_profiled_steps,
                'mean_raw_expert_max_over_mean': sum(
                    item['raw_expert_max_over_mean'] for item in layer_steps
                ) / num_profiled_steps,
                'max_raw_expert_max_over_mean': max(
                    item['raw_expert_max_over_mean'] for item in layer_steps
                ),
                'mean_raw_expert_cv': sum(
                    item['raw_expert_cv'] for item in layer_steps
                ) / num_profiled_steps,
                'mean_admitted_gpu_max_over_mean': sum(
                    item['admitted_gpu_max_over_mean'] for item in layer_steps
                ) / num_profiled_steps,
                'mean_drop_percent': sum(
                    item['drop_percent'] for item in layer_steps
                ) / num_profiled_steps,
                'mean_slot_utilization_percent': (
                    sum(item['slot_utilization_percent'] for item in layer_steps)
                    / num_profiled_steps
                    if capacity_by_layer is not None else None
                ),
            }
            layer_profiles.append(layer_profile)

        summary = {
            'data_parallel_rank': dp_rank,
            'data_parallel_size': dp_size,
            'stage': stage_rank,
            'global_layer_range': [layer_start, layer_end],
            'profiled_steps': num_profiled_steps,
            'profiled_training_steps': router_profile_steps,
            'router_profile_interval': router_profile_interval,
            'num_global_experts': num_global_experts,
            'num_local_experts': num_local_experts,
            'top_k': top_value,
            'moe_backend': args.moe_backend,
            'capacity_factor': args.capacity_factor,
            'router_bias_update_rate': args.router_bias_update_rate,
            'per_source_expert_capacity': (
                [
                    float(value)
                    for value in capacity_by_layer.float().mean(dim=0).tolist()
                ]
                if capacity_by_layer is not None else None
            ),
            'fixed_compute_slots_per_gpu': (
                sum(
                    item['fixed_compute_slots_per_gpu']
                    for item in layer_profiles
                ) / len(layer_profiles)
                if capacity_by_layer is not None else None
            ),
            'mean_raw_gpu_max_over_mean': sum(
                item['mean_raw_gpu_max_over_mean'] for item in layer_profiles
            ) / len(layer_profiles),
            'max_raw_gpu_max_over_mean': max(
                item['max_raw_gpu_max_over_mean'] for item in layer_profiles
            ),
            'mean_raw_gpu_cv': sum(
                item['mean_raw_gpu_cv'] for item in layer_profiles
            ) / len(layer_profiles),
            'mean_raw_expert_max_over_mean': sum(
                item['mean_raw_expert_max_over_mean']
                for item in layer_profiles
            ) / len(layer_profiles),
            'max_raw_expert_max_over_mean': max(
                item['max_raw_expert_max_over_mean']
                for item in layer_profiles
            ),
            'mean_raw_expert_cv': sum(
                item['mean_raw_expert_cv'] for item in layer_profiles
            ) / len(layer_profiles),
            'mean_admitted_gpu_max_over_mean': sum(
                item['mean_admitted_gpu_max_over_mean']
                for item in layer_profiles
            ) / len(layer_profiles),
            'mean_drop_percent': sum(
                item['mean_drop_percent'] for item in layer_profiles
            ) / len(layer_profiles),
            'mean_slot_utilization_percent': (
                sum(
                    item['mean_slot_utilization_percent']
                    for item in layer_profiles
                ) / len(layer_profiles)
                if capacity_by_layer is not None else None
            ),
        }
        router_profile = {
            'summary': summary,
            'layers': layer_profiles,
            'steps': step_profiles,
        }
        router_profile_dir = os.environ.get(
            'PIPER_ROUTER_PROFILE_DIR', 'piper-router-profile'
        )
        os.makedirs(router_profile_dir, exist_ok=True)
        dp_suffix = f'-dp{dp_rank}' if dp_size > 1 else ''
        router_profile_path = os.path.join(
            router_profile_dir, f'stage-{stage_rank}{dp_suffix}.json'
        )
        with open(router_profile_path, 'w') as handle:
            json.dump(router_profile, handle, indent=2, sort_keys=True)
            handle.write('\n')
        torch.save({
            'metadata': summary,
            'source_expert_tokens': source_dispatch.to(
                device='cpu', dtype=torch.int32
            ),
            'global_expert_tokens': global_raw.to(
                device='cpu', dtype=torch.int32
            ),
            'admitted_source_expert_tokens': source_admitted.to(
                device='cpu', dtype=torch.int32
            ),
            'admitted_global_expert_tokens': global_admitted.to(
                device='cpu', dtype=torch.int32
            ),
            'owner_gpu_tokens': raw_gpu.to(device='cpu', dtype=torch.int32),
            'capacity_by_step_layer': (
                capacity_by_layer.to(device='cpu', dtype=torch.int32)
                if capacity_by_layer is not None else None
            ),
            'expert_bias_by_step_layer': (
                bias_by_step.to(device='cpu', dtype=torch.float32)
                if bias_by_step is not None else None
            ),
        }, os.path.join(
            router_profile_dir,
            f'stage-{stage_rank}{dp_suffix}-history.pt',
        ))
        if args.moe_backend == 'primus_uneven':
            print(
                'ROUTER-SUMMARY stage=%d layers=%d:%d backend=primus_uneven '
                'raw_max_over_mean=%.4f raw_cv=%.4f drop_pct=0.0000'
                % (
                    stage_rank, layer_start, layer_end,
                    summary['mean_raw_gpu_max_over_mean'],
                    summary['mean_raw_gpu_cv'],
                ),
                flush=True,
            )
        else:
            print(
                'ROUTER-SUMMARY stage=%d layers=%d:%d backend=tutel '
                'raw_max_over_mean=%.4f raw_cv=%.4f '
                'admitted_max_over_mean=%.4f drop_pct=%.4f '
                'slot_util_pct=%.4f fixed_compute_slots_per_gpu=%.1f'
                % (
                    stage_rank, layer_start, layer_end,
                    summary['mean_raw_gpu_max_over_mean'],
                    summary['mean_raw_gpu_cv'],
                    summary['mean_admitted_gpu_max_over_mean'],
                    summary['mean_drop_percent'],
                    summary['mean_slot_utilization_percent'],
                    summary['fixed_compute_slots_per_gpu'],
                ),
                flush=True,
            )

print("Got out of the loop", flush=True)
average_time /= measurement_steps
print(f'\n[Summary] Average synchronized step_time = {average_time:.6f} sec.', flush=True)
# Tutel's overlapped all-to-all path owns a private NCCL stream.  Drain all
# device work before tearing down torch.distributed so native communicator and
# caching-allocator finalizers cannot race outstanding overlap work at exit.
if torch.cuda.is_available():
    torch.cuda.synchronize()
dist.barrier()
dist.destroy_process_group()
print("Distributed teardown complete", flush=True)
# Tutel's native overlap extension and the Primus uneven OD>1 path both retain
# process-global ROCm objects after the distributed process group is gone.  On
# Lux their C++ static finalizers can hang or SIGABRT after every rank has
# already printed successful teardown.  Skip interpreter finalizers for every
# Tutel OD>1 path; all benchmark output and router artifacts have already been
# flushed above.
if (
    args.moe_backend == 'tutel'
    and args.a2a_ffn_overlap_degree > 1
):
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
