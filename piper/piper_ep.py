#!/usr/bin/env python3

# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import os
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch import nn
import argparse
import torch.distributed as dist

from tutel import system
from tutel import moe as tutel_moe
from tutel import net

if __package__:
    from .attentions import AttentionSDPA
else:
    from attentions import AttentionSDPA
import torch
from torch.utils.checkpoint import checkpoint


parser = argparse.ArgumentParser()

parser.add_argument('--local_rank', type=int, default=-1)
parser.add_argument('--batch_size', type=int, default=16)
parser.add_argument('--num_tokens', type=int, default=512)
parser.add_argument('--model_dim', type=int, default=4096)
parser.add_argument('--hidden_size', type=int, default=4096)
parser.add_argument('--num_local_experts', type=int, default=2)
#parser.add_argument('--num_local_experts', type=float, default=2)
parser.add_argument('--dtype', type=str, default='float16')
parser.add_argument('--fp32_gate', default=True, action='store_true')
parser.add_argument('--top', type=int, default=2)
parser.add_argument('--l_aux_wt', type=float, default=0.0)
parser.add_argument('--a2a_ffn_overlap_degree', type=int, default=1)
parser.add_argument('--allreduce_degree', type=int, default=1)
parser.add_argument('--num_steps', type=int, default=100)
parser.add_argument('--parallel_type', type=str, default='adaptive:1')
parser.add_argument('--checkpoint_path', type=str, default='')
parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
parser.add_argument('--use_2dh', default=False, action='store_true')
parser.add_argument('--eval', default=False, action='store_true')
parser.add_argument('--capacity_factor', type=float, default=1.0)  # 0.0 for dMoE (dropless-MoE), negative for no-padded capacity.
parser.add_argument('--megablocks_size', type=int, default=0)
parser.add_argument('--use_tensorcore', default=False, action='store_true')
parser.add_argument('--expert_type', type=str, default='ffn')
parser.add_argument('--num_layers', type=int, default=1)

# Attention related arguments
parser.add_argument('--num_attention_heads', type=int, default=16)
parser.add_argument('--attention_dropout', type=float, default=0.0)
parser.add_argument('--use_rotary_pos_emb', default=False, action='store_true')

parser.add_argument('--profile_location', type=str,default="profile-1N")
args = parser.parse_args()


if args.use_tensorcore:
  torch.backends.cuda.matmul.allow_tf32 = True

from datetime import timedelta

master_port = "29500"
default_pg_timeout = timedelta(minutes=1)

def setup_distributed_env(init_method=None, rank = 0, world_size=16, master_addr="127.0.0.1"):
    world_size = int(os.environ['SLURM_NPROCS'])
    world_rank = int(os.environ['SLURM_PROCID'])

    print(f"SD: world_size = {world_size}, world_rank = {world_rank}")
    backend = "nccl"
    master_addr = os.environ['MASTER_ADDR']
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['MASTER_PORT'] = "29500"
    os.environ['RANK'] = str(world_rank)
    os.environ['LOCAL_RANK'] = str(world_rank % 8)
    
    print("initialization parameters:", init_method, backend, world_rank, world_size, os.environ['MASTER_ADDR'], flush=True)
    '''
    torch.distributed.init_process_group(backend,
                                        timeout=default_pg_timeout,
                                        init_method=init_method,
                                        rank=world_rank,
                                        world_size=world_size)
    '''
setup_distributed_env()

'''
world_size = dist.get_world_size()
world_rank = dist.get_rank()

print(f"After manual initialization, world view = {world_rank}/{world_size}")
'''
parallel_env = system.init_data_model_parallel(group_count=1, backend='nccl' if args.device == 'cuda' else 'gloo')

dist_rank, dist_world_size, dist_print = parallel_env.global_rank, parallel_env.global_size, parallel_env.dist_print
args.local_rank = parallel_env.local_device.index

dist_print(f"Running with arguments = {args}")
batch_size = args.batch_size
num_tokens = args.num_tokens
model_dim = args.model_dim
hidden_size = args.hidden_size
num_local_experts = args.num_local_experts
top_value = args.top
a2a_ffn_overlap_degree = args.a2a_ffn_overlap_degree
device = parallel_env.local_device
num_layers = args.num_layers

if args.dtype == 'float32':
    torch.set_default_dtype(torch.float32)
elif args.dtype == 'float64':
    torch.set_default_dtype(torch.float64)
elif args.dtype == 'float16':
    torch.set_default_dtype(torch.float16)
elif args.dtype == 'bfloat16':
    torch.set_default_dtype(torch.bfloat16)
else:
    raise Exception('Unrecognized data type specified: %s' % args.dtype)

class PartMoELayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        
        #self.attn = AttentionSDPA(model_dim, args.num_attention_heads,attention_dropout=args.attention_dropout, use_rotary_pos_emb=args.use_rotary_pos_emb)
        
        self.moe = tutel_moe.moe_layer(
                gate_type = {'type': 'top', 'k': top_value, 'fp32_gate': args.fp32_gate, 'capacity_factor': args.capacity_factor},
                experts = {'type': 'ffn', 'num_experts_per_device': num_local_experts, 'hidden_size_per_expert': hidden_size, 'activation_fn': lambda x: F.relu(x)},
                model_dim = model_dim,
                scan_expert_func = lambda name, param: setattr(param, 'skip_allreduce', True),
                seeds = (1, dist_rank + 1, 1),
                a2a_ffn_overlap_degree = a2a_ffn_overlap_degree,
                parallel_type = args.parallel_type,
                use_2dh=args.use_2dh
            )

    def forward(self, input):
        result = input
        #attn, _ = self.attn(result)
        
        #print(f"attn shape = {attn.shape}")
        if args.megablocks_size > 0:
            result = self.moe(result, megablocks_size=args.megablocks_size)
        else:
            result = self.moe(result)
        ''' 
        print(f"shape of result = {result.shape}")
        result = F.log_softmax(torch.sum(result, dim=2), dim=1)
        print(f"shape of result after activation = {result.shape}")
        '''
        return result 

class AttnMoELayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        
        self.attn = AttentionSDPA(model_dim, args.num_attention_heads,attention_dropout=args.attention_dropout, use_rotary_pos_emb=args.use_rotary_pos_emb)
        
        
    def forward(self, input):
        result = input
        attn, _ = self.attn(result)
        return attn 


class FullMoELayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        
        self.attn = AttentionSDPA(model_dim, args.num_attention_heads,attention_dropout=args.attention_dropout, use_rotary_pos_emb=args.use_rotary_pos_emb)
        
        self.moe = tutel_moe.moe_layer(
                gate_type = {'type': 'top', 'k': top_value, 'fp32_gate': args.fp32_gate, 'capacity_factor': args.capacity_factor},
                experts = {'type': 'ffn', 'num_experts_per_device': num_local_experts, 'hidden_size_per_expert': hidden_size, 'activation_fn': lambda x: F.relu(x)},
                model_dim = model_dim,
                scan_expert_func = lambda name, param: setattr(param, 'skip_allreduce', True),
                seeds = (1, dist_rank + 1, 1),
                a2a_ffn_overlap_degree = a2a_ffn_overlap_degree,
                parallel_type = args.parallel_type,
                use_2dh=args.use_2dh
            )

    def forward(self, input):
        result = input
        #attn, _ = self.attn(result)
        attn_out, _ = checkpoint(self.attn, x, use_reentrant=False)   
        #print(f"attn shape = {attn.shape}")
        if args.megablocks_size > 0:
            result = self.moe(attn_out, megablocks_size=args.megablocks_size)
        else:
            result = self.moe(attn_out)
        ''' 
        print(f"shape of result = {result.shape}")
        result = F.log_softmax(torch.sum(result, dim=2), dim=1)
        print(f"shape of result after activation = {result.shape}")
        '''
        return result 

def count_params(model):
    def total_params(model):
        return sum(p.numel() for p in model.parameters())

    local_params = total_params(model)
    total_params_tensor = torch.tensor(local_params).cuda() # Move to GPU if using CUDA
    
    # Use all_reduce to sum the counts across all ranks
    dist.all_reduce(total_params_tensor, op=dist.ReduceOp.SUM)
    total_params = total_params_tensor.item() / 1E9
    return total_params

class SMOREModel(torch.nn.Module):
    def __init__(self, num_layers=1):
        super().__init__()
        self._num_layers = num_layers
        self._moe_layers =[]

        for i in range(self._num_layers):
            self._moe_layers.append(FullMoELayer())

        self._moe_layers = torch.nn.Sequential(*self._moe_layers)

    def forward(self, input):
        result = input
        if args.megablocks_size > 0:
            for i in range(self.num_layers):
                result = self._moe_layers[i](result, megablocks_size=args.megablocks_size)
        else:
            for i in range(self._num_layers):
                result = self._moe_layers[i](result)

        result = F.log_softmax(torch.sum(result, dim=2), dim=1)

        return result


class ExampleModel(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self._moe_layer = tutel_moe.moe_layer(
            gate_type = {'type': 'top', 'k': top_value, 'fp32_gate': args.fp32_gate, 'capacity_factor': args.capacity_factor},
            experts = {'type': args.expert_type, 'num_experts_per_device': num_local_experts, 'hidden_size_per_expert': hidden_size, 'activation_fn': lambda x: F.relu(x)},
            model_dim = model_dim,
            scan_expert_func = lambda name, param: setattr(param, 'skip_allreduce', True),
            seeds = (1, dist_rank + 1, 1),
            a2a_ffn_overlap_degree = a2a_ffn_overlap_degree,
            parallel_type = args.parallel_type,
            use_2dh=args.use_2dh,
        )

        # Summary of different parameter types: gate, local_experts
        local_count = sum([torch.numel(param) for name, param in self._moe_layer.get_parameter_iterator(param_type='local_experts')])
        shared_count = sum([torch.numel(param) for name, param in self._moe_layer.get_parameter_iterator(param_type='gate')])
        dist_print('[Statistics] param count for MoE local_experts = %s, param count for MoE gate = %s.\n' % (local_count, shared_count))

    def forward(self, input):
        if args.megablocks_size > 0:
          result = self._moe_layer(input, megablocks_size=args.megablocks_size)
        else:
          result = self._moe_layer(input)
        result = F.log_softmax(torch.sum(result, dim=2), dim=1)
        return result

model = SMOREModel(num_layers=num_layers).to(device)
dist_print(model)

if args.checkpoint_path:
    checkpoint_path = system.apply_rank_size_from_pattern(args.checkpoint_path, rank=parallel_env.global_rank, size=parallel_env.global_size)
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path))
    else:
        print('Checkpoint not loaded: file `%s` is not found. Will train the model from start.' % checkpoint_path)

optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)

torch.manual_seed(0)
x = torch.tensor(torch.randn([batch_size, num_tokens, model_dim], dtype=torch.float32, device='cpu').detach().numpy(), dtype=torch.get_default_dtype(), requires_grad=False, device=device)
y = torch.LongTensor(batch_size).random_(1).to(device)

tuples = (dist_world_size, args.dtype, model_dim, hidden_size, batch_size * num_tokens, num_local_experts, top_value, a2a_ffn_overlap_degree, args.parallel_type, device)
dist_print('[Benchmark] world_size = %s, dtype = %s, model_dim = %s, hidden_size = %s, samples = %s, num_local_experts = %s, topK = %s, a2a_ffn_overlap_degree = %s, parallel_type = `%s`, device = `%s`' % tuples)

average_time, num_steps = 0, args.num_steps

if args.allreduce_degree == -1:
    params_for_all_reduce = []
else:
    params_for_all_reduce = [p for p in model.parameters() if not hasattr(p, 'skip_allreduce') and getattr(p, 'requires_grad', False)]

total_params = count_params(model)
dist_print(f"Total parameter count = {total_params}")
     
for i in range(num_steps):
    t_start = system.record_time()

    if not args.eval:
        optimizer.zero_grad()
        output = model(x)
        loss = F.nll_loss(output, y)
        if args.l_aux_wt:
            loss += args.l_aux_wt * model._moe_layer.l_aux
        loss.backward()
        '''
        if dist_world_size > 1:
            for p in params_for_all_reduce:
                p.grad /= dist_world_size
                p.grad = net.simple_all_reduce(p.grad)
        '''
        optimizer.step()
    else:
        with torch.no_grad():
            output = model(x)
            loss = F.nll_loss(output, y)
    
    t_stop = system.record_time()

    num_global_experts = tutel_moe.moe_layer.global_expert_count(num_local_experts, group=system.get_local_session().model_group)
    mm_coef, cap_coef = 1 if args.eval else 3, min(args.top, num_global_experts)
    
    tflops_ffn = (batch_size * num_tokens * model_dim * hidden_size) * 4 * mm_coef * cap_coef * 1e-12
    #tflops_ffn = 0
    tflops_attn = mm_coef * (8 * (batch_size * num_tokens) * (model_dim * model_dim) + 4 * batch_size * (num_tokens * num_tokens) * model_dim) * 1e-12 
    #tflops_attn = 0
    tflops = num_layers * (tflops_ffn + tflops_attn) / (t_stop - t_start)
    
    '''
    mm_coef = 1 if args.eval else 3
    tflops_ffn = (batch_size * num_tokens * model_dim * hidden_size
                  * 4 * mm_coef * top_value * layer_count * 1e-12)
    tflops_attn = ((8 * batch_size * num_tokens * model_dim * model_dim
                    + 4 * batch_size * num_tokens * num_tokens * model_dim)
                   * mm_coef * layer_count * 1e-12)
    tflops = (tflops_ffn + tflops_attn) / (t_stop - t_start) 
    print(
        'STEP-%s [stage %d]: loss = %.5f, step_time = %.6f sec, perf = %.2f tflops.'
        % (i, stage_rank, mean_loss, t_stop - t_start, tflops)
    )
    '''
    #dist_print(f'number of global experts = {num_global_experts}')
    dist_print('STEP-%s: [ batch_size = %d ], loss = %.5f, step_time = %.6f sec, perf = %.2f tflops.' % (i, args.batch_size, float(loss.data), t_stop - t_start, tflops))

    if i + 10 >= num_steps:
        average_time += t_stop - t_start


average_time /= 10
dist_print('\n[Summary] Average synchronized step_time = %s sec.' % average_time)

if args.checkpoint_path:
    torch.save(model.state_dict(), checkpoint_path)
