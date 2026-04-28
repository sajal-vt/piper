#!/bin/bash

#SBATCH -A stf218
#SBATCH -J moe-nas-1N 
#SBATCH -o logs/deepseek-160e-1n-rocprof-sys-%j.o
#SBATCH -e logs/deepseek-160e-1n-rocprof-sys-%j.e
#SBATCH -t 01:00:00
#SBATCH --gpus-per-node 8
#SBATCH -p testing
##SBATCH -q debug
##SBATCH --ntasks-per-node=8
##SBATCH --exclusive
##SBATCH --cluster-constraint=green
#SBATCH -N 1

export OMP_NUM_THREADS=4
set +x

source /lustre/orion/world-shared/stf218/sajal/experiments_6.3.1/set_env_tutel.sh
module load rocprofiler-systems/1.0.1

export CUDA_DEVICE_MAX_CONNECTIONS=1
export HF_HOME=/lustre/orion/stf218/proj-shared/sajal/
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_DATASETS_OFFLINE=0

ranks_per_node=8
gpus_per_rank=$((8/$ranks_per_node))
ranks_total=$(($ranks_per_node*$SLURM_JOB_NUM_NODES))
echo "total ranks = "-$ranks_total

export all_proxy=socks://proxy.ccs.ornl.gov:3128/
export ftp_proxy=ftp://proxy.ccs.ornl.gov:3128/
export http_proxy=http://proxy.ccs.ornl.gov:3128/
export https_proxy=http://proxy.ccs.ornl.gov:3128/
export no_proxy='localhost,127.0.0.0/8,*.ccs.ornl.gov'

PYTORCH_HIP_ALLOC_CONF="expandable_segments:True,max_split_size_mb:512,garbage_collection_threshold:0.5"

nodes_total=$SLURM_JOB_NUM_NODES

scontrol show hostnames $SLURM_NODELIST > job.node.list
input="./job.node.list"
readarray -t arr <"$input"
first=${arr[0]}
echo "first=" $first
ips=`ssh $first hostname -I`
read -ra arr <<< ${ips}
export MASTER_ADDR=${arr[0]}
echo "MASTER_ADDR=" $MASTER_ADDR

export TOKENIZERS_PARALLELISM=true
unset NCCL_DEBUG

#export PYTHON_EXE=/lustre/orion/world-shared/stf218/sajal/experiments_6.3.1/moe_env_6.3.1/bin/python
export PYTHON_EXE=python
mkdir -p sys_prof_out
#time srun -u -n1 -c2 --ntasks-per-node=1 --gpus-per-node=1 \
#    rocprof-sys-run \
#    --config ${SLURM_SUBMIT_DIR}/rocprof_sys.cfg \
#    -- python run_smore_ep.py \
#    --batch_size=16 --dtype float16 --num_local_experts 20 \
#    --model_dim 5120 --hidden_size 1536 --num_layers 1 \
#    --num_steps 2 --num_tokens 2048 --use_2dh \
#    --a2a_ffn_overlap_degree 2 --top 8 \
#    --parallel_type data --profile_location profile_dsv2_bs16 2>&1

#--config ${SLURM_SUBMIT_DIR}/rocprof_sys.cfg \
mkdir -p sys_prof_out

mkdir -p /lustre/orion/world-shared/stf218/sajal/experiments_6.3.1/tutel_examples/rocprofsys_output

srun -N1 -n8 --ntasks-per-node=1 --gpus-per-node=1 \
	  rocprof-sys-run --trace -- python -c "
import time
print('sleeping...')
time.sleep(3)
print('done')
"

echo "Exit: $?"
find /lustre/orion/world-shared/stf218/sajal/experiments_6.3.1/tutel_examples/rocprofsys_output -type f

#srun -u -n1 -c2 --ntasks-per-node=1 --gpus-per-node=1 \
#    rocprof-sys-run \
#    -- python3 -c "
#import torch
#import torch.distributed as dist
#a = torch.randn(4096, 4096, device='cuda', dtype=torch.float16)
#b = torch.matmul(a, a)
#torch.cuda.synchronize()
#print('done')" 2>&1
#
#
#ls -lh sys_prof_out/*/
#
#time srun -u -n1 -c2 --ntasks-per-node=1 --gpus-per-node=1 \
#    rocprof-sys-run \
#    --config ${SLURM_SUBMIT_DIR}/rocprof_sys.cfg \
#    -- python run_smore_ep.py \
#    --batch_size=16 --dtype float16 --num_local_experts 20 \
#    --model_dim 5120 --hidden_size 1536 --num_layers 1 \
#    --num_steps 2 --num_tokens 2048 --use_2dh \
#    --a2a_ffn_overlap_degree 4 --top 8 \
#    --parallel_type data --profile_location profile_dsv2_bs16 2>&1

#srun -u -n1 -c2 --ntasks-per-node=1 --gpus-per-node=1 \
#    rocprof-sys-run \
#    --config ${SLURM_SUBMIT_DIR}/rocprof_sys.cfg \
#    -- python3 -c "
#import torch
#a = torch.randn(4096, 4096, device='cuda', dtype=torch.float16)
#for _ in range(10):
#    b = torch.matmul(a, a)
#torch.cuda.synchronize()
#print('done')" 2>&1
#
find sys_prof_out/ -type f | sort

#time srun -u -n$ranks_total -c2 --ntasks-per-node=8 --gpus-per-node=8 \
#    rocprof-sys-run \
#    --config ${SLURM_SUBMIT_DIR}/rocprof_sys.cfg \
#    -- python run_smore_ep.py \
#    --batch_size=16 --dtype float16 --num_local_experts 20 \
#    --model_dim 5120 --hidden_size 1536 --num_layers 1 \
#    --num_steps 2 --num_tokens 2048 --use_2dh \
#    --a2a_ffn_overlap_degree 4 --top 8 \
#    --parallel_type data --profile_location profile_dsv2_bs16

#srun -u -n$ranks_total -c2 --ntasks-per-node=8 --gpus-per-node=8 bash ./rocprof_wrapper_pp.sh \
#    python run_smore_ep.py \
#    --batch_size=2 --dtype float16 --num_local_experts 20 \
#    --model_dim 5120 --hidden_size 1536 --num_layers 1 \
#    --num_steps 2 --num_tokens 2048 --use_2dh \
#    --a2a_ffn_overlap_degree 1 --top 8 \
#    --parallel_type data --profile_location profile_dsv2_bs16

#mkdir -p "profile_dsv2_bs24"
#time srun -u -n$ranks_total -c2 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE run_smore_profile.py --batch_size=24 --dtype float16 --num_local_experts 20 --model_dim 7168 --hidden_size 1536 --num_layers 1 --num_steps 5 --num_tokens 2048 --use_2dh --a2a_ffn_overlap_degree 8 --top 8 --parallel_type "data" --profile_location "profile_dsv2_bs24"

#mkdir -p "profile_dsv2_bs8"
#time srun -u -n$ranks_total -c2 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE run_smore_profile.py --batch_size=8 --dtype float16 --num_local_experts 20 --model_dim 7168 --hidden_size 1536 --num_layers 1 --num_steps 5 --num_tokens 2048  --use_2dh --a2a_ffn_overlap_degree 2 --top 8 --parallel_type "data" --profile_location "profile_dsv2_bs8"

#time srun -u -n$ranks_total -c2 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE run_smore_profile.py --batch_size=16 --dtype float16 --num_local_experts 32 --model_dim 7168 --hidden_size 1536 --num_layers 1 --num_steps 5 --num_tokens 4096 --use_2dh --a2a_ffn_overlap_degree 4 --top 8

#time srun -u -n$ranks_total -c2 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE run_smore_profile.py --batch_size=16 --dtype float16 --num_local_experts 32 --model_dim 7168 --hidden_size 1536 --num_layers 1 --num_steps 5 --num_tokens 4096 --use_2dh --a2a_ffn_overlap_degree 8 --top 8


#time srun -u -n$ranks_total -c2 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE run_smore_profile.py --batch_size=8 --dtype float16 --num_local_experts 16 --model_dim 7168 --hidden_size 1536 --num_layers 1 --num_steps 5 --num_tokens 2048 --use_2dh --a2a_ffn_overlap_degree 2 --top 8 --parallel_type "data"

#time srun -u -n$ranks_total -c2 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE run_smore_profile.py --batch_size=32 --dtype float16 --num_local_experts 32 --model_dim 7168 --hidden_size 1536 --num_layers 1 --num_steps 5 --num_tokens 2048 --use_2dh --a2a_ffn_overlap_degree 4 --top 8

#time srun -u -n$ranks_total -c2 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE run_smore_profile.py --batch_size=32 --dtype float16 --num_local_experts 32 --model_dim 7168 --hidden_size 1536 --num_layers 1 --num_steps 5 --num_tokens 2048 --use_2dh --a2a_ffn_overlap_degree 8 --top 8


#echo "Running second time with overlap degree 4"
#time srun -u -n$ranks_total -c2 --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest $PYTHON_EXE run_smore.py --batch_size=16 --dtype float16 --num_local_experts 2 --model_dim=4096 --hidden_size 16384 --num_layers 4 --num_steps 5 --num_tokens 2048 --use_2dh --a2a_ffn_overlap_degree 4
