#!/bin/bash

#SBATCH -A stf218
#SBATCH -J moe-nas-1N 
#SBATCH -o logs/deepseek-160e-1n-%j.o
#SBATCH -e logs/deepseek-160e-1n-%j.e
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
mkdir -p dsv3_prof_out


module load rocprofiler-compute/3.1.0

# profile one rank only (replays kernels many times - expect 10-15x slowdown)
# use --roof-only to minimize passes
mkdir -p roofline_out

srun -u -n8 -c2 --ntasks-per-node=8 --gpus-per-node=8 \
    bash -c $'if [ "${SLURM_LOCALID}" -eq "0" ]; then \
    rocprof-compute profile \
        --name roofline_run \
        --roof-only \
        -- python run_smore_ep.py \
        --batch_size=16 --dtype float16 --num_local_experts 20 \
        --model_dim 5120 --hidden_size 1536 --num_layers 1 \
        --num_steps 1 --num_tokens 2048 --use_2dh \
        --a2a_ffn_overlap_degree 4 --top 8 \
        --parallel_type data --profile_location profile_dsv2_bs16; \
    else \
    python run_smore_ep.py \
        --batch_size=16 --dtype float16 --num_local_experts 20 \
        --model_dim 5120 --hidden_size 1536 --num_layers 1 \
        --num_steps 1 --num_tokens 2048 --use_2dh \
        --a2a_ffn_overlap_degree 4 --top 8 \
        --parallel_type data --profile_location profile_dsv2_bs16; \
    fi 2>&1'

# analyze
omniperf analyze \
    --path ./workloads/roofline_run/MI250X \
    --report roofline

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
