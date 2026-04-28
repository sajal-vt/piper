#!/bin/bash

#SBATCH -A stf218
#SBATCH -J moe-nas-16N 
#SBATCH -o logs/llama4-maverick-32L-32N-%j.o
#SBATCH -e logs/llama4-maverick-32L-32N-%j.e
#SBATCH -t 02:00:00
#SBATCH --gpus-per-node 8
#SBATCH -p testing
##SBATCH -q debug
##SBATCH --ntasks-per-node=8
##SBATCH --exclusive
##SBATCH --cluster-constraint=green
#SBATCH -N 32

export OMP_NUM_THREADS=4
set +x

source /lustre/orion/world-shared/stf218/sajal/experiments_6.3.1/set_env_tutel.sh

# rocprof system profiler
module load rocprofiler-systems
export ROCPROFSYS_OUTPUT_PATH=/lustre/orion/world-shared/stf218/sajal/experiments_6.3.1/tutel_examples/rocprofsys_output
export ROCPROFSYS_OUTPUT_PREFIX="%rank%" 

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
export LOCAL_SIZE=8  # Set to number of GPUs per node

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

mkdir -p /lustre/orion/world-shared/stf218/sajal/experiments_6.3.1/tutel_examples/rocprofsys_output

echo "Llama4-Maverick"

# Total GPUs = 128
# PP = 8, 16, 32
# EP = 16, 8, 4

pp=16
batch_size=48
num_mbs=96
ep=$((ranks_total/pp))
echo "batch_size=${batch_size}, ep=${ep}, pp=${pp}, mbs=${mbs}, num_mbs=${num_mbs}, a2a_ffn_overlap_degree=${overlap_degree}"
local_experts=$((128/ep))

for od in 1 2; do
	time srun -n$ranks_total --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest \
  		python run_sota_pp_ckpt.py \
  		--batch_size=${batch_size} \
  		--dtype float16 \
  		--num_local_experts ${local_experts} \
  		--model_dim 5120 \
  		--hidden_size 12288 \
  		--num_layers 32 \
  		--num_steps 5 \
  		--num_tokens 4096 \
  		--a2a_ffn_overlap_degree ${od} \
  		--top 2 \
  		--num_attention_heads 40 \
  		--ep_size ${ep} \
  		--pp_size ${pp} \
  		--num_microbatches ${num_mbs} \
  		--num_pipeline_stages ${pp}
done 

batch_size=128
num_mbs=64

ep=$((ranks_total/pp))
echo "batch_size=${batch_size}, ep=${ep}, pp=${pp}, mbs=${mbs}, num_mbs=${num_mbs}, a2a_ffn_overlap_degree=${overlap_degree}"
local_experts=$((128/ep))

for od in 1 2; do
        time srun -n$ranks_total --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest \
                python run_sota_pp_ckpt.py \
                --batch_size=${batch_size} \
                --dtype float16 \
                --num_local_experts ${local_experts} \
                --model_dim 5120 \
                --hidden_size 12288 \
                --num_layers 32 \
                --num_steps 5 \
                --num_tokens 4096 \
                --a2a_ffn_overlap_degree ${od} \
                --top 2 \
                --num_attention_heads 40 \
                --ep_size ${ep} \
                --pp_size ${pp} \
                --num_microbatches ${num_mbs} \
                --num_pipeline_stages ${pp}
done
