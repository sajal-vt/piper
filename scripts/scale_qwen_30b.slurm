#!/bin/bash

#SBATCH -A stf218
#SBATCH -J moe-nas-1N 
#SBATCH -o logs/sota-qwen-30b-32l-4n-%j.o
#SBATCH -e logs/sota-qwen-30b-32l-4n-%j.e
#SBATCH -t 00:30:00
#SBATCH --gpus-per-node 8
#SBATCH -p testing
##SBATCH -q debug
##SBATCH --ntasks-per-node=8
##SBATCH --exclusive
##SBATCH --cluster-constraint=green
#SBATCH -N 4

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

echo "Qwen 30B"
# Mixtral 7Bx8
for MBS in 1 2 4 8 16; do
    for pp in 4 8 16; do
        echo "batch_size=${batch_size}, a2a_ffn_overlap_degree=${overlap_degree}"
	ep=$((ranks_total/pp))
	batch_size=$((MBS * 8 * pp))
	local_experts=$((128/ep))
	num_micro_batches=$((8 * pp))

        time srun -n$ranks_total --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest \
          python run_sota_pp_ckpt.py \
          --batch_size=${batch_size} \
          --dtype float16 \
          --num_local_experts ${local_experts} \
          --model_dim 2048 \
          --hidden_size 1152 \
          --num_layers 32 \
          --num_steps 5 \
          --num_tokens 4096 \
          --a2a_ffn_overlap_degree 4 \
          --top 8 \
          --num_attention_heads 16 \
	  --ep_size ${ep} \
          --pp_size ${pp} \
          --num_microbatches ${num_micro_batches} \
          --num_pipeline_stages ${pp} \
          --capacity_factor 1.25 
    done
done

#echo "Qwen 235B"
## Mixtral 22Bx8
#for batch_size in 8 16 32 48; do
#    #for overlap_degree in 1 2 4; do
#        echo "=========================================="
#        echo "Running with batch_size=${batch_size}, a2a_ffn_overlap_degree=${overlap_degree}"
#        echo "=========================================="
#	
#        time srun -N1 -n8 --ntasks-per-node=8 --gpus-per-node=8 --gpu-bind=closest \
#          python run_mixtral_ep.py \
#          --batch_size=${batch_size} \
#          --dtype float16 \
#          --num_local_experts 16 \
#          --model_dim 7168 \
#          --hidden_size 3072 \
#          --num_layers 1 \
#          --num_steps 5 \
#          --num_tokens 4096 \
#          --use_2dh \
#          --a2a_ffn_overlap_degree 4 \
#          --top 8 \
#          --num_attention_heads 56
#
#    #done
#done

