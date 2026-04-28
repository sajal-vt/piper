#!/bin/bash

#SBATCH -A stf218
#SBATCH -J moe-nas-32N 
#SBATCH -o logs/tutel-13b-16e-16n-%j.o
#SBATCH -e logs/tutel-13b-16e-16n-%j.e
#SBATCH -t 00:30:00
#SBATCH --gpus-per-node 8
#SBATCH -p testing
##SBATCH -q debug
##SBATCH --ntasks-per-node=8
#SBATCH -N 16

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

export PYTHON_EXE=/lustre/orion/world-shared/stf218/sajal/experiments_6.3.1/kernel_env_6.3.1/bin/python
HOME=$PWD

echo "--------------------------------------"
echo "Varying TopK"
echo "--------------------------------------"

echo "L = 1, B = 16, E = 16, k = 8"
#time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 $PYTHON_EXE run_smore_pp_profile.py --batch_size=16 --dtype float16 --num_local_experts 2 --model_dim=5120 --hidden_size 20480 --num_layers 16 --num_steps 5 --num_tokens 2048 --use_2dh --a2a_ffn_overlap_degree 2 --top 8 --ep_size 8 --pp_size 16 --num_pipeline_stages 16 --profile_location prof_e16_k8_l16 --num_microbatches 16

#time srun -u -n$ranks_total -c4 --ntasks-per-node=8 --gpus-per-node=8 \
#	rocprof -i inputs-fp16.txt -o prof_e16_k2_l16_temp/${SLURM_JOBID}_${SLURM_PROCID}.csv \
#	 python run_smore_pp_profile.py \
#	 --batch_size=16 --dtype float16 --num_local_experts 2 --model_dim=5120 \
#	 --hidden_size 20480 --num_layers 16 --num_steps 5 --num_tokens 2048 \
#	 --use_2dh --a2a_ffn_overlap_degree 2 --top 8 --ep_size 8 --pp_size 16 \
#	 --num_pipeline_stages 16 --profile_location prof_e16_k8_l16 --num_microbatches 16

export MPICH_GPU_SUPPORT_ENABLED=1

# Fixed parameters
RANKS_TOTAL=128
BATCH_SIZE=64
NUM_LAYERS=32
NUM_MICROBATCHES=32
GLOBAL_EXPERTS=16

# Paired pp_size and ep_size (ep_size * pp_size always == 128)
PP_SIZES=(8 16)
EP_SIZES=(16 8)
SCHEDULES=("gpipe" "1f1b" "interleaved")

mkdir -p logs/16n_experiments_bs64_schedules/

for TOP in 2 4 8; do
    for i in "${!PP_SIZES[@]}"; do
        PP_SIZE=${PP_SIZES[$i]}
        EP_SIZE=${EP_SIZES[$i]}
        NUM_LOCAL_EXPERTS=$((GLOBAL_EXPERTS / EP_SIZE))

        for SCHEDULE in "${SCHEDULES[@]}"; do

            PROFILE_LOC="prof_top${TOP}_pp${PP_SIZE}_ep${EP_SIZE}_${SCHEDULE}"
            OUTPUT_FILE="logs/16n_experiments_bs64_schedules/output_top${TOP}_pp${PP_SIZE}_ep${EP_SIZE}_${SCHEDULE}.log"

            echo "========================================================"
            echo "Running config: top=${TOP}, pp_size=${PP_SIZE}, ep_size=${EP_SIZE}, num_local_experts=${NUM_LOCAL_EXPERTS}, schedule=${SCHEDULE}"
            echo "Profile location: ${PROFILE_LOC}"
            echo "Output file: ${OUTPUT_FILE}"
            echo "========================================================"

            time srun -u \
                -n "${RANKS_TOTAL}" \
                -c 4 \
                --ntasks-per-node=8 \
                --gpus-per-node=8 \
                --gpus-per-task=1 \
                --gpu-bind=closest \
                bash -c '
                  echo "HOST=$HOSTNAME RANK=$SLURM_PROCID LOCALID=$SLURM_LOCALID ROCR_VISIBLE_DEVICES=$ROCR_VISIBLE_DEVICES"
                  python -u run_smore_pp_claude.py \
                      --batch_size '"${BATCH_SIZE}"' \
                      --dtype float16 \
                      --num_local_experts '"${NUM_LOCAL_EXPERTS}"' \
                      --model_dim 5120 \
                      --hidden_size 20480 \
                      --num_layers '"${NUM_LAYERS}"' \
                      --num_steps 5 \
                      --num_tokens 2048 \
                      --use_2dh \
                      --a2a_ffn_overlap_degree 4 \
                      --top '"${TOP}"' \
                      --ep_size '"${EP_SIZE}"' \
                      --pp_size '"${PP_SIZE}"' \
                      --num_pipeline_stages '"${PP_SIZE}"' \
                      --schedule '"${SCHEDULE}"' \
                      --num_microbatches '"${NUM_MICROBATCHES}"'
                ' 2>&1 | tee "${OUTPUT_FILE}"

            echo "Finished config: top=${TOP}, pp_size=${PP_SIZE}, ep_size=${EP_SIZE}, num_local_experts=${NUM_LOCAL_EXPERTS}, schedule=${SCHEDULE}"
            echo ""

        done
    done
done

echo "All 18 configurations completed."

