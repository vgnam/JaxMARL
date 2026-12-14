#!/bin/bash
# Deep ATFQ on modified predator-prey (positional observation), for a shared GPU box.
#
#   baselines/QLearning/scripts/run_mpp_atfq.sh [run ...]
#
# Runs (default: atfq_d indep_d atfq_std iql_std), one after the other in a single
# background queue under flock, resumable like run_smax_resumable.sh:
#   atfq_d         ATFQ, ordered action rule, MPP-D (afterstate assumption holds)
#   indep_d        control: plain independent Q(o, a_i) with ATFQ's inputs, networks and budget, MPP-D
#   atfq_d_friend  ATFQ, plain optimistic argmax, MPP-D
#   atfq_d_oracle  ATFQ with the env's movement rule instead of the learned model (control), MPP-D
#   atfq_std       ATFQ, ordered rule, standard MPP (assumption violated)
#   atfq_std_friend
#   iql_std        IQL (iql_rnn.py), same observation, standard MPP: the reference
#   i2q_std        I2Q (i2q_rnn.py), same observation, standard MPP
# Every run uses one network per agent (PARAM_SHARING=False), obs_type=state and the same
# gradient budget (32 steps of 8 episodes per update, LR 0.001).
#
# "Only if there is room": the queue starts a run only when some GPU has at least
# MIN_FREE_MB (default 3000) MiB free, picks the freest one, and otherwise waits
# WAIT_SLEEP seconds (default 600) and looks again, up to MAX_WAITS (default 144) times.
# JAX is told not to preallocate, so a run takes well under 2 GB.
# Env vars: PENALTY (1.0), SEED (0), NUM_SEEDS (4, vmapped), TOTAL_TIMESTEPS (preset),
# WANDB_KEY_FILE (~/.rac_wandb_key; without it runs log to stdout / JSONL only),
# WANDB_RUN_GROUP, MAX_RETRIES (5), RETRY_SLEEP (60).
set -u
source ~/miniconda3/etc/profile.d/conda.sh
conda activate jaxmarl
cd ~/JaxMARL || exit 1

PENALTY=${PENALTY:-1.0}
SEED=${SEED:-0}
NUM_SEEDS=${NUM_SEEDS:-4}
L=logs/mpp_atfq_P$PENALTY
mkdir -p "$L" checkpoints

runs=("$@")
[ ${#runs[@]} -eq 0 ] && runs=(atfq_d indep_d atfq_std iql_std)

if [ "${MPP_WORKER:-0}" != 1 ]; then
    MPP_WORKER=1 nohup flock -n "$L/queue.lock" "$0" "${runs[@]}" >> "$L/queue.log" 2>&1 &
    echo "queue ${runs[*]} pid $! (logs in $L/)"
    exit 0
fi

export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
KEY=${WANDB_KEY_FILE:-$HOME/.rac_wandb_key}
if [ -f "$KEY" ]; then
    export WANDB_API_KEY=$(cat "$KEY")
    WANDB=(WANDB_MODE=online PROJECT=dtde ENTITY=null)
else
    WANDB=(WANDB_MODE=disabled)
fi
export WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-jaxmarl-mpp-state-P$PENALTY}
STEPS=()
[ -n "${TOTAL_TIMESTEPS:-}" ] && STEPS=(alg.TOTAL_TIMESTEPS="$TOTAL_TIMESTEPS")

# index of the GPU with the most free memory if it has MIN_FREE_MB free, else nothing
free_gpu() {
    nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null |
        sort -t, -k2 -n -r | head -n 1 |
        awk -F', *' -v min="${MIN_FREE_MB:-3000}" '$2 >= min {print $1}'
}

wait_for_room() {
    local w gpu
    for w in $(seq 1 "${MAX_WAITS:-144}"); do
        gpu=$(free_gpu)
        if [ -n "$gpu" ]; then
            export CUDA_VISIBLE_DEVICES=$gpu
            return 0
        fi
        echo "[$(date '+%F %T')] no GPU with ${MIN_FREE_MB:-3000} MiB free, waiting"
        sleep "${WAIT_SLEEP:-600}"
    done
    return 1
}

run_one() {
    local r=$1 alg env args meta try
    local common=(PARAM_SHARING=False SEED="$SEED" NUM_SEEDS="$NUM_SEEDS" alg.ENV_KWARGS.penalty="$PENALTY"
        alg.ENV_KWARGS.obs_type=state SAVE_PATH=models "${STEPS[@]}" "${WANDB[@]}")
    local atfq=(baselines/QLearning/atfq_ff.py +alg=atfq_ff_mpp)
    # the references get ATFQ's gradient budget (atfq_ff_mpp.yaml), not ql_rnn_mpp's smaller one
    local same_budget=(alg.BUFFER_BATCH_SIZE=8 alg.NUM_EPOCHS=32 alg.LR=0.001 alg.LR_LINEAR_DECAY=False)
    case $r in
        atfq_d)          alg=atfq_ff_ind;        env=ModifiedPredatorPreyD; args=("${atfq[@]}" alg.MPP_D=True) ;;
        indep_d)         alg=atfq_ff_indepq_ind; env=ModifiedPredatorPreyD; args=("${atfq[@]}" alg.MPP_D=True alg.ABLATION_IQL=True alg.ALG_NAME=atfq_ff_indepq) ;;
        atfq_d_friend)   alg=atfq_ff_friend_ind; env=ModifiedPredatorPreyD; args=("${atfq[@]}" alg.MPP_D=True alg.ACT_RULE=friend alg.ALG_NAME=atfq_ff_friend) ;;
        atfq_d_oracle)   alg=atfq_ff_oracle_ind; env=ModifiedPredatorPreyD; args=("${atfq[@]}" alg.MPP_D=True alg.KINEMATICS=oracle alg.ALG_NAME=atfq_ff_oracle) ;;
        atfq_std)        alg=atfq_ff_ind;        env=ModifiedPredatorPrey;  args=("${atfq[@]}") ;;
        atfq_std_friend) alg=atfq_ff_friend_ind; env=ModifiedPredatorPrey;  args=("${atfq[@]}" alg.ACT_RULE=friend alg.ALG_NAME=atfq_ff_friend) ;;
        iql_std)         alg=iql_rnn_ind;        env=ModifiedPredatorPrey;  args=(baselines/QLearning/iql_rnn.py +alg=ql_rnn_mpp "${same_budget[@]}") ;;
        i2q_std)         alg=i2q_rnn_ind;        env=ModifiedPredatorPrey;  args=(baselines/QLearning/i2q_rnn.py +alg=i2q_rnn_mpp "${same_budget[@]}") ;;
        *) echo "unknown run $r"; return 1 ;;
    esac
    local ckpt=checkpoints/P$PENALTY
    meta=$ckpt/${alg}_${env}_seed${SEED}/meta.json
    for try in $(seq 1 "${MAX_RETRIES:-5}"); do
        if grep -q '"finished": true' "$meta" 2>/dev/null; then
            echo "[$(date '+%F %T')] $r finished"
            return 0
        fi
        wait_for_room || { echo "[$(date '+%F %T')] $r: no room on any GPU, giving up"; return 1; }
        echo "[$(date '+%F %T')] start $r on GPU $CUDA_VISIBLE_DEVICES (attempt $try)"
        python "${args[@]}" "${common[@]}" CHECKPOINT_DIR="$ckpt" >> "$L/$r.log" 2>&1
        echo "[$(date '+%F %T')] $r exited with code $?"
        grep -q '"finished": true' "$meta" 2>/dev/null || sleep "${RETRY_SLEEP:-60}"
    done
    echo "[$(date '+%F %T')] $r gave up after ${MAX_RETRIES:-5} attempts"
    return 1
}

for r in "${runs[@]}"; do
    run_one "$r"
done
echo "[$(date '+%F %T')] queue done"
