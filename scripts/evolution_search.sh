# conda activate TER-NAS
# python evolution_search.py --ss nb301 --gpu 1 --nm TER --log_freq 1
# bash scripts/evolution_search.sh

#!/bin/bash

echo "Starting experiments..."

# num_popus=(1000)
num_popus=(500) # nb301
# num_popus=(100) # nb201
# nas_methods=('ER' 'ER+conn' 'ER+dist' 'ER+PR' 'ER+deg')
nas_methods=('ER+PR')
# nas_methods=('MeCo_opt' 'NASWOT' 'swap' 'near' 'zico' 'zen')
# nas_methods=('jacob_cov') # random input is necessary for jacob_cov
datasets=('cifar10')
# datasets=('cifar100' 'ImageNet16-120')
# available_gpus=(6 0 1 7 2)  # available GPU list
available_gpus=(6 0)  # available GPU list
gpu_count=${#available_gpus[@]}  # GPU number
max_processes=$((1 * gpu_count))  # maximum number of concurrent processes
seeds=(111 222)
# seeds=(42 43 44 45 46)

# Traverse all combinations
for seed in "${seeds[@]}"; do
    for ds in "${datasets[@]}"; do
        for nm in "${nas_methods[@]}"; do

            # Wait until the current number of processes is less than max_processes
            while [ $(jobs -r | wc -l) -ge $max_processes ]; do
                sleep 1
            done
            sleep 3

            # Count the number of tasks on each GPU and select the least busy GPU
            declare -A gpu_tasks
            for g in "${available_gpus[@]}"; do
                gpu_tasks["gpu$g"]=0
            done    
            # Count the number of tasks currently on each GPU
            for pid in $(jobs -p); do
                gpu_used=$(ps -o args= $pid | sed -n 's/.*--gpu \([0-9]\+\).*/\1/p')
                if [ -n "$gpu_used" ]; then
                    ((gpu_tasks["gpu$gpu_used"]++))
                fi
            done
            # Find the GPU with the least number of tasks
            min_tasks=9999
            for g in "${available_gpus[@]}"; do
                if [ ${gpu_tasks["gpu$g"]} -lt $min_tasks ]; then
                    min_tasks=${gpu_tasks["gpu$g"]}
                    gpu=$g
                fi
            done

            # python evolution_search.py --gpu $gpu --nm $nm --log_freq 1 --seed $seed --ds $ds --ss tss &
            # python evolution_search.py --gpu $gpu --nm $nm --log_freq 1 --seed $seed --ds $ds &
            python evolution_search.py --gpu $gpu --nm $nm --log_freq 1 --seed $seed --ds $ds --es_mutat_mode mutation_only &

        done
    done
done

# Wait for all background tasks to complete
wait

echo "All experiments completed!"

# conda activate TER-NAS
# bash scripts/evolution_search.sh
