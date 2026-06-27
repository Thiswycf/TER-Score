# !/bin/bash

echo "Starting experiments..."

# nas_methods=('ER' 'ER+conn' 'ER+dist' 'ER+PR' 'ER+deg')
nas_methods=('ER')
# nas_methods=('az_nas' 'vkdnw' 'zico' 'near' 'swap')
# nas_methods=('zico' 'near')
# nas_methods=('XAZ' 'XAZT' 'XMeCo_opt' 'XMeCo_optT')
# nas_methods=('TER_ana')
# nas_methods=('ER' 'MeCo_opt' 'NASWOT' 'swap' 'near' 'zico' 'params'  'gradnorm')
# nas_methods=('az_nas' 'zen' 'flops' 'SynFlow' 'te_nas' 'ntkt')
# nas_methods=('ER+PR')
lowest_accs=(0)
# lowest_accs=(94.0 94.1 94.2 94.3 94.4 94.5)
available_gpus=(7)  # available GPU list
batch_sizes=(16)
# batch_sizes=(4 8 32 64)
gpu_count=${#available_gpus[@]}  # GPU number
max_processes=$((1 * gpu_count))  # maximum number of concurrent processes

# sleep 4h # Use with caution!!! Otherwise it will be hard to turn off
# Traverse all combinations
for bs in "${batch_sizes[@]}"; do
    for lowest_acc in "${lowest_accs[@]}"; do
        for nm in "${nas_methods[@]}"; do
            # Wait until the current number of processes is less than max_processes
            while [ $(jobs -r | wc -l) -ge $max_processes ]; do
                sleep 1
            done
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

            python nb301.py --gpu $gpu --bs $bs --nm $nm --lowest_acc $lowest_acc --N 100000 &
            # python nb301.py --gpu $gpu --bs $bs --nm $nm &
            # python nb301.py --gpu $gpu --bs $bs --nm $nm --lowest_acc $lowest_acc --N 2000 &
            # python nb301.py --gpu $gpu --bs $bs --nm $nm --ri &
        done
    done
done



# Wait for all background tasks to complete
wait

echo "All experiments completed!"

# bash scripts/nb301.sh