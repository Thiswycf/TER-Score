#!/bin/bash
# bash scripts/tnb101.sh

echo "Starting experiments..."

# nas_methods=('ER' 'ER+conn' 'ER+dist' 'ER+PR' 'ER+deg')
# nas_methods=('ER')
# nas_methods=('az_nas' 'vkdnw')
nas_methods=('az_nas')
# nas_methods=('SynFlow')
# nas_methods=('gradnorm')

# search_spaces=('micro' 'macro')  # Search space array
# search_spaces=('micro')  # Search space array
search_spaces=('macro')  # Search space array

# datasets=('autoencoder' 'class_scene' 'class_object' 'normal')  # 2 encoding and decoding 2 classification task dataset
# datasets=('jigsaw' 'segmentsemantic' 'room_layout')  # other datasets except above
# datasets=('jigsaw' 'autoencoder' 'class_scene' 'class_object' 'segmentsemantic' 'normal' 'room_layout')  # All datasets
# datasets=('class_scene' 'class_object')
# datasets=('segmentsemantic' 'room_layout' 'jigsaw')
datasets=('jigsaw')

available_gpus=(0)  # available GPU list
gpu_count=${#available_gpus[@]}  # GPU number
max_processes=$((3 * gpu_count))  # maximum number of concurrent processes

# sleep 2h # Use with caution!!! Otherwise it will be hard to turn off
# Traverse all combinations
for nm in "${nas_methods[@]}"; do
    for ss in "${search_spaces[@]}"; do
        for ds in "${datasets[@]}"; do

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
            
            python tnb101.py --gpu $gpu --bs 16 --nm $nm --ss $ss --ds $ds --seed 42 &

        done
    done
done

# Wait for all background tasks to complete
wait

echo "All experiments completed!"

# bash scripts/tnb101.sh