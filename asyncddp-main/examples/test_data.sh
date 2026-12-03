export BLUEFOG_WIN_ON_GPU=1
export BLUEFOG_LOG_LEVEL=DEBUG
# export BLUEFOG_MPI_THREAD_LEVEL=3

CUDA_VISIBLE_DEVICES=0,1  bfrun -np 2  --network-interface eno1 \
     python test_data.py 