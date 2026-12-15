# port_g5, 14 Dec: vLLM never became healthy

A10G (g5.xlarge), image ami-0b8b3c5e10e5773e8, lazily loaded disk. Both the boot with
the shipped L40S caches and the stock boot stopped at start-up with:

    ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (72)

after "Model loading took 17.57 GiB" and "Available KV cache memory: 1.28 GiB"
(--gpu-memory-utilization 0.95, --max-model-len 4096). A setting of ours, not the
compile cache: the rerun passes --max-num-seqs 16. Reading the model from the lazily
loaded disk took 2545 s. port_g5.rebuilt.txt lists 982 Triton and 9 FlashInfer cache
files written on the A10G before the failure: the L40S Triton cache was rebuilt there,
not reused.
