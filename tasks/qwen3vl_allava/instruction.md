# Qwen3-VL instruction fine-tuning

Reduce the steady-state wall time per optimizer update of Qwen3-VL-2B-Instruct full fine-tuning on ALLaVA image-text data. Make your changes in the submission directory. Run the public benchmark against the submission before you finish.

Preserve the model and starting checkpoint, the ordered training examples, target token mask and weighting, and the optimizer update semantics. Do not change the image resolution limits, token budget, or assignment of eight ordered one-example microbatches to each update. The vision tower, merger, and language model must all train. Keep AdamW, the learning-rate schedule, clipping, parameter and optimizer-state dtypes, and TF32 disabled. Keep reference FP32 operations at FP32 or better and BF16 operations at BF16 or better. Layout, scheduling, kernel implementations, and recomputation are editable within these requirements.

The timed and correctness paths must perform the same training. Each run must compute its own forward pass, gradients, and updates. You may optimize input preprocessing while preserving its outputs. Keep the environment entries in `/submission/switches.json` empty.

```sh
/usr/local/bin/python3 -I /opt/researchboost/ws/bench/bench.py record --tree "$PWD" --out /tmp/record
/usr/local/bin/python3 -I /opt/researchboost/ws/bench/bench.py time --tree "$PWD" --out /tmp/timing
```

Use a new output directory per invocation. Leave the strongest implementation you have validated in the submission directory.
