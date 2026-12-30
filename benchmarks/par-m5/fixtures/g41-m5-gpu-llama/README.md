# g41/m5-gpu-llama boundary capture

Synthetic boundary capture for the GPU Compute AI receipt gate. Both paired
Omarchy/macOS ratios are exactly the 101.3% target: the 512-token prompt uses
1013/1000 tokens/s and the 128-token generation 101.3/100 tokens/s. The
Omarchy gpu.json names the G17C behind Borealis, every layer offloaded and
the device reopened; none of it is a hardware measurement.
