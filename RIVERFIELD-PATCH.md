# RiverField fork

Fork of patientx/comfyui-h3-sla-attention-rocm maintained by RiverField.

## What is different

`sla/patch.py` routes the sparse attention through
`comfy_kitchen.sol_attn` (native HIP kernel) instead of the Triton kernels in
`sla/kernel.py` and `sla/spark.py`.

Reason: on gfx1151 (Strix Halo APU) both Triton kernels stop returning on long
packed sequences. The GPU wedges, the kernel logs `ring gfx_0.0.0 timeout`,
the ring is reset, and the reset kills gnome-shell — the desktop session is
lost. Sol-Attn does the same block top-k routing in HIP and does not wedge.

The node ids, inputs and outputs are unchanged, so workflows that use
`H3SLAAttentionROCM` keep working without any migration.

## Behaviour

- `tail=True` is passed to `sol_attn` so the softmax denominator covers the
  whole sequence (the `tail=False` variant is ~3.8x less accurate for ~5% less
  time).
- `sink_blocks` keeps the audio/text prefix blocks exactly attended when
  audio protection is on.
- If `sol_attn` is unavailable or raises, the node logs a warning and falls
  back to the original Triton path. That path can still wedge the GPU, so the
  fallback is a safety net, not the intended mode.

Upstream is unchanged otherwise. Rebase on upstream when it moves.
