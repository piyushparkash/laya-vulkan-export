# Laya on mobile GPUs via ExecuTorch Vulkan

Export recipe + fix getting [Laya](https://huggingface.co/convaiinnovations/laya) (a 421M-param
ModernBERT-based decision model) running with full GPU delegation on real Android phones via
[PyTorch ExecuTorch](https://github.com/pytorch/executorch)'s Vulkan backend -- including on
GPUs that don't support `storageBuffer8BitAccess`, where the export otherwise fails outright.

Compiled `.pte` model files are at [killbanhar/laya-vulkan-export](https://huggingface.co/killbanhar/laya-vulkan-export) on Hugging Face.

## Results

Full Vulkan GPU delegation (62/63 top-level partitions on-GPU, only tiny mask-construction ops
fall back to CPU), confirmed on two real phones over wireless ADB with a natively-built
`executor_runner`, 10-iteration benchmarks:

| GPU | Phone | Steady-state inference | Notes |
|---|---|---|---|
| Arm Mali-G72 (Bifrost) | Samsung Galaxy M31 | ~3.86 s | Has `storageBuffer8BitAccess`; needed only the upstream barrier-bug fix (below) |
| Qualcomm Adreno 619 | OnePlus CPH2467 | ~5.9 s (iters 2-10 avg; iter 1 was 3.85s, model/shader warmup varies) | Lacks `storageBuffer8BitAccess`; needed the bool-mask fix in this repo |

Model load (first run, includes shader compilation): ~26 s on the Adreno 619.

As far as we're aware this is the first public report of a 400M+ parameter transformer decision
model running with full GPU delegation on a sub-$200 Android phone via ExecuTorch Vulkan.

## Problem 1: Mali-G72 `VK_ERROR_DEVICE_LOST`

A GLSL `barrier()` call inside non-uniform control flow crashed Mali-G72 (Bifrost) with
`VK_ERROR_DEVICE_LOST`. Already fixed upstream: [pytorch/executorch#22325](https://github.com/pytorch/executorch/issues/22325),
fixed by [#22326](https://github.com/pytorch/executorch/pull/22326)/[#22348](https://github.com/pytorch/executorch/pull/22348),
merged into `main` as commit `2512896c`. Just build against current `main` (or anything after
that commit) and this one doesn't need any local patching. We independently reproduced it and
confirmed the fix on real Mali-G72 hardware.

## Problem 2: bool tensors and `storageBuffer8BitAccess`

Vulkan textures have no bool pixel format, so any `torch.bool`-dtype tensor that's a real graph
*value* (not a compile-time constant) is unconditionally resolved to **buffer** storage by
ExecuTorch's Vulkan backend -- this isn't the usual texture/buffer storage-type heuristic, bool
is a hard special case (`backends/vulkan/runtime/VulkanBackend.cpp`, the
`VulkanBackend::init()` check around the comment "Vulkan bool buffer tensors require 8-bit
storage buffer support"). Buffer-storage bool tensors need the Vulkan `storageBuffer8BitAccess`
feature (`VK_KHR_8bit_storage`, core since Vulkan 1.2, mandatory only from 1.4). Adreno 619
reports Vulkan 1.1.192 and doesn't have it, so loading the model fails immediately:

```
Vulkan bool buffer tensors require 8-bit storage buffer support
Init failed for backend VulkanBackend: 0x10
```

This was added deliberately and correctly in [pytorch/executorch#23246](https://github.com/pytorch/executorch/pull/23246)
(it fixed a worse, silent correctness bug) -- so this isn't a bug to fix upstream, just a
constraint to export around.

### Where the bool tensor actually comes from

Not an obvious culprit. HuggingFace Transformers' shared `masking_utils.py` builds ModernBERT's
SDPA attention mask as bool internally (`sdpa_mask()`'s own docstring: "Create a 4D boolean
mask... True indicates attend"), fed straight into `scaled_dot_product_attention` as the
`attn_mask=` keyword argument. There's also an *earlier* internal 2D bool cast
(`_preprocess_mask_arguments`, `attention_mask.to(dtype=torch.bool)`) used purely during mask
construction -- this one persists as a shared multi-consumer graph value and is what actually
reaches the Vulkan backend (confirmed via `ET_LOG` instrumentation showing the exact failing
tensor: `dims=[batch, seq_len]`).

Two more bool tensors come from the model's own masking code
(`laya.common`: a key-padding mask and a marker-position mask), fixed in `patches/laya_common.patch`.

### What does NOT fix it (tried, rejected)

- **Patching the early bool cast in `masking_utils.py` directly** (keeping `attention_mask` as
  int64 instead of bool through the combinator pipeline) is **not safe**: `_ignore_causal_mask_sdpa`'s
  `~` on a non-bool tensor is bitwise-complement, not logical negation (silent wrong answer, not
  a crash), and both `eager_mask`'s `torch.where(mask, ...)` and `F.scaled_dot_product_attention`
  itself hard-require a literal bool (or float) mask dtype downstream.
- **Switching `attn_implementation` to `"eager"`**: `eager_mask()` just calls `sdpa_mask()`
  internally and converts to float at the very last step -- same bool tensor, same crash. It also
  separately collapsed Vulkan partition count from 62 to 7 (an unrelated FX
  `CapabilityBasedPartitioner` global-horizontal-fusion fragmentation effect, not an op-support
  issue) for zero benefit.
- **Building a 4D float mask upfront and passing it directly**, exploiting `masking_utils.py`'s
  "already 4D, return as-is" early exit: doesn't work for ModernBERT specifically, because it's a
  hybrid local/global attention model (alternating full and sliding-window layers) and the
  sliding-window mask builder has the *same* unconditional 4D early-exit with zero sliding-window
  logic applied -- passing one shared tensor silently disables the sliding-window restriction on
  local layers.
- **Hand-rolling a `VulkanPartitioner` subclass overriding `is_node_supported`** to exclude bool
  nodes: has zero effect. `VulkanPartitioner` is `@final`; the actual per-node dtype check is done
  by `VulkanSupportedOperators.is_node_supported`, a *different* class instantiated fresh inside
  `partition()` on every call -- not reachable by subclassing `VulkanPartitioner`.

### What actually works

Two independent, complementary fixes:

1. **`patches/modeling_modernbert.patch`** -- after `create_bidirectional_mask`/
   `create_bidirectional_sliding_window_mask` build the (bool) masks, convert them to additive
   float (`torch.where(mask, 0.0, torch.finfo(dtype).min)`) right there. `scaled_dot_product_attention`
   accepts a float additive mask exactly as well as a bool one. `patches/laya_common.patch` does
   the same for the model's own two masks.
2. **`VulkanPartitioner`'s own built-in dtype exclusion** -- the correct way to keep any
   remaining bool-touching node off Vulkan (falls back to CPU for just those ops, Vulkan handles
   everything else): `VulkanPartitioner(unsupported_dtypes={torch.bool})` on current
   executorch, or `VulkanPartitioner(compile_options={"skip_bool_tensors": True})` on older
   installs (check `inspect.signature(VulkanPartitioner.__init__)` -- `compile_options` is older
   and only checks a node's own I/O and direct `args`, not `kwargs`, so apply patch (1) too rather
   than relying on it alone).

Together: 62/63 partitions still delegate to the GPU, model loads and runs correctly on hardware
lacking `storageBuffer8BitAccess`.

Fix (1) has been upstreamed: [huggingface/transformers#52034](https://github.com/huggingface/transformers/pull/52034).
`patches/modeling_modernbert.patch` reflects the exact version in that PR (guarded to 4D tensors
only, so it doesn't affect FlashAttention-2's unrelated 2D mask) -- once merged, that patch step
won't be needed on a recent enough `transformers` install.

## Applying this

1. Build/clone ExecuTorch at or after commit `2512896c` (has the Mali barrier-bug fix).
2. Apply `patches/modeling_modernbert.patch` to your installed
   `transformers/models/modernbert/modeling_modernbert.py`, and `patches/laya_common.patch` to
   your installed `laya/common.py` (`patch -p0 --backup < patches/<file>.patch`, run from inside
   each package's directory, or apply by hand -- they're short).
3. Run `export_vulkan.py` (adjust `MODEL_DIR` to your local Laya checkpoint).
4. Push the resulting `laya_vulkan.pte` plus a Vulkan-enabled `executor_runner` to a device over
   ADB and run as usual.

## License

This repo's own code (export script, patches, this writeup): MIT.

Laya's weights and `laya` package are Apache-2.0 (Convai Innovations) -- see the
[model card](https://huggingface.co/convaiinnovations/laya). The compiled `.pte` files in the
companion HF repo are a derived/compiled form of those Apache-2.0 weights, redistributed under
the same license with attribution.

If you use Laya, consider citing the original paper (see the model card's citation section).
