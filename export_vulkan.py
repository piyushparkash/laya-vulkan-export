"""Export the Laya decision model (https://huggingface.co/convaiinnovations/laya) through
ExecuTorch's VulkanPartitioner, producing a .pte that runs with full GPU delegation on real
mobile Vulkan hardware -- including GPUs that lack storageBuffer8BitAccess (e.g. Qualcomm
Adreno 619), via a two-part fix:

1. patches/modeling_modernbert.patch and patches/laya_common.patch convert the model's internal
   bool-dtype attention/padding masks to additive float masks, and
2. VulkanPartitioner(compile_options={"skip_bool_tensors": True}) excludes any node that still
   touches a bool tensor from GPU delegation, falling back to CPU for just those few ops.

Apply the patches to your installed `transformers` and `laya` packages before running this
(see README.md for exact paths and `patch -p0` invocation). Confirmed working with full Vulkan
delegation (62/63 top-level partitions) on real hardware: Arm Mali-G72 and Qualcomm Adreno 619.
See README.md for the full writeup and benchmark numbers.
"""
import json
import os

import torch
from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
from executorch.exir import to_edge_transform_and_lower
from torch.export import export

from laya.agent import Agent

MODEL_DIR = "model"

agent = Agent(MODEL_DIR, compile=False, device="cpu")
model = agent.model
model.eval()

# ExecuTorch's Vulkan native_layer_norm requires a non-None bias. ModernBERT's LayerNorm
# modules are bias-free by design; an all-zero bias is mathematically identical to no bias,
# so give each affected module one instead of patching the Vulkan backend itself.
patched_layernorms = 0
for module in model.modules():
    if module.__class__.__name__ == "LayerNorm" and getattr(module, "bias", "unset") is None:
        module.bias = torch.nn.Parameter(torch.zeros_like(module.weight), requires_grad=False)
        patched_layernorms += 1
print(f"Patched {patched_layernorms} bias-free LayerNorm modules with a zero bias", flush=True)

batch, seq_len, num_markers = 2, 16, 2
generator = torch.Generator().manual_seed(0)
input_ids = torch.randint(0, 100, (batch, seq_len), generator=generator, dtype=torch.long)
attention_mask = torch.ones((batch, seq_len), dtype=torch.long)
marker_pos = torch.arange(1, num_markers + 1, dtype=torch.long).repeat(batch, 1)
marker_mask = torch.ones((batch, num_markers), dtype=torch.int8)
attention_mask[1, seq_len - 1:] = 0
marker_mask[1, -1] = 0
qtype = torch.arange(batch, dtype=torch.long) % 4
example_inputs = (input_ids, attention_mask, marker_pos, marker_mask, qtype)

print("Tracing with torch.export ...", flush=True)
exported = export(model, example_inputs, strict=False)
print("torch.export OK", flush=True)

# `unsupported_dtypes={torch.bool}` is the current executorch API for this; older installs
# (as of Dec 2026) expose the same mechanism as `compile_options={"skip_bool_tensors": True}`.
# Check `inspect.signature(VulkanPartitioner.__init__)` and use whichever your version has.
partitioner = VulkanPartitioner(compile_options={"skip_bool_tensors": True})
print("Lowering with VulkanPartitioner(skip_bool_tensors=True) ...", flush=True)
lowered = to_edge_transform_and_lower(exported, partitioner=[partitioner])
print("Lowering done", flush=True)

exec_program = lowered.to_executorch()
program = exec_program.exported_program()

delegate_calls = 0
cpu_ops = {}
for node in program.graph.nodes:
    if node.op == "call_function":
        name = str(node.target)
        if "executorch_call_delegate" in name or "delegate" in name.lower():
            delegate_calls += 1
        elif "call_delegate" not in name:
            cpu_ops[name] = cpu_ops.get(name, 0) + 1

report = {
    "delegate_calls_in_top_graph": delegate_calls,
    "non_delegate_call_function_nodes": sum(cpu_ops.values()),
    "cpu_op_breakdown": cpu_ops,
}
print(json.dumps(report, indent=2))

out_path = "laya_vulkan.pte"
with open(out_path, "wb") as handle:
    handle.write(exec_program.buffer)
print(f"WROTE {out_path} ({len(exec_program.buffer)} bytes)", flush=True)
