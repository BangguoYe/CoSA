# Rethinking Quantized Fine-Tuning in Foundation Models: A Code-Scale Perspective

This is the official implementation repository for **Rethinking Quantized Fine-Tuning in Foundation Models: A Code-Scale Perspective**.

## Abstract

*Quantized low-rank adaptation (QLoRA) is a parameter-efficient fine-tuning method that trains a high-precision task adapter on a frozen low-bit backbone. Merging the adapter simplifies deployment, but the mismatch between mixed-precision training and inference with re-quantized weights can lower task performance. To understand why task loss can rise or fall, we split the merge displacement into components tangent and normal to the manifold of fixed-rank adapter updates. A signed loss identity separates first-order directional effects from curvature along the merge path. We then decompose the task-loss gap to the full-precision optimum into quantization-resolution, code-selection, and scale-optimization errors. Within a given format, the codes determine which weights are reachable by varying the scales. Based on these observations, we propose Code-Conditioned Scale Adaptation (CoSA), which selects pretrained or adapter-merged codes and keeps them fixed while optimizing the group scales with full or low-rank updates. Across tasks on RoBERTa, ViT, Qwen, and Llama, CoSA improves average task scores over re-quantized adapter baselines when initialized with pretrained codes and over continued training of the corresponding adapters when initialized with merged codes. These results show that task performance with low-bit weights depends on both the choice of quantization codes and how their associated scales are optimized.*

### Method Overview

![Overview of CoSA: code selection, Full and Rank-k scale updates, and native decoding](cosa_overview.png)

*Overview of CoSA from the paper. Pretrained or merged codes stay fixed while their group scales are adapted with Full or Rank-k parameters.*

CoSA keeps the selected quantization codes fixed and adapts their group scales:

$$
S_\theta = S_{\mathrm{ref}} \odot m(\kappa_s P_\theta),
\qquad W_\theta = \mathcal{D}(C_{\mathrm{ref}}, S_\theta).
$$

- **Full:** learn every entry of the scale-update field.
- **Rank-k:** represent that field with two low-rank factors.
- **Base / Merged:** start from pretrained codes or an already merged and re-quantized model, respectively. Codes and reference scales always come from the same starting model.

The field starts at zero, so the initial scale multiplier is one. After training, the learned scales can be stored with the original codes for adapter-free deployment.

## Installation

**1. Create and activate an environment:**

```bash
conda create -n cosa python=3.10 -y
conda activate cosa
```

**2. Install PyTorch for your CUDA environment:**

The implementation uses PyTorch 2.3.0. For CUDA 11.8:

```bash
python -m pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu118
```

**3. Install dependencies from the repository root:**

```bash
python -m pip install -r requirements.txt
```

The requirements include PEFT 0.18.1, Transformers 4.51.0, bitsandbytes 0.43.2, and Triton 2.3.0 for packed CUDA execution on Linux. A working CUDA driver and compatible Triton compiler toolchain are required for GPU execution.

Run Python from this repository's root so that `from cosa import ...` resolves the local source. For scripts located elsewhere, add the repository root to `PYTHONPATH`:

```bash
export PYTHONPATH="/path/to/CoSA-v2${PYTHONPATH:+:$PYTHONPATH}"
```

## Usage

CoSA offers two implementations of the same scale parameterization. **Choose one configuration below**, then use the common injection call. `mode` selects Full or Rank-k; `implementation` independently selects PEFT-like or packed execution. Both implementations support both modes.

### PEFT-like Implementation

`implementation="peft"` is the default. It evaluates the frozen quantized backbone and adds a separate scale-correction output. The Full field or Rank-k factors determine the correction, and dropout, if enabled, acts only on that correction branch. The returned model retains the PEFT wrapper.

```python
from cosa import CoSAConfig

config = CoSAConfig(
    mode="full",             # "full" or "rank"
    implementation="peft",  # Original two-branch execution
    rank=8,
    alpha=16.0,
    dropout=0.0,
)
```

### Packed Implementation

`implementation="packed"` constructs the effective group scales, decodes the fixed packed NF4 codes, and evaluates a single linear branch. Its custom backward reduces weight gradients within each quantization group to obtain scale gradients. This removes the separate correction computation and the PEFT dispatch wrapper, while retaining the same trainable scale field or factors and any declared task head.

```python
from cosa import CoSAConfig

config = CoSAConfig(
    mode="full",               # "full" or "rank"
    implementation="packed",  # Optimized single-branch execution
    rank=8,
    alpha=16.0,
    dropout=0.0,                # Required for packed execution
)
```

Packed execution uses BF16 or FP32 on a single device and requires `dropout=0`. Keep trainable scale parameters in FP32 and use autocast for mixed precision. The CUDA path uses Triton; CPU execution is a mathematical reference. It creates dense temporaries for the current layer, but does not retain a dense coefficient matrix for the whole model. Decoding and GEMM are separate operations, and speed depends on the model and workload.

### Switching and Injecting CoSA

**To select the other implementation, change `implementation` before calling `get_cosa_model`.** Load and place the quantized starting model first, prepare it for k-bit training, inject CoSA, and then create the optimizer:

```python
from peft import prepare_model_for_kbit_training
from cosa import get_cosa_model

# model is an already loaded NF4 model on the intended device.
# config is ONE of the configurations above.
model = prepare_model_for_kbit_training(model)
model = get_cosa_model(
    model,
    config,
    target_modules=["q_proj", "v_proj"],
    task_type="CAUSAL_LM",
)

# Create the optimizer and start your training loop after injection.
```

Choose target projection names for your architecture. Use `task_type="SEQ_CLS"` for a supported text classifier or omit `task_type` for a generic model. Passing `modules_to_save=["classifier"]` keeps a classification head trainable and saves it with the scale parameters.

To start a run with the other implementation, reload the same quantized starting model and repeat the preparation and injection steps with the new setting. Changing `model.cosa_config.implementation` after injection does **not** replace its layers. Create a new optimizer after constructing the selected implementation. Checkpoints record their implementation, and `load_adapter` restores that implementation; cross-implementation checkpoint or optimizer-state conversion is not provided.

| Property | PEFT-like | Packed |
|---|---|---|
| Configuration | `implementation="peft"` | `implementation="packed"` |
| Linear computation | Frozen base plus scale correction | One effective-weight branch |
| Trainable parameters | Relative Full field or Rank-k factors | The same relative field or factors |
| Adapter dropout | Applies to the correction branch | Must be zero |
| Returned model | PEFT wrapper with CoSA layers | Underlying model with packed CoSA layers |
| CUDA backend | bitsandbytes and PyTorch | Triton decoding/reduction and PyTorch GEMM |

Both implementations support NF4 with groups of 64 and complete groups within each weight row. With zero dropout, their expressions are algebraically equivalent; BF16 rounding and gradient precision differ, so identical training trajectories are not guaranteed.

### Scale Configuration

The field coefficient is `alpha / rank` in **both** modes. In Rank-k, `rank` also sets the factor size; in Full, it does not reduce the number of field entries.

The default map is `scale_map="bounded_positive_tanh"`, with $m(z)=\exp(b\tanh(z/b))$ and `scale_log_bound=log(3)`. The other choices are `legacy_linear`, with $m(z)=1+z$, and `positive_exp`, with $m(z)=e^z$.

### Saving and Deployment

| Function | Purpose |
|---|---|
| `save_adapter(model, directory)` | Save trainable scales/factors and any declared task head |
| `load_adapter(base_model, directory)` | Restore onto the matching, prepared quantized starting model |
| `bake_scales(model)` | Return `(quantized_model, report)` with learned scales and unchanged code bytes |

CoSA checkpoints record the implementation and bind to the quantized reference. Supply the matching Base or Merged model when loading; checkpoints do not include backbone weights or optimizer state. Use these helpers for both implementations.

`bake_scales` modifies the supplied model, removes its CoSA modules, and returns an evaluation model. It expands nested scale statistics to FP32 without re-quantizing codes. Use this function for deployment rather than PEFT's `merge_and_unload()`.

## Release Roadmap

- Enriching the codebase and documentation.
- Add examples and support more scenarios.
- Add baseline implementations.

## Acknowledgements

Our implementation builds on [PyTorch](https://github.com/pytorch/pytorch), [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft), [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes), and [Triton](https://github.com/triton-lang/triton). We thank their authors and contributors.

Released under the [Apache-2.0 license](LICENSE).
