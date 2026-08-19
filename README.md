# MiniQuant

A from scratch build of LLM weight quantization, taken all the way from a single tensor to a real, bit packed, DPO aligned checkpoint of a Hugging Face model. No quantization library used for the core logic, the quantizer, the calibration methods, and the bit packing are all hand written.

## How it is structured

Each chapter builds directly on the last.

### Ch2, bit width fundamentals

Wrote uniform affine quantize/dequantize from scratch (`quant.py`), both symmetric and asymmetric modes. Swept bit widths from 8 down to 2 bits on random data and measured mean absolute reconstruction error.

![Quantization error vs bit width](ch2_error_vs_bits.png)

### Ch3, granularity

Implemented per tensor, per channel, and group wise quantization from scratch. Built synthetic weight matrices with injected outliers (1% of values scaled 25x) to mimic real LLM weight distributions, and measured how much granularity actually helps once outliers are present.

![Granularity ladder](ch3_granularity.png)

### Ch4, calibration

Implemented three ways to choose the clipping range: naive min-max, percentile clipping, and MSE-optimal range search. On a heavy tailed synthetic distribution, naive min-max turned out badly suboptimal compared to a properly calibrated clip.

![Calibration sweet spot](ch4_calibration.png)

### Ch5, applying it to a real LLM

Vectorized the group wise quantizer, then quantized every Linear layer of Qwen2.5-0.5B-Instruct and evaluated perplexity on WikiText-103 across 6 configurations:

| Config | Size | Perplexity |
|---|---|---|
| fp16 baseline | 715.7 MB | 14.550 |
| int8 group-128 | 369.0 MB | 14.526 |
| int4 per-tensor minmax | 178.9 MB | 54,526,092 |
| int4 per-tensor, 99.9th pct clip | 178.9 MB | 6,311.669 |
| int4 per-channel | 180.1 MB | 26.468 |
| int4 group-128 | 190.1 MB | 17.320 |

Naive per-tensor int4 completely breaks the model, a single outlier in the weight matrix blows up the shared scale for the whole tensor. Group wise quantization recovers almost all of the quality loss. Also benchmarked against production `bitsandbytes` NF4 quantization (15.821 ppl) as an external sanity check, the from scratch group-128 implementation landed in the same range as a real production library.

### DPO alignment on the quantized model

Attached a LoRA adapter (rank 16, targeting all attention and MLP projection matrices) to the int4 quantized model and ran DPO fine tuning with TRL's `DPOTrainer` on 3,000 preference pairs, aligning the model after quantization rather than before.

### Capstone, real bit packing

Went beyond fake quantization (int4 values stored in fp16 slots, standard for research and evaluation) to actually packing two 4 bit codes into a single byte, plus fp16 per group scale and zero point. Verified the packed representation reconstructs the weights bit exact, saved it to disk, reloaded it, reattached the DPO adapter, and generated real output, proving a genuine packed file to working model round trip with no fp16 download required.

### Capstone, full evaluation

A 4 arm comparison, fp16 baseline, int4 with no alignment, int4 plus DPO, and a 3x larger unquantized reference model (Qwen2.5-1.5B-Instruct), judged by Qwen2.5-7B-Instruct as an LLM judge over 50 held out prompts, each pairwise comparison run in both orders to control for position bias.

| Arm | Perplexity | Avg response length | Size |
|---|---|---|---|
| fp16 baseline | 13.502 | 111 words | 715.7 MB |
| int4, no alignment | 16.024 | 103 words | 190.1 MB |
| int4 + DPO | 15.924 | 109 words | 190.1 MB |
| 1.5B reference (fp16) | 9.080 | 104 words | 2,620.4 MB |

Head to head win rates (int4 + DPO vs each opponent, judged by an LLM):

* vs int4 with no alignment: **54.0%**, DPO measurably improved preference alignment
* vs the fp16 baseline: **44.0%**, the aligned quantized model nearly matches full precision despite being about 3.8x smaller
* vs the 1.5B reference model: **38.0%**, wins over a third of judgments against a model roughly 3x its size

DPO's effect on perplexity was essentially neutral (-0.1), alignment did not hurt fluency.

## Datasets

* `Salesforce/wikitext` (`wikitext-103-raw-v1` and `wikitext-2-raw-v1`), used for perplexity evaluation
* `HuggingFaceH4/ultrafeedback_binarized`, the `train_prefs` split (3,000 pairs) used for DPO training, and the separate, disjoint `test_prefs` split used as the LLM judge evaluation prompts, no overlap between the two

## Models

* Qwen2.5-0.5B-Instruct, the model being quantized and aligned
* Qwen2.5-1.5B-Instruct, larger reference model for the size comparison
* Qwen2.5-7B-Instruct (itself loaded in 4 bit), used purely as the LLM judge

## Stack

Python, PyTorch, Hugging Face transformers / datasets / peft / trl, bitsandbytes (comparison baseline and judge model loading), matplotlib

## Notes

This was a learning project, all quantization and calibration logic in Ch2 to Ch4 is implemented from first principles before being applied to a real model in Ch5 onward. Evaluation numbers come from a single run on a single Colab/Kaggle T4 GPU, not averaged across seeds.
