<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Which weight width to use

Start with 6 bits. Results on Qwen3-1.7B with GPTQ, one scale per output channel and the folded rotation, as KL divergence from the FP32 model (lower is better), computed with the compiler's emulator:

| Weights | WikiText-2 | Chat | Held-out chat |
| --- | ---: | ---: | ---: |
| 4 bits | 0.184 | 0.135 | 0.181 |
| 5 bits | 0.095 | 0.055 | 0.083 |
| 6 bits | 0.057 | 0.022 | 0.052 |
| 7 bits | 0.047 | 0.020 | 0.042 |
| 8 bits | 0.047 | 0.019 | 0.040 |
| 6 bits, two activation planes in the feed-forward block | 0.026 | 0.011 | 0.021 |

llama.cpp's Q4_K_M, at 5.12 bits per weight with FP32 activations, scores 0.111, 0.183 and 0.115. With 2-bit weights the models we tried break.

Whole Qwen3-1.7B packs on the card:

| Pack | KL, WikiText-2 | Top-1 agreement |
| --- | ---: | ---: |
| 6 bits | 0.0796 | 87.7% |
| 6 bits, folded rotation | 0.0542 | 90.5% |
| 5.0 bits on average, folded rotation | 0.0886 | 87.3% |

For a new model:

1. Use 6 bits, GPTQ and the folded rotation. The rotation is applied when the weights are prepared and costs no time on the card.
2. Use two activation planes wherever the graph allows it.
3. If the model does not fit in 3.92 GiB, move the least sensitive projections to 5 bits, then to 4. Going from 6 to 4 bits saves memory but little time.
4. Prefer 5 bits with one scale per output channel over 4 bits with a scale per 64 inputs: the size is the same, and it is faster and more accurate.
5. Check answers as well as KL below 6 bits. On 33 short questions the 6-bit pack answered 29 correctly, like FP32, and packs of 5.0 to 5.5 bits 22 to 26.

The options are in the compiler's [quantization notes](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/docs/quantization-and-calibration.md).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
