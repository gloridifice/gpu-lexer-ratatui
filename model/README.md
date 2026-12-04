# Embedded model

This is an unofficial native port of [vercel-labs/gpu-lexer at `1c9faae`](https://github.com/vercel-labs/gpu-lexer/tree/1c9faae8bae7ea8a45835cf6409d2160e78fcf64), by Shu Ding. The shader, weights and ported feature/dispatch logic are MIT licensed. See [the original license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).

Checkpoint `20261202T142052.236Z`, format 9 (`local-affine-tree`), feature version 3. `weights.f32le` contains the 50,681 **dequantized deployed int5 weights** in shader order (202,724 bytes), not the float training checkpoint. `model.wgsl` is the upstream FP32 shader with [one portability patch](../tools/portable-descent.patch): stage child states before overwriting data that partner lanes still read. Both assets are embedded at compile time; no build script or network fetch is required.

| Asset | SHA-256 (LF for WGSL) |
| --- | --- |
| `weights.f32le` | `da417046a7f65c01cd86241fb290bf333790021c352bea6512d4c0a5740b52ac` |
| `model.wgsl` | `84578169d72d1496c0e44df39e8e8d4915a1f6e60246ad72a2585c0d5b21ae6b` |

See the [model card](https://github.com/vercel-labs/gpu-lexer/blob/1c9faae8bae7ea8a45835cf6409d2160e78fcf64/MODEL_CARD.md) for training and limitations; see [development](../docs/development.md) to reproduce the assets and reference fixture.
