# Third-Party Notices

## Strata (MIT License)

The headers under `third_party/strata/` and the base implementation of `glimmer_tiled_sm86.cuh` are derived from [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT License, see `third_party/strata/LICENSE`).

Copyright (c) 2026 Niko1221 and the Strata contributors.

Vendored minimal files (for standalone single-command compilation):
- `third_party/strata/src/glimmer/glimmer_gguf.hpp`
- `third_party/strata/src/glimmer/glimmer_kernels.cuh`
- `third_party/strata/src/glimmer/glimmer_pdl.cuh`
- `third_party/strata/src/glimmer/glimmer_iq_repack.cuh`
- `third_party/strata/src/glimmer/glimmer_tc16.cuh`
- `third_party/strata/src/glimmer/glimmer_tc16_ext.cuh`
- `third_party/strata/src/glimmer/glimmer_tc16_wide.cuh`
- `third_party/strata/src/glimmer/nc_iq_tables.hpp`
- `third_party/strata/include/strata/quant/strata-quant-common.h`

Local modifications in `glimmer_tiled_sm86.cuh`:
- Added `STRATA_PP_NTILES` environment variable tuning for prefill tiling.
- Added `STRATA_SM75_WO_MODE` tuning (`intra_sk<4,2>`).

## Muse Glimmer 1.5 Models (Apache-2.0)

This repository does **not** include model weights. Model weights (`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, and tokenizer/chat template from `meta-models/Muse-Glimmer-1.5-30B-NVFP4`) are licensed under Apache-2.0 by their respective authors.
