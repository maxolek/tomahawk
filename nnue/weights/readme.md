# Network weights

[Project overview](../../README.md) | [NNUE architecture](../../docs/nnue.md) | [Engine integration](../../docs/engine.md)

This directory contains one network artifact. The comparison table retains historical records for four artifacts that are not present in this checkout. The build selects the network architecture with `SMALL_NET` and compatible weights with `EVALFILE`; release builds bundle the selected weights in the sibling `nnue/` folder beside the executable.

Only the v2 small-net artifact is present in this checkout; its filename, size, and SHA-256 are verified. The historical v1/v3 entries below are archival metadata, not available weight files. The present v2 artifact is headerless and has the historical int16 head, so the current strict loader rejects it. The archival v3 payloads are not available to inspect or load; any new export must include the correct `THL1` or `THQ1` header. Training provenance, strength, and release decisions are intentionally left as **TODO** fields for the owner to fill in. A default is not a claim that a net is the strongest.

## Loading and compatibility

The active dimensions and layout are fixed in [network.h](../network.h), [nnue.h](../nnue.h), and [NNUE::load](../nnue.cpp). V3 uses 7,680 input indices, 1,024 values per perspective, pairwise multiplication, hidden widths 16 and 32, and eight material buckets. Its input tensors are int16, dense weights int8, and dense biases int32. New v3 training defaults to `THQ1` (`QA=255`) with a 9-bit right shift of pairwise products (`QP=127`); `QA=127` explicitly selects legacy `THL1`. Both formats use `QB/QC = 64/64` and output scale 400. Small-net exports use `THS1`, with an int8 head and int32 bias. All three headers are required; headerless files and historical small-net int16 heads are rejected. The checked-in v2 artifact has the historical int16 head; the v3 artifacts have no format header and must be re-exported with their original quantization settings.

The v3 loader reads 15,867,680 bytes of tensors in order: `l0w`, `l0b`, `l1w`, `l1b`, `l2w`, `l2b`, `l3w`, `l3b`. `THL1` and `THQ1` prepend a four-byte marker and are padded to 64-byte alignment (15,867,712 bytes). The small-net loader strips the required `THS1` marker and reads only the int8/int32 head layout. Loaders reject incorrect headers and payload sizes while tolerating up to 63 bytes of alignment padding; they do not infer architecture from filenames. Historical v1 nets remain incompatible with either v2 or v3 loaders.

The selected network is fixed per build. CMake chooses the default from
`SMALL_NET` or accepts an explicit `-DEVALFILE=<path>`, copies that file to
`nnue/<engine>.nnue.bin` beside the executable, and compiles the bundled path
into the engine. The registry hashes this bundled file, so builds using
different weights are recorded as distinct engines.

For release builds, use `release.py --nnue-file <path>` to select a compatible
network and rebuild. The `SMALL_NET` setting must match the network format.
Record the selected file's checksum with any benchmark. The comparison below
documents the files in this directory; it does not rank or select a default.

## Profile completion guide

Use the same fields for every net so training runs and strength tests can be compared. Replace `TODO` with a value, a source link, or `N/A` with a reason. Do not infer dataset composition, WDL weighting, training duration, or filtering thresholds from filename fragments such as `25wdl`, `1000`, `leela99`, or `filtered`.

For strength results, report the baseline engine **and** baseline net, engine revisions, openings, time control, hardware, thread/hash settings, games and W/D/L (or pentanomial counts), Elo confidence interval, and SPRT configuration/decision where used. Keep raw logs and the test command/config linked alongside the result. Describe changes in both strength and inference/search speed.

## Network comparison

Sizes use decimal MB (1,000,000 bytes). Checksums identify the artifacts currently in this directory. The filenames distinguish the artifacts; dataset names, proportions, and exact filtering recipes remain to be documented and confirmed by the owner.

| Field | v1: Base net | v2: Small net | v3: leela99 | v3: leela99_filt | v3: T60T70Farseer_filtered |
|---|---|---|---|---|---|
| File | `768_128x2.bin` (not present) | [output_buckets_25wdl_1000.bin](output_buckets_25wdl_1000.bin) | `1024_16_32_pairmul_screlu_leela99.bin` (not present) | `1024_16_32_pairmul_screlu_leela99_filt.bin` (not present) | `1024_16_32_pairmul_screlu_T60T70Farseer_filtered.bin` (not present) |
| Status | Archival reference only; incompatible with current v3 loader. | Present, but headerless with an int16 head; rejected by current `SMALL_NET` loader. | Archival reference only; no file available to verify or load. | Archival reference only; no file available to verify or load. | Archival reference only; no file available to verify or load. |
| Architecture | Historical base architecture: 768 inputs, 128 values per perspective, 256-to-1 output. See [v1 layer diagram](../../docs/nnue.md#v1-base-net). | Historical bucketed architecture: 10 input buckets, 1024 values per perspective, SCReLU, 8 output heads; L0 and head weights/biases i16. See [v2 layer diagram](../../docs/nnue.md#v2-small-net). | 10 input buckets, dual 1024-wide accumulators, pairwise multiplication, 16/32 hidden layers, 8 output heads. See [v3 layer diagram](../../docs/nnue.md#v3-big-net). | 10 input buckets, dual 1024-wide accumulators, pairwise multiplication, 16/32 hidden layers, 8 output heads. See [v3 layer diagram](../../docs/nnue.md#v3-big-net). | 10 input buckets, dual 1024-wide accumulators, pairwise multiplication, 16/32 hidden layers, 8 output heads. See [v3 layer diagram](../../docs/nnue.md#v3-big-net). |
| Size (bytes) | 197,440 | 15,763,520 | 15,867,712 | 15,867,712 | 15,867,712 |
| Size (MB) | 0.197 | 15.764 | 15.868 | 15.868 | 15.868 |
| SHA-256 | `63aea5ec78407a9c496dd05b487d6d166d00e227c335dd5088da62a0e70e2c23` | `aa55c5deafeb180fb5f90c9138611529afe2eead40bda00d8ecbc091113c2085` | `f8b31563095399e31ad7388d954fc5038122e4056c440be454e7dd2b280d68d9` | `40fb648096394a3bc9b105d7ff7e654c0816f7a701b6071f389d1b0ee997e8f1` | `cb2b86bedc23d68ae8d036b828ec8d8ed94c4befd1a21f623c0ff8edbfd4514b` |
| **Identity and intended use** | | | | | |
| Author / maintainer | TODO | TODO | TODO | TODO | TODO |
| Created / exported date | TODO | TODO | TODO | TODO | TODO |
| Training run ID / checkpoint / epoch | TODO | TODO | TODO | TODO | TODO |
| Engine release or first compatible revision | TODO | TODO | TODO | TODO | TODO |
| Purpose and expected strengths | TODO | TODO | TODO | TODO | TODO |
| Recommended use / selection rationale | TODO | TODO | TODO | TODO | TODO |
| Known weaknesses / limitations | TODO | TODO | TODO | TODO | TODO |
| Artifact and dataset licenses / attribution | TODO | TODO | TODO | TODO | TODO |
| **Training data and labels** | | | | | |
| Sources / dataset versions / download or source links | TODO | TODO | TODO | TODO | TODO |
| Mixture proportions and sampling weights | TODO | TODO | TODO | TODO | TODO |
| Raw positions / retained positions / unique positions | TODO | TODO | TODO | TODO | TODO |
| Filtering pipeline and exact thresholds | TODO | TODO | TODO | TODO | TODO |
| Deduplication and train/validation/test split | TODO | TODO | TODO | TODO | TODO |
| Position coverage: openings, endgames, material, checks | TODO | TODO | TODO | TODO | TODO |
| Label source and teacher engine/net revision | TODO | TODO | TODO | TODO | TODO |
| Teacher search settings / evaluation perspective / scaling | TODO | TODO | TODO | TODO | TODO |
| WDL and score target blend / loss / target transforms | TODO | TODO | TODO | TODO | TODO |
| **Training and export** | | | | | |
| Trainer repository / commit / config / command | TODO | TODO | TODO | TODO | TODO |
| Initialization: random seed, parent net, fine-tuning | TODO | TODO | TODO | TODO | TODO |
| Optimizer / learning-rate schedule / regularization | TODO | TODO | TODO | TODO | TODO |
| Batch size / batches / epochs / positions seen | TODO | TODO | TODO | TODO | TODO |
| Hardware / runtime / precision | TODO | TODO | TODO | TODO | TODO |
| Validation metrics and checkpoint-selection rule | TODO | TODO | TODO | TODO | TODO |
| Factoriser / quantization-aware training / clipping | TODO | TODO | TODO | TODO | TODO |
| Exporter revision / tensor order / quantization / format | TODO | TODO | TODO | TODO | TODO |
| Export verification: scalar vs SIMD, incremental vs full | TODO | TODO | TODO | TODO | TODO |
| **Evaluation and release decision** | | | | | |
| Baseline engine revision and baseline net SHA-256 | TODO | TODO | TODO | TODO | TODO |
| Candidate engine revision / compiler / build flags | TODO | TODO | TODO | TODO | TODO |
| Test framework revision / command / configuration | TODO | TODO | TODO | TODO | TODO |
| Hardware / threads / hash / tablebases / adjudication | TODO | TODO | TODO | TODO | TODO |
| Openings / colors / time control / game count | TODO | TODO | TODO | TODO | TODO |
| W/D/L or pentanomial results | TODO | TODO | TODO | TODO | TODO |
| Elo estimate / confidence interval / statistical method | TODO | TODO | TODO | TODO | TODO |
| SPRT hypotheses / error rates / LLR / decision | TODO | TODO | TODO | TODO | TODO |
| Inference speed / search NPS / memory / fixed-node tests | TODO | TODO | TODO | TODO | TODO |
| Tactical or positional suite results / regressions | TODO | TODO | TODO | TODO | TODO |
| Raw logs / report links / reproducibility notes | TODO | TODO | TODO | TODO | TODO |
| Accepted, experimental, superseded, or rejected; reason | TODO | TODO | TODO | TODO | TODO |
