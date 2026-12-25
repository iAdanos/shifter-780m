# Experimental Qwen3.8-Flash-Next on Vulkan

This branch adds an opt-in text runner for one sequence. The regular
`make` and `serve.py` paths remain independent of it. There is no
vision or concurrent batching support. Provision memory for the model,
workspace and KV together. The resident graph needs **about 43 GiB for
routed experts alone**. Dense weights, KV, temporary buffers and an
optional draft use additional shared memory.

## Requirements and setup

Use a Vulkan 1.3 device with Wave32, cooperative matrices for the WMMA
path and support for 1024 invocations per workgroup along X. Check
`maxComputeWorkGroupInvocations` and `maxComputeWorkGroupSize[0]`.
Use a glslc version with `GL_KHR_cooperative_matrix` support. The ggml
headers and `libggml-base` must both provide `GGML_TYPE_Q2_0`. Shifter
uses the ggml block decoders and runs the inference graph itself.

The experimental text runner reads the original split UD-Q2_K_XL GGUF in place.
Use the four model shards from one revision. Multimodal projection and MTP
files are separate and must be excluded from the index. The test runner
supports one text sequence up to the checkpoint context length. QSA ranks
four-token blocks by summed rectified per-head dot products. The key of
each block is averaged before RMS normalization and rotation at its first
position. Up to 512 complete blocks and the incomplete tail participate.
The first 2048 tokens attend densely. It implements recurrent GDN, hyper-connections, routed and shared
experts, and PLE lookup. Tokenization for text input uses the checkpoint's
tokenizer.json. Passing token IDs bypasses tokenization.

Build with a C++20 compiler, Vulkan headers, glslc, and matching ggml headers
and libggml-base with support for every quantization type in the checkpoint.
Use NumPy, Jinja2 and tokenizers from the dependency lock file.
Set `GGML_INCLUDE` and `GGML_LIB` to the header and library directories.
Make `libggml-base` visible to the runtime loader, for example by placing
its versioned shared object beside `fn.so`. Set `MODEL` to the shard directory.
For a machine-specific benchmark build, pass `FLASH_ARCH_FLAGS=-march=native`
to make.

```sh
make flash-next GGML_INCLUDE="$GGML_INCLUDE" GGML_LIB="$GGML_LIB"
python tools/flash_next_weights.py "$MODEL"/Qwen3.8-Flash-Next-UD-Q2_K_XL-*.gguf > index.json
python tools/flash_next.py index.json build/flash-next --ids 760,6511 --generate 3
python tools/flash_next.py index.json build/flash-next --tokenizer "$MODEL"/tokenizer.json --prompt 'The capital of France is' --generate 3
```

The index holds absolute paths to the shards. Keep it local, and regenerate
it after moving or replacing any file.

The Python executor owns the model graph and recurrent state. Matrix-vector
products dispatch through Shifter's Vulkan runtime. The expert shader reads
IQ2_XXS, IQ2_S, IQ3_XXS and Q5_0 directly. Its IQ codebooks are derived
once from the matching ggml decoder at initialization. Q8_0, Q6_K, IQ4_NL,
Q2_0, BF16 and FP32 projections also use their stored representation. Other
supported codecs expand in bounded tiles. Embedding rows use the CPU decoder.

Dense projections retain up to 12 GiB of weight tiles. Independent projections
of the same activations share a Vulkan command buffer. The resident output
head uses one fence across tiles. Prompt evaluation groups up to 16 tokens
while advancing GDN, attention and PLE state in causal order.

The routed path groups token/expert pairs by expert, using device addresses
for the gate, up and down projections. Each layer has a bounded LRU bank
(up to 192 entries and 320 MiB per layer). A cache miss copies the expert's
original GGUF blocks into a slot; a hit reuses its device addresses.
The gate and up outputs stay on the GPU through SwiGLU and the down
projection. The host reads the outputs after the wave completes, then
combines them in router order. This layout is built on demand in RAM.

For a disk layout check see `tests/flash_next_layout.py`.

To collect host wall-clock intervals for staging, CPU expansion, and Vulkan
command recording through fence completion, set `SHIFTER_FN_PROFILE=1` and
run `tests/flash_next_profile.py INDEX BUILD ORACLE_LOG`. The first line
of ORACLE_LOG contains whitespace-separated token IDs.

## Local text API

Run `PYTHONPATH=tools OPENBLAS_NUM_THREADS=1 python serve_flash.py --index index.json --build build/flash-next --name flash --port 8080`.
The server binds to loopback. It reads the tokenizer and chat template from
the first shard, checks control token IDs and serializes requests. Chat accepts
text, including streamed replies. Thinking defaults to off. Sampling supports
temperature, top_k, top_p, stop strings and seed. The context limit includes both prompt and completion. Use --capacity
to set a smaller limit. Keep space for new tokens when filling the 262144-token context.
For a retrieval check across the dense boundary run
`PYTHONPATH=tools python tests/flash_next_retrieval.py index.json build/flash-next`.
This profile accepts text only. Use a separate model ID for vision or tools.
For native speculation see the resident graph section below.

The last streaming chat event or the JSON response carries the standard
[server timings](https://github.com/busterwood/shifter-780m/pull/47).
Only uncached prompt tokens count toward prompt speed. The first generated
token comes from prefill logits, so the decode rate counts subsequent steps.
The Flash Next handler adds per-request verifier counters when active.

## Resident Vulkan graph

Set `SHIFTER_FN_GRAPH=1` for the text-only Flash Next executor.
The process reads the routed weights directly into Vulkan allocations before
reporting ready. Allow about 43 GiB for these experts plus dense weights, state,
KV and workspace. Allow for the shared CPU/GPU memory budget. Do not start a second
benchmark worker while a large model is resident. A full non-mmap reference
run also allocates the CPU embedding table. Unload other models and enforce
a separate cgroup memory limit on standalone benchmarks.

The graph reads the original GGUF and performs inference in Shifter. It
expects the 48-layer qwen4exp layout and 32-lane subgroups. The worker
serializes access to its single sequence. Attention is dense for the first
2048 positions. GPU selection of pooled blocks continues to `SHIFTER_FN_GPU_LIMIT`
(32768 by default, up to 262144),
then the worker flushes KV and the index into the host implementation.
PLE lookup and convolution stay on the host. Unset the graph and remove
`--draft` and `--draft-extend` to use the original tiled executor.

The server reuses the most recent prompt or its continuation when the
entire saved token sequence matches the new prefix and both `user` and
`prompt_cache_key` match. It cannot rewind a recurrent state to a shorter
common prefix. Set `cache_prompt` to false for an uncached request.
`SHIFTER_FN_PREFIX_CACHE=0` disables the server cache.

### Native multi-token prediction

Add `--draft PATH` for the self-contained Q8_0 draft with a 64k shortlist
and set `SHIFTER_FN_DRAFT_GRAPH=1` for its resident Vulkan graph. The full
vocabulary variant is supported. Allow about 3 GiB extra for resident
experts and the draft output. The verifier saves a log of keys, decays and
rank-one updates (~9 MiB at width 8) and the convolution rings (~30 MiB).
It commits the accepted prefix on the GPU with the original FP32 recurrence.
The draft sees up to 256 prompt tokens and uses at most 2048 positions.
The target keeps all its context. It samples each verified row, discards
the suffix after a mismatch and restores the corresponding GDN and PLE
states. The next tile overwrites any speculative KV suffix.

The default policy starts at four inputs and can try eight. With
`SHIFTER_FN_MTP_ADAPTIVE=1` the verifier uses two to eight inputs including
one pending token. It compares expected accepted tokens per millisecond and
can switch to a target-only step. At the end of the draft window the worker
seeds a new window from the current target suffix. Requests for fewer than
16 output tokens skip MTP. Set `speculative` to false to bypass it.

Use `--draft` with dv64k and `--draft-extend` with its corresponding full
Q8_0 draft to add Cyrillic rows and up to 8192 distinct prompt IDs.
`SHIFTER_FN_MTP_LOOKUP=1` enables verified literal continuations.
`SHIFTER_FN_VERIFY_HEAD=1` appends the output projection to verification.
Adaptive sampling defaults to probabilistic acceptance at positive
temperatures without a seed. Explicit seeds keep target draws by default.
Set `speculative_sampling` to `probabilistic` to opt in with a seed.

Timings include `draft_n`, `draft_n_accepted` and `draft_rounds`. A round
is a verified tile. A discarded suffix counts toward proposal cost, but
only positions tested before or at the first mismatch enter `mtp_tested_n`.
Run `tests/flash_spec_check.py INDEX BUILD DRAFT
ORACLE_LOG ...` to compare greedy output with sequential decode.

## Validation

Run `python -m unittest discover -s tests -p 'test_flash*.py'` to exercise
draft policies, rollback, output handling and prefix reuse without weights.
To run the synthetic Vulkan checks on a supported device, use
`make test-flash-next GGML_INCLUDE="$GGML_INCLUDE" GGML_LIB="$GGML_LIB"`.
These exercise the verifier head, recurrent updates, routing, packed
projections and expert dispatches. They do not measure chat quality.

For a fixed-token reference, compile `tests/flash_perf.cpp` separately
against compatible llama.cpp headers, libllama, libggml and libggml-base.
This test program is independent of the Shifter runner. In an empty
directory, run it with the first shard and a quoted prompt of 2 to 128
tokens. Save stdout as `oracle.log`. Its first line contains the token
IDs. The program writes prefill logits to `oracle.bin`. The optional
third argument (2 to 16384) caps the input and writes only the final
logits for longer runs of `tests/flash_sweep.py INDEX BUILD CASE_DIR ...`.
Use a fresh directory per reference. In the examples below replace
`INDEX` with the generated index and `ORACLE_LOG` with the log path.

Build with `make flash-next` as above. Run checks sequentially, with one
benchmark worker at a time. Use the same input IDs and no prefix reuse.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 SHIFTER_FN_PROFILE=1
python tests/flash_next_codecs.py INDEX build/flash-next
export SHIFTER_FN_GRAPH=1
python tests/flash_graph_check.py INDEX build/flash-next ORACLE_LOG
python tests/flash_perf.py INDEX build/flash-next ORACLE_LOG
```

For the regression test generate ORACLE_LOG from the text
`The capital of France is Paris. The capital of Germany is`.
The test compares graph and tiled logits after zero, one and two copies
of the prompt and exercises the QSA boundary with a synthetic zero prefix.
Use a separate longer prompt for prefill throughput. Report median pp and tg
from the three warm passes. The one-time resident load happens before pp.

The prompt graph accepts up to 4096 tokens per tile. The default is 512.
For the 780M profile set `SHIFTER_FN_TILE=4096` and `SHIFTER_FN_WMMA=1`.
The first tile ends at position 2048 even if a larger one is requested.
Allow roughly one MiB of scratch per configured token. The runtime reads
independent n-gram slices while the first transformer layer runs.

On cooperative-matrix devices, WMMA uses 128×128 dense blocks for Q8_0
and Q6_K. For batches of at least 128, the GPU groups the router's
(token, slot) pairs by expert, then dispatches one 128×32 matrix block per
row block and group. Gate and up weights stay in IQ2_XXS, IQ2_S or
IQ3_XXS, down weights in IQ4_NL, Q2_0 or Q5_0. The shader dequantizes
in registers and scatters results back in the original order. Smaller
batches use groups of 8, 4, 2 and 1. Single-token decode bypasses sorting.

WMMA rounds matrix inputs to FP16 and accumulates in FP32. Routing and
token probabilities may change. Leave `SHIFTER_FN_WMMA` unset for FP32
projections. `SHIFTER_FN_TILED=0` disables tiled dense projections.
`SHIFTER_FN_PROMPT=0` restores the previous prompt path and requires
omitting the draft. `SHIFTER_FN_TRACE=1` prints per-dispatch GPU
timestamps for short command buffers and affects throughput.

Check a warm prompt of at least 4096 tokens with `tests/flash_sweep.py`
and a second prompt of at least 6144 to exercise the full post-QSA tile.
Compare the last top token and KL against the oracle. Also check the
sequential and speculative outputs with the same target settings.


## Example resident configuration

After a short greedy run without a draft, check memory headroom before
trying the larger configuration below. Set `DRAFT` to the reduced Q8_0
draft file and `FULL_DRAFT` to its matching full-vocabulary counterpart.
The following switches are specific to this experimental runner.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export SHIFTER_FN_GRAPH=1 SHIFTER_FN_TILE=4096 SHIFTER_FN_WMMA=1
export SHIFTER_FN_GPU_LIMIT=262144 SHIFTER_FN_FUSED_HEAD=1 SHIFTER_FN_REPACK=1
export SHIFTER_FN_DRAFT_GRAPH=1 SHIFTER_FN_DRAFT_FUSED=1 SHIFTER_FN_VERIFY_HEAD=1
export SHIFTER_FN_MTP_ADAPTIVE=1 SHIFTER_FN_MTP_LOOKUP=1 SHIFTER_FN_MTP_COST=1
export SHIFTER_FN_MTP_GREEDY_FLOOR=0.90 SHIFTER_FN_REPLAY=1 SHIFTER_FN_BATCH_ROUTER=1
export SHIFTER_FN_PACKED_VERIFY=1 SHIFTER_FN_FUSE_COMMIT=1 SHIFTER_FN_EARLY_HEAD=4
export SHIFTER_FN_GPU_HEAD=1 SHIFTER_FN_PACK_X=1 SHIFTER_FN_ATT_Q=dual
export SHIFTER_FN_GDN_LDS=1 SHIFTER_FN_Q6_FULL=1 SHIFTER_FN_IQ3_F16=1
export SHIFTER_FN_MOE_PACK_X=auto SHIFTER_FN_MOE_TAIL16=128 SHIFTER_FN_MOE_EXACT=1
python serve_flash.py --index index.json --build build/flash-next --name flash \
  --port 8080 --draft "$DRAFT" --draft-extend "$FULL_DRAFT"
```

This is a benchmark configuration. Kernel selection, arithmetic precision,
the prompt and draft acceptance can all change the result. Compare both
elapsed time and generated IDs with fewer switches before adopting it.

## Comparing draft settings

`--draft-head-tiles N` is an optional bound on the number of complete
projection tiles to retain from a reduced Q8_0 draft with an absolute
I64 `d2t` table. It needs `--draft-extend` and the matching full draft.
The default of zero retains the whole shortlist. Smaller values can save
bandwidth at the cost of fewer accepted proposals. Compare on the intended
languages and code. Neither option truncates the target vocabulary.

In one Radeon 780M experiment with a 1400 MHz cap and greedy selection,
two tiles improved decode by 3.0–5.8% on four growing code prefixes
(32K through 256K). At 256K the same setting lost 3.3% after adding
a short Russian question. Both comparisons used a 0.90 confidence
floor and matched output IDs within each pair. The full shortlist
remains the default. Do not extrapolate to other workloads or sampling
settings without retesting.

For an isolated benchmark use `python tests/flash_mtp_context.py --help`.
Supply 262144 token IDs in little-endian int32 format with `--ids` and
a JSON list of up to 128 IDs with `--suffix`. Prepare both with the
checkpoint tokenizer. Use a fresh path for `--out`. The output contains
generated text and IDs. Use public or synthetic inputs only for shared results.
The prefix is extended at 32K, 64K, 128K, and 256K, reserving 320 tokens
for the suffix and the reply. Each branch restores the same model state.
Count only distinct prefill segments. Compare generation as the total number
of post-prefill steps divided by their combined elapsed time.
