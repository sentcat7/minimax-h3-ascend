# Dependency provenance and reproducibility status

Audit: 2026-12-13. This is a source/metadata audit, not a clean-machine reproduction or a new benchmark.

The running SGLang installation is an editable installation from a local fork. Its distribution metadata points to a local source directory, not a Git URL. The deployed source tree has no `.git` directory. Consequently no trustworthy source commit or publicly fetchable fork URL can be recovered from these artifacts. **Do not substitute an arbitrary upstream HEAD or describe this repository as fully reproducible yet.**

Verified file: `python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/constants.py`

SHA256: `3e6fb90b53b2ff3cc1d1f2bd1caf869d7855dc082a7650d6026b82d19c73f2cc`

It declares minimum duration 4.0 seconds and maximum duration 10.0 seconds. The optional gateway now defaults to 10 and refuses overrides above 10. This fingerprint identifies a file, not a complete dependency lock.

## Source status

- `acctransformer`: public source https://github.com/mindspore-ai/acctransformer, pinned at `1ed103dc579219d580ed2168623489ad9b25ce8b`; declared as the `third_party/acctransformer` submodule in `.gitmodules`.
- `SGLang`: still unresolved (localhost editable fork with no `.git` or public fork URL/commit in the deployed artifacts).

## Release blockers

- Recover the fork owner/source history, publish the required source changes if licensed, and record a publicly fetchable repository URL and immutable commit. A local editable directory is not a dependency acquisition instruction.
- Record exact Python/PyTorch/torch_npu/SGLang dependencies, driver/SDK versions and custom-op build inputs. Validate patch application against that exact source; do not claim the patch works with every SGLang release.
- Document the model owner's permitted checkpoint acquisition and TP8 conversion/provenance. No weights are distributed here.
- Perform an isolated reproduction or clearly label existing measurements as previously reported results with the conditions in BENCHMARKS.md. Website health and online results do not establish source reproducibility.

## License review scope

The repository includes the Apache-2.0 license and NOTICE naming SGLang, acctransformer, PyTorch, torch_npu, FastAPI/uvicorn/httpx, proprietary CANN and separately licensed weights. This confirms declarations exist, not a legal clearance of every copied adaptation file. Before wider distribution review per-file upstream notices, exact source licenses and custom operator provenance. Do not redistribute CANN or model weights under this repository license.

No private addresses, credentials, internal hostnames or customer media are needed to resolve these blockers. Public CNGPU contribution should disclose the fork reproducibility gap; do not claim a verified clean-machine release solely on the strength of a running private deployment.