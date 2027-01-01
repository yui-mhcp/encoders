# :yum: CHANGELOG :yum:

This file tracks the major updates of the [encoders](https://github.com/yui-mhcp/encoders) project. For the global, cross-project overview of all the `yui-mhcp` repositories, see the [central CHANGELOG](https://github.com/yui-mhcp/yui-mhcp/blob/main/CHANGELOG.md) :smile:

## [v1.3.0] - 01/01/2027 - New Year update ! :yum:

The `AudioEncoder` is back, with its pretrained weights !

### Major updates

- The `AudioEncoder` is back, converted to `keras 3` ! :yum: The `audio_encoder_256_mel_lstm` model is now published on [Hugging Face](https://huggingface.co/yui-mhcp/audio_encoder_256_mel_lstm), and automatically downloaded at its first use (the Google Drive archive is now considered as legacy)
- The `speaker_verification` notebook has been updated : it downloads its own samples, compares multiple recording sessions, and computes the `Equal Error Rate`
- The `AudioEncoder` now embeds the complete audios at inference, making its results deterministic (the random crop is only used for training)

### Minor updates

- The `GE2EMetric` is back (`custom_train_objects/metrics/ge2e_metric.py`)
- `huggingface_hub` is now a dependency of the project
- The shared `utils` / `loggers` / `models/core` foundation has been synced (see the [data_processing CHANGELOG](https://github.com/yui-mhcp/data_processing/blob/main/CHANGELOG.md) and the [base_dl_project CHANGELOG](https://github.com/yui-mhcp/base_dl_project/blob/main/CHANGELOG.md))

### Bugs fixed

- The `contrast` mode of `GE2ELoss` and `GE2EMetric` is now properly working

## [v1.2.0] - 25/12/2026 - Christmas update ! :yum:

The text encoders now run on `llama.cpp`, without any Deep Learning framework !

### Major updates

- This repository becomes a **read-only copy** of [companion](https://github.com/yui-mhcp/companion), the new main repository of the `yui-mhcp` projects. It keeps its own documentation and notebooks, but the issues and pull requests are now welcome in [companion](https://github.com/yui-mhcp/companion/issues) !
- New `llama_cpp` runtime (`runtimes/llama_cpp/`) : quantized (`GGUF`) language and embedding models, through the `llama-server` of [llama.cpp](https://github.com/ggml-org/llama.cpp), without CUDA toolkit, `torch` nor `tensorflow` ! The `bge-m3` model is supported (`encode_only = True`)
- **[BREAKING CHANGE]** The runtimes have moved from `utils/keras/runtimes` to the new `runtimes` module, at the root of the project : replace `from utils.keras import build_runtime` by `from runtimes import build_runtime`
- **[BREAKING CHANGE]** The legacy TensorRT-LLM engines have been removed (`runtime = 'trt_llm'`, `CustomModelRunnerCpp` and the `BERT` runtime) : use the `LLM API` instead (`runtime = 'trt_llm_api'`)

### Minor updates

- The `TextEncoder` shares its tokenizer with its runtime, instead of loading it twice
- **[BREAKING CHANGE]** `get_text_hash` (`models/encoder/rag.py`) has been replaced by `utils.hash_text`
- The text accuracy metric (`custom_train_objects/metrics/text_accuracy.py`) is now shipped with this project
- The shared `utils` / `loggers` / `models/core` foundation has been synced (see the [data_processing CHANGELOG](https://github.com/yui-mhcp/data_processing/blob/main/CHANGELOG.md) and the [base_dl_project CHANGELOG](https://github.com/yui-mhcp/base_dl_project/blob/main/CHANGELOG.md)) : better pdf parsing, new `Tokenizer.escape_special_tokens` and new tests
- The [installation guide](INSTALLATION.md) has been updated : `llama.cpp` section, and `tensorrt_llm 1.4.0rc6` with `torch 2.15`

## [v1.1.0] - 01/11/2026 - November update ! :yum:

Minor release, mainly synced with the shared foundation, with an experimental TensorRT-LLM support for text encoders !

### Major updates

- The shared `utils` / `loggers` / `models/core` foundation has been synced (see the [data_processing CHANGELOG](https://github.com/yui-mhcp/data_processing/blob/main/CHANGELOG.md) and the [base_dl_project CHANGELOG](https://github.com/yui-mhcp/base_dl_project/blob/main/CHANGELOG.md)) : new `image_augmentation` module, `Tokenizer` support of `transformers 5`, new `TensorRTLLMAPIRuntime` (TensorRT-LLM `LLM API`), new append-only `JSONLDatabase`, `keras 3.16` compatibility and an extended test suite

### Minor updates

- **[EXPERIMENTAL]** The `TextEncoder` supports the TensorRT-LLM `LLM API` (`runtime = 'trt_llm_api'`, `encode_only` mode) : variable-length batches are packed without padding (×1.75–2.9 faster than `transformers` on mixed-length batches, `float16`, RTX 5090). **Known limitation** : `bge-m3` (`XLMRobertaModel`) is not yet supported by the upstream TensorRT-LLM library (tested with `1.3.0rc29`), so it currently requires a TensorRT-LLM build with `XLMRoberta` support
- The `information_retrieval` notebook has been updated
- `VectorDatabase` / `VectorIndex` (from the socle) : column-based filtering and faster search
- `keras 3.16` compatibility of the shared `architectures` : the RNN masking is explicitly re-enabled (`enable_rnn_masking`), `backend_rnn` resolves the moved `keras.src.backend.rnn` module, and the masks are handled through `get_keras_mask` / `set_keras_mask` instead of the private `_keras_mask` attribute

### Bugs fixed

- `pip install -e .` works again with the recent `setuptools` versions : the `License ::` classifier, superseded by the PEP 639 `license` expression (`AGPL-3.0-or-later`), has been removed from the `pyproject.toml`

## [v1.0.0] - 21/07/2026 - Major refactoring release ! :yum:

First tagged release (`v1.0.0`) following a large refactoring of the embedding models, built on top of the `BaseModel` foundation (see the [base_dl_project CHANGELOG](https://github.com/yui-mhcp/base_dl_project/blob/main/CHANGELOG.md)) and the shared `utils` / `loggers` socle (see the [data_processing CHANGELOG](https://github.com/yui-mhcp/data_processing/blob/main/CHANGELOG.md)) !

### Major updates

- The installation now relies on `pyproject.toml` instead of `requirements.txt` : install with `pip install -e .` and pick a keras backend extra (`tf` or `torch`), plus the modality extras you need (`text`, `audio`, `image`, `datasets`, `dev`)
- The backend is no longer hard-coded : it is selected at runtime through the `KERAS_BACKEND` environment variable, and the base install ships no backend
- The test suite has been migrated to `pytest`, mirroring the `utils` / `loggers` and model tree, with auto-skipped markers (`tensorflow`, `torch`, `keras`, `cv2`, `gpu`, `slow`, ...)
- The minimum supported Python is now `3.12` (aligned with the keras backend wheels), and the version is single-sourced in `__version__`
- **[BREAKING CHANGE]** the model interfaces have been fully restructured : the old `models/interfaces/base_*_model.py` classes are gone. Encoders now build on the `models/core` foundation (`base_model.py` composed from the `models/core/mixins/` — `audio`, `text`, `classification`, `processing`, `checkpoint`, `training`, ...) shared with `base_dl_project`
- **[BREAKING CHANGE]** the encoder classes now live in `models/encoder/` : `base_encoder.py` (abstract `BaseEncoder`, trained with the GE2E loss), `audio_encoder.py` (`AudioEncoder`) and `text_encoder.py` (`TextEncoder`, using pretrained embedding models)

### Minor updates

- New `models/encoder/rag.py` : a Retrieval-Augmented-Generation layer on top of `TextEncoder` (document ingestion / chunking, a `VectorDatabase` keyed by chunk hash, and semantic search)
- `TextEncoder` now defaults to the `BAAI/bge-m3` multilingual embedding model (`architectures/transformers/xlm_roberta_arch.py`)
- `custom_train_objects` cleanup : GE2E loss (`losses/ge2e_loss.py`) and metric (`metrics/equal_error_rate.py`), the `ge2e_generator` / `file_cache_generator` generators, `lr_schedulers`, and the `CheckpointManager` / `History` classes
- The `architectures` module keeps the generic layers, transformer architectures (`bart`, `bert`, `gpt2`, `mistral`, `t5`, `whisper`, `xlm_roberta`, ...) and the `simple_models` helpers
- The `information_retrieval.ipynb` notebook has been reworked around the new `TextEncoder` + RAG interface

### Known limitations

- The `AudioEncoder` / speaker-verification flow (`speaker_verification.ipynb`) is still being finalized as part of the migration from the legacy [siamese_networks](https://github.com/yui-mhcp/siamese_networks) project, and will be refined in a future update
