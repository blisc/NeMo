# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace

import pytest
import scripts.tts.easy_magpietts_oomptimizer as easy_magpie_oomptimizer
import torch
from click.testing import CliRunner
from scripts.speech_recognition.oomptimizer import ProfilingBatchGenerator
from scripts.tts.easy_magpietts_oomptimizer import (
    BatchSizeSearch,
    _load_config,
    bucket_index,
    collect_bucket_examples,
    expand_singleton_batch,
    main,
    pad_cached_codes_for_bucket,
)

from nemo.collections.tts.models.easy_magpietts import EasyMagpieTTSModel


def _cached_code_batch(target_frames: int, context_frames: int = 4) -> dict:
    return {
        "audio_codes": torch.arange(2 * target_frames).reshape(1, 2, target_frames),
        "audio_codes_lens": torch.tensor([target_frames], dtype=torch.int32),
        "context_audio_codes": torch.arange(2 * context_frames).reshape(1, 2, context_frames),
        "context_audio_codes_lens": torch.tensor([context_frames], dtype=torch.int32),
        "text": torch.tensor([[1, 2, 3]]),
        "text_lens": torch.tensor([3]),
        "raw_texts": ["hello"],
    }


@pytest.mark.unit
def test_standalone_cli_requires_input_cfg_instead_of_shar_path():
    result = CliRunner().invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "--input-cfg" in result.output
    assert "required" in result.output
    assert "--shar-path" not in result.output
    assert "HYDRA_OVERRIDES" in result.output


@pytest.mark.unit
def test_load_config_replaces_placeholder_with_input_cfg_path(tmp_path):
    config_path = tmp_path / "model.yaml"
    input_cfg_path = tmp_path / "train_all.yaml"
    config_path.write_text(
        "model:\n"
        "  train_ds:\n"
        "    dataset:\n"
        "      input_cfg:\n"
        "        - type: lhotse_shar\n"
        "          shar_path: ???\n"
    )
    input_cfg_path.write_text("- type: lhotse_shar\n  shar_path: /data/train\n")

    cfg = _load_config(
        config_path,
        input_cfg_path,
        overrides=("model.train_ds.dataset.input_cfg=ignored.yaml",),
    )

    assert cfg.model.train_ds.dataset.input_cfg == str(input_cfg_path)


@pytest.mark.unit
def test_bucket_index_uses_upper_bounds():
    bins = [2.0, 4.0, 8.0]
    assert bucket_index(0.5, bins) == 0
    assert bucket_index(2.0, bins) == 0
    assert bucket_index(2.01, bins) == 1
    assert bucket_index(8.0, bins) == 2
    assert bucket_index(8.01, bins) is None


@pytest.mark.unit
def test_expand_singleton_batch_repeats_tensor_and_metadata():
    expanded = expand_singleton_batch(_cached_code_batch(3), batch_size=4)
    assert expanded["audio_codes"].shape == (4, 2, 3)
    assert expanded["audio_codes_lens"].tolist() == [3, 3, 3, 3]
    assert expanded["raw_texts"] == ["hello"] * 4
    assert expanded["audio_codes"].is_contiguous()


@pytest.mark.unit
def test_expand_singleton_batch_rejects_non_singleton_input():
    with pytest.raises(ValueError, match="Expected singleton tensor"):
        expand_singleton_batch(torch.zeros(2, 3), batch_size=4)


@pytest.mark.unit
def test_pad_cached_codes_for_bucket_sets_worst_case_lengths():
    result = pad_cached_codes_for_bucket(
        _cached_code_batch(target_frames=3, context_frames=2),
        bucket_duration=2.1,
        context_duration=1.1,
        frames_per_second=2.0,
    )
    assert result["audio_codes"].shape == (1, 2, 5)
    assert result["audio_codes_lens"].item() == 5
    assert result["context_audio_codes"].shape == (1, 2, 3)
    assert result["context_audio_codes_lens"].item() == 3


@pytest.mark.unit
def test_collect_bucket_examples_retains_longest_in_each_bucket():
    dataloader = [
        _cached_code_batch(1),
        _cached_code_batch(3),
        _cached_code_batch(2),
        _cached_code_batch(7),
        _cached_code_batch(4),
    ]
    examples = collect_bucket_examples(
        dataloader,
        bucket_duration_bins=[2.0, 4.0],
        frames_per_second=2.0,
        max_batches=10,
    )
    assert examples[0]["audio_codes_lens"].item() == 3
    assert examples[1]["audio_codes_lens"].item() == 7


@pytest.mark.unit
def test_collect_bucket_examples_reports_missing_buckets():
    with pytest.raises(RuntimeError, match="4.0"):
        collect_bucket_examples(
            [_cached_code_batch(2)],
            bucket_duration_bins=[2.0, 4.0],
            frames_per_second=2.0,
            max_batches=1,
        )


@pytest.mark.unit
def test_batch_size_search_converges_to_largest_working_batch():
    search = BatchSizeSearch(current=2, relative_gap_threshold=0.0)
    while not search.done:
        search.record(oom=search.current > 13)
    assert search.max_ok == 13
    assert search.min_oom == 14


@pytest.mark.unit
def test_batch_size_search_handles_initial_oom():
    search = BatchSizeSearch(current=8, relative_gap_threshold=0.0)
    while not search.done:
        search.record(oom=search.current > 3)
    assert search.max_ok == 3
    assert search.min_oom == 4


@pytest.mark.unit
def test_batch_size_search_rejects_singleton_oom():
    search = BatchSizeSearch(current=1)
    with pytest.raises(RuntimeError, match="singleton batch"):
        search.record(oom=True)


@pytest.mark.unit
def test_generic_oomptimizer_accepts_a_whole_batch_factory():
    calls = []

    def batch_factory(**kwargs):
        calls.append(kwargs)
        return torch.zeros(kwargs["batch_size"], kwargs["output_seq_length"])

    generator = ProfilingBatchGenerator(
        schema={"batch_factory": batch_factory, "modalities": ("audio", "text")},
        start_batch_size=3,
        device="cpu",
    )
    batch = generator(input_seq_length=16000, output_seq_length=12)

    assert batch.shape == (3, 12)
    assert calls == [
        {
            "batch_size": 3,
            "input_seq_length": 16000,
            "output_seq_length": 12,
            "device": "cpu",
        }
    ]


@pytest.mark.unit
def test_easy_magpie_synthetic_factory_uses_audio_and_context_boundaries():
    model = SimpleNamespace(
        codec_model_samples_per_frame=4,
        sample_rate=8,
        data_num_audio_codebooks=2,
        cfg={"context_duration_max": 3.0},
        phoneme_tokenizer=object(),
    )

    batch = EasyMagpieTTSModel._oomptimizer_batch_factory(
        model,
        batch_size=3,
        input_seq_length=16,
        output_seq_length=5,
        device="cpu",
    )

    assert batch["audio_codes"].shape == (3, 2, 4)
    assert batch["audio_codes_lens"].tolist() == [4, 4, 4]
    assert batch["context_audio_codes"].shape == (3, 2, 6)
    assert batch["context_text_tokens"].shape == (3, 8)
    assert batch["text"].shape == (3, 5)
    assert batch["phoneme_tokens"].shape == (3, 5)


@pytest.mark.unit
def test_load_config_supports_hydra_override_grammar(tmp_path):
    config_path = tmp_path / "model.yaml"
    input_cfg_path = tmp_path / "train_all.yaml"
    config_path.write_text(
        "model:\n"
        "  decoder_type: nemotron_h\n"
        "  automodel_kwargs:\n"
        "    backend:\n"
        "      attn: flash_attention_2\n"
        "  train_ds:\n"
        "    dataset:\n"
        "      input_cfg: placeholder.yaml\n"
    )
    input_cfg_path.write_text("- type: lhotse_shar\n  shar_path: /data/train\n")

    cfg = _load_config(
        config_path,
        input_cfg_path,
        overrides=(
            "model.decoder_type=nemo_automodel",
            "model.automodel_kwargs.backend.attn=sdpa",
            "+model.automodel_kwargs.backend.linear=torch",
        ),
    )

    assert cfg.model.decoder_type == "nemo_automodel"
    assert cfg.model.automodel_kwargs.backend.attn == "sdpa"
    assert cfg.model.automodel_kwargs.backend.linear == "torch"


@pytest.mark.unit
def test_cli_forwards_trailing_hydra_overrides(tmp_path, monkeypatch):
    config_path = tmp_path / "model.yaml"
    input_cfg_path = tmp_path / "train_all.yaml"
    config_path.write_text("model: {}\n")
    input_cfg_path.write_text("[]\n")
    captured = {}

    def capture_overrides(config_path, input_cfg, overrides):
        captured["overrides"] = overrides
        raise RuntimeError("stop after parsing")

    monkeypatch.setattr(easy_magpie_oomptimizer, "_load_config", capture_overrides)
    result = CliRunner().invoke(
        main,
        [
            "--config-path",
            str(config_path),
            "--input-cfg",
            str(input_cfg_path),
            "model.decoder_type=nemo_automodel",
            "model.automodel_kwargs.backend.attn=sdpa",
        ],
    )

    assert isinstance(result.exception, RuntimeError)
    assert captured["overrides"] == (
        "model.decoder_type=nemo_automodel",
        "model.automodel_kwargs.backend.attn=sdpa",
    )
