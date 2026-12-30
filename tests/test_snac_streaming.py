"""Unit tests for SNAC token packing, streaming crossfade decode, and training prompt masking."""

import numpy as np
import torch

from prosody.snac_codec import (
    BASE_OFFSET,
    BOS_ID,
    EOA_ID,
    EOH_ID,
    EOS_ID,
    EOT_ID,
    SOA_ID,
    SOH_ID,
    SOS_ID,
    StreamingSNACDecoder,
    build_training_example,
    deinterleave_snac_codes,
    interleave_snac_codes,
)
from prosody.streaming_orpheus import clean_for_orpheus
from prosody.turn_head import ConformerTurnConfig, ConformerTurnHead


class _DummyTokenizer:
    def __call__(self, text: str, return_tensors: str = "pt"):
        ids = [BOS_ID] + [100 + i for i in range(len(text.split()))]
        return type("Out", (), {"input_ids": torch.tensor([ids], dtype=torch.long)})()


def test_snac_interleave_roundtrip():
    t = 6
    c0 = torch.randint(0, 4096, (1, t))
    c1 = torch.randint(0, 4096, (1, 2 * t))
    c2 = torch.randint(0, 4096, (1, 4 * t))

    packed = interleave_snac_codes([c0, c1, c2])
    assert len(packed) == 7 * t
    assert all(tok >= BASE_OFFSET for tok in packed)

    l1, l2, l3 = deinterleave_snac_codes(packed)
    assert l1 == c0[0].tolist()
    assert l2 == c1[0].tolist()
    assert l3 == c2[0].tolist()


def test_training_example_loss_masking():
    tok = _DummyTokenizer()
    snac_tokens = [BASE_OFFSET + i for i in range(14)]
    input_ids, labels = build_training_example(tok, "ruckus", "well well well", snac_tokens)

    assert input_ids[0] == SOH_ID
    assert EOT_ID in input_ids and EOH_ID in input_ids and SOA_ID in input_ids
    sos_idx = input_ids.index(SOS_ID)
    assert all(x == -100 for x in labels[: sos_idx + 1])
    assert labels[sos_idx + 1 :] == snac_tokens + [EOS_ID, EOA_ID]


def test_streaming_snac_decoder_emits_and_flushes():
    def fake_decode(tokens):
        n_frames = len(tokens) // 7
        return np.ones(n_frames * 2048, dtype=np.float32) * 0.5

    dec = StreamingSNACDecoder(fake_decode, min_first_frames=4, chunk_frames=2, context_frames=2)
    frames_7 = [BASE_OFFSET + i for i in range(7 * 7)]  # 7 frames total

    chunks = dec.push_tokens(frames_7[: 7 * 3])
    assert chunks == []  # waiting for min_first_frames=4

    chunks = dec.push_tokens(frames_7[7 * 3 : 7 * 6])
    assert len(chunks) == 1  # emitted frames 0..6
    assert len(chunks[0]) == 6 * 2048

    assert dec.push_tokens(frames_7[7 * 6 :]) == []  # 1 frame < chunk_frames=2
    tail = dec.flush()
    assert tail is not None and len(tail) == 2048


def test_clean_for_orpheus_keeps_tags_strips_stage_directions():
    s = "*clears throat* <gasp> Wait—don't walk away! *laughs loudly* <sigh>"
    assert clean_for_orpheus(s) == "<gasp> Wait—don't walk away! <sigh>"


def test_conformer_turn_head_shape_and_causality():
    head = ConformerTurnHead(ConformerTurnConfig(encoder_dim=64, d_model=32, n_heads=4, n_layers=2)).eval()
    enc = torch.randn(1, 16, 64)
    mic = torch.rand(1, 16, 1)
    spk = torch.rand(1, 16, 1)
    with torch.inference_mode():
        out1 = head(enc, mic, spk)
        assert out1.shape == (1, 16, 4)
        enc_mod = enc.clone()
        enc_mod[:, 10:, :] += 5.0
        out2 = head(enc_mod, mic, spk)
        assert torch.allclose(out1[:, :10, :], out2[:, :10, :], atol=1e-5)


if __name__ == "__main__":
    test_snac_interleave_roundtrip()
    test_training_example_loss_masking()
    test_streaming_snac_decoder_emits_and_flushes()
    test_clean_for_orpheus_keeps_tags_strips_stage_directions()
    test_conformer_turn_head_shape_and_causality()
    print("ALL_PROSODY_TESTS_PASS")
