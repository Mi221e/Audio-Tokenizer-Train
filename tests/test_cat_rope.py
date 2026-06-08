import math

import torch

from audio_tokenizer.nn.transformer import apply_rope


def test_apply_rope_rotates_interleaved_dimension_pairs():
    q = torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]]])
    k = torch.tensor([[[[5.0, 6.0, 7.0, 8.0]]]])
    offset = torch.tensor([1])

    q_out, k_out = apply_rope(q, k, offset, max_period=10_000.0)

    freqs = torch.tensor([1.0, math.exp(-math.log(10_000.0) * 0.5)])
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)

    expected_q = torch.tensor(
        [
            [
                [
                    [
                        1.0 * cos[0] - 2.0 * sin[0],
                        1.0 * sin[0] + 2.0 * cos[0],
                        3.0 * cos[1] - 4.0 * sin[1],
                        3.0 * sin[1] + 4.0 * cos[1],
                    ]
                ]
            ]
        ]
    )
    expected_k = torch.tensor(
        [
            [
                [
                    [
                        5.0 * cos[0] - 6.0 * sin[0],
                        5.0 * sin[0] + 6.0 * cos[0],
                        7.0 * cos[1] - 8.0 * sin[1],
                        7.0 * sin[1] + 8.0 * cos[1],
                    ]
                ]
            ]
        ]
    )

    torch.testing.assert_close(q_out, expected_q)
    torch.testing.assert_close(k_out, expected_k)
