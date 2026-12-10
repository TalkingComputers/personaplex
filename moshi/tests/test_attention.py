"""Checks that a causal StreamingMultiheadAttention gives what the mask built from its keys' positions gives.

The reference is the attention as it was computed before full sequences passed `is_causal`: the keys at most
CONTEXT - 1 steps before a query, chosen by an explicit mask. A full sequence of CONTEXT steps runs the causal
kernel and one past CONTEXT runs the mask. A stream writes a first chunk into its cache and then goes a step at a time
at later offsets, with empty slots masked, up to the step that fills its ring: from there RingKVCache gives its oldest
slot the position of the next step, so a stream reads CONTEXT - 1 keys where a full sequence reads CONTEXT. All on CPU
in float32.
Usage: python -m unittest discover tests (from moshi/)
"""

import unittest

import torch
from einops import rearrange
from torch.nn import functional as F

from moshi.modules.rope import RotaryEmbedding
from moshi.modules.transformer import StreamingMultiheadAttention
from moshi.utils.compile import no_compile

CONTEXT = 48
FIRST_CHUNK = 40
HEADS = 4
WIDTH = HEADS * 32
BATCH = 2
TOLERANCE = 1e-5


def build_attention() -> StreamingMultiheadAttention:
    torch.manual_seed(0)
    return StreamingMultiheadAttention(
        WIDTH, HEADS, causal=True, context=CONTEXT, rope=RotaryEmbedding(10_000)
    ).eval()


def attend_with_mask(
    attention: StreamingMultiheadAttention, x: torch.Tensor
) -> torch.Tensor:
    q, k, v = rearrange(
        F.linear(x, attention.in_proj_weight),
        "b t (p h d) -> p b h t d",
        p=3,
        h=HEADS,
    )
    q, k = attention.rope(q, k, torch.zeros(1, dtype=torch.long))
    steps = torch.arange(x.shape[1])
    delta = steps[:, None] - steps[None]
    mask = (delta >= 0) & (delta < CONTEXT)
    return attention.out_proj(
        rearrange(F.scaled_dot_product_attention(q, k, v, mask), "b h t d -> b t (h d)")
    )


class TestAttention(unittest.TestCase):
    def test_a_full_sequence_matches_the_mask(self) -> None:
        attention = build_attention()
        for steps in (CONTEXT, 3 * CONTEXT + 5):
            x = torch.randn(BATCH, steps, WIDTH)
            with torch.no_grad(), no_compile():
                difference = attention(x, x, x) - attend_with_mask(attention, x)
            self.assertLess(difference.abs().max().item(), TOLERANCE, steps)

    def test_a_stream_matches_the_mask(self) -> None:
        attention = build_attention()
        x = torch.randn(BATCH, CONTEXT - 1, WIDTH)
        chunks = x.split([FIRST_CHUNK] + [1] * (CONTEXT - 1 - FIRST_CHUNK), 1)
        with torch.no_grad(), no_compile():
            with attention.streaming(BATCH):
                streamed = torch.cat([attention(c, c, c) for c in chunks], 1)
            difference = streamed - attend_with_mask(attention, x)
        self.assertLess(difference.abs().max().item(), TOLERANCE)


if __name__ == "__main__":
    unittest.main()
