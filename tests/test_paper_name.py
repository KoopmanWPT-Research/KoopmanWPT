"""Check the manuscript name against the original checkpoint interface."""
import unittest

import torch

from koopmanwpt import KoopmanWPT, WADE, build


class PaperNameTest(unittest.TestCase):
    def test_checkpoint_compatibility(self):
        self.assertIs(WADE, KoopmanWPT)
        for h in (144, 288):
            with self.subTest(h=h):
                original = build(h=h).eval()
                named = WADE(h=h).eval()
                named.load_state_dict(original.state_dict(), strict=True)
                x = torch.randn(2, 5 * h, 3)
                with torch.inference_mode():
                    y = named(x)
                    self.assertEqual(tuple(y.shape), (2, h, 3))
                    torch.testing.assert_close(y, original(x), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
