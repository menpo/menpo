"""Pickles written by menpo 0.13.0's development version (master before BooleanImage became a shim), with
``BooleanImage`` and ``MaskedImage`` in them: they must keep loading, whatever the classes become.

Each is ``{"mask": BooleanImage(MASK) with landmarks "corners" [[0, 0], [5, 6]],
"masked": MaskedImage(arange(126).reshape(3, 6, 7) / 10, mask=MASK) with landmarks "corners" [[1, 1], [4, 5]]}``
at one pickle protocol, compressed with zlib and base64 encoded.
"""

import base64
import pickle
import zlib

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from menpo.image import Image, MaskedImage

MASK = np.array(
    [
        [0, 1, 1, 0, 0, 1, 1],
        [1, 1, 1, 0, 1, 1, 1],
        [0, 0, 1, 1, 1, 0, 0],
        [1, 0, 1, 0, 1, 0, 1],
        [1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 1],
    ],
    dtype=bool,
)

PICKLES = {
    2: (
        "eNqd1suP20QYAHA7+3a3bXY3+37lHW+hgaUPChTiPii07qbFPJTbynbcTtTEzmc7UldqJDjQZSU4cSonJKRKSBxARahVEYfmD6Mz"
        "9uc0H4gLY8V2xvP75vPMaJIvU32Q1Ma4JEkdM7gHst1x3K5XbXXMu07V8ry2Y7rK5fh6XVQqkNr5Csb6MK42FM7226bb7Jj+vQAm"
        "ECc1VcsMHOUmftszXc59BSa5n+rDdCM9yvfv+l6vG8CMbXvttmOHLc8NlFt+0/Gd5tWWHSqg7BhwrDHFle35ruMHMIs9BszsOtWu"
        "13JDu+31msptcXsluoXjvL8TfTipsol6Y5LrqF0AadvtdboH1X0ezal2eu2wZfq+eaDs+47NOw/9nuh1Lm6muM34Kczr0tewYHPW"
        "dOxAcVxxo0CmIfPYFixGfbTNsOXuwtJDWDZg5RBWDVhTdVlP6amHsI4hm+FBl8uNRoqLOxdg8+ibQ9gyYFvVx6JoFyFbr9dv/M1L"
        "dNKlEHLWEcs0stJ/lYwWX1c0yDPef8GAYgglq2cFgRW/f+u+0w6gzOZY9C4VxhNUDdgRCcr6pD51CKdYnJW1C6+JrF434HSS1QOo"
        "/iurN6KsTomOZVl8eBFnCU/xgSVOUIY3RX67BrwVwhmeX5ScWIZOE86ShRhXKnvRBZfhOT6t5/vwNp9WJpbUhT68w2aYWCTvslkm"
        "Zv29PlwUs87Syau+L171AwNqw7nQ2LbIPD8cv8GvtX/cpLVkZOGSyPiyAVdCuBqPKBsO44ci9jUDPhKxx+Jh/DiOfm7i1fy8+OHF"
        "o+HxrDb6dXBUOxOVwfe0/lGS0o9Jg59qd6IyeExb/lwbfDf4dnj88updSLPfkjhPaPvfk7B/JPAphc8S+JzCPxP4F0JJG30uaaNR"
        "ZC1unNLiYGM4wOPEjBMzgWYSzRSaaWKmiZlBo6A5hmaWmFlijqM5geakliyCuD5NbBpbzZEYc2jm0cwTM49mgZiF4SKLTYaYDJpF"
        "YhbRLKFZImYJzTIxy8PtITYrxKygWSVmFc0amjVi1tCsE7OOZgPNBjEbaDaJ2USzhWaLmC0028Rso8ni0yzaLGmVJZGyaHJocmhy"
        "xOSIyaHJo8mjyROTJyaPpoCmgKZATIGYApoimiKaIjFFYopoSmhKaErElIgpoSmjKaMpE1MmpoymgqaCpkJMhZgKGhWNikYlRiVG"
        "RbOjwXWx4d4wQA/hpsVkJv587PWhHm3rw633lth6bxvwycgvmMFO/4+fpE9Ff58Z8HkIX/ANnh/Vl8JhSkU="
    ),
    4: (
        "eNqd1M9P02AYB/B2GxsOkDFgDBhjv1dMaGL04MFkDXjRyTT8A0u3Fd6Frl3aLZFEEz0okvTG60H/E/8EEz158mZiYmLiAaMxGo36"
        "tu+3BQJcfBbavu/7efq0T0sfRp6VY4IXD6jkRHqqvUOd6Z5m9E2521O3NbllmrqmGtQZX+NHN91pekBXHlE3J97UVaPTU60dO8j0"
        "Z+SWamvUmbyN8YZqsFzLT3YSQW5z2zKHfXaGsbap61p70DUNd3TH6miW1rnRbQ/crE3qxNqmZWgWW0zxYjZR+5rcN7vGoK2bww51"
        "4nfdwbo38K+TxBpO1ENupjHs9XflJjuVJveG+qCrWpa6y+6xaWltVnlgDb2CzognWVWjw8kBrQuP6brYont0k0p1sR6qh55QknFG"
        "OoPdvtsYJ7R1je4/5ethR7xOG43Grb8svE1dGNDW/npOODNmFL5PK5SxYcu2W+y6u/c03aZkkWTd6iTn1xbr0Xpsj5KyE2pdPl7z"
        "/pk1LwmiKLA/Fu5WwIb/ELy8yKs7UfeN0FhPk8ffCX9ybMM7OPlGkBiJe0dkgiTYEyNJMhs8A5I+fRO8gVLQksPayX1C8VsTtISs"
        "nj5NGL2Q9tcOw0cNffHcjZc1vn9Vu+LFW4zfocZ7zH+obXnxEeufam9eu/E5uCY+/wX+K9a/Ie873A+4n3C/4H7D/YETFD4vKNyL"
        "Cl8PKTwvjHuPwEXgRuCicDG4UbhRuAtwcbgxuHG4cbgJuItwk4rfez6fgE9gfQp5U3BJuCRcEm4abjp4htzNwM3AzcLNwqXgUnAp"
        "uDm4ueDfhLs0XBpuHm4ebgFuAW4BbhFuES4Dl4HLwC3BLcFl4bJwWbhluGW4HOZz8Dms55CXg8vD5eHycHm4PFwBrgBXgCvAFeCK"
        "cEW4IlwRrghXgivBleBKcCW4MlwZrgxXhivDVeAqcBW4ClwFrgpXhavCVeGqcBKcBCfBSXAS3Ir3bSAiiRx9albP/15e/Y9vIfvJ"
        "/wCU1XKF"
    ),
    5: (
        "eNqd1E1rE0EYB/BskiY1bW2atmn6nvdsBBfEiwchi/WisVH6BcIm2XRCk92wm4AFBb1Yhbk5FvSb+BEEPXnyJgiC4KGiiEVRZ3b+"
        "mzYiHnxCdnZmfs/MZIbMvYknx5GAF3eZSsM9w91jdL5nWn1b6/SMXVNr2HbXNCxGp6/It2uimT1m5ftM5MTqXcNq9Qxnzx1l+i1a"
        "w3BNRmdvoL5tWDzX8ZNpfJRb33XsYZ+PMNW0u12zOejYlqjddFqmY7audpoDkbXDaLRpO5bp8M6knMwlRt/U+nbHGjS79rDFaOyW"
        "qGx5FX+dJFqjEQ+JZVrDXn9fq/OhTI2/m06nySertx271xi2294S1cN04F+xoMsypTM64Q3Iy9Zgvy82hwbbl9ijhwdsh6nVEFUu"
        "s1qtdv0XD+9RDQxYoxqsBh8wqmyxAWfDhus2+BI7t82uy8iqenjOn0lRxJeHeAbwkB8EHCObNNi4cHriO3+bWKlGqtEDRopyYhoR"
        "527ynUucPnm/cWrbexk/dxIlMe+NzJA4PxeSIIujnSYpsf7x7TuqjJdx3d9GRrJyK/z18I0gZTHCUWh8y589FfG8IssXlYtevEb9"
        "DUZ+i/Z3lbYX79H/ofLqpYiPo5XI9k/wn9H/BXlf4b7BHcN9h/sB9xMuoMv2gC69osv+oC7zQvjFYbgw3ARcBC4KNwk3CXcGLgY3"
        "BTcNNw03A3cWblb3d1y2x+Hj6J9D3hxcAi4Bl4Cbh5sfnZx0C3ALcItwi3BJuCRcEm4Jbmn0R5IuBZeCW4ZbhluBW4FbgVuFW4Vb"
        "g1uDW4Nbh1uH24DbgNuA24TbhEujPQ2fRn8aeWm4DFwGLgOXgcvAZeGycFm4LFwWLgeXg8vB5eBycHm4PFweLg+XhyvAFeAKcAW4"
        "AlwRrghXhCvCFeFKcCW4ElwJrgSnwqlwKpwKp8KVvRshdPqOIgoJn9wu5f+9Hc//efPxj/YbI+5YyA=="
    ),
}


def _load(protocol):
    return pickle.loads(zlib.decompress(base64.b64decode(PICKLES[protocol])))


@pytest.mark.parametrize("protocol", sorted(PICKLES))
def test_a_pickled_mask_loads_as_a_mask(protocol):
    mask = _load(protocol)["mask"]
    # BooleanImage is a deprecated name now: the mask loads as an Image
    assert type(mask) is Image
    assert mask.pixels.dtype == bool and mask.pixels.shape == (1, 6, 7)
    assert_array_equal(mask.pixels[0], MASK)
    assert mask.n_true() == MASK.sum()
    assert_array_equal(mask.true_indices(), np.argwhere(MASK))
    assert_array_equal(mask.landmarks["corners"].points, [[0, 0], [5, 6]])


@pytest.mark.parametrize("protocol", sorted(PICKLES))
def test_a_pickled_masked_image_keeps_its_mask(protocol):
    masked = _load(protocol)["masked"]
    assert isinstance(masked, MaskedImage)
    assert_array_equal(masked.pixels, np.arange(126).reshape(3, 6, 7) / 10.0)
    assert type(masked.mask) is Image and masked.mask.pixels.dtype == bool
    assert_array_equal(masked.mask.pixels[0], MASK)
    assert masked.n_true_pixels() == MASK.sum()
    assert_array_equal(masked.as_vector(), masked.pixels[:, MASK].ravel())
    assert_array_equal(masked.landmarks["corners"].points, [[1, 1], [4, 5]])
