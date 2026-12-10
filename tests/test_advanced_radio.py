import numpy as np
import torch

from advanced_study.radio import decode, reference_decode


def test_vectorized_decoder_matches_independent_reference_on_sic_chain():
    edge = torch.ones(4, 4) - torch.eye(4)
    tx = torch.zeros(4, 3, dtype=torch.bool)
    tx[0, 0] = True
    tx[2, [0, 1]] = True

    vectorized = decode(tx.unsqueeze(0), edge.unsqueeze(0))[0][0].cpu().numpy()
    reference = reference_decode(tx, edge)

    np.testing.assert_array_equal(vectorized, reference)
    np.testing.assert_array_equal(reference, [True, False, True, False])
