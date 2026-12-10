import numpy as np
import torch

from advanced_study.policies import GRAPH_MODES, make_model
from advanced_study.radio import rng, snapshot


def test_all_graph_modes_preserve_probability_and_copy_budget():
    model = make_model(902)
    x, edge, on, _ = snapshot(3, 20, 20, .8, rng(2312226, 902), "cpu")
    with torch.no_grad():
        model.refine.weight.copy_(.03 * torch.randn(
            model.refine.weight.shape, generator=torch.Generator().manual_seed(902)))
        probabilities = {
            mode: model.probabilities(x, edge, mode)
            for mode in ("dnn", *GRAPH_MODES)
        }

    degrees = torch.arange(1, 9).float()
    for mode, prob in probabilities.items():
        np.testing.assert_allclose(prob.sum(-1), 1, atol=2e-6, err_msg=mode)
        np.testing.assert_allclose(prob @ degrees, 3, atol=2e-5, err_msg=mode)
    assert not torch.allclose(probabilities["gnn"], probabilities["shuffled"])
    assert not torch.allclose(probabilities["capacity"], probabilities["gnn"])
    assert model.residual_parameter_count() > 0
