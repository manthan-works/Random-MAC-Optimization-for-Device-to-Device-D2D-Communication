import torch

from advanced_study.policies import make_model, set_mode_trainable
from advanced_study.radio import random_frame, rng, schedule, snapshot
from advanced_study.training import reinforce_batch


def test_reinforce_uses_exact_delivery_and_backpropagates_through_graph_scores():
    model = make_model(17)
    parameters = set_mode_trainable(model, "gnn")
    x, edge, on, _ = snapshot(4, 20, 20, .8, rng(2312226, 17), "cpu")
    draws = random_frame(4, 20, 20, rng(2312226, 18), "cpu")

    batch = reinforce_batch(model, "gnn", x, edge, on, 20, draws)
    batch.loss.backward()

    assert batch.loss.ndim == 0 and batch.loss.requires_grad
    assert torch.isfinite(batch.loss)
    assert ((batch.reward >= 0) & (batch.reward <= 1)).all()
    assert (batch.degrees[on] >= 1).all() and (batch.degrees[on] <= 8).all()
    assert (batch.degrees[~on] == 0).all()
    plan = schedule(batch.degrees, draws[0], 20)
    assert torch.equal(plan.sum(-1), batch.degrees)
    assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in parameters)
    assert all(parameter.grad is None for parameter in model.local.parameters())


def test_policy_gradient_fit_records_checkpoints_and_restores_one_selected_state():
    from advanced_study.config import make_config
    from advanced_study.training import delivery_validation_set, fit_policy_gradient

    config = make_config("smoke")
    model = make_model(17)
    panels = delivery_validation_set(config, "cpu", config.split("checkpoint"))

    history, lambdas = fit_policy_gradient(model, "gnn", config, 17, "cpu", panels)

    assert len(history) == 2
    assert sum(row["selected"] for row in history) == 1
    assert [row["step"] for row in history] == [0, 2]
    assert [row["step"] for row in lambdas] == [0, 1, 2]
    assert all(row["method"] == "REINFORCE" for row in history)


def test_queue_reinforce_conserves_arrivals_and_has_finite_loss():
    from advanced_study.config import make_config
    from advanced_study.training import queue_reinforce_batch

    config = make_config("smoke")
    model = make_model(101)
    set_mode_trainable(model, "gnn")
    batch = queue_reinforce_batch(model, "gnn", config, 101, 1, "cpu", config.split("queue_training"))
    batch.loss.backward()

    assert torch.isfinite(batch.loss)
    assert ((batch.reward >= 0) & (batch.reward <= 1)).all()
    assert torch.equal(batch.delivered + batch.overflow + batch.expired, batch.arrivals)


def test_mse_training_draws_are_seeded_and_distinct_across_steps():
    from advanced_study.config import make_config
    from advanced_study.training import training_example

    config = make_config("smoke")
    model = make_model(17)
    first = training_example(model, "dnn", config, 17, 0, 0, "cpu", split=100, draw_id=1)
    repeated = training_example(model, "dnn", config, 17, 0, 0, "cpu", split=100, draw_id=1)
    later = training_example(model, "dnn", config, 17, 0, 0, "cpu", split=100, draw_id=2)

    assert torch.equal(first[0], repeated[0]) and torch.equal(first[3], repeated[3])
    assert not torch.equal(first[0], later[0])
