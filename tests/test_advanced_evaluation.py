from advanced_study.config import make_config
from advanced_study.evaluation import queue_sweep
from advanced_study.policies import make_model


def test_queue_conservation_holds_for_controlled_frame_and_deadline_settings():
    config = make_config("smoke")
    model = make_model(101)
    records = queue_sweep(
        {"base": model, "gnn": model}, {}, config, 101, "cpu", 2500,
        ("Fixed 3", "DNN", "Delivery DNN + GNN"),
        slots=10, deadline_frames=4, arrival_frames=10,
    )

    assert len(records) == config.episodes * 3
    for row in records:
        assert row["delivered"] + row["overflow"] + row["expired"] == row["arrivals"]
        assert row["deadline_slots"] == 40
        assert row["frame_slots"] == 10
        for importance in range(1, 4):
            total = row[f"importance_{importance}_delivered"] + row[f"importance_{importance}_overflow"] + row[f"importance_{importance}_expired"]
            assert total == row[f"importance_{importance}_arrivals"]
    for episode in range(config.episodes):
        arrivals = {row["arrivals"] for row in records if row["episode"] == episode}
        assert len(arrivals) == 1
