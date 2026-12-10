"""Locked experiment settings; smoke is for verification, standard for research runs."""

from dataclasses import asdict, dataclass
from pathlib import Path

ORIGINAL_CASES = ((20, 20), (60, 20), (60, 50))
ORIGINAL_LOADS = (.30, .60, .80, 1.00)
CENTRAL_RADIUS = (.24, .57)


@dataclass(frozen=True)
class StudyConfig:
    preset: str
    mse_steps: int
    pg_steps: int
    queue_pg_steps: int
    batch: int
    validation_layouts: int
    validation_frames: int
    test_layouts: int
    test_frames: int
    episodes: int
    arrival_frames: int
    queue_train_episodes: int
    queue_train_arrival_frames: int
    bootstraps: int
    master_seed: int = 2312226
    cases: tuple = ORIGINAL_CASES
    loads: tuple = ORIGINAL_LOADS
    queue_cap: int = 5
    deadline: int = 6
    radius_range: tuple = CENTRAL_RADIUS
    splits: tuple = (2100, 2200, 2300, 2400, 2500, 2600, 2700, 2800)

    @property
    def train_seeds(self):
        return (101, 211) if self.preset == "smoke" else (101, 211, 307, 401, 503, 601)

    @property
    def mse_check_every(self):
        return max(2, self.mse_steps // 4)

    @property
    def pg_check_every(self):
        return max(2, self.pg_steps // 4)

    @property
    def queue_pg_check_every(self):
        return max(1, self.queue_pg_steps // 2)

    def split(self, name):
        names = ("checkpoint", "rules", "heuristics", "test", "queues", "generalization", "queue_training", "queue_validation")
        return self.splits[names.index(name)]

    def as_dict(self):
        result = asdict(self)
        result["train_seeds"] = self.train_seeds
        return result


def make_config(preset="smoke"):
    profiles = {
        "smoke": dict(mse_steps=2, pg_steps=2, queue_pg_steps=2, batch=3,
                      validation_layouts=2, validation_frames=2, test_layouts=3,
                      test_frames=2, episodes=2, arrival_frames=10,
                      queue_train_episodes=4, queue_train_arrival_frames=10,
                      bootstraps=200),
        "standard": dict(mse_steps=100, pg_steps=100, queue_pg_steps=50, batch=16,
                         validation_layouts=16, validation_frames=4, test_layouts=40,
                         test_frames=8, episodes=24, arrival_frames=40,
                         queue_train_episodes=8, queue_train_arrival_frames=10,
                         bootstraps=2000),
    }
    if preset not in profiles:
        raise ValueError(f"Unknown preset {preset!r}; choose smoke or standard.")
    return StudyConfig(preset=preset, **profiles[preset])


def prepare_output(preset, output_root=None):
    import tempfile
    root = Path(output_root) if output_root is not None else Path.cwd()
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"d2d_advanced_{preset}_", dir=root))
