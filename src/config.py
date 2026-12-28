"""Validated run configuration.

Why a config object instead of loose kwargs: an invalid fraction or a
confidence floor outside [0, 1] should fail loudly at startup, not
silently produce a plausible-looking but meaningless report.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class RunConfig:
    epochs: int = 12
    lr: float = 1e-3
    seed: int = 0
    val_frac: float = 0.2
    test_frac: float = 0.2
    abstain_threshold: float = 0.9
    pretrained: bool = False
    augment: bool = True

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if not 0 < self.lr < 1:
            raise ValueError("lr must be in (0, 1)")
        for name in ("val_frac", "test_frac"):
            if not 0 < getattr(self, name) < 0.5:
                raise ValueError(f"{name} must be in (0, 0.5)")
        if self.val_frac + self.test_frac >= 1:
            raise ValueError("val_frac + test_frac must leave a train split")
        if not 0.5 <= self.abstain_threshold <= 1.0:
            raise ValueError("abstain_threshold must be in [0.5, 1.0]")
