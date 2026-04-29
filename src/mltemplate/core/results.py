from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TrainResult:
    model_key: str
    trainer_key: str
    loss: float
    metadata: dict = field(default_factory=dict)


@dataclass
class ValidationResult:
    validator_key: str
    metrics: dict[str, float]

    def summary(self) -> str:
        lines = [f"Validator: {self.validator_key}"]
        for k, v in self.metrics.items():
            lines.append(f"  {k}: {v:.4f}")
        return "\n".join(lines)
