from dataclasses import dataclass, field
from typing import Any, Dict, List

@dataclass
class LayerOutput:
    layer_name: str
    executed: bool = True
    score: float = 0.0
    confidence: float = 50.0
    meta: Dict[str, Any] = field(default_factory=dict)
