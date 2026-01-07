from dataclasses import dataclass

@dataclass
class CraftTextDetectionConfig:
    name: str = "craft_text_detection"
    config_type: str = "model"
    text_threshold: float = 0.7
    link_threshold: float = 0.5
    low_text: float = 0.2
    poly: bool = False
    estimate_num_chars: bool = False
    
