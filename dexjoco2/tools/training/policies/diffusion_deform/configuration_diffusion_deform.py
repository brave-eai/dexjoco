from dataclasses import dataclass, field

from lerobot.configs import PreTrainedConfig
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig

from tools.training.common.policy_contract import FINGERS, MODES, TACMAP_ENCODING


# Checkpoint row assignments are independent of the active hands and token order.
HANDS = MODES["bimanual"]
SENSOR_IDS = {
    f"observation.tactile.{side}.{finger}": (hand_id, finger_id)
    for hand_id, side in enumerate(HANDS)
    for finger_id, finger in enumerate(FINGERS)
}


@PreTrainedConfig.register_subclass("diffusion_deform")
@dataclass
class DiffusionDeformConfig(DiffusionConfig):
    use_tactile: bool = True
    use_finger_embedding: bool = False  # Enabled by the diffusion_deform presets.
    tactile_keys: list[str] = field(default_factory=lambda: list(SENSOR_IDS))
    tactile_shape: tuple[int, int] = (240, 240)
    tactile_encoding: str = "mm"  # Checkpoints predating Lite store millimetres.
    tactile_type: str = "feat"
    tactile_image_size: tuple[int, int] = (256, 256)
    tactile_depth_scale_mm: float = 15.0
    tactile_projection_dim: int = 24

    def __post_init__(self):
        super().__post_init__()
        if self.tactile_encoding not in ("mm", TACMAP_ENCODING):
            raise ValueError("Unknown tactile encoding")
        if self.tactile_type not in ("feat", "full"):
            raise ValueError("tactile_type must be 'feat' or 'full'")
        if self.tactile_depth_scale_mm <= 0:
            raise ValueError("tactile_depth_scale_mm must be positive")
        if self.tactile_projection_dim <= 0:
            raise ValueError("tactile_projection_dim must be positive")
        if not self.tactile_keys or len(set(self.tactile_keys)) != len(self.tactile_keys):
            raise ValueError("tactile_keys must be nonempty and unique")
        if any(not key.startswith("observation.tactile.") for key in self.tactile_keys):
            raise ValueError("tactile_keys must start with observation.tactile.")
        if self.use_tactile and self.use_finger_embedding:
            for key in self.tactile_keys:
                if key not in SENSOR_IDS:
                    raise ValueError(f"Unknown tactile key for hand and finger embeddings: {key}")
        if any(len(shape) != 2 or min(shape) <= 0 for shape in (self.tactile_shape, self.tactile_image_size)):
            raise ValueError("Tactile shapes must have two positive dimensions")

    def set_dataset_feature_metadata(self, features: dict) -> None:
        if not self.use_tactile:
            return
        for key in self.tactile_keys:
            if key not in features:
                raise ValueError(f"Dataset is missing tactile depth field {key}")
            feature = features[key]
            if tuple(feature["shape"]) != tuple(self.tactile_shape) or feature["dtype"] != "float32":
                raise ValueError(f"{key}: expected float32 {self.tactile_shape}, got {feature}")

    def validate_features(self) -> None:
        # Wrench is intentionally not an input modality in this depth-only adapter.
        self.input_features = {
            key: value
            for key, value in self.input_features.items()
            if not key.startswith(("observation.tactile.", "observation.finger_wrench."))
        }
        super().validate_features()
