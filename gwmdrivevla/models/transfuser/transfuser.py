# Modified for GWMDriveVLA: package namespace and integration names.
"""Framework model boundary for the released SimScale LTF policy."""

from gwmdrivevla.models.base import BaseModel

from .assets import verify_checkpoint


class Model(BaseModel):
    @classmethod
    def from_config(cls, config, *, device, distributed):
        del distributed
        return cls(config, device=device)

    def __init__(self, config, *, device="cpu"):
        super().__init__(config)
        path = self.model_config.get("CHECKPOINT")
        if not path:
            raise ValueError("MODEL.CHECKPOINT is required for TransFuser")
        self.checkpoint_identity = verify_checkpoint(path)
        from .policy import LtfPolicy

        self.policy = LtfPolicy(path, device=device)
        self.network = self.policy.model

    def forward(self, requests):
        return self.policy.predict_batch(requests)

    def predict_batch(self, requests):
        return self(requests)

    def get_checkpoint_metadata(self):
        return {
            "public_asset": self.checkpoint_identity,
            "trajectory_steps": 8,
            "seconds_per_step": 0.5,
            "frame": "rig",
        }
