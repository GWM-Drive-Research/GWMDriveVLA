from gwmdrivevla.models.drivebase.drivebase import DriveBaseModel
from gwmdrivevla.utils.config import normalized_config

class DriveBasePlusModel(DriveBaseModel):
    @classmethod
    def from_config(cls, config, *, device, distributed=None):
        config = normalized_config(config)
        settings = config['MODEL'].setdefault('CONFIG', {})
        # Cached planner evaluation uses already adapted features; no second LoRA pass.
        settings['ADAPT_VLM'] = not settings.get('USE_CACHED_VLM', True)
        return super().from_config(config, device=device, distributed=distributed)

Model = DriveBasePlusModel
