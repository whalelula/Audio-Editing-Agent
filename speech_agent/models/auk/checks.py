"""AuK required local assets."""
from ..assets import check_assets


def asset_checks(config):
    return check_assets('auk', config, ('config', 'checkpoint', 'qwen_path'),
                        files={'checkpoint': ('vae.safetensors',)})
