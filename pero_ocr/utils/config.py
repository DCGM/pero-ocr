"""Reading values from the configs (config.ini sections)."""
import json
import logging

logger = logging.getLogger(__name__)


def config_get_list(config, key, fallback=None):
    """Get list from config."""
    fallback = fallback if fallback is not None else []

    if key not in config:
        return fallback

    try:
        value = json.loads(config[key])
    except json.decoder.JSONDecodeError as e:
        logger.info(f'Failed to parse list from config key "{key}", returning fallback {fallback}:\n{e}')
        return fallback
    else:
        return value
