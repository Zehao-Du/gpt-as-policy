import json
from pathlib import Path

JOG_MAX_STEP_MM = 20

def load_config(path):
    path=Path(path).expanduser().resolve()
    config=json.loads(path.read_text())
    config.setdefault('hold_verified',False)
    config.setdefault('feedback_timeout',.5)
    config['log_dir']=str((path.parent/config.get('log_dir','logs')).resolve())
    if 'single_arm_script' in config:
        config['single_arm_script'] = str((path.parent / config['single_arm_script']).resolve())
    return config
