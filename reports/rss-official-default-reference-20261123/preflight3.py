from pathlib import Path
import importlib.metadata
import json
import sys
import time
ROOT=Path('/storage/scratch1/1/gliu386/VLA_Startup')
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.extend([str(ROOT/'.runtime/reference_torchvision0201_cpu_20261123'),str(ROOT/'.runtime/server/lib/python3.11/site-packages')])
print('NATIVE_PREFLIGHT_OVERLAY_APPENDED',flush=True)
from vla_arena.models.openpi import evaluator as official
print('NATIVE_PREFLIGHT_EVALUATOR_IMPORTED',flush=True)
cfg=official.GenerateConfig(train_config_name='pi05_vla_arena',policy_checkpoint_dir=str(ROOT/'.runtime/checkpoints/pi05_vla_arena-official-redownload-20261123'),auto_start_policy_server=False)
target=official._resolve_policy_target(cfg)
print('NATIVE_PREFLIGHT_TARGET_RESOLVED',flush=True)
names=['mujoco','robosuite','torch','numpy','jax','jaxlib','flax','transformers','torchvision','websockets']
record={'time':time.time(),'target_config':target[2],'checkpoint':str(target[1]),'sys_path':sys.path,'packages':{n:importlib.metadata.version(n) for n in names},'module_files':{n:getattr(sys.modules.get(n),'__file__',None) for n in names}}
from rss_official_default_reference import require_arena_runtime, require_torchvision_runtime
require_arena_runtime(record);require_torchvision_runtime(record)
(ROOT/'reports/rss-official-default-reference-20261123/preflight3.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2),flush=True)
