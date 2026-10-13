import json,os,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'workspace/gpu/runtime'),str(root/'workspace/gpu')]
from gpu_backend import Backend
started=time.monotonic()
backend=Backend()
result=dict(ready=True,source='isolated repaired candidate',initialization_seconds=time.monotonic()-started,robot_config=str(root/'workspace/gpu/so101.xrdf'))
(root/'diagnostics/gpu-check.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
