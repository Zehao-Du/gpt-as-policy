"""Vendor HDF5 import; heavy dependencies are only needed in the helper process."""
import json
import math
from pathlib import Path
import sys


def resolve_times(values, count, fps):
    if count < 2: raise ValueError('至少需要两帧')
    if values is None:
        if fps is None or not math.isfinite(fps) or fps<=0: raise ValueError('无可靠时间戳，请明确填写采集频率')
        return [i/fps for i in range(count)]
    values=[float(x) for x in values]
    if len(values)!=count or not all(math.isfinite(x) for x in values) or any(b<=a for a,b in zip(values,values[1:])):
        raise ValueError('时间戳必须有限且严格递增；不能静默用默认频率替代')
    return [x-values[0] for x in values]


def read_episode(path, fps=None, previews_only=False):
    import h5py
    import numpy as np
    from .controller import vector
    path=Path(path).resolve()
    with h5py.File(path,'r') as f:
        count=int(f['size'][()])
        if count<2: raise ValueError('有效帧不足')
        left=f['arm/jointStatePosition/puppetLeft'][:]
        right=f['arm/jointStatePosition/puppetRight'][:]
        if left.shape!=(count,7) or right.shape!=(count,7): raise ValueError('从臂记录形状无效')
        positions=[vector(list(a)+list(b)) for a,b in zip(left,right)]
        raw=f['timestamp'][:].tolist() if 'timestamp' in f else None
        timing_error=None
        try: times=resolve_times(raw,count,fps)
        except ValueError as exc:
            if not previews_only: raise
            times=None; timing_error=str(exc)
        cameras={}
        for camera in ('front','left','right'):
            values=f['camera/color/'+camera]
            if len(values)!=count: raise ValueError('图像与动作帧数不一致')
            paths=[]
            for index in (0,count-1):
                value=values[index]
                if not isinstance(value,(str,bytes,np.bytes_)): raise ValueError('本版预览需要厂商图片路径索引格式')
                relative=value.decode() if isinstance(value,bytes) else value
                target=(path.parent/relative).resolve()
                if not target.is_relative_to(path.parent) or not target.is_file(): raise ValueError('图片路径越界或缺失：'+str(target))
                paths.append(str(target))
            cameras[camera]=paths
        return dict(path=str(path),name=str(path.parent.name),count=count,positions=positions,
                    times=times,timing_error=timing_error,cameras=cameras,
                    timing_source='timestamp' if raw is not None else 'explicit_fps')


def scan(root):
    root=Path(root)
    paths=[root] if root.is_file() else sorted(root.rglob('*.hdf5'))
    records=[]; errors=[]
    for path in paths:
        if any(part.startswith('.') for part in path.parts): continue
        try: records.append(read_episode(path,previews_only=True))
        except Exception as exc: errors.append(f'{path}: {exc}')
    return {'episodes':records,'errors':errors}

if __name__=='__main__':
    try:
        if sys.argv[1]=='scan': result=scan(sys.argv[2])
        else: result=read_episode(sys.argv[2],float(sys.argv[3]) if len(sys.argv)>3 else None)
        print(json.dumps(result,allow_nan=False))
    except Exception as exc: print(str(exc),file=sys.stderr); sys.exit(1)
