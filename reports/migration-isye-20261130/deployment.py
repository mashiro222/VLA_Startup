"""Explicit cross-cluster allocation guard and legacy reference mapping."""
import json
import os
import re
import ctypes
import subprocess
from pathlib import Path
from cbf_static.common import ROOT, digest


def settings():
    return json.loads((ROOT/'deployment.json').read_text())


def allocation_id():
    site=settings()['site']
    if site=='ucr':
        job=os.environ.get('SLURM_JOB_ID')
        if not job or not os.environ.get('CUDA_VISIBLE_DEVICES'):raise RuntimeError('UCR requires allocated Slurm GPU')
        return 'ucr-slurm:'+job
    if site=='isye':
        path=os.environ.get('_CONDOR_JOB_AD'); scratch=os.environ.get('_CONDOR_SCRATCH_DIR')
        if not path or not scratch or not Path(path).is_file() or not Path(scratch).is_dir():
            raise RuntimeError('ISyE requires a real HTCondor execute allocation')
        if not os.environ.get('CUDA_VISIBLE_DEVICES'):raise RuntimeError('HTCondor did not assign a GPU')
        ad=Path(path).read_text()
        def field(k):
            m=re.search(r'^'+k+r'\s*=\s*(\d+)\s*$',ad,re.M|re.I)
            if not m:raise RuntimeError('Missing Condor job identity '+k)
            return m.group(1)
        return 'isye-condor:'+field('ClusterId')+'.'+field('ProcId')
    raise RuntimeError('Unregistered deployment site')


def require_allocation():
    return allocation_id()


def check_gpu(name,phase):
    require_allocation()
    allowed=settings()['gpu_name_patterns']
    if not any(re.fullmatch(p,name) for p in allowed):
        raise RuntimeError(f'GPU {name!r} is outside the user-authorized site allowlist')


def resolve_reference(value):
    old=Path(settings()['original_root']).resolve(); path=Path(value)
    new_root=ROOT.resolve()
    if path.is_absolute():
        path=path.resolve()
        try:target=(new_root/path.relative_to(old)).resolve()
        except ValueError:
            if path.is_relative_to(new_root):return path
            raise ValueError('Reference is outside original/deployed project')
    else:target=(new_root/path).resolve()
    if not target.is_relative_to(new_root):raise ValueError('Reference escapes deployed project')
    return target


def validate_deployment(run,manifest):
    migration=manifest['migration']
    original=json.loads((run/'origin-manifest.json').read_text())
    if digest(run/'origin-manifest.json')!=migration['original_manifest_sha256']:
        raise ValueError('Original manifest receipt changed')
    if digest(run/'config.json')!=original['config_sha256']:
        raise ValueError('Migration changed scientific config/checkpoint identity')
    if not migration['scientific_config_unchanged']:raise ValueError('Unapproved scientific change')
    d=settings()
    if d['site']=='isye' and d['gpu_name_patterns']!=['NVIDIA A100.*','NVIDIA RTX A6000']:
        raise ValueError('ISyE must remain A100/A6000 only')
    if d['site']=='ucr' and d['gpu_name_patterns']!=['NVIDIA RTX 6000 Ada Generation']:
        raise ValueError('Unexpected UCR hardware contract')


def resolve_allocated_gpu(assigned, inventory):
    """Resolve Condor's abbreviated CUDA UUID against full NVML identities."""
    if ',' in assigned or not assigned:
        raise RuntimeError('Expected exactly one assigned CUDA GPU')
    rows = [[value.strip() for value in row.split(',')] for row in inventory.strip().splitlines()]
    if any(len(row) != 3 for row in rows):
        raise RuntimeError('Malformed NVIDIA GPU identity inventory')
    matches = [row for row in rows if (row[0] == assigned if assigned.isdigit()
               else assigned.startswith('GPU-') and row[2].startswith(assigned))]
    if len(matches) != 1:
        raise RuntimeError('Assigned GPU UUID is missing or ambiguous in NVIDIA inventory')
    return matches[0]


def canonical_pci_bus_id(value):
    """Normalize NVML/CUDA/DRM formatting without discarding the PCI domain."""
    match = re.fullmatch(r'([0-9a-fA-F]{1,8}):([0-9a-fA-F]{1,2}):([0-9a-fA-F]{1,2})\.([0-7])', value.strip())
    if not match:
        raise ValueError('Malformed PCI bus ID: ' + repr(value))
    domain, bus, device, function = (int(part, 16) for part in match.groups())
    return f'{domain:04x}:{bus:02x}:{device:02x}.{function:x}'


def select_egl_device(details, expected_uuid):
    """Require a unique CUDA UUID; virtualized DRM PCI paths can alias."""
    matches = [d['egl_index'] for d in details
               if d.get('cuda_uuid', '').lower() == expected_uuid.lower()]
    if len(matches) != 1:
        raise RuntimeError(f'Cannot uniquely map allocated GPU UUID to EGL: {details}')
    return matches[0]


def egl_device_index():
    """Resolve Condor's GPU UUID without changing CUDA_VISIBLE_DEVICES.

    Match the EGL_NV_device_cuda handle's full UUID to the allocated UUID.
    PCI addresses are diagnostic only: virtualization can expose aliases.
    """
    require_allocation()
    assigned=os.environ['CUDA_VISIBLE_DEVICES']
    if ',' in assigned:raise RuntimeError('Expected a single assigned Condor GPU')
    inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,pci.bus_id,uuid','--format=csv,noheader,nounits'],text=True)
    physical,pci,uuid=resolve_allocated_gpu(assigned,inventory)
    cuda=ctypes.CDLL('libcuda.so.1')
    if cuda.cuInit(0):raise RuntimeError('CUDA initialization failed during EGL mapping')
    egl=ctypes.CDLL('libEGL.so.1')
    egl.eglGetProcAddress.argtypes=[ctypes.c_char_p];egl.eglGetProcAddress.restype=ctypes.c_void_p
    def proc(name,result,*args):
        address=egl.eglGetProcAddress(name.encode())
        if not address:raise RuntimeError('Missing EGL device query '+name)
        return ctypes.CFUNCTYPE(result,*args)(address)
    query=proc('eglQueryDevicesEXT',ctypes.c_uint,ctypes.c_int,ctypes.POINTER(ctypes.c_void_p),ctypes.POINTER(ctypes.c_int))
    string=proc('eglQueryDeviceStringEXT',ctypes.c_char_p,ctypes.c_void_p,ctypes.c_int)
    attribute=proc('eglQueryDeviceAttribEXT',ctypes.c_uint,ctypes.c_void_p,ctypes.c_int,ctypes.POINTER(ctypes.c_ssize_t))
    devices=(ctypes.c_void_p*32)();count=ctypes.c_int()
    if not query(32,devices,ctypes.byref(count)):raise RuntimeError('EGL device enumeration failed')
    details=[]
    for i in range(count.value):
        render=string(devices[i],0x3377);device_pci=None
        if render:
            device=Path('/sys/class/drm')/Path(render.decode()).name/'device'
            if device.exists():device_pci=canonical_pci_bus_id(device.resolve().name)
        ordinal=ctypes.c_ssize_t(-1)
        has_ordinal=bool(attribute(devices[i],0x323A,ctypes.byref(ordinal)))
        cuda_pci=None;cuda_uuid=''
        if has_ordinal:
            bus=ctypes.create_string_buffer(64)
            if cuda.cuDeviceGetPCIBusId(bus,len(bus),ordinal.value)==0:
                cuda_pci=canonical_pci_bus_id(bus.value.decode())
            raw_uuid=(ctypes.c_ubyte*16)()
            if cuda.cuDeviceGetUuid(ctypes.byref(raw_uuid),ordinal.value)==0:
                h=bytes(raw_uuid).hex()
                cuda_uuid='GPU-'+h[:8]+'-'+h[8:12]+'-'+h[12:16]+'-'+h[16:20]+'-'+h[20:]
        details.append({'egl_index':i,'pci_bus_id':device_pci,'cuda_pci_bus_id':cuda_pci,'cuda_device_attribute':ordinal.value if has_ordinal else None,'cuda_uuid':cuda_uuid})
        egl.eglGetError()
    selected=select_egl_device(details,uuid)
    from cbf_static.common import save
    save(ROOT/'infra'/('egl-mapping-'+allocation_id().replace(':','-')+'.json'),
         {'allocated_cuda_visible_devices':assigned,'gpu_uuid':uuid,'pci_bus_id':pci,'egl_index':selected,'devices':details,'mapping_method':'EGL_CUDA_DEVICE_NV + cuDeviceGetUuid'})
    return selected
