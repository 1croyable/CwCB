"""Compile CUDA with bundled NVRTC and launch PTX through the CUDA driver."""

import ctypes as ct
import hashlib
import os
import tempfile
from pathlib import Path
import torch

# Two warps per block, with smaller thread groups for individual states.
THREADS_PER_BLOCK = 64
FORWARD_LANES_PER_STATE = 8
BACKWARD_LANES_PER_STATE = 16

_modules = {}
_nvrtc_library = None


def _compile(source, capability, defines):
    global _nvrtc_library
    if _nvrtc_library is None:
        libraries = Path(torch.__file__).parent / "lib"
        library = next(p for p in libraries.glob("nvrtc64_*.dll") if ".alt." not in p.name)
        directory = os.add_dll_directory(str(libraries))
        compiler = ct.WinDLL(str(library))
        compiler._directory_handle = directory
        compiler.nvrtcCreateProgram.argtypes = [
            ct.POINTER(ct.c_void_p),
            ct.c_char_p,
            ct.c_char_p,
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
        ]
        compiler.nvrtcCompileProgram.argtypes = [ct.c_void_p, ct.c_int, ct.POINTER(ct.c_char_p)]
        compiler.nvrtcGetProgramLogSize.argtypes = [ct.c_void_p, ct.POINTER(ct.c_size_t)]
        compiler.nvrtcGetProgramLog.argtypes = [ct.c_void_p, ct.c_void_p]
        compiler.nvrtcGetPTXSize.argtypes = [ct.c_void_p, ct.POINTER(ct.c_size_t)]
        compiler.nvrtcGetPTX.argtypes = [ct.c_void_p, ct.c_void_p]
        compiler.nvrtcDestroyProgram.argtypes = [ct.POINTER(ct.c_void_p)]
        _nvrtc_library = compiler
    c = _nvrtc_library
    program = ct.c_void_p()
    code = c.nvrtcCreateProgram(
        ct.byref(program), source.read_bytes(), source.name.encode(), 0, None, None
    )
    if code:
        raise RuntimeError(f"nvrtcCreateProgram failed: {code}")
    try:
        options = [
            f"--gpu-architecture=compute_{capability[0]}{capability[1]}".encode(),
            b"--std=c++17",
        ]
        options.extend(f"-DRAYBIND_{name}={value}".encode() for name, value in defines.items())
        array = (ct.c_char_p * len(options))(*options)
        code = c.nvrtcCompileProgram(program, len(options), array)
        if code:
            size = ct.c_size_t()
            c.nvrtcGetProgramLogSize(program, ct.byref(size))
            log = ct.create_string_buffer(size.value)
            c.nvrtcGetProgramLog(program, log)
            raise RuntimeError(
                "Native CUDA compilation failed:\n" + log.value.decode(errors="replace")
            )
        size = ct.c_size_t()
        c.nvrtcGetPTXSize(program, ct.byref(size))
        ptx = ct.create_string_buffer(size.value)
        c.nvrtcGetPTX(program, ptx)
        return ptx.value
    finally:
        c.nvrtcDestroyProgram(ct.byref(program))


def _check(code):
    if code:
        name = ct.c_char_p()
        _driver().cuGetErrorName(code, ct.byref(name))
        raise RuntimeError(f"CUDA driver error {code}: {name.value}")


def _driver():
    if not hasattr(_driver, "value"):
        d = ct.WinDLL("nvcuda.dll")
        d.cuModuleLoad.argtypes = [ct.POINTER(ct.c_void_p), ct.c_char_p]
        d.cuModuleGetFunction.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_char_p]
        d.cuLaunchKernel.argtypes = [
            ct.c_void_p,
            ct.c_uint,
            ct.c_uint,
            ct.c_uint,
            ct.c_uint,
            ct.c_uint,
            ct.c_uint,
            ct.c_uint,
            ct.c_void_p,
            ct.POINTER(ct.c_void_p),
            ct.c_void_p,
        ]
        _driver.value = d
    return _driver.value


def _module(interval, shift_code, lanes, pipeline=0):
    device = torch.cuda.current_device()
    cache_key = (device, interval, shift_code, lanes, pipeline)
    if cache_key in _modules:
        return _modules[cache_key]

    defines = {
        "REVERSE_BUILD": int(interval > 0),
        "REV_INTERVAL": interval,
        "SHIFT_CODE": int(shift_code),
        "LANES": lanes,
        "PIPE_TILE": pipeline,
    }
    capability = torch.cuda.get_device_capability()
    source = Path(__file__).with_name("cuda_forward.cu")
    digest = hashlib.sha256(source.read_bytes() + repr(defines).encode()).hexdigest()
    default_cache = Path.home() / ".cache" / "raybind"
    cache = Path(os.environ.get("RAYBIND_CACHE_DIR", default_cache)) / "native"
    cache.mkdir(parents=True, exist_ok=True)
    ptx = cache / f"{digest[:16]}_sm{capability[0]}{capability[1]}.ptx"
    if not ptx.is_file():
        code = _compile(source, capability, defines)
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as temporary:
            temporary.write(code)
        path = Path(temporary.name)
        try:
            path.replace(ptx)
        except OSError:
            if not ptx.is_file():
                raise
        finally:
            path.unlink(missing_ok=True)

    driver = _driver()
    _check(driver.cuInit(0))
    module = ct.c_void_p()
    _check(driver.cuModuleLoad(ct.byref(module), str(ptx).encode("utf-8")))
    forward = ct.c_void_p()
    backward = ct.c_void_p()
    name = b"raybind_forward_pipeline" if pipeline else b"raybind_forward64"
    _check(driver.cuModuleGetFunction(ct.byref(forward), module, name))
    _check(driver.cuModuleGetFunction(ct.byref(backward), module, b"raybind_backward64"))
    _modules[cache_key] = module, forward, backward
    return _modules[cache_key]


def forward(
    values,
    outputs,
    history,
    epsilon,
    store,
    prepared=None,
    reversible=None,
    lanes_override=None,
):
    M, H, a, ck, pa, pc, ra, cq, p, alpha, beta, nu, theta, label, ql, gain = values
    y, mf, hf = outputs
    sm, sh = history
    batch, heads, time, channels, _ = ck.shape
    editor, norm, kappa = prepared if prepared is not None else (M, M, M)
    cache, flags, interval = reversible if reversible is not None else (M, M, 0)
    states = batch * heads * channels
    pipeline = 0
    if prepared is not None and states <= 128 and time >= 128 and not interval and not store:
        pipeline = 4 if states <= 64 else 8
    lanes = lanes_override or FORWARD_LANES_PER_STATE
    # The pipeline uses one warp for each of the two memory updates.
    compile_lanes = 32 if pipeline else lanes
    function = _module(interval, pc.ndim == 4, compile_lanes, pipeline)[1]
    if pipeline:
        tensors = (
            M,
            H,
            a,
            ck,
            ra,
            cq,
            editor,
            kappa,
            alpha,
            beta,
            nu,
            theta,
            label,
            ql,
            gain,
            y,
            mf,
            hf,
        )
        scalars = (
            ct.c_int(heads),
            ct.c_int(time),
            ct.c_int(channels),
            ct.c_float(epsilon),
        )
    else:
        tensors = (
            M,
            H,
            a,
            ck,
            pa,
            pc,
            ra,
            cq,
            p,
            editor,
            norm,
            kappa,
            alpha,
            beta,
            nu,
            theta,
            label,
            ql,
            gain,
            y,
            mf,
            hf,
            sm,
            sh,
            cache,
            flags,
        )
        scalars = (
            ct.c_int(batch * heads),
            ct.c_int(heads),
            ct.c_int(time),
            ct.c_int(channels),
            ct.c_int(int(store)),
            ct.c_float(epsilon),
            ct.c_int(int(prepared is not None)),
            ct.c_int(interval),
        )
    arguments = [ct.c_void_p(x.data_ptr()) for x in tensors] + list(scalars)
    addresses = (ct.c_void_p * len(arguments))(
        *(ct.cast(ct.byref(x), ct.c_void_p).value for x in arguments)
    )
    threads = THREADS_PER_BLOCK
    per_block = threads // lanes
    grid = (
        batch * heads * channels
        if pipeline
        else (batch * heads * channels + per_block - 1) // per_block
    )
    _check(
        _driver().cuLaunchKernel(
            function,
            grid,
            1,
            1,
            threads,
            1,
            1,
            0,
            ct.c_void_p(torch.cuda.current_stream().cuda_stream),
            addresses,
            None,
        )
    )


def backward(values, history, cotangents, grads, graw, epsilon, prepared, reversible=None):
    batch, heads, time, channels, _ = values[3].shape
    placeholder = values[0]
    editor, norm, kappa = prepared if prepared is not None else (placeholder,) * 3
    cache, flags, interval = reversible if reversible is not None else (placeholder, placeholder, 0)
    lanes = BACKWARD_LANES_PER_STATE
    function = _module(interval, values[5].ndim == 4, lanes)[2]
    head_tmp = placeholder.new_empty(batch, heads, time, channels, 32)
    replay = placeholder
    if interval:
        replay = placeholder.new_empty(batch, heads, channels, interval, 3, 64)
    tensors = (
        *history,
        *values[2:9],
        editor,
        norm,
        kappa,
        *values[9:],
        *cotangents,
        *grads,
        graw,
        cache,
        flags,
        head_tmp,
        replay,
    )
    arguments = [ct.c_void_p(x.data_ptr()) for x in tensors]
    arguments.extend(
        (
            ct.c_int(batch * heads),
            ct.c_int(heads),
            ct.c_int(time),
            ct.c_int(channels),
            ct.c_float(epsilon),
            ct.c_int(int(prepared is not None)),
            ct.c_int(interval),
        )
    )
    addresses = (ct.c_void_p * len(arguments))(
        *(ct.cast(ct.byref(x), ct.c_void_p).value for x in arguments)
    )
    groups = batch * heads * channels
    threads = THREADS_PER_BLOCK
    per_block = threads // lanes
    _check(
        _driver().cuLaunchKernel(
            function,
            (groups + per_block - 1) // per_block,
            1,
            1,
            threads,
            1,
            1,
            0,
            ct.c_void_p(torch.cuda.current_stream().cuda_stream),
            addresses,
            None,
        )
    )
    import triton
    from .kernels import head_gradient_reduce

    head_gradient_reduce[(batch * heads * time,)](
        head_tmp,
        grads[2],
        grads[4],
        grads[6],
        grads[9],
        grads[10],
        grads[12],
        grads[13],
        grads[14],
        channels,
        triton.next_power_of_2(channels),
        num_warps=4,
    )
