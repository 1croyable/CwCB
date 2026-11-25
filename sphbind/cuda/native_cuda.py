import ctypes as ct
import os
from functools import cache
from pathlib import Path
import torch

# Two warps per block, with smaller thread groups for individual states.
THREADS_PER_BLOCK = 64

@cache
def _compiler():
    library_dir = Path(torch.__file__).parent / "lib"
    if os.name == "nt":
        library = next((p for p in library_dir.glob("nvrtc64_*.dll") if ".alt." not in p.name), None)
        if library is None:
            raise OSError("CUDA NVRTC DLL was not found in the PyTorch environment.")
        directory = os.add_dll_directory(str(library_dir))
        compiler = ct.WinDLL(str(library))
        compiler._directory_handle = directory
    else:
        wheel_dir = library_dir.parent.parent / "nvidia" / "cuda_nvrtc" / "lib"
        candidates = [*wheel_dir.glob("libnvrtc.so.*"), *library_dir.glob("libnvrtc.so.*"),
                      "libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"]
        for candidate in candidates:
            try:
                compiler = ct.CDLL(str(candidate))
                break
            except OSError:
                continue
        else:
            raise OSError("CUDA NVRTC was not found in the PyTorch environment.")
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
    compiler.nvrtcGetCUBINSize.argtypes = [ct.c_void_p, ct.POINTER(ct.c_size_t)]
    compiler.nvrtcGetCUBIN.argtypes = [ct.c_void_p, ct.c_void_p]
    compiler.nvrtcDestroyProgram.argtypes = [ct.POINTER(ct.c_void_p)]
    return compiler


def _compile(source, capability, prefix=b""):
    c = _compiler()
    program = ct.c_void_p()
    code = c.nvrtcCreateProgram(ct.byref(program), prefix + source.read_bytes(), source.name.encode(), 0, None, None)
    if code:
        raise RuntimeError(f"nvrtcCreateProgram failed: {code}")
    try:
        options = [
            f"--gpu-architecture=sm_{capability[0]}{capability[1]}".encode(),
            b"--std=c++17",
        ]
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
        c.nvrtcGetCUBINSize(program, ct.byref(size))
        binary = ct.create_string_buffer(size.value)
        c.nvrtcGetCUBIN(program, binary)
        return binary.raw
    finally:
        c.nvrtcDestroyProgram(ct.byref(program))


def _check(code):
    if code:
        name = ct.c_char_p()
        _driver().cuGetErrorName(code, ct.byref(name))
        raise RuntimeError(f"CUDA driver error {code}: {name.value}")


def _driver():
    if not hasattr(_driver, "value"):
        d = ct.WinDLL("nvcuda.dll") if os.name == "nt" else ct.CDLL("libcuda.so.1")
        d.cuModuleLoadData.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p]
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


def _launch(kernel, tensors, sizes, states):
    arguments = [ct.c_void_p(tensor.data_ptr()) for tensor in tensors]
    arguments.extend(ct.c_int(size) for size in sizes)
    parameters = (ct.c_void_p * len(arguments))(
        *(ct.addressof(argument) for argument in arguments)
    )
    groups = THREADS_PER_BLOCK // 8
    blocks = (states + groups - 1) // groups
    stream = torch.cuda.current_stream().cuda_stream
    _check(_driver().cuLaunchKernel(
        kernel, blocks, 1, 1, THREADS_PER_BLOCK, 1, 1, 0, stream, parameters, None
    ))
