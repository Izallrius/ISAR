"""
GPU Utilities for ISAR Simulation
Handles CuPy initialization with fallback to NumPy
"""

import numpy as np
import warnings
import os

def initialize_gpu():
    """
    Initialize GPU acceleration with CuPy
    Falls back to NumPy if GPU is not available
    
    Returns:
        tuple: (USE_GPU, xp, cp)
            - USE_GPU: Boolean indicating if GPU is available
            - xp: NumPy or CuPy module (for array operations)
            - cp: CuPy module or None
    """
    USE_GPU = False
    xp = np  # Default to NumPy
    cp = None
    
    try:
        # Check if CUDA Toolkit is installed (required for CuPy)
        cuda_path = os.environ.get('CUDA_PATH', '')
        
        # Try to find CUDA Toolkit in common locations
        if not cuda_path or not os.path.exists(cuda_path):
            # Check for any version installed
            cuda_base = r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA'
            if os.path.exists(cuda_base):
                # Find the first installed version
                versions = []
                for item in os.listdir(cuda_base):
                    if item.startswith('v') and os.path.isdir(os.path.join(cuda_base, item)):
                        versions.append(item)
                
                if versions:
                    # Sort versions (v13.1, v12.6, etc.) and take the newest
                    versions.sort(reverse=True)
                    cuda_path = os.path.join(cuda_base, versions[0])
                    os.environ['CUDA_PATH'] = cuda_path
                    print(f"[GPU] Found CUDA Toolkit: {versions[0]}")
        
        # Also try common version numbers if not found
        if not cuda_path or not os.path.exists(cuda_path):
            for ver in ['v13.1', 'v13.0', 'v12.6', 'v12.5', 'v12.4', 'v12.3', 'v12.2', 'v12.1', 'v12.0', 'v11.8']:
                test_path = rf'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\{ver}'
                if os.path.exists(test_path):
                    cuda_path = test_path
                    os.environ['CUDA_PATH'] = cuda_path
                    print(f"[GPU] Found CUDA Toolkit: {ver}")
                    break
        
        if os.path.exists(cuda_path):
            cuda_bin = os.path.join(cuda_path, 'bin')
            if os.path.exists(cuda_bin):
                os.environ['PATH'] = cuda_bin + os.pathsep + os.environ.get('PATH', '')
                if hasattr(os, 'add_dll_directory'):
                    os.add_dll_directory(cuda_bin)
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                os.environ.setdefault('CUPY_CACHE_IN_MEMORY', '1')
                import cupy as _cp
                
                # Test GPU operations
                test_a = _cp.array([1.0, 2.0, 3.0])
                _ = float(_cp.sum(test_a))
                
                test_b = test_a * 2.0
                _ = float(_cp.sum(test_b))
                
                USE_GPU = True
                xp = _cp
                cp = _cp
                print("[GPU] CuPy + CUDA verified - GPU acceleration ENABLED")
        else:
            raise FileNotFoundError("CUDA Toolkit not found")
            
    except Exception as e:
        USE_GPU = False
        xp = np
        cp = None
        error_msg = str(e)
        print(f"[GPU] GPU initialization failed: {type(e).__name__}")
        print(f"      Error: {error_msg}")
        if 'cuda_fp16' in error_msg or 'nvrtc' in error_msg or 'CUDA Toolkit' in error_msg or 'CUDA_PATH' in error_msg:
            print("      Note: CUDA Toolkit may need additional configuration")
        print("      Using CPU mode (simulation will be slower)")
    
    return USE_GPU, xp, cp


def to_cpu(array, xp):
    """
    Convert GPU array to CPU NumPy array if needed
    
    Args:
        array: Array (NumPy or CuPy)
        xp: Array module being used
        
    Returns:
        numpy.ndarray: CPU array
    """
    if xp.__name__ == 'cupy':
        return xp.asnumpy(array)
    return array


def ensure_gpu(array, xp):
    """
    Ensure array is on GPU if GPU is being used
    
    Args:
        array: Array (NumPy or CuPy)
        xp: Array module being used
        
    Returns:
        array on GPU if xp is CuPy, otherwise returns as-is
    """
    if xp.__name__ == 'cupy' and not isinstance(array, xp.ndarray):
        return xp.asarray(array)
    return array
