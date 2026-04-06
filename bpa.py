import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import c, k
from scipy import signal

# ==========================================
# GPU ACCELERATION (CuPy with CPU fallback)
# ==========================================
USE_GPU = False
xp = np  # Default to NumPy
cp = None  # Will be set if GPU works

try:
    import warnings
    import os
    import sys
    
    # Check if CUDA Toolkit is installed (required for CuPy)
    cuda_path = os.environ.get('CUDA_PATH', r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0')
    
    # Also try other common CUDA versions
    if not os.path.exists(cuda_path):
        for ver in ['v12.6', 'v12.5', 'v12.4', 'v12.3', 'v12.2', 'v12.1', 'v12.0', 'v11.8']:
            test_path = rf'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\{ver}'
            if os.path.exists(test_path):
                cuda_path = test_path
                os.environ['CUDA_PATH'] = cuda_path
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
            _ = float(_cp.sum(test_a))  # Force execution
            
            # Test basic math ops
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
    if 'cuda_fp16' in error_msg or 'nvrtc' in error_msg or 'CUDA Toolkit' in error_msg or 'CUDA_PATH' in error_msg:
        print("[GPU] GPU not available - CUDA Toolkit required")
        print("      Install CUDA Toolkit from: https://developer.nvidia.com/cuda-downloads")
        print("      Using CPU mode (simulation will be slower)")
    else:
        print(f"[GPU] GPU not available, using CPU ({type(e).__name__})")

def to_gpu(arr):
    """Move array to GPU if available"""
    if USE_GPU and cp is not None:
        return cp.asarray(arr)
    return arr

def to_cpu(arr):
    """Move array back to CPU"""
    if USE_GPU and cp is not None and hasattr(arr, 'get'):
        return arr.get()
    return np.asarray(arr) if not isinstance(arr, np.ndarray) else arr

# ==========================================
# MODULE 1: MISSION CONTROL (ABSOLUTE MODE)
# ==========================================
print("\n" + "="*60)
print("   ISS ISAR SIMULATOR - GPU ACCELERATED")
print("="*60)
print("-> MODE: Absolute Signal Strength (No Auto-Brightness)")
print("-> FEATURES: GPU (CuPy) Accelerated")

try:
    # 1. Geometry
    dist_in = input("\n1. Target Distance (km) [Default: 400]: ")
    target_range = float(dist_in) * 1000.0 if dist_in else 400000.0
    
    angle_in = input("2. View Angle (degrees) [Default: 0]: ")
    view_angle = float(angle_in) if angle_in else 0.0

    # 2. Power Budget
    pwr_in = input("3. Transmit Power (Watts) [Default: 1000]: ")
    Pt = float(pwr_in) if pwr_in else 1000.0
    
    time_in = input("4. Integration Time (seconds) [Default: 4]: ")
    integration_time = float(time_in) if time_in else 4.0
    
except ValueError:
    target_range = 400000.0
    view_angle = 0.0
    Pt = 1000.0
    integration_time = 4.0

# --- HARDWARE SPECS ---
fc = 10e9                
bandwidth = 500e6        
lambda_c = c / fc
Gt = 10**(35/10)         
Gr = 10**(35/10)
Temp = 290               
NF = 10**(3/10)          
Loss = 10**(2/10)        

# Pulse Compression Gain
pulse_duration = 10e-3 
compression_gain_linear = pulse_duration * bandwidth

# Timing
prf = 300.0
num_pulses = int(integration_time * prf)
rotation_rate_deg = 1.5
omega_rad = np.deg2rad(rotation_rate_deg)

# ==========================================
# MODULE 2: DYNAMIC ISS MODEL
# ==========================================
def generate_iss_model(initial_rotation_deg):
    points = []
    # Truss
    for y in np.linspace(-50, 50, 80):
        points.append([0, y, 0, 10.0]) 
    # Modules
    for y in np.linspace(-10, 10, 30):
        for x in np.linspace(-3, 3, 4):
            points.append([x, y, 0, 15.0]) 
    # Solar Wings
    for y_center in [-40, 40]: 
        for x_off in [-5, 5]:    
            for y in np.linspace(y_center-3, y_center+3, 6):
                for z in np.linspace(-15, 15, 20):
                    points.append([x_off, y, z, 5.0]) 
    
    # Apply user rotation
    raw_points = np.array(points)
    theta = np.deg2rad(initial_rotation_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    
    x_new = raw_points[:,0] * cos_t - raw_points[:,1] * sin_t
    y_new = raw_points[:,0] * sin_t + raw_points[:,1] * cos_t
    
    raw_points[:,0] = x_new
    raw_points[:,1] = y_new
    
    return raw_points

iss_data = generate_iss_model(view_angle)
points_xyz = iss_data[:, :3]
base_rcs = iss_data[:, 3]

# ==========================================
# MODULE 3: PHYSICS ENGINE (OPTIMIZED)
# ==========================================
print(f"\n[PHYSICS] Calculating SNR... (GPU: {USE_GPU})")

window_m = 60.0 
r_axis = np.linspace(-window_m, window_m, 1024)

# All computation on CPU with NumPy (optimized vectorization)
radar_data = np.zeros((num_pulses, len(r_axis)), dtype=np.complex128)

# Noise Floor Calculation
noise_power_watts = k * Temp * bandwidth * NF
noise_floor_dbm = 10 * np.log10(noise_power_watts * 1000)
noise_amplitude = np.sqrt(noise_power_watts / 2)

print(f"-> Noise Floor: {noise_floor_dbm:.1f} dBm")
print(f"-> Scatterers: {len(base_rcs)}")
print(f"-> Pulses: {num_pulses}")

# Radar constant (computed once)
radar_const = (Pt * Gt * Gr * lambda_c**2) / ((4 * np.pi)**3 * target_range**4 * Loss)

# Pre-compute amplitudes (same for all pulses)
received_pwr = radar_const * base_rcs * compression_gain_linear 
amplitudes = np.sqrt(received_pwr)  # (N_scatterers,)

# Pre-compute r_axis for broadcasting
r_axis_col = r_axis[:, np.newaxis]  # (N_range, 1)

print("-> Running vectorized simulation...")

for p in range(num_pulses):
    t_slow = p / prf
    angle = omega_rad * t_slow
    
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    
    # Rotate scatterers to get range offsets
    range_offsets = points_xyz[:,0] * cos_a - points_xyz[:,1] * sin_a  # (N_scatterers,)
    
    # FULLY VECTORIZED: Compute all scatterers at once using broadcasting
    # delta_r shape: (N_range, N_scatterers)
    delta_r = r_axis_col - range_offsets  # Broadcasting: (1024,1) - (680,) = (1024, 680)
    
    # Sinc response for all scatterers at all range bins
    sinc_vals = np.sinc(2 * bandwidth * delta_r / c)  # (1024, 680)
    
    # Phase for each scatterer
    phase_vals = np.exp(-1j * 4 * np.pi * range_offsets / lambda_c)  # (680,)
    
    # Weighted sum: amplitude * sinc * phase, summed over scatterers
    # (1024, 680) * (680,) * (680,) -> sum over axis=1 -> (1024,)
    pulse_response = np.sum(amplitudes * sinc_vals * phase_vals, axis=1)

    # Add thermal noise
    thermal_noise = (np.random.randn(len(r_axis)) + 1j * np.random.randn(len(r_axis))) * noise_amplitude
    
    radar_data[p, :] = pulse_response + thermal_noise
    
    if p % 200 == 0: 
        print(f"-> Simulating {p}/{num_pulses}")

# Move data back to CPU for filtering (scipy doesn't support GPU)
radar_data = to_cpu(radar_data)
r_axis = to_cpu(r_axis_gpu) if USE_GPU else r_axis

# ==========================================
# MODULE 4: RECONSTRUCTION (GPU ACCELERATED)
# ==========================================
def run_back_projection(radar_data_in, r_axis_in, use_gpu=None):
    """Back-projection with optional GPU acceleration"""
    
    if use_gpu is None:
        use_gpu = USE_GPU and cp is not None
    
    print("\n[IMAGING] Running Back-Projection..." + (" (GPU)" if use_gpu else " (CPU)"))
    
    grid_size = 60 
    res = 0.5      
    gx = np.arange(-grid_size, grid_size, res)
    gy = np.arange(-grid_size, grid_size, res)
    xx, yy = np.meshgrid(gx, gy)
    grid_flat = np.vstack((xx.flatten(), yy.flatten())).T
    
    # Ensure input is numpy for CPU processing
    radar_data_np = to_cpu(radar_data_in)
    r_axis_np = to_cpu(r_axis_in)
    
    # Move to GPU if available
    if use_gpu and cp is not None:
        grid_flat_gpu = cp.asarray(grid_flat)
        radar_data_gpu = cp.asarray(radar_data_np)
        r_axis_gpu = cp.asarray(r_axis_np)
        image = cp.zeros(len(grid_flat), dtype=cp.complex128)
        arr_lib = cp
    else:
        grid_flat_gpu = grid_flat
        radar_data_gpu = radar_data_np
        r_axis_gpu = r_axis_np
        image = np.zeros(len(grid_flat), dtype=np.complex128)
        arr_lib = np
    
    k_w = 4 * arr_lib.pi / lambda_c 
    r_min = float(r_axis_gpu[0])
    r_step = float(r_axis_gpu[1] - r_axis_gpu[0])
    
    for p in range(num_pulses):
        t_slow = p / prf
        angle = omega_rad * t_slow
        cos_a, sin_a = arr_lib.cos(angle), arr_lib.sin(angle)
        
        range_proj = grid_flat_gpu[:,0] * cos_a - grid_flat_gpu[:,1] * sin_a
        sample_indices = (range_proj - r_min) / r_step
        
        valid = (sample_indices >= 0) & (sample_indices < (len(r_axis_gpu)-1))
        valid_idx = arr_lib.where(valid)[0]
        sample_indices_valid = sample_indices[valid]
        
        idx_floor = arr_lib.floor(sample_indices_valid).astype(int)
        fraction = sample_indices_valid - idx_floor
        
        # Handle GPU indexing - need to get indices on CPU for advanced indexing
        if use_gpu and cp is not None:
            idx_floor_cpu = idx_floor.get()
            val_floor = cp.asarray(radar_data_np[p, idx_floor_cpu])
            val_ceil = cp.asarray(radar_data_np[p, idx_floor_cpu + 1])
        else:
            val_floor = radar_data_gpu[p, idx_floor]
            val_ceil = radar_data_gpu[p, idx_floor + 1]
        
        interp_val = val_floor + fraction * (val_ceil - val_floor)
        
        phase_corr = arr_lib.exp(1j * k_w * range_proj[valid])
        image[valid_idx] += interp_val * phase_corr
        
        if p % 300 == 0: 
            print(f"-> Processing {p}/{num_pulses}")
    
    # Move back to CPU
    if use_gpu and cp is not None:
        image = image.get()
    
    return image.reshape(xx.shape), gx, gy


# Run back-projection
image, gx, gy = run_back_projection(radar_data, r_axis, USE_GPU)

# ==========================================
# MODULE 5: VISUALIZATION (FIXED SCALE)
# ==========================================
grid_size = 60

# Process image
img_mag = np.abs(image)
img_dbm = 10 * np.log10(img_mag**2 * 1000 + 1e-20)

# Calculate SNR Stats
peak_signal = np.max(img_dbm)
snr = peak_signal - noise_floor_dbm

print(f"\n[STATS]")
print(f"-> Peak Signal: {peak_signal:.1f} dBm, SNR: {snr:.1f} dB")
print(f"-> Noise Floor: {noise_floor_dbm:.1f} dBm")

# Fixed color scale
vmin_val = noise_floor_dbm + 5
vmax_val = noise_floor_dbm + 60

# Create figure
fig, ax = plt.subplots(1, 1, figsize=(10, 8))

im = ax.imshow(img_dbm, extent=[-grid_size, grid_size, -grid_size, grid_size], 
               origin='lower', cmap='inferno', vmin=vmin_val, vmax=vmax_val)
ax.set_title(f"ISAR Image | SNR: {snr:.1f} dB")
ax.set_xlabel("Cross-Range (m)")
ax.set_ylabel("Range (m)")
plt.colorbar(im, ax=ax, label="Power (dBm)")

plt.suptitle(f"Angle: {view_angle}° | Power: {Pt}W | Distance: {target_range/1000:.0f}km | GPU: {USE_GPU}", 
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.show()

print("\n[DONE] Simulation complete.")
