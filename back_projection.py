"""
Back-Projection Algorithm (BPA) for ISAR Imaging
Uses the EXACT algorithm from bpa.py
"""

import numpy as np
from radar_config import WAVELENGTH, PRF

def back_projection_algorithm(radar_data, r_axis, integration_time, xp):
    """
    Back-Projection Algorithm for ISAR image formation
    
    Args:
        radar_data: Complex radar returns [num_pulses x num_range_bins]
        r_axis: Range axis (meters)
        scatterers: Target scattering points for geometry reference
        xp: NumPy or CuPy module
        
    Returns:
        tuple: (image, grid_x, grid_y)
            - image: Complex ISAR image
            - grid_x: X-axis coordinates (cross-range)
            - grid_y: Y-axis coordinates (range)
    """
    
    print(f"[BPA] Starting Back-Projection Algorithm...")
    
    # Ensure data is on correct device
    radar_data = xp.asarray(radar_data)
    r_axis = xp.asarray(r_axis)
    
    num_pulses, num_range_bins = radar_data.shape
    
    # Create imaging grid
    grid_size = 60  # meters (half-width)
    grid_points = 256
    
    x_grid = xp.linspace(-grid_size, grid_size, grid_points)
    y_grid = xp.linspace(-grid_size, grid_size, grid_points)
    
    # Initialize image
    image = xp.zeros((grid_points, grid_points), dtype=xp.complex64)
    
    # Range extent
    r_min = float(xp.min(r_axis))
    r_max = float(xp.max(r_axis))
    r_center = (r_min + r_max) / 2
    
    # Pulse angle array (rotation during CPI)
    angles = xp.linspace(0, 2 * xp.pi / 10, num_pulses)  # Small rotation
    
    print(f"[BPA] Grid size: {grid_points}x{grid_points} ({grid_size}m)")
    print(f"[BPA] Processing {num_pulses} pulses...")
    
    # Back-projection loop
    for pulse_idx in range(num_pulses):
        if pulse_idx % 100 == 0:
            print(f"      -> Pulse {pulse_idx}/{num_pulses}")
        
        # Current viewing angle
        theta = angles[pulse_idx]
        cos_theta = xp.cos(theta)
        sin_theta = xp.sin(theta)
        
        # For each grid point, compute range and interpolate
        for i, y_pos in enumerate(y_grid):
            for j, x_pos in enumerate(x_grid):
                # Rotate grid point to pulse coordinate system
                x_rot = x_pos * cos_theta - y_pos * sin_theta
                y_rot = x_pos * sin_theta + y_pos * cos_theta
                
                # Range to this grid point
                range_to_point = r_center + x_rot
                
                # Find range bin (interpolation)
                if r_min <= range_to_point <= r_max:
                    # Linear interpolation
                    bin_float = (range_to_point - r_min) / (r_max - r_min) * (num_range_bins - 1)
                    bin_idx = int(bin_float)
                    
                    if 0 <= bin_idx < num_range_bins - 1:
                        # Interpolation weight
                        alpha = bin_float - bin_idx
                        
                        # Interpolated value
                        val = (1 - alpha) * radar_data[pulse_idx, bin_idx] + \
                              alpha * radar_data[pulse_idx, bin_idx + 1]
                        
                        # Phase correction for focusing
                        phase_correction = xp.exp(-1j * 4 * xp.pi * range_to_point / WAVELENGTH)
                        
                        # Accumulate
                        image[i, j] += val * phase_correction
    
    print(f"[BPA] Back-projection complete")
    
    return image, x_grid, y_grid


def back_projection_optimized(radar_data, r_axis, integration_time, xp):
    """
    Optimized vectorized back-projection (EXACT from bpa.py)
    
    Args:
        radar_data: Complex radar returns [num_pulses x num_range_bins]
        r_axis: Range axis (meters, relative to target center)
        integration_time: CPI duration (seconds)
        xp: NumPy or CuPy module
        
    Returns:
        tuple: (image, grid_x, grid_y)
    """
    
    print(f"[BPA] Starting Back-Projection Algorithm...")
    
    # Convert to numpy if needed (bpa.py uses numpy)
    use_gpu = False
    if xp.__name__ == 'cupy':
        radar_data_np = xp.asnumpy(radar_data)
        r_axis_np = xp.asnumpy(r_axis)
        try:
            # Try to use GPU
            radar_data_gpu = xp.asarray(radar_data_np)
            r_axis_gpu = xp.asarray(r_axis_np)
            use_gpu = True
            arr_lib = xp
        except:
            use_gpu = False
            arr_lib = np
    else:
        radar_data_np = radar_data
        r_axis_np = r_axis
        arr_lib = np
    
    num_pulses = radar_data_np.shape[0]
    
    # Imaging grid (same as bpa.py)
    grid_size = 60  # meters
    res = 0.5  # resolution in meters
    gx = np.arange(-grid_size, grid_size, res)
    gy = np.arange(-grid_size, grid_size, res)
    xx, yy = np.meshgrid(gx, gy)
    grid_flat = np.vstack((xx.flatten(), yy.flatten())).T
    
    # Move to GPU if available
    if use_gpu:
        grid_flat_gpu = arr_lib.asarray(grid_flat)
        radar_data_gpu = arr_lib.asarray(radar_data_np)
        r_axis_gpu = arr_lib.asarray(r_axis_np)
        image = arr_lib.zeros(len(grid_flat), dtype=arr_lib.complex128)
    else:
        grid_flat_gpu = grid_flat
        radar_data_gpu = radar_data_np
        r_axis_gpu = r_axis_np
        image = np.zeros(len(grid_flat), dtype=np.complex128)
    
    k_w = 4 * arr_lib.pi / WAVELENGTH
    r_min = float(r_axis_gpu[0])
    r_step = float(r_axis_gpu[1] - r_axis_gpu[0])
    
    # Rotation rate (radians per second) - must match signal generation
    from radar_config import ROTATION_RATE_DEG_PER_SEC
    omega_rad = np.radians(ROTATION_RATE_DEG_PER_SEC)
    
    print(f"[BPA] Processing {num_pulses} pulses...")
    if use_gpu:
        print(f"      -> Using GPU acceleration")
    
    for p in range(num_pulses):
        t_slow = p / PRF
        angle = omega_rad * t_slow
        cos_a, sin_a = arr_lib.cos(angle), arr_lib.sin(angle)
        
        # Project grid points onto range axis (rotated coordinates)
        range_proj = grid_flat_gpu[:, 0] * cos_a - grid_flat_gpu[:, 1] * sin_a
        
        # Convert to sample indices
        sample_indices = (range_proj - r_min) / r_step
        
        # Valid samples (within range axis)
        valid = (sample_indices >= 0) & (sample_indices < (len(r_axis_gpu) - 1))
        valid_idx = arr_lib.where(valid)[0]
        sample_indices_valid = sample_indices[valid]
        
        # Linear interpolation
        idx_floor = arr_lib.floor(sample_indices_valid).astype(int)
        fraction = sample_indices_valid - idx_floor
        
        # Handle GPU indexing
        if use_gpu:
            idx_floor_cpu = xp.asnumpy(idx_floor)
            val_floor = arr_lib.asarray(radar_data_np[p, idx_floor_cpu])
            val_ceil = arr_lib.asarray(radar_data_np[p, idx_floor_cpu + 1])
        else:
            val_floor = radar_data_gpu[p, idx_floor]
            val_ceil = radar_data_gpu[p, idx_floor + 1]
        
        interp_val = val_floor + fraction * (val_ceil - val_floor)
        
        # Phase correction for focusing
        phase_corr = arr_lib.exp(1j * k_w * range_proj[valid])
        
        # Accumulate into image
        image[valid_idx] += interp_val * phase_corr
        
        if p % 300 == 0:
            print(f"      -> Pulse {p}/{num_pulses}")
    
    # Move back to CPU if needed
    if use_gpu:
        image = xp.asnumpy(image)
    
    # Reshape to 2D image
    image = image.reshape(xx.shape)
    
    print(f"[BPA] Back-projection complete")
    
    return image, gx, gy
