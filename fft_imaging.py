"""
FFT-Based Range-Doppler Imaging
Fast alternative to back-projection algorithm
"""

import numpy as np

def fft_range_doppler(radar_data, xp):
    """
    Generate Range-Doppler image using 2D FFT
    
    This is faster than BPA but provides lower quality imaging
    Good for quick visualization and initial target detection
    
    Args:
        radar_data: Complex radar returns [num_pulses x num_range_bins]
        xp: NumPy or CuPy module
        
    Returns:
        tuple: (rd_image, doppler_axis, range_axis_indices)
            - rd_image: Complex Range-Doppler image
            - doppler_axis: Doppler frequency axis (Hz)
            - range_axis_indices: Range bin indices
    """
    
    print(f"[FFT] Starting Range-Doppler FFT imaging...")
    
    # Convert to numpy if needed
    if xp.__name__ == 'cupy':
        radar_data_np = xp.asnumpy(radar_data)
    else:
        radar_data_np = radar_data
    
    num_pulses, num_range_bins = radar_data_np.shape
    
    print(f"      -> Input size: {num_pulses} pulses x {num_range_bins} range bins")
    
    # Apply windowing to reduce sidelobes
    # Hamming window in slow-time (Doppler dimension)
    doppler_window = np.hamming(num_pulses)[:, np.newaxis]
    
    # Hamming window in fast-time (Range dimension)
    range_window = np.hamming(num_range_bins)[np.newaxis, :]
    
    # Apply 2D window
    windowed_data = radar_data_np * doppler_window * range_window
    
    # 2D FFT: FFT along both dimensions
    # Axis 0 (slow-time) -> Doppler
    # Axis 1 (fast-time) -> Range (already in range, just for spectral analysis)
    print(f"      -> Computing 2D FFT...")
    rd_image = np.fft.fft2(windowed_data)
    
    # FFT shift to center zero frequency
    rd_image = np.fft.fftshift(rd_image, axes=0)  # Shift Doppler axis only
    
    # Create Doppler axis (slow-time FFT)
    from radar_config import PRF
    doppler_freqs = np.fft.fftshift(np.fft.fftfreq(num_pulses, 1/PRF))
    
    # Range axis is just the bin indices (already in range from signal processing)
    range_indices = np.arange(num_range_bins)
    
    print(f"[FFT] Range-Doppler image complete")
    print(f"      -> Doppler range: {doppler_freqs[0]:.1f} to {doppler_freqs[-1]:.1f} Hz")
    
    return rd_image, doppler_freqs, range_indices


def doppler_to_velocity(doppler_freq, wavelength):
    """
    Convert Doppler frequency to radial velocity
    
    Args:
        doppler_freq: Doppler frequency in Hz
        wavelength: Radar wavelength in meters
        
    Returns:
        velocity: Radial velocity in m/s
    """
    return doppler_freq * wavelength / 2.0


def format_rd_image_for_display(rd_image, doppler_freqs, r_axis, noise_floor_dbm):
    """
    Convert Range-Doppler image to dBm for display
    
    Args:
        rd_image: Complex Range-Doppler image
        doppler_freqs: Doppler frequency axis
        r_axis: Range axis in meters
        noise_floor_dbm: Noise floor in dBm
        
    Returns:
        tuple: (rd_image_dbm, extent, vmin, vmax)
    """
    # Magnitude and convert to dBm
    rd_mag = np.abs(rd_image)
    rd_dbm = 10 * np.log10(rd_mag**2 * 1000 + 1e-20)
    
    # Calculate extent for imshow
    # [left, right, bottom, top]
    doppler_min = doppler_freqs[0]
    doppler_max = doppler_freqs[-1]
    range_min = r_axis[0] if len(r_axis) == rd_image.shape[1] else -60
    range_max = r_axis[-1] if len(r_axis) == rd_image.shape[1] else 60
    
    extent = [range_min, range_max, doppler_min, doppler_max]
    
    # Color scale
    vmin = noise_floor_dbm + 5
    vmax = noise_floor_dbm + 60
    
    return rd_dbm, extent, vmin, vmax
