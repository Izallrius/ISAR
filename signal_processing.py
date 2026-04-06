"""
Radar Signal Processing
Generates radar returns from target scatterers
Uses the EXACT algorithm from bpa.py for proper ISS visualization
"""

import numpy as np
from radar_config import *

def generate_radar_data(scatterers, rcs_weights, target_range, integration_time, 
                        transmit_power, xp):
    """
    Generate synthetic radar return data using vectorized approach from bpa.py
    
    Args:
        scatterers: Nx3 array of scattering points (meters) [x, y, z]
        rcs_weights: N array of RCS weights for each point
        target_range: Distance to target center (meters)
        integration_time: CPI duration (seconds)
        transmit_power: Transmit power (Watts)
        xp: NumPy or CuPy module
        
    Returns:
        tuple: (radar_data, r_axis, noise_floor_dbm)
            - radar_data: Complex radar returns [num_pulses x num_range_bins]
            - r_axis: Range bin axis (meters)
            - noise_floor_dbm: Noise floor in dBm
    """
    
    # Convert to numpy for compatibility (bpa.py uses numpy)
    if xp.__name__ == 'cupy':
        scatterers = xp.asnumpy(scatterers)
        rcs_weights = xp.asnumpy(rcs_weights)
        xp = np
    
    # Number of pulses in CPI
    num_pulses = int(PRF * integration_time)
    
    # Range axis (relative to target center, in meters)
    window_m = 60.0
    r_axis = np.linspace(-window_m, window_m, 1024)
    
    # Initialize radar data matrix
    radar_data = np.zeros((num_pulses, len(r_axis)), dtype=np.complex128)
    
    # Noise floor calculation
    noise_power_watts = BOLTZMANN_CONSTANT * SYSTEM_TEMPERATURE * BANDWIDTH * (10 ** (NOISE_FIGURE / 10))
    noise_floor_dbm = 10 * np.log10(noise_power_watts * 1000)
    noise_amplitude = np.sqrt(noise_power_watts / 2)
    
    print(f"[SIGNAL] Generating radar returns...")
    print(f"         -> Scatterers: {len(rcs_weights)}")
    print(f"         -> Pulses: {num_pulses}")
    print(f"         -> Range bins: {len(r_axis)}")
    print(f"         -> Noise Floor: {noise_floor_dbm:.1f} dBm")
    
    # Radar constant (computed once)
    G_linear = 10 ** (ANTENNA_GAIN / 10)
    Loss_linear = 10 ** (SYSTEM_LOSSES / 10)
    
    # Pulse compression gain (CRITICAL for signal strength!)
    compression_gain_linear = PULSE_WIDTH * BANDWIDTH
    
    radar_const = (transmit_power * G_linear * G_linear * WAVELENGTH**2) / \
                  ((4 * np.pi)**3 * target_range**4 * Loss_linear)
    
    # Pre-compute amplitudes (same for all pulses)
    received_pwr = radar_const * rcs_weights * compression_gain_linear
    amplitudes = np.sqrt(received_pwr)  # (N_scatterers,)
    
    print(f"         -> Compression gain: {compression_gain_linear:.1f}")
    print(f"         -> Max amplitude: {amplitudes.max():.2e}")
    
    # Pre-compute r_axis for broadcasting
    r_axis_col = r_axis[:, np.newaxis]  # (N_range, 1)
    
    # Rotation rate (radians per second) - slow ISS rotation
    omega_rad = np.radians(ROTATION_RATE_DEG_PER_SEC)
    
    # Speed of light
    c = 3e8
    
    print("         -> Running vectorized simulation...")
    
    # Generate radar data pulse by pulse
    for p in range(num_pulses):
        t_slow = p / PRF
        angle = omega_rad * t_slow
        
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        
        # Rotate scatterers to get range offsets
        range_offsets = scatterers[:, 0] * cos_a - scatterers[:, 1] * sin_a  # (N_scatterers,)
        
        # FULLY VECTORIZED: Compute all scatterers at once using broadcasting
        # delta_r shape: (N_range, N_scatterers)
        delta_r = r_axis_col - range_offsets  # Broadcasting: (1024,1) - (N,) = (1024, N)
        
        # Sinc response for all scatterers at all range bins
        sinc_vals = np.sinc(2 * BANDWIDTH * delta_r / c)  # (1024, N)
        
        # Phase for each scatterer
        phase_vals = np.exp(-1j * 4 * np.pi * range_offsets / WAVELENGTH)  # (N,)
        
        # Weighted sum: amplitude * sinc * phase, summed over scatterers
        # (1024, N) * (N,) * (N,) -> sum over axis=1 -> (1024,)
        pulse_response = np.sum(amplitudes * sinc_vals * phase_vals, axis=1)
        
        # Add thermal noise
        thermal_noise = (np.random.randn(len(r_axis)) + 1j * np.random.randn(len(r_axis))) * noise_amplitude
        
        radar_data[p, :] = pulse_response + thermal_noise
        
        if p % 200 == 0:
            print(f"         -> Pulse {p}/{num_pulses}")
    
    print(f"[SIGNAL] Radar data generated successfully")
    
    return radar_data, r_axis, noise_floor_dbm
