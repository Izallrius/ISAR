"""
Visualization Module for ISAR Results
"""

import matplotlib.pyplot as plt
import numpy as np
from radar_config import WAVELENGTH

def plot_isar_image(image, grid_x, grid_y, noise_floor_dbm, transmit_power, 
                    target_range, view_angle, use_gpu, xp, target_name="Target"):
    """
    Plot ISAR image with proper scaling
    
    Args:
        image: Complex ISAR image
        grid_x: X-axis coordinates
        grid_y: Y-axis coordinates  
        noise_floor_dbm: Noise floor in dBm
        transmit_power: Transmit power in Watts
        target_range: Target distance in meters
        view_angle: Viewing angle in degrees
        use_gpu: Boolean indicating GPU usage
        xp: NumPy or CuPy module
        target_name: Name of the target (optional)
    """
    
    # Convert to CPU if needed
    if xp.__name__ == 'cupy':
        image = xp.asnumpy(image)
        grid_x = xp.asnumpy(grid_x)
        grid_y = xp.asnumpy(grid_y)
    
    # Calculate magnitude in dBm
    img_mag = np.abs(image)
    img_dbm = 10 * np.log10(img_mag**2 * 1000 + 1e-20)
    
    # Calculate SNR
    peak_signal = np.max(img_dbm)
    snr = peak_signal - noise_floor_dbm
    
    print(f"\n[STATS]")
    print(f"-> Peak Signal: {peak_signal:.1f} dBm")
    print(f"-> SNR: {snr:.1f} dB")
    print(f"-> Noise Floor: {noise_floor_dbm:.1f} dBm")
    
    # Color scale
    vmin_val = noise_floor_dbm + 5
    vmax_val = noise_floor_dbm + 60
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    grid_size = (grid_x[-1] - grid_x[0]) / 2
    
    im = ax.imshow(img_dbm, extent=[-grid_size, grid_size, -grid_size, grid_size], 
                   origin='lower', cmap='inferno', vmin=vmin_val, vmax=vmax_val)
    
    ax.set_title(f"{target_name} | SNR: {snr:.1f} dB", fontsize=14, fontweight='bold')
    ax.set_xlabel("Cross-Range (m)", fontsize=12)
    ax.set_ylabel("Range (m)", fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.colorbar(im, ax=ax, label="Power (dBm)")
    
    # Add info text
    info_text = f"Magnetron: 2.45 GHz | Power: {transmit_power:.0f} W\n"
    info_text += f"Distance: {target_range/1000:.0f} km | Angle: {view_angle:.0f}°\n"
    info_text += f"GPU: {'ON' if use_gpu else 'OFF (CPU)'}"
    
    plt.suptitle(info_text, fontsize=10, y=0.98)
    
    plt.tight_layout()
    plt.show()


def plot_bpa_and_fft_comparison(bpa_image, grid_x, grid_y, rd_image, doppler_freqs, 
                                 r_axis, noise_floor_dbm, transmit_power, target_range, 
                                 view_angle, use_gpu, xp, target_name="Target"):
    """
    Plot BPA and FFT Range-Doppler images side-by-side for comparison
    
    Args:
        bpa_image: Complex BPA image
        grid_x: BPA X-axis coordinates
        grid_y: BPA Y-axis coordinates
        rd_image: Complex Range-Doppler image
        doppler_freqs: Doppler frequency axis
        r_axis: Range axis
        noise_floor_dbm: Noise floor in dBm
        transmit_power: Transmit power in Watts
        target_range: Target distance in meters
        view_angle: Viewing angle in degrees
        use_gpu: Boolean indicating GPU usage
        xp: NumPy or CuPy module
        target_name: Name of the target
    """
    
    # Convert to CPU if needed
    if xp.__name__ == 'cupy':
        bpa_image = xp.asnumpy(bpa_image)
        rd_image = xp.asnumpy(rd_image)
        grid_x = xp.asnumpy(grid_x)
        grid_y = xp.asnumpy(grid_y)
        doppler_freqs = xp.asnumpy(doppler_freqs) if hasattr(doppler_freqs, '__array__') else doppler_freqs
        r_axis = xp.asnumpy(r_axis)
    
    # Process BPA image
    bpa_mag = np.abs(bpa_image)
    bpa_dbm = 10 * np.log10(bpa_mag**2 * 1000 + 1e-20)
    
    # Process Range-Doppler image
    rd_mag = np.abs(rd_image)
    rd_dbm = 10 * np.log10(rd_mag**2 * 1000 + 1e-20)
    
    # Find peak location in FFT
    peak_idx = np.unravel_index(np.argmax(rd_dbm), rd_dbm.shape)
    peak_doppler_idx, peak_range_idx = peak_idx
    peak_doppler = doppler_freqs[peak_doppler_idx] if peak_doppler_idx < len(doppler_freqs) else 0
    peak_range = r_axis[peak_range_idx] if peak_range_idx < len(r_axis) else 0
    
    # Calculate SNR
    peak_signal_bpa = np.max(bpa_dbm)
    peak_signal_rd = np.max(rd_dbm)
    snr_bpa = peak_signal_bpa - noise_floor_dbm
    snr_rd = peak_signal_rd - noise_floor_dbm
    
    print(f"\n[STATS]")
    print(f"-> BPA Peak: {peak_signal_bpa:.1f} dBm, SNR: {snr_bpa:.1f} dB")
    print(f"-> FFT Peak: {peak_signal_rd:.1f} dBm, SNR: {snr_rd:.1f} dB")
    print(f"   FFT Peak Location: Range={peak_range:.1f}m, Doppler={peak_doppler:.1f}Hz")
    print(f"-> Noise Floor: {noise_floor_dbm:.1f} dBm")
    
    # Color scale
    vmin_val = noise_floor_dbm + 5
    vmax_val = noise_floor_dbm + 60
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # ===== LEFT: BPA Image =====
    grid_size = (grid_x[-1] - grid_x[0]) / 2
    
    im1 = ax1.imshow(bpa_dbm, extent=[-grid_size, grid_size, -grid_size, grid_size], 
                     origin='lower', cmap='inferno', vmin=vmin_val, vmax=vmax_val)
    
    ax1.set_title(f"Back-Projection Algorithm (BPA)\nSNR: {snr_bpa:.1f} dB", 
                  fontsize=12, fontweight='bold')
    ax1.set_xlabel("Cross-Range (m)", fontsize=11)
    ax1.set_ylabel("Range (m)", fontsize=11)
    ax1.grid(True, alpha=0.3, linestyle='--')
    plt.colorbar(im1, ax=ax1, label="Power (dBm)")
    
    # ===== RIGHT: Range-Doppler FFT Image =====
    # Note: rd_dbm shape is (num_pulses, num_range_bins) = (Doppler, Range)
    # For proper display: rows should be Y-axis (Doppler), columns should be X-axis (Range)
    # imshow extent: [left, right, bottom, top] = [x_min, x_max, y_min, y_max]
    range_extent = [r_axis[0], r_axis[-1], doppler_freqs[0], doppler_freqs[-1]]
    
    im2 = ax2.imshow(rd_dbm, extent=range_extent, 
                     origin='lower', cmap='jet', vmin=vmin_val, vmax=vmax_val, aspect='auto',
                     interpolation='bilinear')
    
    ax2.set_title(f"Range-Doppler FFT\nSNR: {snr_rd:.1f} dB", 
                  fontsize=12, fontweight='bold')
    ax2.set_xlabel("Range (m)", fontsize=11)
    ax2.set_ylabel("Doppler Frequency (Hz)", fontsize=11)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.axhline(y=0, color='white', linestyle='--', linewidth=0.5, alpha=0.5)  # Zero Doppler line
    
    # Mark peak location
    ax2.plot(peak_range, peak_doppler, 'w+', markersize=15, markeredgewidth=2, label='Peak')
    
    # Add velocity scale on right y-axis
    ax2_right = ax2.twinx()
    velocity_min = doppler_freqs[0] * WAVELENGTH / 2.0
    velocity_max = doppler_freqs[-1] * WAVELENGTH / 2.0
    ax2_right.set_ylim(velocity_min, velocity_max)
    ax2_right.set_ylabel("Radial Velocity (m/s)", fontsize=11)
    
    plt.colorbar(im2, ax=ax2, label="Power (dBm)")
    
    # Overall title
    info_text = f"{target_name} | Magnetron: 2.45 GHz | Power: {transmit_power:.0f} W | "
    info_text += f"Distance: {target_range/1000:.0f} km | Angle: {view_angle:.0f}° | "
    info_text += f"GPU: {'ON' if use_gpu else 'OFF'}"
    
    plt.suptitle(info_text, fontsize=10, y=0.98)
    
    plt.tight_layout()
    plt.show()


def plot_radar_data(radar_data, r_axis, xp):
    """
    Plot raw radar data (Range-Doppler map)
    
    Args:
        radar_data: Complex radar returns
        r_axis: Range axis
        xp: NumPy or CuPy module
    """
    
    # Convert to CPU if needed
    if xp.__name__ == 'cupy':
        radar_data = xp.asnumpy(radar_data)
        r_axis = xp.asnumpy(r_axis)
    
    # Magnitude
    mag = np.abs(radar_data)
    mag_db = 20 * np.log10(mag + 1e-10)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Range-Time plot
    im1 = ax1.imshow(mag_db.T, aspect='auto', cmap='jet', origin='lower')
    ax1.set_title("Range-Time Intensity")
    ax1.set_xlabel("Pulse Number")
    ax1.set_ylabel("Range Bin")
    plt.colorbar(im1, ax=ax1, label="Magnitude (dB)")
    
    # Range profile (averaged)
    range_profile = np.mean(mag, axis=0)
    ax2.plot(r_axis, 20 * np.log10(range_profile + 1e-10))
    ax2.set_title("Average Range Profile")
    ax2.set_xlabel("Range (m)")
    ax2.set_ylabel("Magnitude (dB)")
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()
