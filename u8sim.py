"""
U8 File Processor for ISAR Imaging
Reads .u8 raw radar data files and generates BPA/FFT images
No simulation - processes real captured radar data
"""

import numpy as np
import sys
import os

from radar_config import *
from gpu_utils import initialize_gpu
from back_projection import back_projection_optimized
from fft_imaging import fft_range_doppler
from visualization import plot_bpa_and_fft_comparison

def read_u8_file(filepath, num_pulses=None, num_range_bins=None):
    """
    Read .u8 radar data file
    
    .u8 format: Unsigned 8-bit IQ data (interleaved I and Q samples)
    Structure: [I0, Q0, I1, Q1, I2, Q2, ...]
    
    Args:
        filepath: Path to .u8 file
        num_pulses: Number of pulses (slow-time samples)
        num_range_bins: Number of range bins (fast-time samples)
        
    Returns:
        Complex radar data array [num_pulses x num_range_bins]
    """
    
    print(f"[U8] Reading file: {filepath}")
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    
    # Read raw bytes
    data_u8 = np.fromfile(filepath, dtype=np.uint8)
    
    print(f"[U8] File size: {len(data_u8)} bytes ({len(data_u8)/1024/1024:.2f} MB)")
    
    # Convert to signed (center around 0)
    # U8 range: 0-255, center at 127.5
    data_signed = data_u8.astype(np.float32) - 127.5
    
    # Separate I and Q
    # Even indices = I, Odd indices = Q
    I_samples = data_signed[0::2]
    Q_samples = data_signed[1::2]
    
    # Create complex array
    complex_data = I_samples + 1j * Q_samples
    
    print(f"[U8] Total IQ samples: {len(complex_data)}")
    
    # Determine dimensions
    if num_pulses is None or num_range_bins is None:
        # Try to infer dimensions
        total_samples = len(complex_data)
        
        if num_pulses is not None:
            num_range_bins = total_samples // num_pulses
        elif num_range_bins is not None:
            num_pulses = total_samples // num_range_bins
        else:
            # Default: assume square-ish or use common values
            # Try common range bin counts: 512, 1024, 2048
            for rb in [1024, 512, 2048, 256]:
                if total_samples % rb == 0:
                    num_range_bins = rb
                    num_pulses = total_samples // rb
                    print(f"[U8] Auto-detected dimensions: {num_pulses} pulses x {num_range_bins} range bins")
                    break
            
            if num_pulses is None:
                # Couldn't auto-detect, ask user or use square
                num_range_bins = int(np.sqrt(total_samples))
                num_pulses = total_samples // num_range_bins
                print(f"[U8] WARNING: Using estimated dimensions: {num_pulses} x {num_range_bins}")
    
    # Reshape to 2D
    try:
        radar_data = complex_data[:num_pulses * num_range_bins].reshape(num_pulses, num_range_bins)
    except ValueError as e:
        print(f"[ERROR] Cannot reshape data to {num_pulses} x {num_range_bins}")
        print(f"        Available samples: {len(complex_data)}")
        raise
    
    print(f"[U8] Radar data shape: {radar_data.shape}")
    print(f"[U8] Data range: I=[{I_samples.min():.1f}, {I_samples.max():.1f}], Q=[{Q_samples.min():.1f}, {Q_samples.max():.1f}]")
    
    return radar_data


def process_u8_radar_data(filepath, num_pulses=None, num_range_bins=None, 
                          integration_time=None, target_name="Unknown Target"):
    """
    Process .u8 radar data file and generate BPA/FFT images
    
    Args:
        filepath: Path to .u8 file
        num_pulses: Number of pulses (optional, will auto-detect)
        num_range_bins: Number of range bins (optional, will auto-detect)
        integration_time: CPI duration in seconds (optional, will estimate)
        target_name: Name of target for display
    """
    
    # Initialize GPU
    USE_GPU, xp, cp = initialize_gpu()
    
    # Read radar data
    radar_data = read_u8_file(filepath, num_pulses, num_range_bins)
    
    num_pulses, num_range_bins = radar_data.shape
    
    # Estimate integration time if not provided
    if integration_time is None:
        integration_time = num_pulses / PRF
        print(f"[U8] Estimated integration time: {integration_time:.2f} seconds")
    
    # Create range axis (centered at 0)
    # Assume symmetric range window
    window_m = 60.0  # meters
    r_axis = np.linspace(-window_m, window_m, num_range_bins)
    
    # Estimate noise floor from data statistics
    # Use lower percentile as noise estimate
    mag = np.abs(radar_data)
    noise_estimate = np.percentile(mag, 10)  # 10th percentile
    noise_power = noise_estimate ** 2
    noise_floor_dbm = 10 * np.log10(noise_power * 1000 + 1e-20)
    
    print(f"[U8] Estimated noise floor: {noise_floor_dbm:.1f} dBm")
    
    # Convert to appropriate array type
    if USE_GPU:
        radar_data = xp.asarray(radar_data)
        r_axis = xp.asarray(r_axis)
    
    # Run imaging algorithms
    print("\n[IMAGING] Running Back-Projection Algorithm...")
    bpa_image, grid_x, grid_y = back_projection_optimized(
        radar_data, r_axis, integration_time, xp
    )
    
    print("\n[IMAGING] Running FFT Range-Doppler...")
    rd_image, doppler_freqs, range_indices = fft_range_doppler(radar_data, xp)
    
    # Visualization parameters (defaults)
    transmit_power = 1000.0  # Unknown
    target_range = 400000.0  # Unknown
    view_angle = 0.0  # Unknown
    
    # Display results
    print("\n[VIS] Displaying BPA and FFT comparison...")
    plot_bpa_and_fft_comparison(
        bpa_image, grid_x, grid_y, rd_image, doppler_freqs,
        r_axis, noise_floor_dbm, transmit_power, target_range, 
        view_angle, USE_GPU, xp, target_name=target_name
    )
    
    print("\n" + "="*60)
    print("   PROCESSING COMPLETE")
    print("="*60)


def main():
    """Main entry point for U8 file processing"""
    
    print("="*60)
    print("   U8 RADAR DATA PROCESSOR")
    print("   BPA + FFT ISAR Imaging from .u8 Files")
    print("="*60)
    
    # Get file path
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
    else:
        filepath = input("\nEnter path to .u8 file: ").strip()
        if filepath.startswith('"') and filepath.endswith('"'):
            filepath = filepath[1:-1]  # Remove quotes
    
    if not filepath:
        print("[ERROR] No file specified")
        sys.exit(1)
    
    # Get optional parameters
    print("\n" + "="*60)
    print("OPTIONAL PARAMETERS")
    print("(Press Enter to auto-detect/use defaults)")
    print("="*60)
    
    try:
        # Number of pulses
        pulses_input = input("\nNumber of pulses (slow-time samples): ")
        num_pulses = int(pulses_input) if pulses_input else None
        
        # Number of range bins
        bins_input = input("Number of range bins (fast-time samples): ")
        num_range_bins = int(bins_input) if bins_input else None
        
        # Integration time
        time_input = input("Integration time [seconds]: ")
        integration_time = float(time_input) if time_input else None
        
        # Target name
        name_input = input("Target name [default: Unknown Target]: ")
        target_name = name_input if name_input else "Unknown Target"
        
    except ValueError:
        print("\n[WARNING] Invalid input, using defaults")
        num_pulses = None
        num_range_bins = None
        integration_time = None
        target_name = "Unknown Target"
    
    # Process the file
    print("\n" + "="*60)
    print("PROCESSING RADAR DATA")
    print("="*60)
    
    process_u8_radar_data(
        filepath, num_pulses, num_range_bins, 
        integration_time, target_name
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n[INFO] Processing interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n[ERROR] Processing failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
