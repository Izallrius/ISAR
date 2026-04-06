"""
ISAR Radar Simulation - Main Entry Point
ISS ISAR Simulator with Magnetron Transmitter (2.45 GHz)
"""

import numpy as np
import sys

# Import modules
from radar_config import *
from gpu_utils import initialize_gpu, to_cpu
from target_model import (create_iss_model, rotate_target, get_rcs_weights, 
                          create_target, get_target_info)
from signal_processing import generate_radar_data
from back_projection import back_projection_optimized
from fft_imaging import fft_range_doppler
from visualization import plot_isar_image, plot_radar_data, plot_bpa_and_fft_comparison

def main():
    """Main simulation function"""
    
    print("="*60)
    print("   ISS ISAR SIMULATOR - GPU ACCELERATED")
    print("   MAGNETRON TRANSMITTER @ 2.45 GHz")
    print("="*60)
    
    # ==========================================
    # GPU INITIALIZATION
    # ==========================================
    USE_GPU, xp, cp = initialize_gpu()
    print("-> FEATURES: GPU (CuPy) Accelerated" if USE_GPU else "-> MODE: CPU")
    
    # ==========================================
    # USER INPUT
    # ==========================================
    print("\n" + "="*60)
    print("SIMULATION PARAMETERS")
    print("="*60)
    
    try:
        # Target type selection
        print("\n--- TARGET SELECTION ---")
        print("  1. ISS (International Space Station)")
        print("  2. Satellite")
        print("  3. Asteroid")
        target_choice = input("1. Select Target Type [1-3] (Default: 1): ")
        target_map = {'1': 'iss', '2': 'satellite', '3': 'asteroid', '': 'iss'}
        target_type = target_map.get(target_choice, 'iss')
        
        # Size selection
        print("\n--- SIZE SELECTION ---")
        print("  1. Full size")
        print("  2. Half size (1/2)")
        print("  3. Quarter size (1/4)")
        print("  4. Eighth size (1/8)")
        size_choice = input("2. Select Size [1-4] (Default: 1): ")
        size_map = {'1': 'full', '2': '1/2', '3': '1/4', '4': '1/8', '': 'full'}
        size_scale = size_map.get(size_choice, 'full')
        
        # Display target info
        target_info = get_target_info(target_type, size_scale)
        print(f"\n   Selected: {target_info['name']}")
        print(f"   Type: {target_info['type']}")
        print(f"   Dimensions: {target_info['length']} x {target_info['width']}")
        print(f"   Material: {target_info['material']}")
        print(f"   RCS Range: {target_info['rcs_range']}")
        
        # Distance to target
        distance_input = input(f"\n3. Target Distance [km] (Default: {DEFAULT_TARGET_RANGE/1000:.0f}): ")
        target_range = float(distance_input) * 1000 if distance_input else DEFAULT_TARGET_RANGE
        
        # Viewing angle
        angle_input = input(f"4. Viewing Angle [degrees] (Default: {DEFAULT_VIEW_ANGLE:.0f}): ")
        view_angle = float(angle_input) if angle_input else DEFAULT_VIEW_ANGLE
        
        # Transmit power
        power_input = input(f"5. Magnetron Power [Watts] (Default: {DEFAULT_TRANSMIT_POWER:.0f}): ")
        transmit_power = float(power_input) if power_input else DEFAULT_TRANSMIT_POWER
        
        # Validate power range
        if not (MIN_TRANSMIT_POWER <= transmit_power <= MAX_TRANSMIT_POWER):
            print(f"   WARNING: Power out of range [{MIN_TRANSMIT_POWER}-{MAX_TRANSMIT_POWER}W], using default")
            transmit_power = DEFAULT_TRANSMIT_POWER
        
        # Integration time
        time_input = input(f"6. Integration Time [sec] (Default: {DEFAULT_INTEGRATION_TIME:.1f}): ")
        integration_time = float(time_input) if time_input else DEFAULT_INTEGRATION_TIME
        
    except ValueError:
        print("   Invalid input, using defaults")
        target_type = 'iss'
        size_scale = 'full'
        target_range = DEFAULT_TARGET_RANGE
        view_angle = DEFAULT_VIEW_ANGLE
        transmit_power = DEFAULT_TRANSMIT_POWER
        integration_time = DEFAULT_INTEGRATION_TIME
    
    # ==========================================
    # PRINT RADAR PARAMETERS
    # ==========================================
    print_radar_parameters(transmit_power)
    
    # ==========================================
    # TARGET MODEL CREATION
    # ==========================================
    print("[STEP 1] Creating target model...")
    target_data = create_target(target_type, size_scale)
    target_data = rotate_target(target_data, view_angle)
    
    # Extract coordinates and RCS weights
    scatterers = target_data[:, :3]  # x, y, z
    rcs_weights = get_rcs_weights(target_data)
    
    target_info = get_target_info(target_type, size_scale)
    print(f"         -> Target: {target_info['name']}")
    print(f"         -> Total scatterers: {len(scatterers)}")
    print(f"         -> RCS range: {rcs_weights.min():.1f} - {rcs_weights.max():.1f}")
    print(f"         -> View angle: {view_angle:.1f}°")
    
    # ==========================================
    # RADAR SIGNAL GENERATION
    # ==========================================
    print("\n[STEP 2] Generating radar returns...")
    radar_data, r_axis, noise_floor_dbm = generate_radar_data(
        scatterers, rcs_weights, target_range, integration_time, 
        transmit_power, xp
    )
    
    # ==========================================
    # IMAGING ALGORITHMS
    # ==========================================
    
    # Step 3A: Back-Projection Algorithm
    print("\n[STEP 3A] Running Back-Projection Algorithm (BPA)...")
    bpa_image, grid_x, grid_y = back_projection_optimized(
        radar_data, r_axis, integration_time, xp
    )
    
    # Step 3B: FFT Range-Doppler Imaging
    print("\n[STEP 3B] Running FFT Range-Doppler Imaging...")
    rd_image, doppler_freqs, range_indices = fft_range_doppler(radar_data, xp)
    
    # ==========================================
    # VISUALIZATION
    # ==========================================
    print("\n[STEP 4] Generating visualization...")
    
    # Optional: Plot raw radar data
    show_raw_data = input("\nShow raw radar data? [y/N]: ").lower() == 'y'
    if show_raw_data:
        plot_radar_data(radar_data, r_axis, xp)
    
    # Plot comparison: BPA vs FFT
    print("\n[VIS] Displaying BPA and FFT comparison...")
    plot_bpa_and_fft_comparison(bpa_image, grid_x, grid_y, rd_image, doppler_freqs,
                                r_axis, noise_floor_dbm, transmit_power, target_range, 
                                view_angle, USE_GPU, xp, target_name=target_info['name'])
    
    print("\n" + "="*60)
    print("   SIMULATION COMPLETE")
    print("="*60)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n[INFO] Simulation interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n[ERROR] Simulation failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
