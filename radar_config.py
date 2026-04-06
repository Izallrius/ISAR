"""
ISAR Radar Configuration
Contains all radar system parameters and constants
"""

import numpy as np

# ==========================================
# TRANSMITTER SPECIFICATIONS (MAGNETRON)
# ==========================================
FREQUENCY = 2.45e9  # Hz (2.45 GHz - ISM band magnetron)
WAVELENGTH = 3e8 / FREQUENCY  # meters (~12.24 cm)

# Power - will be set by user input (default values)
DEFAULT_TRANSMIT_POWER = 1000.0  # Watts (1 kW default)
MIN_TRANSMIT_POWER = 100.0       # Watts
MAX_TRANSMIT_POWER = 10000.0     # Watts (10 kW max)

# ==========================================
# ANTENNA SPECIFICATIONS
# ==========================================
ANTENNA_GAIN = 35.0  # dBi (high-gain parabolic dish)
ANTENNA_DIAMETER = 3.0  # meters

# ==========================================
# WAVEFORM PARAMETERS
# ==========================================
BANDWIDTH = 50e6  # Hz (500 MHz chirp bandwidth)
PULSE_WIDTH = 10e-3  # seconds (10 milliseconds - long pulse for high compression gain)
PRF = 300  # Hz (Pulse Repetition Frequency)

# ==========================================
# RADAR EQUATION PARAMETERS
# ==========================================
NOISE_FIGURE = 3.0  # dB
SYSTEM_LOSSES = 2.0  # dB (reduced losses)
BOLTZMANN_CONSTANT = 1.38e-23  # J/K
SYSTEM_TEMPERATURE = 290.0  # Kelvin

# ==========================================
# TARGET SPECIFICATIONS (ISS)
# ==========================================
# ISS Radar Cross Section (RCS) - varies by aspect
RCS_BROADSIDE = 10000.0  # m² (large flat panels)
RCS_NOMINAL = 3000.0     # m² (typical)
RCS_MINIMUM = 500.0      # m² (edge-on view)

# ISS Physical Dimensions
ISS_LENGTH = 109.0  # meters (truss length)
ISS_WIDTH = 73.0    # meters (solar array span)
ISS_DEPTH = 20.0    # meters (module stack height)

# Default simulation parameters
DEFAULT_TARGET_RANGE = 400000.0  # meters (400 km - typical LEO)
DEFAULT_VIEW_ANGLE = 0.0         # degrees
DEFAULT_INTEGRATION_TIME = 4.0   # seconds

# ==========================================
# IMAGING PARAMETERS
# ==========================================
GRID_SIZE = 60  # meters (half-width of imaging grid)
IMAGE_RESOLUTION = 256  # pixels per dimension

# Range resolution
RANGE_RESOLUTION = 3e8 / (2 * BANDWIDTH)  # meters (~0.5 m)

# ==========================================
# SIMULATION PARAMETERS
# ==========================================
NUM_PULSES = 1024  # Number of pulses in CPI
ROTATION_RATE_DEG_PER_SEC = 1.5  # degrees per second (slow ISS rotation)

def calculate_noise_floor(transmit_power_watts):
    """
    Calculate noise floor in dBm based on system parameters
    
    Args:
        transmit_power_watts: Transmit power in Watts
        
    Returns:
        noise_floor_dbm: Noise floor in dBm
    """
    # Thermal noise power
    noise_power = BOLTZMANN_CONSTANT * SYSTEM_TEMPERATURE * BANDWIDTH
    
    # Convert to dBm
    noise_floor_dbm = 10 * np.log10(noise_power * 1000) + NOISE_FIGURE
    
    return noise_floor_dbm


def calculate_max_range(transmit_power_watts, snr_required_db=10.0):
    """
    Calculate maximum detection range using radar equation
    
    Args:
        transmit_power_watts: Transmit power in Watts
        snr_required_db: Required SNR in dB
        
    Returns:
        max_range_km: Maximum detection range in kilometers
    """
    # Convert to linear
    Pt = transmit_power_watts
    G = 10 ** (ANTENNA_GAIN / 10)  # Linear gain
    sigma = RCS_NOMINAL
    SNR_req = 10 ** (snr_required_db / 10)
    
    # Noise power
    N = BOLTZMANN_CONSTANT * SYSTEM_TEMPERATURE * BANDWIDTH
    
    # Losses
    L = 10 ** (SYSTEM_LOSSES / 10)
    
    # Radar equation: R_max^4 = (Pt * G^2 * lambda^2 * sigma) / ((4*pi)^3 * SNR * N * L)
    numerator = Pt * (G ** 2) * (WAVELENGTH ** 2) * sigma
    denominator = ((4 * np.pi) ** 3) * SNR_req * N * L
    
    R_max = (numerator / denominator) ** 0.25
    
    return R_max / 1000.0  # Convert to km


def print_radar_parameters(transmit_power_watts):
    """Print radar system parameters"""
    print("\n" + "="*60)
    print("         ISAR RADAR SYSTEM PARAMETERS")
    print("="*60)
    print(f"\n[TRANSMITTER - MAGNETRON]")
    print(f"  Frequency:        {FREQUENCY/1e9:.2f} GHz")
    print(f"  Wavelength:       {WAVELENGTH*100:.2f} cm")
    print(f"  Transmit Power:   {transmit_power_watts:.0f} W ({10*np.log10(transmit_power_watts/1000):.1f} dBW)")
    
    print(f"\n[ANTENNA]")
    print(f"  Gain:            {ANTENNA_GAIN:.1f} dBi")
    print(f"  Diameter:        {ANTENNA_DIAMETER:.1f} m")
    
    print(f"\n[WAVEFORM]")
    print(f"  Bandwidth:       {BANDWIDTH/1e6:.0f} MHz")
    print(f"  Pulse Width:     {PULSE_WIDTH*1e6:.1f} μs")
    print(f"  PRF:             {PRF:.0f} Hz")
    print(f"  Range Res:       {RANGE_RESOLUTION:.2f} m")
    
    print(f"\n[PERFORMANCE]")
    max_range = calculate_max_range(transmit_power_watts)
    print(f"  Max Range (10dB SNR): {max_range:.0f} km")
    noise_floor = calculate_noise_floor(transmit_power_watts)
    print(f"  Noise Floor:          {noise_floor:.1f} dBm")
    
    print("="*60 + "\n")
