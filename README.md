# ISAR Radar Simulator

ISS Inverse Synthetic Aperture Radar (ISAR) Simulator with Magnetron Transmitter

## Features

- **Magnetron Transmitter**: 2.45 GHz ISM band (configurable power: 100W - 10kW)
- **GPU Acceleration**: CuPy support with automatic CPU fallback
- **Dual Imaging Modes**: 
  - **BPA (Back-Projection Algorithm)**: High-quality ISAR imaging
  - **FFT Range-Doppler**: Fast frequency-domain imaging
- **Multiple Target Types**: ISS, Satellites, and Asteroids
- **Multiple Sizes**: Full, 1/2, 1/4, 1/8 scale options
- **Realistic RCS Models**: Appropriate reflectivity for each material type
- **Modular Design**: Clean separation of concerns

## System Requirements

- Python 3.7+
- NumPy
- Matplotlib
- SciPy
- **Optional**: CuPy + CUDA Toolkit 12.x for GPU acceleration

## Installation

### Required Packages
```bash
pip install numpy matplotlib scipy
```

### GPU Support (Optional but Recommended)
1. Install pre-built CuPy:
   ```bash
   pip install cupy-cuda12x
   ```

2. Install NVIDIA CUDA Toolkit from:
   https://developer.nvidia.com/cuda-downloads

## Usage

### Simulated Radar Data (simulate.py)

Run the full ISAR simulation with synthetic targets:
```bash
python simulate.py
```

This will prompt you for:
1. **Target Type** - Choose from:
   - ISS (International Space Station) - 109m x 73m, metallic with solar panels
   - Satellite - Communication satellite with bus and solar wings
   - Asteroid - Rocky body with irregular shape and low reflectivity
2. **Target Size** - Select scale:
   - Full size (1:1)
   - Half size (1:2)
   - Quarter size (1:4)
   - Eighth size (1:8)
3. **Target Distance** [km] - Distance to target (default: 400 km)
4. **Viewing Angle** [degrees] - Aspect angle (default: 0°)
5. **Magnetron Power** [Watts] - Transmit power (default: 1000 W, range: 100-10000 W)
6. **Integration Time** [seconds] - Coherent processing interval (default: 4.0 s)

### Real Radar Data (u8sim.py)

Process captured .u8 radar data files:
```bash
python u8sim.py path/to/file.u8
```

Or run interactively:
```bash
python u8sim.py
```

This will prompt you for:
1. **File path** - Path to .u8 radar data file
2. **Number of pulses** - Slow-time samples (optional, auto-detects)
3. **Number of range bins** - Fast-time samples (optional, auto-detects)
4. **Integration time** - CPI duration in seconds (optional, estimates from PRF)
5. **Target name** - Label for display

#### .u8 File Format

The .u8 format is a raw binary format commonly used for radar data:
- **Format**: Unsigned 8-bit interleaved IQ samples
- **Structure**: `[I0, Q0, I1, Q1, I2, Q2, ...]`
- **Range**: 0-255 (centered at 127.5)
- **Organization**: `[num_pulses x num_range_bins]` complex samples

Example dimensions:
- Small dataset: 300 pulses × 512 range bins = 307,200 bytes (~300 KB)
- Medium dataset: 1000 pulses × 1024 range bins = 2,048,000 bytes (~2 MB)
- Large dataset: 4000 pulses × 2048 range bins = 16,384,000 bytes (~16 MB)

## Module Structure

```
ISAR_radar/
├── simulate.py              # Main entry point (synthetic simulation)
├── u8sim.py                 # U8 file processor (real radar data)
├── radar_config.py          # System parameters and constants
├── gpu_utils.py             # GPU initialization and utilities
├── target_model.py          # Target models (ISS, satellite, asteroid)
├── signal_processing.py     # Radar signal generation (simulation only)
├── back_projection.py       # BPA imaging algorithm
├── fft_imaging.py           # FFT Range-Doppler imaging
└── visualization.py         # Plotting and display
```

## Technical Specifications

### Transmitter (Magnetron)
- **Frequency**: 2.45 GHz (ISM band)
- **Wavelength**: 12.24 cm
- **Power Range**: 100 W - 10 kW
- **Bandwidth**: 300 MHz (chirp)
- **Pulse Width**: 10 μs
- **PRF**: 1000 Hz

### Antenna
- **Type**: High-gain parabolic dish
- **Gain**: 30 dBi
- **Diameter**: 3.0 m

### Performance
- **Range Resolution**: ~0.5 m
- **Max Detection Range**: ~500-1000 km (depending on power and SNR)
- **Image Grid**: 120m × 120m (256×256 pixels)

### Target Models

#### ISS (International Space Station)
- **Dimensions**: 109m (length) × 73m (width) × 20m (height)
- **Scatterers**: 680 points
- **RCS Range**: 5.0 - 15.0 (high reflectivity)
- **Materials**: Metal structure with solar panels
- **Features**: Truss, pressurized modules, solar arrays

#### Satellite
- **Base Size**: ~15m × 10m (scales with selection)
- **Scatterers**: 24-384 points (depending on size)
- **RCS Range**: 5.0 - 12.0 (moderate-high reflectivity)
- **Materials**: Metal bus with solar panels
- **Features**: Central body, solar wings, antennas

#### Asteroid
- **Base Size**: ~20m × 14m ellipsoidal (scales with selection)
- **Scatterers**: 7-500 points (depending on size)
- **RCS Range**: 1.5 - 3.0 (low reflectivity - 1/3 to 1/5 of metallic objects)
- **Materials**: Rocky, non-metallic surface
- **Features**: Irregular shape with surface roughness

## Example Output

The simulator generates a **side-by-side comparison** display:

### Left Panel: BPA (Back-Projection Algorithm)
- High-resolution 2D image showing target structure
- Cross-range vs Range coordinates
- Excellent for detailed target identification
- Slower processing time

### Right Panel: FFT Range-Doppler
- Fast frequency-domain image
- Range vs Doppler frequency
- Shows velocity information (radial velocity scale)
- Faster processing, lower resolution
- Good for quick target detection

Both images include:
- **SNR Analysis**: Signal-to-noise ratio calculations
- **Power scaling**: dBm color scale
- **Noise floor**: Calculated from system parameters

## Notes

- **CPU Mode**: Works without GPU, but slower (minutes vs seconds)
- **GPU Mode**: Requires CUDA Toolkit installation
- **Noise Floor**: Automatically calculated based on system parameters
- **Radar Equation**: Realistic propagation and SNR modeling

## Troubleshooting

### GPU Not Available
If you see "GPU not available - CUDA Toolkit required":
1. Install CUDA Toolkit 12.x from NVIDIA
2. Restart terminal/command prompt
3. Verify with: `nvidia-smi`

The simulation will work in CPU mode regardless.

## Physics & Algorithms

### Back-Projection Algorithm (BPA)
- Coherent integration of radar pulses
- Phase-accurate focusing
- Handles target rotation and range migration

### Signal Model
- Realistic radar equation
- Thermal noise modeling
- Range-dependent attenuation

Screenshots:
<img width="752" height="605" alt="Screenshot 2026-01-24 223138" src="https://github.com/user-attachments/assets/6b103149-0a05-4553-b178-3538abfdce7c" />
<img width="1395" height="486" alt="Screenshot 2026-01-24 223321" src="https://github.com/user-attachments/assets/861f1b9e-804a-4177-8c8a-ee45f07f70b9" />
<img width="760" height="609" alt="Screenshot 2026-01-24 223338" src="https://github.com/user-attachments/assets/7f9abb1f-84f4-46cd-886a-93e778665b49" />
<img width="1400" height="487" alt="Screenshot 2026-01-24 223459" src="https://github.com/user-attachments/assets/7c0853ea-585b-4c42-a2ef-a4ea7c373f41" />
<img width="1391" height="490" alt="Screenshot 2026-01-24 223933" src="https://github.com/user-attachments/assets/f9a0b0e3-332d-4f76-9b80-57c1b8793946" />
<img width="771" height="632" alt="Screenshot 2026-01-24 223957" src="https://github.com/user-attachments/assets/8eb1e9ec-1a98-4802-b438-824a7bc2fe20" />
<img width="1389" height="489" alt="Screenshot 2026-01-24 224110" src="https://github.com/user-attachments/assets/f8aaf1f9-87a1-4745-927b-d32a2bc9275b" />
<img width="769" height="628" alt="Screenshot 2026-01-24 224131" src="https://github.com/user-attachments/assets/55a54faa-c880-40b3-a34c-897064dda5bd" />
<img width="1393" height="484" alt="Screenshot 2026-01-24 224511" src="https://github.com/user-attachments/assets/90c027d6-a91e-4cd5-9899-6506fae46b50" />
<img width="750" height="630" alt="Screenshot 2026-01-24 224529" src="https://github.com/user-attachments/assets/be3f9300-36b9-4e3f-b0cf-ce41918f270a" />
<img width="1392" height="497" alt="Screenshot 2026-01-23 161748" src="https://github.com/user-attachments/assets/1cfb5f2d-c72f-4c15-836c-ad22d7e9a5bf" />
<img width="864" height="783" alt="Screenshot 2026-01-23 161803" src="https://github.com/user-attachments/assets/5cb0d0fc-9805-4cb0-a26d-d5917cc1089d" />
<img width="1379" height="482" alt="Screenshot 2026-01-23 163131" src="https://github.com/user-attachments/assets/6a1dd583-3557-4ebb-aac7-8741d3aefb24" />
<img width="743" height="673" alt="Screenshot 2026-01-23 163148" src="https://github.com/user-attachments/assets/8212c023-1c73-40cb-a7e2-51421dbccafe" />
<img width="1393" height="489" alt="Screenshot 2026-01-24 223112" src="https://github.com/user-attachments/assets/9fa3bae0-7d11-43f5-8758-1e2a14b6876c" />

- Doppler from target rotation

## Author

ISAR Radar Simulation System
For research and educational purposes
