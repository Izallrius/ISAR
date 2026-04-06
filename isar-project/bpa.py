import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import c, k

# ==========================================
# MODULE 1: MISSION CONTROL (ABSOLUTE MODE)
# ==========================================
print("\n--- ISS PHYSICS SIMULATOR (UNSCALED) ---")
print("-> MODE: Absolute Signal Strength (No Auto-Brightness)")
print("-> PROOF: Change Angle/Power to see real changes.")

try:
    # 1. Geometry
    dist_in = input("1. Target Distance (km) [Default: 400]: ")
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

# Pulse Compression Gain (The physics multiplier)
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
    
    # APPLY USER ROTATION (Proof of dynamic model)
    raw_points = np.array(points)
    theta = np.deg2rad(initial_rotation_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    
    # Rotate around Z axis
    x_new = raw_points[:,0] * cos_t - raw_points[:,1] * sin_t
    y_new = raw_points[:,0] * sin_t + raw_points[:,1] * cos_t
    
    raw_points[:,0] = x_new
    raw_points[:,1] = y_new
    
    return raw_points

iss_data = generate_iss_model(view_angle)
points_xyz = iss_data[:, :3]
base_rcs = iss_data[:, 3]

# ==========================================
# MODULE 3: PHYSICS ENGINE
# ==========================================
print(f"\n[PHYSICS] Calculating SNR...")

window_m = 60.0 
r_axis = np.linspace(-window_m, window_m, 1024)
radar_data = np.zeros((num_pulses, len(r_axis)), dtype=complex)

# Noise Floor Calculation
noise_power_watts = k * Temp * bandwidth * NF
noise_floor_dbm = 10 * np.log10(noise_power_watts * 1000)
noise_amplitude = np.sqrt(noise_power_watts / 2)

print(f"-> Noise Floor: {noise_floor_dbm:.1f} dBm")

for p in range(num_pulses):
    t_slow = p / prf
    angle = omega_rad * t_slow
    
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    rot_x = points_xyz[:,0] * cos_a - points_xyz[:,1] * sin_a
    range_offsets = rot_x
    
    pulse_response = np.zeros_like(r_axis, dtype=complex)
    
    # Radar Equation
    radar_const = (Pt * Gt * Gr * lambda_c**2) / ((4 * np.pi)**3 * target_range**4 * Loss)
    received_pwr = radar_const * base_rcs * compression_gain_linear 
    amplitudes = np.sqrt(received_pwr)
    
    # Accumulate Scatterers
    for i in range(len(range_offsets)):
        r_i = range_offsets[i]
        amp = amplitudes[i]
        delta_r = r_axis - r_i
        sinc_val = np.sinc(2 * bandwidth * delta_r / c)
        phase_val = np.exp(-1j * 4 * np.pi * r_i / lambda_c)
        pulse_response += amp * sinc_val * phase_val

    # Add Noise
    thermal_noise = (np.random.normal(0, 1, len(r_axis)) + 1j*np.random.normal(0, 1, len(r_axis))) * noise_amplitude
    radar_data[p, :] = pulse_response + thermal_noise
    
    if p % 200 == 0: print(f"-> Simulating {p}/{num_pulses}")

# ==========================================
# MODULE 4: RECONSTRUCTION
# ==========================================
print("\n[IMAGING] Running Back-Projection...")
grid_size = 60 
res = 0.5      
gx = np.arange(-grid_size, grid_size, res)
gy = np.arange(-grid_size, grid_size, res)
xx, yy = np.meshgrid(gx, gy)
grid_flat = np.vstack((xx.flatten(), yy.flatten())).T
image = np.zeros(len(grid_flat), dtype=complex)
k_w = 4 * np.pi / lambda_c 
r_min = r_axis[0]
r_step = r_axis[1] - r_axis[0]

for p in range(num_pulses):
    t_slow = p / prf
    angle = omega_rad * t_slow
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    
    range_proj = grid_flat[:,0] * cos_a - grid_flat[:,1] * sin_a
    sample_indices = (range_proj - r_min) / r_step
    
    valid = (sample_indices >= 0) & (sample_indices < (len(r_axis)-1))
    valid_idx = np.where(valid)[0]
    sample_indices = sample_indices[valid]
    
    idx_floor = np.floor(sample_indices).astype(int)
    fraction = sample_indices - idx_floor
    val_floor = radar_data[p, idx_floor]
    val_ceil  = radar_data[p, idx_floor + 1]
    interp_val = val_floor + fraction * (val_ceil - val_floor)
    
    phase_corr = np.exp(1j * k_w * range_proj[valid])
    image[valid_idx] += interp_val * phase_corr
    
    if p % 300 == 0: print(f"-> Processing {p}/{num_pulses}")

# ==========================================
# MODULE 5: VISUALIZATION (FIXED SCALE)
# ==========================================
img_final = image.reshape(xx.shape)
img_mag = np.abs(img_final)

# Convert to dBm (Power)
# P_image = V^2 / R (assume R=1 for relative)
# This is an approximation of pixel power
img_dbm = 10 * np.log10(img_mag**2 * 1000 + 1e-20)

# Calculate SNR Stats
peak_signal_dbm = np.max(img_dbm)
approx_snr = peak_signal_dbm - noise_floor_dbm

print(f"\n[STATS]")
print(f"-> Peak Signal: {peak_signal_dbm:.1f} dBm")
print(f"-> Noise Floor: {noise_floor_dbm:.1f} dBm")
print(f"-> Approx SNR:  {approx_snr:.1f} dB")

plt.figure(figsize=(10, 8))

# THE FIX: FIXED COLOR SCALE
# We define SNR=0dB as the floor.
# vmin = Noise Floor + 3dB (Detection threshold)
# vmax = Noise Floor + 60dB (Saturation)
# This way, weak signals look DIM, strong signals look BRIGHT.

vmin_val = noise_floor_dbm + 5
vmax_val = noise_floor_dbm + 60

plt.imshow(img_dbm, extent=[-grid_size, grid_size, -grid_size, grid_size], 
           origin='lower', cmap='inferno', vmin=vmin_val, vmax=vmax_val)

plt.colorbar(label="Power (dBm)")
plt.title(f"ABSOLUTE MODE | SNR: {approx_snr:.1f} dB\nAngle: {view_angle}° | Pwr: {Pt}W | Dist: {target_range/1000:.0f}km")
plt.xlabel("Cross-Range (m)")
plt.ylabel("Range (m)")
plt.show()