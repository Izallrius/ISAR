import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import c, k 
import scipy.signal as signal

# ==========================================
# MODULE 1: COMMANDER (SINGLE SHARP SCAN)
# ==========================================
print("\n--- UNIVERSAL ISAR COMMANDER (SATURATION MODE) ---")

try:
    dist_in = input("Target Distance (km) [Default: 100]: ")
    target_center_range = float(dist_in) * 1000.0 if dist_in else 100000.0
    
    pwr_in = input("Transmit Power (Watts) [Default: 1000]: ")
    Pt_peak = float(pwr_in) if pwr_in else 1000.0
    
    # We stick to the "Golden" 20s duration
    cpi_duration = 20.0

except ValueError:
    target_center_range = 100000.0
    Pt_peak = 1000.0
    cpi_duration = 20.0

print(f"\nSTATUS: PERFORMING HIGH-CONTRAST SCAN...")

# --- HARDWARE CONSTANTS ---
fc = 2.4e9               
lambda_c = c / fc        
Gt = 10**(20/10)   
Gr = 10**(35/10)   
T_sys_K = 290.0          
NF_linear = 10**(3.0/10) 

fs = 61.44e6             
bandwidth = 60e6         
pulse_width = 100e-6     
chirp_slope = bandwidth / pulse_width

prf = 200.0              
pri = 1.0 / prf          
num_pulses = int(cpi_duration * prf)

# ==========================================
# MODULE 2: TARGET MODEL
# ==========================================
def generate_target_model():
    points = []; rcs = [] 
    points.append([0,0,0]); rcs.append(50.0) # Core
    for x in np.linspace(-50, 50, 100):
        points.append([x, 0, 0]); rcs.append(10.0) 
    for y_cen in [-35, -28, -21, -14, 14, 21, 28, 35]:
        for z in np.linspace(-6, 6, 8):
            for x_off in [-1, 1]:
                points.append([x_off, y_cen, z]); rcs.append(5.0)
    points.append([5, 15, 2]); rcs.append(300.0) 
    points.append([-10, -30, -2]); rcs.append(300.0)
    return np.array(points), np.array(rcs)

target_points_body, target_rcs = generate_target_model()
rotation_rate_vec = np.array([0.0, 0.0, np.deg2rad(1.5)]) 

# ==========================================
# MODULE 3: PHYSICS ENGINE
# ==========================================
t_fast = np.arange(int(pulse_width * fs)) / fs
tx_chirp = np.exp(1j * np.pi * chirp_slope * (t_fast - pulse_width/2)**2)
matched_filter = np.conj(tx_chirp[::-1])

samples_window = len(tx_chirp) * 4
tx_pos = np.array([-5.0, 0, 0])
rx_pos = np.array([5.0, 0, 0])
center_delay = (2 * target_center_range) / c
window_start_time = center_delay - (1.5 * pulse_width) 
target_center_pos = np.array([0, target_center_range, 0])

raw_rx_data = np.zeros((num_pulses, samples_window), dtype=complex)

for p_idx in range(num_pulses):
    current_slow_time = p_idx * pri
    rot_angle = rotation_rate_vec[2] * current_slow_time
    cos_a, sin_a = np.cos(rot_angle), np.sin(rot_angle)
    rot_matrix = np.array([[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]])
    current_points = (target_points_body @ rot_matrix.T) + target_center_pos

    dists_tx = np.linalg.norm(current_points - tx_pos, axis=1)
    dists_rx = np.linalg.norm(current_points - rx_pos, axis=1)
    taus = (dists_tx + dists_rx) / c
    
    numerators = Pt_peak * Gt * Gr * (lambda_c**2) * target_rcs
    denominators = (4 * np.pi)**3 * (dists_tx**2) * (dists_rx**2)
    amps = np.sqrt(numerators / denominators)
    phases = np.exp(-1j * 2 * np.pi * fc * taus)
    
    pulse_accum = np.zeros(samples_window, dtype=complex)
    start_indices = ((taus - window_start_time) * fs).astype(int)
    valid_mask = (start_indices >= 0) & (start_indices < (samples_window - len(tx_chirp)))
    
    for i in np.where(valid_mask)[0]:
        idx = start_indices[i]
        pulse_accum[idx:idx+len(tx_chirp)] += tx_chirp * amps[i] * phases[i]

    noise_pwr = k * T_sys_K * fs * NF_linear
    noise = (np.random.normal(0, 1, samples_window) + 1j*np.random.normal(0, 1, samples_window)) * np.sqrt(noise_pwr/2)
    raw_rx_data[p_idx, :] = pulse_accum + noise
    if p_idx % 1000 == 0: print(f"Pulse {p_idx}/{num_pulses}")

# ==========================================
# MODULE 4: VISUALIZATION (HARD CLAMP)
# ==========================================
print("GENERATING HIGH-CONTRAST IMAGE...")

range_profiles = np.zeros_like(raw_rx_data)
for i in range(num_pulses):
    range_profiles[i, :] = signal.fftconvolve(raw_rx_data[i, :], matched_filter, mode='same')

center_idx = samples_window // 2
zoom_radius = int((200 / c) * fs) 
if zoom_radius > center_idx: zoom_radius = center_idx - 1
focused_data = range_profiles[:, center_idx-zoom_radius : center_idx+zoom_radius]

hamming = np.hamming(num_pulses)
isar_complex = np.fft.fftshift(np.fft.fft(focused_data * hamming[:, None], axis=0), axes=0)
isar_db = 20 * np.log10(np.abs(isar_complex) + 1e-9)
isar_snr = isar_db - np.median(isar_db)

plt.figure(figsize=(10, 6))
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11})

range_samples = focused_data.shape[1]
range_axis = (np.arange(range_samples) - range_samples//2) * (c / (2*fs))
doppler_axis = np.fft.fftshift(np.fft.fftfreq(num_pulses, pri))

# --- THE FIX IS HERE ---
# We force the max brightness (White) to be 8 dB.
# If a glint is 50 dB, it just stays white. It doesn't darken the rest of the image.
vmax_clamp = 8.0 
# For very high power (10MW), we allow a bit more range, but still clamp tight
if Pt_peak > 10000: vmax_clamp = 15.0

plt.imshow(isar_snr, aspect='auto', cmap='gray', 
           extent=[range_axis[0], range_axis[-1], doppler_axis[0], doppler_axis[-1]],
           vmin=2.0, vmax=vmax_clamp) 

plt.colorbar(label="SNR (dB)")
plt.title(f"ISAR SCAN (Saturation Mode)\nTarget: {target_center_range/1000:.1f}km | Pwr: {Pt_peak}W | Clamp: {vmax_clamp}dB")
plt.xlabel("Range (m)")
plt.ylabel("Doppler (Hz)")
plt.tight_layout()
plt.show()