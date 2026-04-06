import numpy as np
import matplotlib.pyplot as plt

# --- 1. CONFIGURATION ---
fs = 2e6                  # Sample Rate: 2 MHz
duration = 0.002          # 2 milliseconds of "listening" time
t = np.arange(0, duration, 1/fs)

# Target Physics (The ISS)
target_range = 400000     # 400 km away
target_velocity = -7600   # 7.6 km/s approaching
fc = 2.45e9               # 2.45 GHz Carrier
c = 3e8                   # Speed of light

# --- 2. CALCULATE PARAMETERS ---
# Doppler Shift
wavelength = c / fc
doppler_freq = (-2 * target_velocity) / wavelength 

# Pulse Timing
relative_delay = 0.0005   # Echo arrives at 0.5ms
pulse_width = 50e-6       # 50 microseconds duration (Variable was missing before!)

print(f"SIMULATION START")
print(f"Expected Spike at: {doppler_freq/1000:.2f} kHz")

# --- 3. GENERATE SIGNAL (Pure Tone Mode) ---
# Create empty container
tx_signal = np.zeros_like(t, dtype=complex)

# Calculate start and end indices
start_idx = int(relative_delay * fs)
end_idx = start_idx + int(pulse_width * fs)

# Create a Pure Sine Wave Pulse (Concentrated energy)
# This is a "rectangular pulse" of a single tone
if end_idx < len(tx_signal):
    tx_signal[start_idx:end_idx] = 1.0 + 0j

# --- 4. APPLY PHYSICS (Doppler & Noise) ---
# Rotate phase to simulate Doppler shift
doppler_phasor = np.exp(1j * 2 * np.pi * doppler_freq * t)
rx_signal_shifted = tx_signal * doppler_phasor

# Add Noise
noise_power = 0.5 
signal_power = 1.0 # High power to make the spike obvious
amplitude_scaling = np.sqrt(signal_power)

noise = (np.random.normal(0, 1, len(t)) + 1j*np.random.normal(0, 1, len(t))) * np.sqrt(noise_power/2)
raw_rx_signal = (rx_signal_shifted * amplitude_scaling) + noise

# --- 5. VISUALIZATION ---
plt.figure(figsize=(10, 6))

# Frequency Spectrum (FFT)
# We apply a window function to smooth edges and prevent leakage
window = np.hanning(len(raw_rx_signal))
spectrum = np.fft.fftshift(np.fft.fft(raw_rx_signal * window))
spectrum_mag = 20 * np.log10(np.abs(spectrum) + 1e-9)
freqs = np.fft.fftshift(np.fft.fftfreq(len(raw_rx_signal), 1/fs))

plt.plot(freqs/1000, spectrum_mag, color='purple', label='Received Signal')
plt.title(f"Doppler Verification\nTarget Velocity: 7.6 km/s -> Shift: {doppler_freq/1000:.1f} kHz")
plt.xlabel("Frequency (kHz)")
plt.ylabel("Magnitude (dB)")
plt.xlim(-200, 200) # Zoom into the relevant area
plt.grid(True, alpha=0.3)
plt.axvline(x=doppler_freq/1000, color='red', linestyle='--', label='Theoretical Peak')
plt.legend()

plt.tight_layout()
plt.show()

# Save the data
np.save('raw_radar_data_iss.npy', raw_rx_signal)