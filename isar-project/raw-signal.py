import numpy as np
import matplotlib.pyplot as plt

# --- 1. CONFIGURATION (The Virtual Hardware) ---
fs = 2e6                  # Sample Rate: 2 MHz (SDR Setting)
duration = 0.002          # 2 milliseconds of "listening" time
t = np.arange(0, duration, 1/fs)

# Target Physics (The ISS)
target_range = 400000     # 400 km away
target_velocity = -7600   # 7.6 km/s approaching (Negative = closing)
fc = 2.45e9               # 2.45 GHz Carrier
c = 3e8                   # Speed of light

# --- 2. CALCULATE THE SHIFTS ---
# Time Delay (Where is the echo?)
# Round trip time = 2 * Range / c
time_delay = (2 * target_range) / c 
# We cheat slightly: Since 400km delay (2.6ms) is longer than our 2ms buffer,
# we will simulate the echo arriving at t=0.5ms relative to the start of this buffer.
# (In real life, you send a pulse, wait 2.6ms, then record. We simulate the recording window).
relative_delay = 0.0005   # Echo arrives 0.5ms into our recording

# Doppler Shift (How fast is it?)
# f_doppler = -2 * v / lambda
wavelength = c / fc
doppler_freq = (-2 * target_velocity) / wavelength # Expect ~124 kHz

print(f"SIMULATION PARAMETERS:")
print(f"Target Delay: {relative_delay*1000} ms")
print(f"Doppler Shift: {doppler_freq/1000:.2f} kHz")

# --- 3. GENERATE THE RAW SIGNALS ---

# A. The Echo (The Signal)
# Let's use a standard Linear FM Chirp (Radar Pulse)
pulse_width = 50e-6 # 50 microseconds
bandwidth = 500e3   # 500 kHz chirp width

# Create a container of zeros (Silence)
tx_signal = np.zeros_like(t, dtype=complex)

# Find the index where the pulse starts
start_idx = int(relative_delay * fs)
end_idx = start_idx + int(pulse_width * fs)

# Generate the Chirp ONLY at that specific time slot
# Formula: exp(j * pi * (B/T) * t^2)
t_pulse = np.linspace(0, pulse_width, int(pulse_width*fs))
chirp = np.exp(1j * np.pi * (bandwidth/pulse_width) * t_pulse**2)

# Insert the chirp into the silence
if end_idx < len(tx_signal):
    tx_signal[start_idx:end_idx] = chirp

# B. APPLY DOPPLER (The Physics)
# We rotate the phase of the ENTIRE signal array at the Doppler rate.
# Even though the pulse is only 50us long, the Doppler shift applies to the wave structure.
doppler_phasor = np.exp(1j * 2 * np.pi * doppler_freq * t)
rx_signal_clean = tx_signal * doppler_phasor

# C. ADD NOISE (The Reality)
# Radar echoes are usually weak. Let's bury it.
# SNR = -10 dB (Signal is 10 times weaker than noise)
noise_power = 1.0
signal_power = 50 # -10 dB
amplitude_scaling = np.sqrt(signal_power)

noise = (np.random.normal(0, 1, len(t)) + 1j*np.random.normal(0, 1, len(t))) * np.sqrt(noise_power/2)
raw_rx_signal = (rx_signal_clean * amplitude_scaling) + noise

# --- 4. VISUALIZATION (What you observe) ---

plt.figure(figsize=(12, 8))

# Plot 1: The Raw Time Domain (What the Pi sees)
plt.subplot(2, 1, 1)
plt.plot(t[:1000]*1000, np.real(raw_rx_signal[:1000]), label='Real (I)', alpha=0.7)
plt.plot(t[:1000]*1000, np.imag(raw_rx_signal[:1000]), label='Imag (Q)', alpha=0.7)
plt.title("1. Raw Baseband Signal (First 1000 samples)\n(Notice: It just looks like random noise!)")
plt.xlabel("Time (ms)")
plt.ylabel("Voltage (V)")
plt.legend(loc='upper right')

# Plot 2: The Frequency Spectrum (The Proof)
# We use FFT to look for the hidden Doppler spike
plt.subplot(2, 1, 2)
freqs = np.fft.fftshift(np.fft.fftfreq(len(raw_rx_signal), 1/fs))
spectrum = np.fft.fftshift(np.fft.fft(raw_rx_signal))
spectrum_mag = 20 * np.log10(np.abs(spectrum))

plt.plot(freqs/1000, spectrum_mag, color='purple')
plt.title(f"2. Frequency Spectrum (FFT)\nLook for the spike at {doppler_freq/1000:.1f} kHz")
plt.xlabel("Frequency (kHz)")
plt.ylabel("Magnitude (dB)")
plt.grid(True, alpha=0.3)
plt.xlim(-500, 500) # Zoom into +/- 500 kHz
plt.axvline(x=doppler_freq/1000, color='red', linestyle='--', label='Expected Doppler')
plt.legend()

plt.tight_layout()
plt.show()

# --- 5. SAVE FOR LATER ---
# This saves the complex data to a file you can load in another script
np.save('raw_radar_data_iss.npy', raw_rx_signal)
print("Raw data saved to 'raw_radar_data_iss.npy'")
