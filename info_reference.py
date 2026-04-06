from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

def create_isar_spec_doc():
    document = Document()

    # --- Title ---
    title = document.add_heading('Technical Specifications & Engineering Calculations\nfor S-Band Quasi-Monostatic ISAR Radar System', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # --- Intro ---
    p = document.add_paragraph()
    p.add_run('The proposed system is a ground-based, quasi-monostatic radar engineered for Space Situational Awareness (SSA), specifically targeting objects in Low Earth Orbit (LEO) at ranges of ').font.size = Pt(11)
    p.add_run('400–700 km').bold = True
    p.add_run('. The architecture employs a "Coherent-on-Receive" methodology to compensate for the inherent phase instability of the magnetron transmitter, enabling precise Doppler tracking and ISAR imaging. The system comprises two physically separated stations: a High-Power Transmitter and a High-Gain Receiver.').font.size = Pt(11)

    # --- Section 1: Transmitter ---
    document.add_heading('1. High-Power Transmitter Station (Tx)', level=1)
    
    p = document.add_paragraph('The transmitter functions as the "illuminator," generating a high-power microwave pulse. It is designed as an integrated unit where the signal source and antenna are physically coupled to minimize transmission line losses.')
    
    # Bullet 1: RF Source
    p = document.add_paragraph(style='List Bullet')
    p.add_run('RF Source: ').bold = True
    p.add_run('A Magnetron operating at a center frequency of 2.45 GHz with a peak power of 1 kW (60 dBm).')
    
    # Sub-bullet: Wavelength
    p = document.add_paragraph(style='List Bullet 2')
    p.add_run('Wavelength (λ):').bold = True
    document.add_paragraph('      λ = c / f = 299,792,458 / (2.45 × 10^9) ≈ 0.1224 m = 12.24 cm', style='No Spacing')

    # Bullet 2: Waveguide
    p = document.add_paragraph(style='List Bullet')
    p.add_run('Waveguide Chassis (Throat): ').bold = True
    p.add_run('The magnetron is mounted into a custom-fabricated circular aluminum waveguide.')
    
    # Sub-bullets
    p = document.add_paragraph(style='List Bullet 2')
    p.add_run('Diameter (Dt): 90 mm (9.0 cm) to support the dominant TE11 mode while suppressing higher-order modes.')
    
    p = document.add_paragraph(style='List Bullet 2')
    p.add_run('Probe Position (Lp): The magnetron\'s monopole probe is positioned at λg/4 from the closed backplate for constructive interference.')

    # Calculations for Probe
    document.add_paragraph('      Step 1: Calculate Cutoff Wavelength (λc) for 90mm tube:', style='No Spacing')
    document.add_paragraph('      λc = 1.706 × D = 1.706 × 9.0 cm = 15.35 cm', style='No Spacing')
    document.add_paragraph('      Step 2: Calculate Guide Wavelength (λg):', style='No Spacing')
    document.add_paragraph('      λg = λ / sqrt(1 - (λ/λc)^2) = 12.24 / sqrt(1 - (12.24/15.35)^2) ≈ 20.3 cm', style='No Spacing')
    document.add_paragraph('      Step 3: Probe Offset:', style='No Spacing')
    document.add_paragraph('      Offset = λg / 4 = 20.3 / 4 ≈ 5.1 cm (tuned to ≈ 57 mm in practice)', style='No Spacing')

    # Bullet 3: Antenna
    p = document.add_paragraph(style='List Bullet')
    p.add_run('Transmitting Antenna (Conical Horn): ').bold = True
    p.add_run('The waveguide flares into a Conical Horn Antenna to achieve a target gain of ~20 dBi.')
    
    # Sub-bullets Antenna
    p = document.add_paragraph(style='List Bullet 2')
    p.add_run('Mouth Diameter (Dm): Calculated for 20 dBi Gain (G = 100) with ~52% efficiency (ε_ap).')
    document.add_paragraph('      Dm = (λ/π) * sqrt(G/ε_ap) = (0.1224/π) * sqrt(100/0.52) ≈ 0.54 m = 540 mm', style='No Spacing')
    
    p = document.add_paragraph(style='List Bullet 2')
    p.add_run('Axial Length (L_horn): Optimized to minimize phase error.')
    document.add_paragraph('      L_horn ≈ (Dm^2) / (3λ) = (0.54^2) / (3 × 0.1224) ≈ 0.79 m ≈ 800 mm', style='No Spacing')
    
    p = document.add_paragraph(style='List Bullet 2')
    p.add_run('Flare Angle: The horn expands linearly from the 90 mm throat to the 540 mm mouth over 800 mm, resulting in a flare angle of ~32 degrees.')

    # Bullet 4: Reference Channel
    p = document.add_paragraph(style='List Bullet')
    p.add_run('Phase Sampling (Reference Channel): ').bold = True
    p.add_run('To enable coherence, a "sniffer" probe extracts a reference signal.')
    
    p = document.add_paragraph(style='List Bullet 2')
    p.add_run('Hardware: An SMA Panel Mount connector with a 5mm copper loop is installed on the waveguide wall.')
    
    p = document.add_paragraph(style='List Bullet 2')
    p.add_run('Signal Conditioning: A 30 dB Coaxial Attenuator is screwed directly onto this port.')
    document.add_paragraph('      Power Reduction: 1000 W → -30 dB → 1 W. This is safe for the high-power handling input of the attenuator, preventing damage to the SDR.', style='No Spacing')

    # --- Section 2: Receiver ---
    document.add_heading('2. High-Gain Receiver Station (Rx)', level=1)
    
    p = document.add_paragraph('The receiver functions as the "listener," situated 5–10 meters away from the transmitter for spatial isolation.')

    # Bullet 1: Dish
    p = document.add_paragraph(style='List Bullet')
    p.add_run('Receiving Antenna: ').bold = True
    p.add_run('A 10-foot (3.05 meter) Prime Focus Parabolic Dish with 12 truss ribs.')
    
    p = document.add_paragraph(style='List Bullet 2')
    p.add_run('Gain Calculation (Grx): Assuming 60% efficiency (η = 0.6).')
    document.add_paragraph('      Grx = 10 * log10( η * (π * D / λ)^2 )', style='No Spacing')
    document.add_paragraph('      Grx = 10 * log10( 0.6 * (π * 3.05 / 0.1224)^2 ) ≈ 35.6 dBi', style='No Spacing')
    
    p = document.add_paragraph(style='List Bullet 2')
    p.add_run('Beamwidth (θ_3dB):')
    document.add_paragraph('      θ_3dB ≈ 70 * (λ / D) = 70 * (0.1224 / 3.05) ≈ 2.8 degrees', style='No Spacing')
    document.add_paragraph('      This narrow beam requires precise mechanical tracking.', style='No Spacing')

    # Bullet 2: Feed
    p = document.add_paragraph(style='List Bullet')
    p.add_run('Feed System: ').bold = True
    p.add_run('A "Cantenna" circular waveguide mounted at the focal point.')
    
    p = document.add_paragraph(style='List Bullet 2')
    p.add_run('Focal Length (f): For a standard f/D ≈ 0.4:')
    document.add_paragraph('      f = 0.4 × 3.05 m = 1.22 meters', style='No Spacing')
    
    p = document.add_paragraph(style='List Bullet 2')
    p.add_run('Feed Dimensions: Identical to the Tx throat (90 mm ID), with a probe height of:')
    document.add_paragraph('      Hp = λ / 4 = 12.24 / 4 = 3.06 cm', style='No Spacing')

    # Bullet 3: LNA
    p = document.add_paragraph(style='List Bullet')
    p.add_run('Low Noise Amplification: ').bold = True
    p.add_run('An LNA with Noise Figure < 0.8 dB is connected directly to the feed probe to establish system sensitivity.')

    # --- Section 3: Processing ---
    document.add_heading('3. Signal Processing & Link Budget', level=1)
    
    p = document.add_paragraph('The system is controlled by a Raspberry Pi 5 interfacing with a dual-channel SDR (e.g., SDRplay RSPduo).')

    # Bullet 1: Link Budget
    p = document.add_paragraph(style='List Bullet')
    p.add_run('Radar Link Budget (Pr): ').bold = True
    p.add_run('Calculating received power from the ISS (RCS ≈ 400 m^2) at 400 km range (R).')
    
    document.add_paragraph('      Pr = (Pt * Gt * Gr * λ^2 * σ) / ((4π)^3 * R^4)', style='No Spacing')
    document.add_paragraph('      Pt = 1000 W | Gt = 100 (20 dBi) | Gr = 3630 (35.6 dBi)', style='No Spacing')
    document.add_paragraph('      σ = 400 m^2 | R = 400,000 m', style='No Spacing')
    document.add_paragraph('      Pr ≈ 1.2 × 10^-13 Watts ≈ -99 dBm', style='No Spacing')
    
    p = document.add_paragraph(style='List Bullet 2')
    p.add_run('Margin: With a receiver noise floor of approx -130 dBm (after integration), this provides a healthy 30 dB SNR, sufficient for clear detection.')

    # Bullet 2: Coherence
    p = document.add_paragraph(style='List Bullet')
    p.add_run('Coherence Processing: ').bold = True
    p.add_run('The Pi performs pulse-to-pulse subtraction:')
    document.add_paragraph('      Δφ(t) = φ_echo(t) - φ_ref(t)', style='No Spacing')

    # Bullet 3: Doppler
    p = document.add_paragraph(style='List Bullet')
    p.add_run('Doppler Analysis: ').bold = True
    p.add_run('The expected Doppler shift for an object moving at velocity v = 7.6 km/s is:')
    document.add_paragraph('      Δf = (2 * v * fc) / c = (2 * 7660 * 2.45 * 10^9) / (3 * 10^8) ≈ 125 kHz', style='No Spacing')
    p.add_run('\nThe system tracks this ±125 kHz shift to isolate the target from static clutter.')

    # Save
    filename = 'ISAR_Radar_Specs.docx'
    document.save(filename)
    print(f"Document created successfully: {filename}")

if __name__ == "__main__":
    create_isar_spec_doc()