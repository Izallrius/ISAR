"""
Target Models for ISAR Simulation
Includes ISS, satellites, and asteroids with various sizes
Each target has appropriate RCS characteristics
"""

import numpy as np

# ==========================================
# ISS MODEL (Reference size)
# ==========================================

def create_iss_model():
    """
    Create ISS scattering point model with RCS weights
    This is the EXACT model from bpa.py
    
    Returns:
        numpy.ndarray: Nx4 array of scattering points [x, y, z, rcs_weight]
    """
    points = []
    
    # === MAIN TRUSS (Central backbone) ===
    for y in np.linspace(-50, 50, 80):
        points.append([0, y, 0, 10.0])  # RCS weight: 10.0
    
    # === PRESSURIZED MODULES (Central cluster) ===
    for y in np.linspace(-10, 10, 30):
        for x in np.linspace(-3, 3, 4):
            points.append([x, y, 0, 15.0])  # RCS weight: 15.0 (higher reflectivity)
    
    # === SOLAR ARRAYS (Large flat panels) ===
    for y_center in [-40, 40]:  # Two wing positions
        for x_off in [-5, 5]:   # Port/starboard offset
            for y in np.linspace(y_center - 3, y_center + 3, 6):
                for z in np.linspace(-15, 15, 20):
                    points.append([x_off, y, z, 5.0])  # RCS weight: 5.0
    
    return np.array(points)


def rotate_target(points, angle_degrees):
    """
    Rotate target around Z-axis (yaw rotation)
    
    Args:
        points: Nx4 array of points [x, y, z, rcs]
        angle_degrees: Rotation angle in degrees
        
    Returns:
        numpy.ndarray: Rotated points [x, y, z, rcs]
    """
    theta = np.radians(angle_degrees)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    
    # Extract coordinates and RCS
    xyz = points[:, :3].copy()
    rcs = points[:, 3].copy()
    
    # Rotate X and Y coordinates
    x_new = xyz[:, 0] * cos_t - xyz[:, 1] * sin_t
    y_new = xyz[:, 0] * sin_t + xyz[:, 1] * cos_t
    
    # Combine back
    rotated = np.column_stack([x_new, y_new, xyz[:, 2], rcs])
    
    return rotated


def get_rcs_weights(points):
    """
    Extract RCS weights from the target model
    
    Args:
        points: Nx4 array of scattering points [x, y, z, rcs]
        
    Returns:
        numpy.ndarray: RCS weights for each point
    """
    return points[:, 3]


# ==========================================
# SATELLITE MODELS (Smaller than ISS)
# ==========================================

def create_satellite_model(scale_factor=1.0):
    """
    Create satellite model with box + solar panels
    Scale factor: 1.0 = full size, 0.5 = half size, etc.
    
    Satellite design:
    - Central bus (rectangular body)
    - Two solar panel wings
    - Communication antennas
    
    Args:
        scale_factor: Size relative to base satellite (1.0 = ~10m)
        
    Returns:
        numpy.ndarray: Nx4 array of scattering points [x, y, z, rcs_weight]
    """
    points = []
    
    # Base size (about 1/5 of ISS)
    base_size = 10.0 * scale_factor
    
    # Central bus (body) - higher RCS for metal structure
    bus_length = base_size
    bus_width = base_size * 0.6
    bus_height = base_size * 0.6
    
    for x in np.linspace(-bus_length/2, bus_length/2, int(8 * scale_factor) + 2):
        for y in np.linspace(-bus_width/2, bus_width/2, int(5 * scale_factor) + 2):
            for z in np.linspace(-bus_height/2, bus_height/2, int(5 * scale_factor) + 2):
                points.append([x, y, z, 12.0])  # Metal bus - good reflector
    
    # Solar panels (wings) - very high RCS
    panel_length = base_size * 1.5
    panel_width = base_size * 0.3
    panel_offset = bus_width / 2 + panel_width / 2
    
    for side in [-1, 1]:  # Port and starboard
        for x in np.linspace(-panel_length/2, panel_length/2, int(15 * scale_factor) + 2):
            for y_panel in np.linspace(-panel_width/2, panel_width/2, int(3 * scale_factor) + 1):
                y = side * panel_offset + y_panel
                points.append([x, y, 0, 8.0])  # Solar panels - moderate RCS
    
    # Communication antennas (small dishes)
    for antenna_pos in [[-bus_length/3, 0, bus_height/2], [bus_length/3, 0, -bus_height/2]]:
        for offset in np.linspace(-0.5, 0.5, 3):
            points.append([antenna_pos[0] + offset, antenna_pos[1], antenna_pos[2], 5.0])
    
    return np.array(points)


def create_asteroid_model(scale_factor=1.0):
    """
    Create asteroid model - irregular rocky body
    Scale factor: 1.0 = full size, 0.5 = half size, etc.
    
    Asteroid characteristics:
    - Irregular shape (ellipsoidal with bumps)
    - Low RCS (rough, non-metallic surface)
    - No flat panels
    
    Args:
        scale_factor: Size relative to base asteroid (1.0 = ~20m)
        
    Returns:
        numpy.ndarray: Nx4 array of scattering points [x, y, z, rcs_weight]
    """
    points = []
    
    # Base size (similar to ISS truss length)
    base_size = 20.0 * scale_factor
    
    # Ellipsoidal shape with randomization
    a = base_size  # Semi-axis X
    b = base_size * 0.7  # Semi-axis Y
    c = base_size * 0.5  # Semi-axis Z
    
    num_points = int(500 * (scale_factor ** 2))  # Fewer points for smaller asteroids
    
    # Generate points using spherical coordinates with randomization
    np.random.seed(42)  # For reproducibility
    
    for i in range(num_points):
        # Spherical coordinates
        theta = np.random.uniform(0, 2 * np.pi)
        phi = np.random.uniform(0, np.pi)
        
        # Ellipsoidal surface
        r_base = 1.0
        x = a * r_base * np.sin(phi) * np.cos(theta)
        y = b * r_base * np.sin(phi) * np.sin(theta)
        z = c * r_base * np.cos(phi)
        
        # Add surface roughness (bumps and craters)
        roughness = np.random.uniform(0.7, 1.2)  # 30% variation
        x *= roughness
        y *= roughness
        z *= roughness
        
        # Low RCS for rocky surface (non-metallic, rough)
        # Asteroids have much lower RCS than metallic spacecraft
        rcs = np.random.uniform(1.5, 3.0)  # 1/3 to 1/5 of satellite RCS
        
        points.append([x, y, z, rcs])
    
    return np.array(points)


# ==========================================
# TARGET SELECTION AND CREATION
# ==========================================

def create_target(target_type, size_scale):
    """
    Create target based on type and size
    
    Args:
        target_type: String - 'iss', 'satellite', or 'asteroid'
        size_scale: String or float - 'full', '1/2', '1/4', '1/8' or numeric value
        
    Returns:
        numpy.ndarray: Nx4 array of scattering points [x, y, z, rcs_weight]
    """
    # Parse size scale
    if isinstance(size_scale, str):
        size_map = {
            'full': 1.0,
            '1/2': 0.5,
            '1/4': 0.25,
            '1/8': 0.125
        }
        scale = size_map.get(size_scale.lower(), 1.0)
    else:
        scale = float(size_scale)
    
    # Create target
    target_type = target_type.lower()
    
    if target_type == 'iss':
        # ISS is already full size, scale by resizing
        model = create_iss_model()
        if scale != 1.0:
            # Scale the coordinates
            model[:, 0] *= scale
            model[:, 1] *= scale
            model[:, 2] *= scale
            # Keep RCS weights the same (they're already optimized)
        return model
    
    elif target_type == 'satellite':
        return create_satellite_model(scale)
    
    elif target_type == 'asteroid':
        return create_asteroid_model(scale)
    
    else:
        raise ValueError(f"Unknown target type: {target_type}. Use 'iss', 'satellite', or 'asteroid'")


def get_target_info(target_type, size_scale):
    """
    Get descriptive information about the target
    
    Args:
        target_type: Target type string
        size_scale: Size scale string or float
        
    Returns:
        dict: Target information
    """
    if isinstance(size_scale, str):
        size_map = {'full': 1.0, '1/2': 0.5, '1/4': 0.25, '1/8': 0.125}
        scale = size_map.get(size_scale.lower(), 1.0)
    else:
        scale = float(size_scale)
    
    target_type = target_type.lower()
    
    if target_type == 'iss':
        return {
            'name': f'International Space Station ({size_scale} scale)',
            'type': 'Space Station',
            'length': f'{109 * scale:.1f} m',
            'width': f'{73 * scale:.1f} m',
            'material': 'Metal structure with solar panels',
            'rcs_range': '5.0 - 15.0 (high)'
        }
    elif target_type == 'satellite':
        return {
            'name': f'Satellite ({size_scale} scale)',
            'type': 'Communication Satellite',
            'length': f'{15 * scale:.1f} m',
            'width': f'{10 * scale:.1f} m',
            'material': 'Metal bus with solar panels',
            'rcs_range': '5.0 - 12.0 (moderate-high)'
        }
    elif target_type == 'asteroid':
        return {
            'name': f'Asteroid ({size_scale} scale)',
            'type': 'Rocky Body',
            'length': f'{20 * scale:.1f} m',
            'width': f'{14 * scale:.1f} m',
            'material': 'Rocky, non-metallic surface',
            'rcs_range': '1.5 - 3.0 (low)'
        }
    else:
        return {'name': 'Unknown', 'type': 'Unknown'}
