#!/usr/bin/env python3
"""
Demonstration of niimath Python bindings.

This script showcases the high-level Python API for niimath operations.
"""

import numpy as np
import niimath

def create_sample_data():
    """Create sample 3D brain-like data for demonstration."""
    # Create a 3D volume with some brain-like structure
    nx, ny, nz = 64, 64, 32
    
    # Create coordinate grids
    x, y, z = np.meshgrid(np.linspace(-1, 1, nx),
                          np.linspace(-1, 1, ny), 
                          np.linspace(-1, 1, nz), indexing='ij')
    
    # Create brain-like shape (ellipsoid with some noise)
    brain_mask = (x**2/0.8**2 + y**2/0.6**2 + z**2/0.4**2) < 1
    
    # Add some random structure inside
    data = np.random.normal(100, 20, (nx, ny, nz))
    data[~brain_mask] = 0
    
    # Add some "activation" spots
    center_x, center_y, center_z = nx//2, ny//2, nz//2
    for dx, dy, dz in [(10, 5, 3), (-8, -7, -2), (5, -10, 4)]:
        xx, yy, zz = center_x + dx, center_y + dy, center_z + dz
        if 0 <= xx < nx and 0 <= yy < ny and 0 <= zz < nz:
            # Create small activation blob
            for i in range(-2, 3):
                for j in range(-2, 3):
                    for k in range(-1, 2):
                        xi, yi, zi = xx + i, yy + j, zz + k
                        if (0 <= xi < nx and 0 <= yy < ny and 0 <= zi < nz and
                            i*i + j*j + k*k <= 4):
                            data[xi, yi, zi] += 50
    
    return data.astype(np.float32)

def basic_operations_demo():
    """Demonstrate basic arithmetic and threshold operations."""
    print("=== Basic Operations Demo ===")
    
    # Create sample data
    data = create_sample_data()
    img = niimath.create_image(data)
    
    print(f"Original image: shape={img.shape}, dtype={img.dtype}")
    print(f"  Range: {img.min():.2f} to {img.max():.2f}")
    print(f"  Mean: {img.mean():.2f}, Std: {img.std():.2f}")
    print(f"  Non-zero voxels: {img.volume()}")
    
    # Arithmetic operations
    print("\n--- Arithmetic Operations ---")
    scaled = img.multiply(2.0)
    print(f"After multiplying by 2: range {scaled.min():.2f} to {scaled.max():.2f}")
    
    offset = scaled.add(10.0)
    print(f"After adding 10: range {offset.min():.2f} to {offset.max():.2f}")
    
    # Threshold operations
    print("\n--- Threshold Operations ---")
    thresh = img.threshold(50.0)
    print(f"After threshold(50): {thresh.volume()} non-zero voxels remain")
    
    upper_thresh = img.upper_threshold(150.0)
    print(f"After upper_threshold(150): {upper_thresh.volume()} non-zero voxels remain")
    
    clamped = img.clamp(20.0, 180.0)
    print(f"After clamp(20, 180): range {clamped.min():.2f} to {clamped.max():.2f}")

def mathematical_functions_demo():
    """Demonstrate mathematical functions."""
    print("\n=== Mathematical Functions Demo ===")
    
    # Create positive data for log/sqrt operations
    data = np.abs(create_sample_data()) + 1
    img = niimath.create_image(data)
    
    print(f"Original (positive) image: range {img.min():.2f} to {img.max():.2f}")
    
    # Mathematical functions
    sqrt_img = img.sqrt()
    print(f"Square root: range {sqrt_img.min():.2f} to {sqrt_img.max():.2f}")
    
    log_img = img.log()
    print(f"Natural log: range {log_img.min():.2f} to {log_img.max():.2f}")
    
    exp_img = log_img.exp()  # Should approximately recover original
    print(f"Exponential of log: range {exp_img.min():.2f} to {exp_img.max():.2f}")
    
    power_img = img.power(0.5)  # Same as sqrt
    print(f"Power(0.5): range {power_img.min():.2f} to {power_img.max():.2f}")
    
    # Rounding functions
    print("\n--- Rounding Functions ---")
    rounded = img.round()
    floored = img.floor()
    ceiled = img.ceil()
    truncated = img.trunc()
    
    print(f"Rounded: range {rounded.min():.2f} to {rounded.max():.2f}")
    print(f"Floored: range {floored.min():.2f} to {floored.max():.2f}")
    print(f"Ceiled: range {ceiled.min():.2f} to {ceiled.max():.2f}")
    print(f"Truncated: range {truncated.min():.2f} to {truncated.max():.2f}")

def morphological_operations_demo():
    """Demonstrate morphological operations."""
    print("\n=== Morphological Operations Demo ===")
    
    # Create binary mask data
    data = create_sample_data()
    binary_img = niimath.create_image((data > 100).astype(np.float32))
    
    print(f"Binary image: {binary_img.volume()} non-zero voxels")
    
    # Morphological operations
    dilated = binary_img.dilate(1)
    print(f"After dilation: {dilated.volume()} non-zero voxels")
    
    eroded = binary_img.erode(1)
    print(f"After erosion: {eroded.volume()} non-zero voxels")
    
    opened = binary_img.opening(1)
    print(f"After opening: {opened.volume()} non-zero voxels")
    
    closed = binary_img.closing(1)
    print(f"After closing: {closed.volume()} non-zero voxels")

def filtering_operations_demo():
    """Demonstrate filtering and smoothing operations."""
    print("\n=== Filtering Operations Demo ===")
    
    data = create_sample_data()
    img = niimath.create_image(data)
    
    print(f"Original image std: {img.std():.2f}")
    
    # Gaussian smoothing
    smoothed = img.smooth(2.0)  # 2mm FWHM
    print(f"After Gaussian smooth (2mm): std = {smoothed.std():.2f}")
    
    # Edge detection
    edges = img.sobel()
    print(f"Sobel edges: range {edges.min():.2f} to {edges.max():.2f}")
    print(f"  Non-zero edge voxels: {edges.volume()}")
    
    # Unsharp masking
    sharpened = img.unsharp(1.0, 0.5)
    print(f"After unsharp mask: std = {sharpened.std():.2f}")

def advanced_operations_demo():
    """Demonstrate advanced operations."""
    print("\n=== Advanced Operations Demo ===")
    
    data = create_sample_data()
    binary_data = (data > 50).astype(np.float32)
    
    img = niimath.create_image(data)
    binary_img = niimath.create_image(binary_data)
    
    # Connected component labeling
    labeled = binary_img.bwlabel(26)  # 26-connectivity
    unique_labels = len(np.unique(labeled.data)) - 1  # -1 for background
    print(f"Connected components (26-conn): {unique_labels} components found")
    
    # Euclidean distance transform
    edt = binary_img.edt()
    print(f"Distance transform: range {edt.min():.2f} to {edt.max():.2f}")
    
    # Otsu thresholding
    otsu_result = img.otsu(3)  # Mode 3 (medium threshold)
    print(f"Otsu threshold: {otsu_result.volume()} voxels above threshold")

def time_series_demo():
    """Demonstrate time series operations (4D data)."""
    print("\n=== Time Series Operations Demo ===")
    
    # Create 4D time series data
    nx, ny, nz, nt = 32, 32, 16, 50
    
    # Create base brain shape
    x, y, z = np.meshgrid(np.linspace(-1, 1, nx),
                          np.linspace(-1, 1, ny),
                          np.linspace(-1, 1, nz), indexing='ij')
    brain_mask = (x**2/0.8**2 + y**2/0.6**2 + z**2/0.4**2) < 1
    
    # Create time series with trend and noise
    time_data = np.zeros((nx, ny, nz, nt), dtype=np.float32)
    for t in range(nt):
        # Add linear trend
        trend = 100 + t * 0.5
        # Add some temporal variation
        signal = trend + 10 * np.sin(2 * np.pi * t / 20) + np.random.normal(0, 5, (nx, ny, nz))
        time_data[:, :, :, t] = signal * brain_mask
    
    time_img = niimath.create_image(time_data)
    print(f"Time series: shape={time_img.shape}")
    
    # Temporal statistics
    tmean = time_img.temporal_mean()
    print(f"Temporal mean: range {tmean.min():.2f} to {tmean.max():.2f}")
    
    tstd = time_img.temporal_std()
    print(f"Temporal std: range {tstd.min():.2f} to {tstd.max():.2f}")
    
    # Remove mean signal
    demeaned = time_img.demean()
    demean_mean = demeaned.temporal_mean()
    print(f"After demean, temporal mean: range {demean_mean.min():.6f} to {demean_mean.max():.6f}")
    
    # Remove linear trend
    detrended = time_img.detrend()
    print(f"After detrend: temporal std = {detrended.temporal_std().mean():.2f}")
    
    # Crop time series
    cropped = time_img.crop(10, 30)  # Take volumes 10-39
    print(f"After crop(10, 30): shape={cropped.shape}")

def file_io_demo():
    """Demonstrate file I/O operations."""
    print("\n=== File I/O Demo ===")
    
    # Create sample data
    data = create_sample_data()
    img = niimath.create_image(data)
    
    print("This demo would require actual file I/O.")
    print("Example usage:")
    print("  # Load from file")
    print("  img = niimath.load('input.nii.gz')")
    print("  ")
    print("  # Process image")
    print("  processed = img.smooth(2.0).threshold(50)")
    print("  ")
    print("  # Save result")
    print("  processed.save('output.nii.gz')")
    print("  ")
    print("  # Generate mesh")
    print("  img.to_mesh('brain_surface.stl', isolevel=100)")

def chained_operations_demo():
    """Demonstrate method chaining."""
    print("\n=== Method Chaining Demo ===")
    
    data = create_sample_data()
    img = niimath.create_image(data)
    
    print(f"Original: range {img.min():.2f} to {img.max():.2f}")
    
    # Chain multiple operations
    result = (img
              .smooth(1.0)          # Smooth with 1mm kernel
              .threshold(30)        # Threshold at 30
              .dilate(1)           # Dilate by 1 voxel
              .multiply(2.0)       # Scale by 2
              .clamp(0, 200))      # Clamp to [0, 200]
    
    print(f"After chained operations: range {result.min():.2f} to {result.max():.2f}")
    print(f"  Non-zero voxels: {result.volume()}")

def main():
    """Run all demonstrations."""
    print("niimath Python Bindings Demonstration")
    print("=" * 40)
    
    try:
        basic_operations_demo()
        mathematical_functions_demo()
        morphological_operations_demo()
        filtering_operations_demo()
        advanced_operations_demo()
        time_series_demo()
        chained_operations_demo()
        file_io_demo()
        
        print("\n" + "=" * 40)
        print("Demo completed successfully!")
        print("\nNote: This demo uses synthetic data.")
        print("In practice, you would load real NIfTI files using:")
        print("  img = niimath.load('your_file.nii.gz')")
        
    except Exception as e:
        print(f"\nDemo failed with error: {e}")
        print("\nThis is likely because the C extension is not compiled yet.")
        print("To build the extension, run:")
        print("  pip install -e .")
        print("or")
        print("  python -m pip install .")

if __name__ == "__main__":
    main()