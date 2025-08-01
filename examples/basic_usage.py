#!/usr/bin/env python3
"""
Basic usage examples for niimath Python bindings.

This script shows simple, practical examples of using niimath with Python.
"""

import numpy as np
import niimath

def example_1_load_and_process():
    """Example 1: Load a NIfTI file and apply basic operations."""
    print("Example 1: Load and Process")
    print("-" * 30)
    
    # Note: Replace with actual file path
    # img = niimath.load('brain.nii.gz')
    
    # For demonstration, create synthetic data
    data = np.random.normal(100, 20, (64, 64, 32)).astype(np.float32)
    data[data < 50] = 0  # Create background
    img = niimath.create_image(data)
    
    print(f"Loaded image: {img.shape}")
    print(f"Data range: {img.min():.1f} to {img.max():.1f}")
    
    # Apply threshold
    thresholded = img.threshold(75)
    print(f"After threshold(75): {thresholded.volume()} non-zero voxels")
    
    # Smooth the image
    smoothed = thresholded.smooth(2.0)  # 2mm FWHM
    print(f"After smoothing: std = {smoothed.std():.2f}")
    
    # Save result (uncomment to actually save)
    # smoothed.save('processed_brain.nii.gz')
    print("(Result would be saved to 'processed_brain.nii.gz')")

def example_2_statistical_analysis():
    """Example 2: Statistical analysis of brain data."""
    print("\nExample 2: Statistical Analysis")
    print("-" * 30)
    
    # Create sample activation data
    nx, ny, nz = 64, 64, 32
    baseline = np.random.normal(100, 15, (nx, ny, nz))
    
    # Add some "activation" in specific regions
    activation = np.zeros_like(baseline)
    activation[20:30, 25:35, 10:15] = 30  # Region 1
    activation[40:45, 15:25, 18:22] = 25  # Region 2
    
    brain_data = baseline + activation
    brain_data[brain_data < 70] = 0  # Background
    
    img = niimath.create_image(brain_data.astype(np.float32))
    
    print(f"Brain image statistics:")
    print(f"  Mean: {img.mean():.2f}")
    print(f"  Std:  {img.std():.2f}")
    print(f"  Range: {img.min():.1f} to {img.max():.1f}")
    
    # Find activation above threshold
    activation_mask = img.threshold(120)
    print(f"  Activation voxels (>120): {activation_mask.volume()}")
    
    # Apply statistical threshold using Otsu's method
    otsu_thresh = img.otsu(4)  # Mode 4 = bright threshold
    print(f"  Otsu threshold voxels: {otsu_thresh.volume()}")

def example_3_morphological_processing():
    """Example 3: Morphological processing for brain extraction."""
    print("\nExample 3: Morphological Processing")
    print("-" * 30)
    
    # Create brain-like shape with noise
    x, y, z = np.meshgrid(np.linspace(-1, 1, 64),
                          np.linspace(-1, 1, 64),
                          np.linspace(-1, 1, 32), indexing='ij')
    
    # Brain shape (ellipsoid)
    brain_shape = (x**2/0.8**2 + y**2/0.6**2 + z**2/0.4**2) < 1
    
    # Add noise and small holes
    noisy_brain = brain_shape.copy()
    noise = np.random.random(brain_shape.shape) < 0.05
    noisy_brain[noise] = ~noisy_brain[noise]  # Flip some voxels
    
    img = niimath.create_image(noisy_brain.astype(np.float32))
    print(f"Noisy brain mask: {img.volume()} voxels")
    
    # Clean up using morphological operations
    # 1. Opening to remove small noise
    opened = img.opening(1)
    print(f"After opening: {opened.volume()} voxels")
    
    # 2. Closing to fill small holes
    cleaned = opened.closing(2)
    print(f"After closing: {cleaned.volume()} voxels")
    
    # 3. Keep only largest connected component
    labeled = cleaned.bwlabel(26)
    # In practice, you'd identify and keep the largest component
    # For demo, just report number of components
    n_components = len(np.unique(labeled.data)) - 1
    print(f"Number of connected components: {n_components}")

def example_4_time_series_preprocessing():
    """Example 4: fMRI time series preprocessing."""
    print("\nExample 4: Time Series Preprocessing")
    print("-" * 30)
    
    # Create synthetic fMRI time series
    nx, ny, nz, nt = 32, 32, 16, 100
    
    # Create brain mask
    x, y, z = np.meshgrid(np.linspace(-1, 1, nx),
                          np.linspace(-1, 1, ny),
                          np.linspace(-1, 1, nz), indexing='ij')
    mask = (x**2 + y**2 + z**2) < 0.8
    
    # Create time series with drift and noise
    time_series = np.zeros((nx, ny, nz, nt))
    for t in range(nt):
        # Linear drift
        drift = 100 + t * 0.2
        # Physiological noise
        physio = 5 * np.sin(2 * np.pi * t / 10)  # "heartbeat"
        # Random noise
        noise = np.random.normal(0, 3, (nx, ny, nz))
        
        time_series[:, :, :, t] = (drift + physio + noise) * mask
    
    img = niimath.create_image(time_series.astype(np.float32))
    print(f"fMRI time series: {img.shape}")
    
    # Preprocessing steps
    # 1. Remove linear trend
    detrended = img.detrend()
    print("Applied linear detrending")
    
    # 2. Temporal mean removal
    demeaned = detrended.demean()
    print("Removed temporal mean")
    
    # 3. Spatial smoothing
    smoothed = demeaned.smooth(3.0)  # 3mm FWHM
    print("Applied spatial smoothing (3mm)")
    
    # 4. Temporal filtering (if available)
    # filtered = smoothed.bandpass(0.01, 0.1, 2.0)  # TR=2s
    # print("Applied bandpass filter (0.01-0.1 Hz)")
    
    # Check the preprocessing effect
    original_std = img.temporal_std().mean()
    processed_std = smoothed.temporal_std().mean()
    print(f"Temporal variability - Original: {original_std:.2f}, Processed: {processed_std:.2f}")

def example_5_brain_surface_extraction():
    """Example 5: Extract brain surface mesh."""
    print("\nExample 5: Brain Surface Extraction")
    print("-" * 30)
    
    # Create brain-like 3D volume
    nx, ny, nz = 64, 64, 32
    x, y, z = np.meshgrid(np.linspace(-2, 2, nx),
                          np.linspace(-2, 2, ny),
                          np.linspace(-1, 1, nz), indexing='ij')
    
    # Create brain-like intensity with sulci/gyri
    brain_intensity = 200 * np.exp(-(x**2 + y**2 + 2*z**2))
    
    # Add some surface variation
    brain_intensity += 30 * np.sin(3*x) * np.sin(3*y) * np.sin(2*z)
    brain_intensity = np.maximum(brain_intensity, 0)
    
    img = niimath.create_image(brain_intensity.astype(np.float32))
    print(f"Brain volume: range {img.min():.1f} to {img.max():.1f}")
    
    # Extract surface at different intensity levels
    print("Surface extraction options:")
    print("  img.to_mesh('brain_surface.stl', isolevel=100)")
    print("  img.to_mesh('brain_surface.obj', isolevel='medium')")
    print("  img.to_mesh('brain_surface.ply', isolevel='bright', reduce_fraction=0.5)")
    
    # In practice, you would call:
    # img.to_mesh('brain_surface.stl', isolevel=100)
    print("(Mesh files would be saved)")

def example_6_method_chaining():
    """Example 6: Efficient method chaining."""
    print("\nExample 6: Method Chaining")
    print("-" * 30)
    
    # Create noisy data
    data = np.random.normal(100, 25, (48, 48, 24)).astype(np.float32)
    # Add some structure
    data[20:28, 20:28, 10:14] = 150
    data[data < 50] = 0
    
    img = niimath.create_image(data)
    print(f"Original: {img.volume()} non-zero voxels, std={img.std():.2f}")
    
    # Process with method chaining
    result = (img
              .smooth(1.5)           # Smooth first
              .threshold(60)         # Remove low values
              .dilate(1)            # Fill small gaps
              .erode(1)             # Restore size
              .multiply(1.2)        # Increase intensity
              .clamp(0, 200))       # Cap maximum values
    
    print(f"Processed: {result.volume()} non-zero voxels, std={result.std():.2f}")
    print("Operations applied: smooth → threshold → dilate → erode → multiply → clamp")

def main():
    """Run all examples."""
    print("niimath Python Bindings - Basic Usage Examples")
    print("=" * 50)
    
    try:
        example_1_load_and_process()
        example_2_statistical_analysis()
        example_3_morphological_processing()
        example_4_time_series_preprocessing()
        example_5_brain_surface_extraction()
        example_6_method_chaining()
        
        print("\n" + "=" * 50)
        print("All examples completed successfully!")
        print("\nTo use with real data:")
        print("1. Install: pip install niimath")
        print("2. Load file: img = niimath.load('your_file.nii.gz')")
        print("3. Process: result = img.smooth(2.0).threshold(100)")
        print("4. Save: result.save('output.nii.gz')")
        
    except Exception as e:
        print(f"\nExamples failed with error: {e}")
        print("The C extension may not be compiled yet.")
        print("Run 'pip install -e .' to build the extension.")

if __name__ == "__main__":
    main()