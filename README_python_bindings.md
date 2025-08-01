# niimath Python Bindings

This document describes the Python bindings for niimath, providing a high-level, Pythonic interface to niimath's powerful NIfTI image processing capabilities.

## Installation

### From PyPI (when available)
```bash
pip install niimath
```

### From Source
```bash
git clone https://github.com/rordenlab/niimath.git
cd niimath
pip install -e .
```

### Dependencies
- Python >= 3.7
- NumPy >= 1.19.0
- Optional: nibabel >= 3.0.0 (for fallback I/O when C extension not available)

## Quick Start

```python
import niimath

# Load a NIfTI file
img = niimath.load('brain.nii.gz')

# Apply operations
processed = (img
    .smooth(2.0)        # Gaussian smooth, 2mm FWHM
    .threshold(100)     # Threshold at 100
    .dilate(1)         # Morphological dilation
    .multiply(2.0))    # Scale intensities

# Save result
processed.save('processed_brain.nii.gz')

# Generate surface mesh
img.to_mesh('brain_surface.stl', isolevel=120)
```

## Architecture

The Python bindings consist of two main components:

### 1. C Extension (`niimath_c`)
- Direct bindings to niimath's C functions
- Provides maximum performance
- Handles NIfTI I/O and core image processing
- Supports all niimath operations

### 2. Python Wrapper (`niimath.core`)
- High-level, object-oriented interface
- Method chaining support
- Type hints and documentation
- Graceful fallback when C extension unavailable

## Core Classes

### `NiimathImage`
The main class representing a NIfTI image with associated operations.

```python
# Create from numpy array
img = niimath.create_image(numpy_array)

# Load from file
img = niimath.load('input.nii.gz')

# Properties
print(img.shape)      # Image dimensions
print(img.dtype)      # Data type
print(img.min())      # Minimum value
print(img.mean())     # Mean value
print(img.volume())   # Non-zero voxel count

# Get raw numpy array
array = np.asarray(img)
```

## Operations

### Arithmetic Operations
```python
# Basic arithmetic
result = img.add(10)           # Add constant
result = img.multiply(2.5)     # Multiply by constant
result = img.subtract(img2)    # Subtract another image
result = img.divide(100)       # Divide by constant
result = img.remainder(3)      # Integer modulus
result = img.mod(2.5)         # Fractional modulus
```

### Threshold Operations
```python
# Thresholding
result = img.threshold(50)           # Set values < 50 to zero
result = img.upper_threshold(200)    # Set values > 200 to zero
result = img.clamp(10, 180)         # Clamp to range [10, 180]
```

### Mathematical Functions
```python
# Mathematical operations
result = img.exp()         # Exponential
result = img.log()         # Natural logarithm
result = img.sqrt()        # Square root
result = img.power(2.0)    # Raise to power
result = img.abs()         # Absolute value
result = img.floor()       # Floor (round down)
result = img.ceil()        # Ceiling (round up)
result = img.round()       # Round to nearest
result = img.trunc()       # Truncate decimals
```

### Filtering and Smoothing
```python
# Spatial filtering
smoothed = img.smooth(2.0)              # Gaussian smooth (2mm FWHM)
edges = img.sobel()                     # Sobel edge detection
sharpened = img.unsharp(1.0, 0.5)      # Unsharp masking

# Temporal filtering (for 4D data)
filtered = img.bandpass(0.01, 0.1, 2.0) # Bandpass filter (HR, LR, TR)
mean_img = img.temporal_mean()           # Temporal mean
std_img = img.temporal_std()             # Temporal standard deviation
demeaned = img.demean()                  # Remove mean signal
detrended = img.detrend()                # Remove linear trend
```

### Morphological Operations
```python
# Binary morphology
dilated = img.dilate(1)      # Morphological dilation
eroded = img.erode(1)        # Morphological erosion
opened = img.opening(1)      # Opening (erosion + dilation)
closed = img.closing(1)      # Closing (dilation + erosion)
```

### Advanced Operations
```python
# Connected components
labeled = img.bwlabel(26)           # 26-connected labeling
components = len(np.unique(labeled.data)) - 1

# Distance transforms
distances = img.edt()               # Euclidean distance transform

# Automatic thresholding
otsu_result = img.otsu(3)          # Otsu threshold (mode 1-5)

# Image resizing
resized = img.resize(2.0, 2.0, 1.0, method=1)  # 2x upsample X,Y

# Volume cropping (for 4D data)
cropped = img.crop(10, 50)         # Volumes 10-59
```

### Mesh Generation
```python
# Generate surface meshes
img.to_mesh('output.stl', isolevel=100)           # Specific isolevel
img.to_mesh('output.obj', isolevel='medium')      # Automatic threshold
img.to_mesh('output.ply', 
           isolevel='bright',
           reduce_fraction=0.5,                    # 50% mesh reduction
           fill_bubbles=True,                      # Fill internal voids
           post_smooth=2)                          # Smoothing iterations
```

## Method Chaining

Operations can be chained for efficient processing:

```python
result = (img
    .smooth(1.5)           # Spatial smoothing
    .threshold(75)         # Threshold
    .dilate(1)            # Morphological dilation
    .multiply(1.2)        # Scale intensities
    .clamp(0, 255))       # Clamp range
```

## File I/O

### Loading Images
```python
# Load NIfTI files
img = niimath.load('brain.nii.gz')         # Compressed
img = niimath.load('brain.nii')            # Uncompressed
img = niimath.load('4d_fmri.nii.gz')      # 4D time series

# Create from numpy array
data = np.random.random((64, 64, 32))
img = niimath.create_image(data)

# Copy existing image structure
new_img = niimath.zeros_like(existing_img)
ones_img = niimath.ones_like(existing_img)
```

### Saving Images
```python
# Save processed images
img.save('output.nii.gz')          # Compressed (default)
img.save('output.nii')             # Uncompressed

# Header information is preserved from original image
```

### Header Information
```python
# Access header information
header = img.get_header_info()
print(header['nx'], header['ny'], header['nz'])  # Dimensions
print(header['dx'], header['dy'], header['dz'])  # Voxel sizes
print(header['datatype'])                        # Data type code
```

## Performance

The Python bindings provide excellent performance by:

1. **C Extension**: Direct calls to optimized C code
2. **Minimal Copying**: Operations modify data in-place when possible
3. **Memory Efficient**: Uses numpy arrays with shared memory
4. **Parallel Processing**: Supports OpenMP parallelization

Performance comparison (approximate, system-dependent):
- Pure Python: 1x baseline
- nibabel + scipy: 2-5x faster
- niimath Python bindings: 10-50x faster
- niimath CLI: Similar to Python bindings

## Examples

### Brain Extraction Workflow
```python
import niimath

# Load T1-weighted image
t1 = niimath.load('T1.nii.gz')

# Brain extraction pipeline
brain_mask = (t1
    .smooth(1.0)                    # Light smoothing
    .otsu(3)                        # Otsu thresholding
    .opening(2)                     # Remove noise
    .closing(3)                     # Fill holes
    .bwlabel(26))                   # Connected components

# Extract brain
brain = t1.multiply(brain_mask > 0)
brain.save('brain_extracted.nii.gz')

# Generate brain surface
brain.to_mesh('brain_surface.stl', isolevel='medium')
```

### fMRI Preprocessing
```python
# Load 4D fMRI data
fmri = niimath.load('fmri_timeseries.nii.gz')

# Preprocessing pipeline
preprocessed = (fmri
    .detrend()                      # Remove linear drift
    .smooth(3.0)                    # Spatial smoothing
    .bandpass(0.01, 0.1, 2.0)      # Temporal filtering
    .demean())                      # Remove mean signal

preprocessed.save('preprocessed_fmri.nii.gz')
```

### Statistical Analysis
```python
# Load statistical map
stat_map = niimath.load('tstat.nii.gz')

# Apply multiple comparison correction and thresholding
significant = (stat_map
    .threshold(2.3)                 # t > 2.3
    .bwlabel(26)                    # Find clusters
    .multiply(stat_map))            # Preserve original values

significant.save('significant_activation.nii.gz')
```

## Error Handling

```python
try:
    img = niimath.load('nonexistent.nii.gz')
except IOError as e:
    print(f"Failed to load image: {e}")

try:
    result = img.power(-1)  # May fail for zero values
except RuntimeError as e:
    print(f"Operation failed: {e}")
```

## Fallback Behavior

When the C extension is not available, the bindings provide graceful fallback:

1. **File I/O**: Uses nibabel if available
2. **Basic Operations**: Uses numpy implementations
3. **Advanced Operations**: Raises NotImplementedError with helpful message

```python
# Check if C extension is available
import niimath
if hasattr(niimath, 'niimath_c'):
    print("C extension available - full performance")
else:
    print("Using fallback mode - limited functionality")
```

## Development

### Building from Source
```bash
# Install build dependencies
pip install numpy scikit-build-core cmake

# Build in development mode
pip install -e .

# Run tests
python examples/python_bindings_demo.py
```

### Adding New Operations

1. Add C function to `niimath_c.c`
2. Add Python wrapper to `core.py`
3. Add tests and documentation
4. Update examples

## Troubleshooting

### Common Issues

**Import Error**: `ModuleNotFoundError: No module named 'niimath_c'`
- Solution: Rebuild with `pip install -e .`
- Check: numpy and C compiler are available

**Memory Error**: For large images
- Solution: Process in chunks or use lower precision
- Check: Available system memory

**Performance Issues**: Slower than expected
- Check: C extension is compiled with OpenMP
- Solution: Set environment variable `OMP_NUM_THREADS=4`

### Getting Help

- Check examples in `examples/` directory
- Review function docstrings: `help(img.smooth)`
- Compare with CLI: `niimath --help`
- Report issues on GitHub

## License

Same as niimath: BSD 2-Clause License