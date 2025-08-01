"""High-level Python interface to niimath operations."""

import numpy as np
from typing import Union, List, Optional, Tuple, Dict, Any
from pathlib import Path
import warnings

try:
    from . import niimath_c
    HAS_C_EXTENSION = True
except ImportError:
    HAS_C_EXTENSION = False
    warnings.warn("C extension not available, falling back to subprocess interface")

from . import main as subprocess_main


class NiimathImage:
    """A NIfTI image object with niimath operations."""
    
    def __init__(self, data: np.ndarray, header: Optional[Dict] = None, 
                 capsule: Optional[Any] = None, filename: Optional[str] = None):
        """Initialize NiimathImage.
        
        Args:
            data: Numpy array containing image data
            header: Dictionary with header information
            capsule: Internal NIfTI capsule (for C extension)
            filename: Source filename (optional)
        """
        self.data = np.asarray(data)
        self.header = header or {}
        self._capsule = capsule
        self.filename = filename
        
    @classmethod
    def load(cls, filename: Union[str, Path]) -> 'NiimathImage':
        """Load a NIfTI file.
        
        Args:
            filename: Path to NIfTI file
            
        Returns:
            NiimathImage object
        """
        filename = str(filename)
        
        if HAS_C_EXTENSION:
            data, header, capsule = niimath_c.load_nifti(filename)
            return cls(data, header, capsule, filename)
        else:
            # Fallback: Use nibabel if available, otherwise raise error
            try:
                import nibabel as nib
                img = nib.load(filename)
                data = img.get_fdata()
                header = {
                    'nx': img.shape[0] if len(img.shape) > 0 else 1,
                    'ny': img.shape[1] if len(img.shape) > 1 else 1,
                    'nz': img.shape[2] if len(img.shape) > 2 else 1,
                    'nt': img.shape[3] if len(img.shape) > 3 else 1,
                    'affine': img.affine.tolist(),
                    'pixdim': img.header['pixdim'].tolist()
                }
                return cls(data, header, None, filename)
            except ImportError:
                raise ImportError("Neither C extension nor nibabel available for loading NIfTI files")
    
    def save(self, filename: Union[str, Path]) -> None:
        """Save image to NIfTI file.
        
        Args:
            filename: Output filename
        """
        filename = str(filename)
        
        if HAS_C_EXTENSION and self._capsule is not None:
            niimath_c.save_nifti(filename, self.data, self._capsule)
        else:
            # Fallback to nibabel
            try:
                import nibabel as nib
                affine = np.array(self.header.get('affine', np.eye(4)))
                img = nib.Nifti1Image(self.data, affine)
                nib.save(img, filename)
            except ImportError:
                raise ImportError("Neither C extension nor nibabel available for saving NIfTI files")
    
    def copy(self) -> 'NiimathImage':
        """Create a copy of this image."""
        return NiimathImage(self.data.copy(), self.header.copy(), self._capsule, self.filename)
    
    def get_header_info(self) -> Dict:
        """Get detailed header information."""
        if HAS_C_EXTENSION and self._capsule is not None:
            return niimath_c.get_header_info(self._capsule)
        else:
            return self.header.copy()
    
    # Arithmetic operations
    def add(self, value: Union[float, 'NiimathImage']) -> 'NiimathImage':
        """Add a value or another image."""
        return self._binary_operation('add', value)
    
    def subtract(self, value: Union[float, 'NiimathImage']) -> 'NiimathImage':
        """Subtract a value or another image."""
        return self._binary_operation('sub', value)
    
    def multiply(self, value: Union[float, 'NiimathImage']) -> 'NiimathImage':
        """Multiply by a value or another image."""
        return self._binary_operation('mul', value)
    
    def divide(self, value: Union[float, 'NiimathImage']) -> 'NiimathImage':
        """Divide by a value or another image."""
        return self._binary_operation('div', value)
    
    def remainder(self, value: Union[float, 'NiimathImage']) -> 'NiimathImage':
        """Integer modulus remainder."""
        return self._binary_operation('rem', value)
    
    def mod(self, value: Union[float, 'NiimathImage']) -> 'NiimathImage':
        """Modulus fractional remainder."""
        return self._binary_operation('mod', value)
    
    # Threshold operations
    def threshold(self, value: float) -> 'NiimathImage':
        """Threshold image (set values < threshold to zero)."""
        return self._unary_operation('thr', [value])
    
    def upper_threshold(self, value: float) -> 'NiimathImage':
        """Upper threshold (set values > threshold to zero)."""
        return self._unary_operation('uthr', [value])
    
    def clamp(self, min_val: float, max_val: float) -> 'NiimathImage':
        """Clamp values to range [min_val, max_val]."""
        return self._unary_operation('clamp', [min_val, max_val])
    
    # Mathematical functions
    def exp(self) -> 'NiimathImage':
        """Exponential of image."""
        return self._unary_operation('exp')
    
    def log(self) -> 'NiimathImage':
        """Natural logarithm of image."""
        return self._unary_operation('log')
    
    def sqrt(self) -> 'NiimathImage':
        """Square root of image."""
        return self._unary_operation('sqrt')
    
    def power(self, exponent: float) -> 'NiimathImage':
        """Raise image to power."""
        return self._unary_operation('power', [exponent])
    
    def abs(self) -> 'NiimathImage':
        """Absolute value of image."""
        return self._unary_operation('abs')
    
    def floor(self) -> 'NiimathImage':
        """Floor (round down) values."""
        return self._unary_operation('floor')
    
    def ceil(self) -> 'NiimathImage':
        """Ceiling (round up) values."""
        return self._unary_operation('ceil')
    
    def round(self) -> 'NiimathImage':
        """Round values to nearest integer."""
        return self._unary_operation('round')
    
    def trunc(self) -> 'NiimathImage':
        """Truncate decimal part."""
        return self._unary_operation('trunc')
    
    # Smoothing and filtering
    def smooth(self, sigma: float) -> 'NiimathImage':
        """Gaussian smoothing with given sigma (in mm)."""
        return self._unary_operation('s', [sigma])
    
    def bandpass(self, highpass: float, lowpass: float, tr: float) -> 'NiimathImage':
        """Butterworth bandpass filter.
        
        Args:
            highpass: High-pass frequency in Hz
            lowpass: Low-pass frequency in Hz  
            tr: Repetition time in seconds
        """
        return self._unary_operation('bandpass', [highpass, lowpass, tr])
    
    def temporal_mean(self) -> 'NiimathImage':
        """Temporal mean across volumes."""
        return self._unary_operation('Tmean')
    
    def temporal_std(self) -> 'NiimathImage':
        """Temporal standard deviation."""
        return self._unary_operation('Tstd')
    
    def demean(self) -> 'NiimathImage':
        """Remove mean signal across volumes."""
        return self._unary_operation('demean')
    
    def detrend(self) -> 'NiimathImage':
        """Remove linear trend and mean."""
        return self._unary_operation('detrend')
    
    # Morphological operations
    def dilate(self, kernel_size: int = 1) -> 'NiimathImage':
        """Morphological dilation."""
        return self._unary_operation('dilM', [kernel_size])
    
    def erode(self, kernel_size: int = 1) -> 'NiimathImage':
        """Morphological erosion."""
        return self._unary_operation('ero', [kernel_size])
    
    def opening(self, kernel_size: int = 1) -> 'NiimathImage':
        """Morphological opening (erosion followed by dilation)."""
        return self.erode(kernel_size).dilate(kernel_size)
    
    def closing(self, kernel_size: int = 1) -> 'NiimathImage':
        """Morphological closing (dilation followed by erosion)."""
        return self.dilate(kernel_size).erode(kernel_size)
    
    # Advanced operations
    def bwlabel(self, connectivity: int = 26) -> 'NiimathImage':
        """Connected component labeling.
        
        Args:
            connectivity: Neighbor connectivity (6, 18, or 26)
        """
        return self._unary_operation('bwlabel', [connectivity])
    
    def edt(self) -> 'NiimathImage':
        """Euclidean distance transform."""
        return self._unary_operation('edt')
    
    def sobel(self) -> 'NiimathImage':
        """Sobel edge detection."""
        return self._unary_operation('sobel')
    
    def unsharp(self, sigma: float, amount: float = 1.0) -> 'NiimathImage':
        """Unsharp mask edge enhancement.
        
        Args:
            sigma: Gaussian sigma in mm
            amount: Enhancement amount
        """
        return self._unary_operation('unsharp', [sigma, amount])
    
    def otsu(self, mode: int = 3) -> 'NiimathImage':
        """Otsu thresholding.
        
        Args:
            mode: Threshold mode (1-5, higher = more bright voxels)
        """
        return self._unary_operation('otsu', [mode])
    
    def resize(self, scale_x: float, scale_y: float, scale_z: float, 
               method: int = 1) -> 'NiimathImage':
        """Resize image.
        
        Args:
            scale_x, scale_y, scale_z: Scaling factors
            method: Interpolation method (0=nearest, 1=linear, 2=spline, 3=Lanczos, 4=Mitchell)
        """
        return self._unary_operation('resize', [scale_x, scale_y, scale_z, method])
    
    def crop(self, tmin: int, tsize: int) -> 'NiimathImage':
        """Crop volumes.
        
        Args:
            tmin: Starting volume (0-based)
            tsize: Number of volumes (-1 for all remaining)
        """
        return self._unary_operation('crop', [tmin, tsize])
    
    # Mesh generation
    def to_mesh(self, filename: Union[str, Path], isolevel: Optional[float] = None,
                reduce_fraction: float = 1.0, pre_smooth: int = 0,
                only_largest: bool = False, fill_bubbles: bool = False,
                post_smooth: int = 0, verbose: bool = False, quality: int = 0) -> None:
        """Generate mesh from image.
        
        Args:
            filename: Output mesh filename
            isolevel: Isosurface level (None for automatic)
            reduce_fraction: Mesh reduction factor (0-1)
            pre_smooth: Pre-smoothing iterations
            only_largest: Keep only largest connected component
            fill_bubbles: Fill internal bubbles
            post_smooth: Post-smoothing iterations
            verbose: Verbose output
            quality: Mesh quality setting
        """
        filename = str(filename)
        
        if HAS_C_EXTENSION and self._capsule is not None:
            isolevel = isolevel if isolevel is not None else -1.0
            niimath_c.mesh(self.data, self._capsule, filename, isolevel,
                          reduce_fraction, pre_smooth, int(only_largest),
                          int(fill_bubbles), post_smooth, int(verbose), quality)
        else:
            # Fallback to subprocess
            raise NotImplementedError("Mesh generation requires C extension")
    
    # Helper methods
    def _unary_operation(self, operation: str, operands: Optional[List] = None) -> 'NiimathImage':
        """Apply unary operation."""
        if HAS_C_EXTENSION and self._capsule is not None:
            result_data = niimath_c.process_image(self.data, self._capsule, 
                                                operation, operands or [])
            return NiimathImage(result_data, self.header.copy(), self._capsule)
        else:
            # Fallback to subprocess implementation
            return self._subprocess_operation(operation, operands or [])
    
    def _binary_operation(self, operation: str, value: Union[float, 'NiimathImage']) -> 'NiimathImage':
        """Apply binary operation."""
        if isinstance(value, (int, float)):
            operands = [str(value)]
        elif isinstance(value, NiimathImage):
            # This would require more complex handling for image operations
            raise NotImplementedError("Image-to-image operations not yet implemented")
        else:
            raise TypeError(f"Unsupported operand type: {type(value)}")
        
        return self._unary_operation(operation, operands)
    
    def _subprocess_operation(self, operation: str, operands: List) -> 'NiimathImage':
        """Fallback operation using subprocess interface."""
        # This would need to save/load temporary files
        raise NotImplementedError("Subprocess fallback not implemented yet")
    
    # Statistical operations
    def min(self) -> float:
        """Get minimum value."""
        return float(np.min(self.data))
    
    def max(self) -> float:
        """Get maximum value."""
        return float(np.max(self.data))
    
    def mean(self) -> float:
        """Get mean value."""
        return float(np.mean(self.data))
    
    def std(self) -> float:
        """Get standard deviation."""
        return float(np.std(self.data))
    
    def volume(self) -> int:
        """Get number of non-zero voxels."""
        return int(np.count_nonzero(self.data))
    
    # Properties
    @property
    def shape(self) -> Tuple[int, ...]:
        """Image shape."""
        return self.data.shape
    
    @property
    def dtype(self) -> np.dtype:
        """Data type."""
        return self.data.dtype
    
    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        return self.data.ndim
    
    @property
    def size(self) -> int:
        """Total number of elements."""
        return self.data.size
    
    def __repr__(self) -> str:
        return f"NiimathImage(shape={self.shape}, dtype={self.dtype})"
    
    def __array__(self) -> np.ndarray:
        """Support numpy array interface."""
        return self.data


# Convenience functions
def load(filename: Union[str, Path]) -> NiimathImage:
    """Load a NIfTI file.
    
    Args:
        filename: Path to NIfTI file
        
    Returns:
        NiimathImage object
    """
    return NiimathImage.load(filename)


def zeros_like(image: NiimathImage) -> NiimathImage:
    """Create zero image with same dimensions and header."""
    data = np.zeros_like(image.data)
    return NiimathImage(data, image.header.copy(), image._capsule)


def ones_like(image: NiimathImage) -> NiimathImage:
    """Create image of ones with same dimensions and header."""
    data = np.ones_like(image.data)
    return NiimathImage(data, image.header.copy(), image._capsule)


def create_image(data: np.ndarray, template: Optional[NiimathImage] = None) -> NiimathImage:
    """Create image from numpy array with optional template header.
    
    Args:
        data: Numpy array
        template: Template image for header information
        
    Returns:
        NiimathImage object
    """
    if template is not None:
        return NiimathImage(data, template.header.copy(), template._capsule)
    else:
        return NiimathImage(data)