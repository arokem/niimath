#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <numpy/arrayobject.h>
#include "../src/nifti2_io.h"
#include "../src/core.h"
#include "../src/core32.h"
#ifdef HAVE_64BITS
#include "../src/core64.h"
#endif

// Forward declarations
static PyObject *niimath_load_nifti(PyObject *self, PyObject *args);
static PyObject *niimath_save_nifti(PyObject *self, PyObject *args);
static PyObject *niimath_process_image(PyObject *self, PyObject *args, PyObject *kwargs);
static PyObject *niimath_get_header_info(PyObject *self, PyObject *args);
static PyObject *niimath_mesh(PyObject *self, PyObject *args, PyObject *kwargs);

// Helper function to convert nifti_image to numpy array
static PyObject *nifti_to_numpy(nifti_image *nim) {
    if (!nim || !nim->data) {
        PyErr_SetString(PyExc_ValueError, "Invalid NIfTI image");
        return NULL;
    }
    
    // Determine numpy dtype from NIfTI datatype
    int numpy_type;
    switch (nim->datatype) {
        case NIFTI_TYPE_UINT8:   numpy_type = NPY_UINT8; break;
        case NIFTI_TYPE_INT16:   numpy_type = NPY_INT16; break;
        case NIFTI_TYPE_INT32:   numpy_type = NPY_INT32; break;
        case NIFTI_TYPE_FLOAT32: numpy_type = NPY_FLOAT32; break;
        case NIFTI_TYPE_FLOAT64: numpy_type = NPY_FLOAT64; break;
        case NIFTI_TYPE_INT8:    numpy_type = NPY_INT8; break;
        case NIFTI_TYPE_UINT16:  numpy_type = NPY_UINT16; break;
        case NIFTI_TYPE_UINT32:  numpy_type = NPY_UINT32; break;
        default:
            PyErr_Format(PyExc_ValueError, "Unsupported NIfTI datatype: %d", nim->datatype);
            return NULL;
    }
    
    // Create dimensions array
    npy_intp dims[7];
    int ndim = 0;
    if (nim->nx > 1) dims[ndim++] = nim->nx;
    if (nim->ny > 1) dims[ndim++] = nim->ny;
    if (nim->nz > 1) dims[ndim++] = nim->nz;
    if (nim->nt > 1) dims[ndim++] = nim->nt;
    if (nim->nu > 1) dims[ndim++] = nim->nu;
    if (nim->nv > 1) dims[ndim++] = nim->nv;
    if (nim->nw > 1) dims[ndim++] = nim->nw;
    
    if (ndim == 0) {
        dims[0] = 1;
        ndim = 1;
    }
    
    // Create numpy array
    PyObject *array = PyArray_SimpleNew(ndim, dims, numpy_type);
    if (!array) return NULL;
    
    // Copy data
    size_t nbytes = nifti_get_volsize(nim);
    memcpy(PyArray_DATA((PyArrayObject*)array), nim->data, nbytes);
    
    return array;
}

// Helper function to convert numpy array to nifti_image
static nifti_image *numpy_to_nifti(PyObject *array, nifti_image *template_nim) {
    if (!PyArray_Check(array)) {
        PyErr_SetString(PyExc_TypeError, "Expected numpy array");
        return NULL;
    }
    
    PyArrayObject *arr = (PyArrayObject*)array;
    
    // Create new nifti_image
    nifti_image *nim = nifti_copy_nim_info(template_nim);
    if (!nim) {
        PyErr_SetString(PyExc_MemoryError, "Failed to create NIfTI image");
        return NULL;
    }
    
    // Set dimensions
    int ndim = PyArray_NDIM(arr);
    npy_intp *dims = PyArray_DIMS(arr);
    
    nim->nx = (ndim > 0) ? dims[0] : 1;
    nim->ny = (ndim > 1) ? dims[1] : 1;
    nim->nz = (ndim > 2) ? dims[2] : 1;
    nim->nt = (ndim > 3) ? dims[3] : 1;
    nim->nu = (ndim > 4) ? dims[4] : 1;
    nim->nv = (ndim > 5) ? dims[5] : 1;
    nim->nw = (ndim > 6) ? dims[6] : 1;
    
    nim->nvox = nim->nx * nim->ny * nim->nz * nim->nt * nim->nu * nim->nv * nim->nw;
    
    // Set datatype based on numpy array
    int numpy_type = PyArray_TYPE(arr);
    switch (numpy_type) {
        case NPY_UINT8:   nim->datatype = NIFTI_TYPE_UINT8; nim->nbyper = 1; break;
        case NPY_INT8:    nim->datatype = NIFTI_TYPE_INT8; nim->nbyper = 1; break;
        case NPY_INT16:   nim->datatype = NIFTI_TYPE_INT16; nim->nbyper = 2; break;
        case NPY_UINT16:  nim->datatype = NIFTI_TYPE_UINT16; nim->nbyper = 2; break;
        case NPY_INT32:   nim->datatype = NIFTI_TYPE_INT32; nim->nbyper = 4; break;
        case NPY_UINT32:  nim->datatype = NIFTI_TYPE_UINT32; nim->nbyper = 4; break;
        case NPY_FLOAT32: nim->datatype = NIFTI_TYPE_FLOAT32; nim->nbyper = 4; break;
        case NPY_FLOAT64: nim->datatype = NIFTI_TYPE_FLOAT64; nim->nbyper = 8; break;
        default:
            nifti_image_free(nim);
            PyErr_Format(PyExc_ValueError, "Unsupported numpy dtype: %d", numpy_type);
            return NULL;
    }
    
    // Allocate and copy data
    size_t nbytes = nim->nvox * nim->nbyper;
    nim->data = malloc(nbytes);
    if (!nim->data) {
        nifti_image_free(nim);
        PyErr_SetString(PyExc_MemoryError, "Failed to allocate image data");
        return NULL;
    }
    
    memcpy(nim->data, PyArray_DATA(arr), nbytes);
    
    return nim;
}

// Load NIfTI file
static PyObject *niimath_load_nifti(PyObject *self, PyObject *args) {
    const char *filename;
    
    if (!PyArg_ParseTuple(args, "s", &filename)) {
        return NULL;
    }
    
    nifti_image *nim = nifti_image_read(filename, 1);
    if (!nim) {
        PyErr_Format(PyExc_IOError, "Failed to load NIfTI file: %s", filename);
        return NULL;
    }
    
    PyObject *array = nifti_to_numpy(nim);
    
    // Create header info dictionary
    PyObject *header = PyDict_New();
    PyDict_SetItemString(header, "nx", PyLong_FromLong(nim->nx));
    PyDict_SetItemString(header, "ny", PyLong_FromLong(nim->ny));
    PyDict_SetItemString(header, "nz", PyLong_FromLong(nim->nz));
    PyDict_SetItemString(header, "nt", PyLong_FromLong(nim->nt));
    PyDict_SetItemString(header, "dx", PyFloat_FromDouble(nim->dx));
    PyDict_SetItemString(header, "dy", PyFloat_FromDouble(nim->dy));
    PyDict_SetItemString(header, "dz", PyFloat_FromDouble(nim->dz));
    PyDict_SetItemString(header, "dt", PyFloat_FromDouble(nim->dt));
    PyDict_SetItemString(header, "datatype", PyLong_FromLong(nim->datatype));
    
    // Store the nifti_image as a capsule for later use
    PyObject *capsule = PyCapsule_New(nim, "nifti_image", (PyCapsule_Destructor)nifti_image_free);
    
    PyObject *result = PyTuple_New(3);
    PyTuple_SetItem(result, 0, array);
    PyTuple_SetItem(result, 1, header);
    PyTuple_SetItem(result, 2, capsule);
    
    return result;
}

// Save NIfTI file
static PyObject *niimath_save_nifti(PyObject *self, PyObject *args) {
    const char *filename;
    PyObject *array;
    PyObject *capsule;
    
    if (!PyArg_ParseTuple(args, "sOO", &filename, &array, &capsule)) {
        return NULL;
    }
    
    if (!PyCapsule_CheckExact(capsule)) {
        PyErr_SetString(PyExc_TypeError, "Expected NIfTI capsule");
        return NULL;
    }
    
    nifti_image *template_nim = (nifti_image*)PyCapsule_GetPointer(capsule, "nifti_image");
    if (!template_nim) {
        PyErr_SetString(PyExc_ValueError, "Invalid NIfTI capsule");
        return NULL;
    }
    
    nifti_image *nim = numpy_to_nifti(array, template_nim);
    if (!nim) return NULL;
    
    // Copy important header fields from template
    nim->qform_code = template_nim->qform_code;
    nim->sform_code = template_nim->sform_code;
    nim->quatern_b = template_nim->quatern_b;
    nim->quatern_c = template_nim->quatern_c;
    nim->quatern_d = template_nim->quatern_d;
    nim->qoffset_x = template_nim->qoffset_x;
    nim->qoffset_y = template_nim->qoffset_y;
    nim->qoffset_z = template_nim->qoffset_z;
    nim->qfac = template_nim->qfac;
    nim->pixdim[1] = template_nim->pixdim[1];
    nim->pixdim[2] = template_nim->pixdim[2];
    nim->pixdim[3] = template_nim->pixdim[3];
    nim->pixdim[4] = template_nim->pixdim[4];
    
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            nim->sto_xyz.m[i][j] = template_nim->sto_xyz.m[i][j];
            nim->qto_xyz.m[i][j] = template_nim->qto_xyz.m[i][j];
        }
    }
    
    int result = nifti_set_filenames(nim, filename, 0, 1);
    if (result) {
        nifti_image_free(nim);
        PyErr_Format(PyExc_IOError, "Failed to set filename: %s", filename);
        return NULL;
    }
    
    nifti_image_write(nim);
    nifti_image_free(nim);
    
    Py_RETURN_NONE;
}

// Main image processing function
static PyObject *niimath_process_image(PyObject *self, PyObject *args, PyObject *kwargs) {
    const char *operation;
    PyObject *array;
    PyObject *capsule;
    PyObject *operands = NULL;
    int precision = 32; // default to float32
    
    static char *kwlist[] = {"array", "capsule", "operation", "operands", "precision", NULL};
    
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOs|Oi", kwlist, 
                                     &array, &capsule, &operation, &operands, &precision)) {
        return NULL;
    }
    
    if (!PyCapsule_CheckExact(capsule)) {
        PyErr_SetString(PyExc_TypeError, "Expected NIfTI capsule");
        return NULL;
    }
    
    nifti_image *template_nim = (nifti_image*)PyCapsule_GetPointer(capsule, "nifti_image");
    if (!template_nim) {
        PyErr_SetString(PyExc_ValueError, "Invalid NIfTI capsule");
        return NULL;
    }
    
    nifti_image *nim = numpy_to_nifti(array, template_nim);
    if (!nim) return NULL;
    
    // Build command line arguments for processing
    PyObject *cmd_list = PyList_New(0);
    PyList_Append(cmd_list, PyUnicode_FromString("niimath"));
    PyList_Append(cmd_list, PyUnicode_FromString("-"));  // input from memory
    PyList_Append(cmd_list, PyUnicode_FromString(operation));
    
    // Add operands if provided
    if (operands && PyList_Check(operands)) {
        Py_ssize_t n_operands = PyList_Size(operands);
        for (Py_ssize_t i = 0; i < n_operands; i++) {
            PyObject *operand = PyList_GetItem(operands, i);
            if (PyUnicode_Check(operand)) {
                PyList_Append(cmd_list, operand);
            } else if (PyFloat_Check(operand) || PyLong_Check(operand)) {
                PyObject *str_operand = PyObject_Str(operand);
                PyList_Append(cmd_list, str_operand);
                Py_DECREF(str_operand);
            }
        }
    }
    
    PyList_Append(cmd_list, PyUnicode_FromString("-"));  // output to memory
    
    // Convert Python list to char* array
    Py_ssize_t argc = PyList_Size(cmd_list);
    char **argv = malloc(argc * sizeof(char*));
    for (Py_ssize_t i = 0; i < argc; i++) {
        PyObject *item = PyList_GetItem(cmd_list, i);
        argv[i] = strdup(PyUnicode_AsUTF8(item));
    }
    
    // Set up temporary storage for the processed image
    nifti_image *result_nim = NULL;
    
    // Call the appropriate main function based on precision
    int result;
    if (precision == 64) {
        #ifdef HAVE_64BITS
        result = main64((int)argc, argv);
        #else
        PyErr_SetString(PyExc_ValueError, "64-bit precision not compiled");
        goto cleanup;
        #endif
    } else {
        result = main32((int)argc, argv);
    }
    
    if (result != 0) {
        PyErr_Format(PyExc_RuntimeError, "niimath operation failed with code %d", result);
        goto cleanup;
    }
    
    // For now, return the original array (this would need modification to capture actual output)
    PyObject *output_array = nifti_to_numpy(nim);
    
cleanup:
    // Cleanup
    for (Py_ssize_t i = 0; i < argc; i++) {
        free(argv[i]);
    }
    free(argv);
    Py_DECREF(cmd_list);
    nifti_image_free(nim);
    
    return output_array;
}

// Get header information
static PyObject *niimath_get_header_info(PyObject *self, PyObject *args) {
    PyObject *capsule;
    
    if (!PyArg_ParseTuple(args, "O", &capsule)) {
        return NULL;
    }
    
    if (!PyCapsule_CheckExact(capsule)) {
        PyErr_SetString(PyExc_TypeError, "Expected NIfTI capsule");
        return NULL;
    }
    
    nifti_image *nim = (nifti_image*)PyCapsule_GetPointer(capsule, "nifti_image");
    if (!nim) {
        PyErr_SetString(PyExc_ValueError, "Invalid NIfTI capsule");
        return NULL;
    }
    
    PyObject *info = PyDict_New();
    
    // Basic dimensions
    PyDict_SetItemString(info, "nx", PyLong_FromLong(nim->nx));
    PyDict_SetItemString(info, "ny", PyLong_FromLong(nim->ny));
    PyDict_SetItemString(info, "nz", PyLong_FromLong(nim->nz));
    PyDict_SetItemString(info, "nt", PyLong_FromLong(nim->nt));
    PyDict_SetItemString(info, "nu", PyLong_FromLong(nim->nu));
    PyDict_SetItemString(info, "nv", PyLong_FromLong(nim->nv));
    PyDict_SetItemString(info, "nw", PyLong_FromLong(nim->nw));
    
    // Voxel sizes
    PyDict_SetItemString(info, "dx", PyFloat_FromDouble(nim->dx));
    PyDict_SetItemString(info, "dy", PyFloat_FromDouble(nim->dy));
    PyDict_SetItemString(info, "dz", PyFloat_FromDouble(nim->dz));
    PyDict_SetItemString(info, "dt", PyFloat_FromDouble(nim->dt));
    
    // Data properties
    PyDict_SetItemString(info, "datatype", PyLong_FromLong(nim->datatype));
    PyDict_SetItemString(info, "nbyper", PyLong_FromLong(nim->nbyper));
    PyDict_SetItemString(info, "nvox", PyLong_FromLongLong(nim->nvox));
    
    // Transform codes
    PyDict_SetItemString(info, "qform_code", PyLong_FromLong(nim->qform_code));
    PyDict_SetItemString(info, "sform_code", PyLong_FromLong(nim->sform_code));
    
    return info;
}

// Mesh generation function
static PyObject *niimath_mesh(PyObject *self, PyObject *args, PyObject *kwargs) {
    PyObject *array;
    PyObject *capsule;
    const char *filename;
    float isolevel = -1.0;  // Use automatic detection by default
    float reduce_fraction = 1.0;
    int pre_smooth = 0;
    int only_largest = 0;
    int fill_bubbles = 0;
    int post_smooth = 0;
    int verbose = 0;
    int quality = 0;
    
    static char *kwlist[] = {"array", "capsule", "filename", "isolevel", "reduce_fraction", 
                            "pre_smooth", "only_largest", "fill_bubbles", "post_smooth", 
                            "verbose", "quality", NULL};
    
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOs|fiiiiiiii", kwlist,
                                     &array, &capsule, &filename, &isolevel, &reduce_fraction,
                                     &pre_smooth, &only_largest, &fill_bubbles, &post_smooth,
                                     &verbose, &quality)) {
        return NULL;
    }
    
    if (!PyCapsule_CheckExact(capsule)) {
        PyErr_SetString(PyExc_TypeError, "Expected NIfTI capsule");
        return NULL;
    }
    
    nifti_image *template_nim = (nifti_image*)PyCapsule_GetPointer(capsule, "nifti_image");
    if (!template_nim) {
        PyErr_SetString(PyExc_ValueError, "Invalid NIfTI capsule");
        return NULL;
    }
    
    nifti_image *nim = numpy_to_nifti(array, template_nim);
    if (!nim) return NULL;
    
    #ifdef NII2MESH
    // Convert image data to float for mesh processing
    float *float_data = malloc(nim->nvox * sizeof(float));
    if (!float_data) {
        nifti_image_free(nim);
        PyErr_SetString(PyExc_MemoryError, "Failed to allocate float data");
        return NULL;
    }
    
    // Convert data to float based on datatype
    for (size_t i = 0; i < nim->nvox; i++) {
        switch (nim->datatype) {
            case NIFTI_TYPE_UINT8:
                float_data[i] = ((uint8_t*)nim->data)[i];
                break;
            case NIFTI_TYPE_INT16:
                float_data[i] = ((int16_t*)nim->data)[i];
                break;
            case NIFTI_TYPE_FLOAT32:
                float_data[i] = ((float*)nim->data)[i];
                break;
            case NIFTI_TYPE_FLOAT64:
                float_data[i] = ((double*)nim->data)[i];
                break;
            default:
                free(float_data);
                nifti_image_free(nim);
                PyErr_SetString(PyExc_ValueError, "Unsupported datatype for mesh generation");
                return NULL;
        }
    }
    
    // Call mesh generation function
    int result = nii2mesh(float_data, nim, 0, isolevel, reduce_fraction, pre_smooth,
                         only_largest, fill_bubbles, post_smooth, verbose, 
                         (char*)filename, quality);
    
    free(float_data);
    nifti_image_free(nim);
    
    if (result != 0) {
        PyErr_Format(PyExc_RuntimeError, "Mesh generation failed with code %d", result);
        return NULL;
    }
    #else
    nifti_image_free(nim);
    PyErr_SetString(PyExc_RuntimeError, "Mesh generation not compiled in this build");
    return NULL;
    #endif
    
    Py_RETURN_NONE;
}

// Method definitions
static PyMethodDef niimath_methods[] = {
    {"load_nifti", niimath_load_nifti, METH_VARARGS, 
     "Load a NIfTI file and return (array, header, capsule)"},
    {"save_nifti", niimath_save_nifti, METH_VARARGS, 
     "Save a numpy array as NIfTI file using header info from capsule"},
    {"process_image", (PyCFunction)niimath_process_image, METH_VARARGS | METH_KEYWORDS,
     "Process image with niimath operations"},
    {"get_header_info", niimath_get_header_info, METH_VARARGS,
     "Get detailed header information from NIfTI capsule"},
    {"mesh", (PyCFunction)niimath_mesh, METH_VARARGS | METH_KEYWORDS,
     "Generate mesh from image volume"},
    {NULL, NULL, 0, NULL}
};

// Module definition
static struct PyModuleDef niimath_module = {
    PyModuleDef_HEAD_INIT,
    "niimath_c",
    "Python bindings for niimath C library",
    -1,
    niimath_methods
};

// Module initialization
PyMODINIT_FUNC PyInit_niimath_c(void) {
    import_array();  // Initialize numpy
    
    PyObject *module = PyModule_Create(&niimath_module);
    if (!module) return NULL;
    
    // Add version information
    PyModule_AddStringConstant(module, "__version__", "1.0.0");
    
    return module;
}