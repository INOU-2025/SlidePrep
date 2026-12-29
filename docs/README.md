# SlidePrep Documentation

Welcome to the SlidePrep documentation. This folder contains essential guides for using and understanding the SlidePrep microscopy image processing pipeline.

## 📚 Documentation Index

### Core Guides
- **[`SYSTEM_OVERVIEW.md`](SYSTEM_OVERVIEW.md)** - System architecture and development guide
- **[`CONFIGURATION_GUIDE.md`](CONFIGURATION_GUIDE.md)** - Complete configuration reference
- **[`TILE_PREPARATION.md`](TILE_PREPARATION.md)** - Tile naming, grid layout, pixel size, and pre-flight checklist
- **[`BINARIZATION_METHODS_GUIDE.md`](BINARIZATION_METHODS_GUIDE.md)** - Binarization methods and optimization
- **[`DEBUG_SYSTEM_GUIDE.md`](DEBUG_SYSTEM_GUIDE.md)** - Debug visualization system
- **[`LOGGING_CONFIGURATION.md`](LOGGING_CONFIGURATION.md)** - Logging setup and configuration
- **[`BENCHMARKING_GUIDE.md`](BENCHMARKING_GUIDE.md)** - Pipeline benchmarking for SoftwareX paper timing claims
- **[`API_REFERENCE.md`](API_REFERENCE.md)** - Web API endpoints, form fields, and pipeline stages

### Developer Guides
- **[`STEP_EXTENSION_GUIDE.md`](STEP_EXTENSION_GUIDE.md)** - End-to-end walkthrough for adding a new pipeline step
- **[`TROUBLESHOOTING.md`](TROUBLESHOOTING.md)** - Common errors and fixes (installation, CLI, stitching, web mode)

## 🚀 Quick Start

### For Production Use
The system uses the **Combined Differential** method by default - just use `BinarizationConfig()`:

```python
from src.steps import BinarizationStep
from src.config import BinarizationConfig

config = BinarizationConfig()  # Uses combined_differential by default
step = BinarizationStep(config)
result = step.run(image_array)
binary_image = result.to_array()
```

### Image Conversion
Convert images to a specific format (output is always normalised to grayscale):

```python
from src.steps import ImgConversionStep
from src.config import ImgConversionConfig

cfg = ImgConversionConfig(format="jpeg")
step = ImgConversionStep(cfg)
result = step.run(image_array)
converted = result.to_array()
metadata = result.metadata
```

### For Research and Experimentation
Use the binarization utilities for access to all 7 methods:

```python
from src.utils.binarization import BinarizationMethods, ThresholdMethod

methods = BinarizationMethods()
binary = methods.apply_method(ThresholdMethod.MULTI_OTSU, image)
```

### Batch Evaluation
Compare methods across a folder of images:

```bash
python src/utils/binarization/evaluate_binarization_methods.py path/to/config.json
# or a subset: --methods otsu,adaptive,combined_differential
```

Compare grid detection (template matching vs. standard and probabilistic Hough) — see [GRID_DETECTION_EVALUATION.md](GRID_DETECTION_EVALUATION.md):

```bash
python src/utils/detection/evaluate_detection_methods.py path/to/config.json
# figures of the template matcher's 3 search stages, per tile:
python src/utils/detection/visualize_detection_strategies.py path/to/config.json
# inpainting mask after grid refinement, per tile:
python src/utils/detection/render_inpaint_masks.py path/to/config.json
```

## 📖 What Each Document Covers

### BINARIZATION_METHODS_GUIDE.md
- **All 7 binarization methods** with working code examples
- **Parameter explanations** and best practices
- **Method selection guidelines** 

### SYSTEM_OVERVIEW.md
- **Complete architecture overview** with typed components
- **Pipeline design patterns** and step interfaces
- **Production vs research usage** with clear API examples

### CONFIGURATION_GUIDE.md
- **Full configuration reference** with type validation
- **JSON schema documentation** and validation rules
- **Environment-specific settings** for different deployments

### DEBUG_SYSTEM_GUIDE.md
- **Visualization system** for development and debugging
- **Debug output management** and analysis tools

## 📝 Code Quality Standards

### Type Hints (PEP 484)
All functions include comprehensive type annotations for better IDE support and static analysis:

```python
def run(self, data: Any) -> StepResult:
    """Convert grayscale image to binary using configured method."""
```

### Documentation (PEP 257)
Professional docstrings explain behavior and purpose rather than implementation:

```python
class BinarizationStep(PipelineStep):
    """Pipeline step for converting grayscale images to binary using thresholding methods.
    
    Applies configurable binarization algorithms to separate foreground from background,
    with automatic grayscale conversion for color inputs.
    """
```

### API Design
- **Direct array processing**: Functions return results directly, not through context objects
- **Clear type contracts**: Every function signature includes input/output types
- **Comprehensive validation**: Configuration classes validate parameters automatically
- **Behavioral documentation**: Docstrings explain what functions do and why, not how 
- **Troubleshooting** common issues
- **Integration examples** for production and research

### SYSTEM_OVERVIEW.md  
- **Pipeline architecture** and component overview
- **Configuration system** and how components interact
- **Development guidelines** for extending the system

### CONFIGURATION_GUIDE.md
- **Complete configuration reference** with all settings explained
- **Validation and error handling** guide
- **Best practices** for production and development
- **Troubleshooting** common configuration issues
### DEBUG_SYSTEM_GUIDE.md
- **Debug visualization** system for development and grid detection
- **Integration with new result/metadata structure** (no legacy objects)
- **Drawer configuration** and usage, with all parameters sourced from JSON config
- **Creating custom debug outputs** for new pipeline steps

### LOGGING_CONFIGURATION.md
- **Logging setup** and configuration
- **Log levels** and output formats
- **Integration** with the pipeline system

## 📁 Project Structure

```
SlidePrep/
├── config/          # JSON configuration files
├── docs/            # This documentation folder
├── scripts/         # Step-level test runners and validation scripts
├── src/             # Source code
│   ├── config/      # Pydantic configuration schemas
│   ├── core/        # Core pipeline interfaces and utilities
│   ├── steps/       # Individual processing steps
│   └── utils/       # Utility modules (binarization, debug, etc.)
```

## 🆘 Getting Help

1. **For binarization questions**: Start with [`BINARIZATION_METHODS_GUIDE.md`](BINARIZATION_METHODS_GUIDE.md)
2. **For system architecture**: See [`SYSTEM_OVERVIEW.md`](SYSTEM_OVERVIEW.md)  
3. **For debugging issues**: Check [`DEBUG_SYSTEM_GUIDE.md`](DEBUG_SYSTEM_GUIDE.md)

