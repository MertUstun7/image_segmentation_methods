# 🖼️ Image Segmentation Methods

🎯 A comprehensive web application for image segmentation using multiple classical and deep learning-based approaches.

## 📋 Project Overview

✨ This project is a FastAPI-based web service that implements various image segmentation algorithms. It provides both REST API endpoints for segmentation tasks and a web-based user interface for interactive processing.

## 📁 Project Structure

```
image_segmentation_methods/
├── main.py                              # FastAPI application entry point
├── index.html                           # Web UI interface (Turkish)
├── associated_func/                     # Helper utilities
│   ├── business.py                      # Enum definitions for methods and parameters
│   └── common.py                        # Common utilities (plotting, response handling)
├── threshold_based_segmentation/        # Threshold-based segmentation module
│   ├── business_logic/
│   │   └── threshold_segmentation.py   # Threshold implementation
│   └── presentation/
│       └── routing.py                   # API endpoint for threshold segmentation
├── region_based_segmentation/           # Region-based segmentation module
│   ├── business_logic/
│   │   └── region_segmentation.py      # Region-based methods implementation
│   └── presentation/
│       └── routing.py                   # API endpoint for region segmentation
├── edge_based_segmentation/             # Edge detection segmentation module
│   ├── business_logic/
│   │   └── edge_segmentation.py        # Edge detection implementation
│   └── presentation/
│       └── routing.py                   # API endpoint for edge detection
├── clustering_based_segmentation/       # Clustering-based segmentation module
│   ├── business_logic/
│   │   └── clustering_segmentation.py  # Clustering methods implementation
│   └── presentation/
│       └── router.py                    # API endpoint for clustering segmentation
└── deep_learning_based_segmentation/    # Deep learning segmentation module
    ├── business_logic/
    │   └── deep_segmentation.py        # Deep learning models implementation
    └── presentation/
        └── routing.py                   # API endpoint for deep learning segmentation
```

## 🎨 Implemented Segmentation Methods

### 1️⃣ Threshold-Based Segmentation
Converts images to binary or multi-level representations based on pixel intensity thresholds.

**Available Methods:**
- 🔲 **Otsu**: Automatic threshold calculation based on image histogram
- 📊 **Adaptive Mean**: Threshold varies locally based on mean of neighborhood
- 📈 **Sauvola**: Local adaptive threshold using variance
- 🎲 **Niblack**: Local adaptive threshold with contrast coefficient
- 📉 **Multi-Otsu**: Multiple threshold levels for multi-class segmentation
- ✋ **Manual**: Fixed threshold value specified by user

**Color Spaces Supported:** Grayscale, RGB, HSV

**Configurable Parameters:**
- `window_size`: Neighborhood size for adaptive methods (default: 25)
- `k_value`: Contrast coefficient for Sauvola/Niblack (default: 0.8)
- `threshold_value`: Manual threshold value (default: 127)

**API Endpoint:** `POST /segment`

### 2️⃣ Region-Based Segmentation
Groups pixels into connected regions based on similarity criteria.

**Available Methods:**
- 🌱 **Region Growing**: Expands regions from seed points based on pixel similarity
- 💧 **Watershed**: Treats image as topographic map and fills basins
- 🌈 **Paper RGB Channels**: Independent region growing on RGB channels with optional pixel elimination
- 🔀 **Split/Merge**: Hierarchical approach combining quad-tree decomposition and region merging

**Color Spaces Supported:** Grayscale, RGB, HSV

**Configurable Parameters:**
- `seeds_json`: JSON list of seed points `[[x1, y1], [x2, y2], ...]`
- `tolerance`: Threshold for region similarity (default: 20)
- `connectivity`: 4 or 8 neighbor connectivity (default: 4)
- `merge_thresh`: Threshold for split/merge operations (default: 15)
- `fixed_range`: Use fixed range color distance (default: true)
- `alpha`: Transparency for overlay visualization (default: 0.35)
- `rpe_iters`: Random pixel elimination iterations (default: 1)
- `max_depth`: Maximum depth for hierarchical operations (default: 10)

**API Endpoint:** `POST /region-segmentation`

### 3️⃣ Edge-Based Segmentation
Detects and highlights image boundaries and transitions.

**Available Methods:**
- 🔍 **Canny**: Multi-stage edge detection with non-maximum suppression
- 💫 **Sobel**: Gradient-based edge detection using horizontal/vertical kernels
- ∇ **Laplacian**: Second derivative-based edge detection
- 🔲 **Prewitt**: Edge detection using 3×3 Prewitt operators
- ✕ **Roberts**: Edge detection using 2×2 Roberts cross operators
- 🎯 **DoG (Difference of Gaussian)**: Edge detection using Gaussian blur differences

**Color Spaces Supported:** Grayscale, RGB, HSV

**Configurable Parameters:**
- `kernel`: Kernel size for edge detection (default: 3)
- `sensitivity`: Threshold parameter or sensitivity level (default: 100)

**API Endpoint:** `POST /edge-detection`

### 4️⃣ Clustering-Based Segmentation
Groups similar pixels/regions using clustering algorithms.

**Available Methods:**
- 📍 **K-Means**: Partitions pixels into k clusters based on color similarity
- 🎯 **Mean Shift**: Density-based clustering using mode-seeking procedure
- 🔷 **SLIC (Simple Linear Iterative Clustering)**: Superpixel generation maintaining spatial locality

**Color Spaces Supported:** Grayscale, RGB, HSV

**Configurable Parameters:**
- `cluster_k`: Number of clusters for K-Means (default: 8)
- `segment_num`: Number of superpixels for SLIC (default: 200)
- `sp`: Spatial bandwidth for mean shift (default: 20)
- `sr`: Range bandwidth for mean shift (default: 40)

**API Endpoint:** `POST /clustering-segmentation`

### 5️⃣ Deep Learning-Based Segmentation
Modern deep learning approaches for instance and semantic segmentation.

**Available Methods:**
- 🚀 **YOLOv11**: Instance segmentation using YOLOv11n-seg model
- ✨ **SAM2**: Segment Anything Model 2 for zero-shot segmentation
- 🧠 **DeepLab**: Semantic segmentation using DeepLabv3 with ResNet50 backbone
- 🎭 **Mask R-CNN**: Instance segmentation using Mask R-CNN with ResNet50 FPN

**Features:**
- Automatic model downloading and caching
- GPU acceleration support (requires PyTorch with CUDA)
- Colored mask overlays with contour drawing

**API Endpoint:** `POST /deep-detection`

## 🔗 Current API Integration Status

### ✅ Active Endpoints
- `POST /segment` - Threshold-based segmentation
- `POST /region-segmentation` - Region-based segmentation

### ⏳ Available but Not Integrated
- `POST /edge-detection` - Edge-based segmentation (implementation complete)
- `POST /clustering-segmentation` - Clustering-based segmentation (implementation complete)
- `POST /deep-detection` - Deep learning segmentation (implementation complete)

These endpoints are implemented but not included in the main FastAPI application. To enable them, add the following lines to `main.py`:

```python
from edge_based_segmentation.presentation.routing import edge_based_segmentation_router
from clustering_based_segmentation.presentation.router import clustering_based_segmentation_router
from deep_learning_based_segmentation.presentation.routing import deep_learning_based_segmentation_router

app.include_router(edge_based_segmentation_router, tags=["Edge Based Segmentation"])
app.include_router(clustering_based_segmentation_router, tags=["Clustering Based Segmentation"])
app.include_router(deep_learning_based_segmentation_router, tags=["Deep Learning Segmentation"])
```

## 🚀 Installation

```bash
# Clone the repository
git clone <repository-url>
cd image_segmentation_methods

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## ▶️ Running the Application

```bash
# Start the FastAPI server
python main.py

# Server will be available at: http://127.0.0.1:8000

# API documentation (Swagger UI): http://127.0.0.1:8000/docs
# Alternative documentation (ReDoc): http://127.0.0.1:8000/redoc
```

## 🌐 Web Interface

The application includes an interactive web UI (`index.html`) built with Bootstrap and JavaScript. Features include:

- Method selection from sidebar
- Image upload and preview
- Real-time parameter adjustment
- Side-by-side comparison of original and segmented images
- Support for multiple segmentation methods

## 🏗️ Architecture

The project follows a layered architecture:

- **Presentation Layer** (`presentation/`): FastAPI routers and HTTP endpoints
- **Business Logic Layer** (`business_logic/`): Core segmentation algorithms
- **Data Access Layer** (`data_access/`): Placeholder for future data operations
- **Utilities** (`associated_func/`): Shared helper functions and enumerations

## 📦 Dependencies

Key Python packages required:
- `fastapi`: Web framework
- `uvicorn`: ASGI server
- `opencv-python`: Computer vision library
- `numpy`: Numerical computing
- `scikit-image`: Image processing algorithms
- `matplotlib`: Plotting and image display
- `torch`: Deep learning framework (for deep learning methods)
- `ultralytics`: YOLO models
- `torchvision`: PyTorch vision utilities
- `pydantic`: Data validation

## 📸 Response Format

All segmentation endpoints return a matplotlib-generated PNG image showing:
- Original image (left panel)
- Segmentation result (right panel)
- Title with method and color space information

The response is streamed as an image file with proper content-type headers.

## 📝 Notes

- All color images are processed in BGR format (OpenCV default) internally
- RGB and HSV color spaces are converted as needed for specific algorithms
- Deep learning models download pre-trained weights on first use
- The application includes CORS middleware to allow cross-origin requests

## 🖼️ Results

![alt text](<images/Ekran görüntüsü 2025-12-27 032849.png>)

![alt text](<images/Ekran görüntüsü 2025-12-27 031523.png>)

![alt text](<images/Ekran görüntüsü 2025-12-25 032701.png>)

![alt text](<images/Ekran görüntüsü 2025-12-25 024853.png>)

![alt text](<images/Ekran görüntüsü 2025-12-25 005613.png>)