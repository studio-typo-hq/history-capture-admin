# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec file for Face Swap Unified application.

Build with: pyinstaller build.spec

Models are bundled for fully offline operation.
Cross-platform: macOS, Windows, Linux
"""

import sys
import os
import shutil
from pathlib import Path

block_cipher = None

# Get the project root
project_root = Path(SPECPATH)

# Model paths
home_dir = os.path.expanduser("~")
insightface_models = os.path.join(home_dir, ".insightface", "models", "buffalo_l")
hyperswap_model = os.path.join(project_root, "models", "hyperswap_1c_256.onnx")

# Find OpenSSL libraries (macOS Homebrew only)
openssl_lib = None
if sys.platform == 'darwin':
    for path in ['/opt/homebrew/opt/openssl@3/lib', '/usr/local/opt/openssl@3/lib', '/opt/homebrew/Cellar/openssl@3/3.6.0/lib']:
        if os.path.exists(path):
            openssl_lib = path
            break

# Build datas list
datas = [
    ('app/static', 'app/static'),
    ('models/hyperswap_1c_256.onnx', 'models'),
    ('models/inswapper_128.onnx', 'models'),
    ('data/targets', 'data/targets'),
    ('data/attribute_config.json', 'data'),
    ('exhibition_config.json', '.'),
    ('Loop.mp4', '.'),
    ('Countdown.mp4', '.'),
    ('RULETTI_POP_VALITTU.wav', '.'),
    ('RULETTI_END TONE.wav', '.'),
    ('Error.jpg', '.'),
    ('AMMATIT-RULETTI-PNG', 'AMMATIT-RULETTI-PNG'),
]

# Add InsightFace buffalo_l models if they exist
if os.path.exists(insightface_models):
    datas.append((insightface_models, os.path.join('.insightface', 'models', 'buffalo_l')))

# Add CelebA facial attributes model (glasses + beard detection)
celeba_model_dir = os.path.join(project_root, "models", "facial_attributes")
if os.path.exists(celeba_model_dir):
    datas.append((celeba_model_dir, os.path.join('models', 'facial_attributes')))

# Add MediaPipe face landmarker model if exists
face_landmarker_model = os.path.join(project_root, "models", "face_landmarker.task")
if os.path.exists(face_landmarker_model):
    datas.append((face_landmarker_model, 'models'))

# Add glasses detector model if exists
glasses_model = os.path.join(project_root, "models", "glasses_detector.tflite")
if os.path.exists(glasses_model):
    datas.append((glasses_model, 'models'))

# Add GFPGAN face restoration model if exists
gfpgan_model = os.path.join(project_root, "models", "GFPGANv1.4.pth")
if os.path.exists(gfpgan_model):
    datas.append((gfpgan_model, 'models'))

# Add facexlib weights (detection + parsing models used by GFPGAN)
facexlib_weights = os.path.join(project_root, 'gfpgan', 'weights')
if os.path.exists(facexlib_weights):
    datas.append((facexlib_weights, os.path.join('gfpgan', 'weights')))

a = Analysis(
    ['main.py'],
    pathex=[str(project_root)],
    binaries=[],
    datas=datas,
    hiddenimports=[
        # App modules
        'app',
        'app.api',
        'app.api.routes',
        'app.core',
        'app.core.unified_pipeline',
        'app.analysis',
        'app.analysis.glasses_detector',
        'app.analysis.skin_tone',
        'app.analysis.facial_hair',
        'app.analysis.face_shape',
        'app.matching',
        'app.matching.target_database',
        'app.swap',
        'app.swap.face_swap',
        'app.config',
        # Uvicorn
        'uvicorn',
        'uvicorn.logging',
        'uvicorn.loops',
        'uvicorn.loops.auto',
        'uvicorn.protocols',
        'uvicorn.protocols.http',
        'uvicorn.protocols.http.auto',
        'uvicorn.protocols.http.h11_impl',
        'uvicorn.protocols.http.httptools_impl',
        'uvicorn.protocols.websockets',
        'uvicorn.protocols.websockets.auto',
        'uvicorn.lifespan',
        'uvicorn.lifespan.on',
        'uvicorn.lifespan.off',
        # FastAPI
        'fastapi',
        'starlette',
        'starlette.routing',
        'starlette.middleware',
        'starlette.middleware.cors',
        'starlette.responses',
        # InsightFace
        'insightface',
        'insightface.app',
        'insightface.model_zoo',
        'insightface.utils',
        # ONNX Runtime
        'onnxruntime',
        # OpenCV
        'cv2',
        # MediaPipe
        'mediapipe',
        'mediapipe.python',
        'mediapipe.python.solutions',
        'mediapipe.python.solutions.face_mesh',
        # TensorFlow (for glasses detector)
        'tensorflow',
        'tensorflow.lite',
        'tensorflow.lite.python',
        'tensorflow.lite.python.interpreter',
        # Scikit-learn
        'sklearn',
        'sklearn.cluster',
        # GFPGAN / Face Restoration
        'gfpgan',
        'gfpgan.utils',
        'gfpgan.archs',
        'gfpgan.archs.gfpganv1_clean_arch',
        'gfpgan.archs.gfpganv1_arch',
        'gfpgan.archs.gfpgan_bilinear_arch',
        'basicsr',
        'basicsr.utils',
        'basicsr.utils.download_util',
        'basicsr.utils.registry',
        'basicsr.archs',
        'facexlib',
        'facexlib.utils',
        'facexlib.utils.face_restoration_helper',
        'facexlib.detection',
        'facexlib.parsing',
        # PyTorch (required by GFPGAN)
        'torch',
        'torch.hub',
        'torch.nn',
        'torch.nn.functional',
        'torchvision',
        'torchvision.transforms',
        'torchvision.transforms.functional',
        # Other
        'multipart',
        'python_multipart',
        'PIL',
        'PIL.Image',
        'jinja2',
        'pydantic',
        'gdown',
    ],
    hookspath=['extra-hooks'],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'tkinter',
        'PyQt5',
        'PyQt6',
        'PySide2',
        'PySide6',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# Don't filter anything - let PyInstaller handle it
# We'll fix SSL after COLLECT

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='FaceSwapUnified',
    debug=True,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='FaceSwapUnified',
)

# Post-build: Fix SSL library conflicts (macOS only)
# Replace OpenCV's SSL with Homebrew's SSL (newer version compatible with Python)
import atexit

def fix_ssl_libs():
    # Only needed on macOS
    if sys.platform != 'darwin':
        print("Skipping SSL fix (not macOS)")
        return

    dist_internal = os.path.join(DISTPATH, 'FaceSwapUnified', '_internal')

    if not os.path.exists(dist_internal):
        print("Warning: dist/_internal not found, skipping SSL fix")
        return

    ssl_targets = [
        os.path.join(dist_internal, 'libssl.3.dylib'),
        os.path.join(dist_internal, 'libcrypto.3.dylib'),
        os.path.join(dist_internal, 'cv2', '.dylibs', 'libssl.3.dylib'),
        os.path.join(dist_internal, 'cv2', '.dylibs', 'libcrypto.3.dylib'),
    ]

    if openssl_lib:
        ssl_src = os.path.join(openssl_lib, 'libssl.3.dylib')
        crypto_src = os.path.join(openssl_lib, 'libcrypto.3.dylib')

        if os.path.exists(ssl_src) and os.path.exists(crypto_src):
            print(f"Fixing SSL libraries from {openssl_lib}...")

            for target in ssl_targets:
                if os.path.exists(target) or os.path.islink(target):
                    os.remove(target)

            # Copy to _internal (main location)
            shutil.copy2(ssl_src, os.path.join(dist_internal, 'libssl.3.dylib'))
            shutil.copy2(crypto_src, os.path.join(dist_internal, 'libcrypto.3.dylib'))

            # Also copy to cv2/.dylibs if it exists
            cv2_dylibs = os.path.join(dist_internal, 'cv2', '.dylibs')
            if os.path.exists(cv2_dylibs):
                shutil.copy2(ssl_src, os.path.join(cv2_dylibs, 'libssl.3.dylib'))
                shutil.copy2(crypto_src, os.path.join(cv2_dylibs, 'libcrypto.3.dylib'))

            print("SSL libraries fixed successfully!")
        else:
            print(f"Warning: OpenSSL libs not found at {openssl_lib}")
    else:
        print("Warning: OpenSSL path not found (Homebrew not installed?)")

atexit.register(fix_ssl_libs)
