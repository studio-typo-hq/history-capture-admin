"""
Upscaler Models Configuration - Registry of available super-resolution models.

Models are loaded via spandrel (for .pth SR models) or gfpgan (for face restoration).
Models auto-download to models/upscalers/ on first use.
"""

from dataclasses import dataclass


@dataclass
class UpscalerModelInfo:
    name: str
    display_name: str
    filename: str
    url: str
    scale: int
    architecture: str
    category: str  # "sr" for super-resolution, "face" for face restoration
    description: str
    engine: str  # "spandrel" or "gfpgan"
    input_size: int = 128  # standardized input size for Mode A face crop


UPSCALER_MODELS: dict[str, UpscalerModelInfo] = {
    "realesrgan_x4": UpscalerModelInfo(
        name="realesrgan_x4",
        display_name="Real-ESRGAN x4",
        filename="RealESRGAN_x4plus.pth",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        scale=4,
        architecture="RRDBNet",
        category="sr",
        description="Industry standard 4x upscaler, excellent general-purpose quality",
        engine="spandrel",
    ),
    "realesrgan_x2": UpscalerModelInfo(
        name="realesrgan_x2",
        display_name="Real-ESRGAN x2",
        filename="RealESRGAN_x2plus.pth",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        scale=2,
        architecture="RRDBNet",
        category="sr",
        description="Lighter 2x upscaler, subtler enhancement with fewer artifacts",
        engine="spandrel",
    ),
    "realesrnet_x4": UpscalerModelInfo(
        name="realesrnet_x4",
        display_name="Real-ESRNet x4",
        filename="RealESRNet_x4plus.pth",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth",
        scale=4,
        architecture="RRDBNet",
        category="sr",
        description="Non-GAN version of Real-ESRGAN — smoother output, no GAN artifacts",
        engine="spandrel",
    ),
    "esrgan_x4": UpscalerModelInfo(
        name="esrgan_x4",
        display_name="ESRGAN x4",
        filename="ESRGAN_SRx4_DF2KOST.pth",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/ESRGAN_SRx4_DF2KOST_official-ff704c30.pth",
        scale=4,
        architecture="RRDBNet",
        category="sr",
        description="Classic ESRGAN baseline — sharp but may introduce GAN artifacts",
        engine="spandrel",
    ),
    "bsrgan_x4": UpscalerModelInfo(
        name="bsrgan_x4",
        display_name="BSRGAN x4",
        filename="BSRGAN.pth",
        url="https://github.com/cszn/KAIR/releases/download/v1.0/BSRGAN.pth",
        scale=4,
        architecture="RRDBNet",
        category="sr",
        description="Blind SR — excels on compressed/degraded images, robust to artifacts",
        engine="spandrel",
    ),
    "realesrgan_anime": UpscalerModelInfo(
        name="realesrgan_anime",
        display_name="Real-ESRGAN Anime x4",
        filename="RealESRGAN_x4plus_anime_6B.pth",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        scale=4,
        architecture="RRDBNet",
        category="sr",
        description="Optimized for anime/illustration — interesting comparison for faces",
        engine="spandrel",
        input_size=512,
    ),
    "faceupsharp_ldat": UpscalerModelInfo(
        name="faceupsharp_ldat",
        display_name="4xFaceUpSharpLDAT",
        filename="4xFaceUpSharpLDAT.safetensors",
        url="https://huggingface.co/Phips/4xFaceUpSharpLDAT/resolve/main/4xFaceUpSharpLDAT.safetensors",
        scale=4,
        architecture="DAT",
        category="face",
        description="Face-specific 4x DAT upscaler — designed for 128×128 face input, sharp output with denoising",
        engine="spandrel",
    ),
}

DEFAULT_MODEL_ORDER = [
    "faceupsharp_ldat",
    "realesrgan_x4",
    "realesrgan_x2",
    "realesrnet_x4",
    "esrgan_x4",
    "bsrgan_x4",
    "realesrgan_anime",
]
