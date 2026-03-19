import base64
import io
from pathlib import Path

from PIL import Image
import pypdfium2 as pdfium


SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


class InvoiceConversionError(RuntimeError):
    """Raised when invoice conversion to image fails."""


def _pil_to_png_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def invoice_to_base64(invoice_path: Path) -> tuple[str, str]:
    """Load a PDF/image invoice and return (base64_data, mime_type)."""
    suffix = invoice_path.suffix.lower()

    try:
        if suffix == ".pdf":
            pdf = pdfium.PdfDocument(str(invoice_path))
            if len(pdf) == 0:
                raise InvoiceConversionError("No pages found in PDF.")
            page = pdf[0]
            bitmap = page.render(scale=2)
            pil_image = bitmap.to_pil()
            if pil_image.mode not in ("RGB", "RGBA"):
                pil_image = pil_image.convert("RGB")
            return _pil_to_png_base64(pil_image), "image/png"

        if suffix in SUPPORTED_IMAGE_EXTENSIONS:
            with Image.open(invoice_path) as img:
                if img.mode not in ("RGB", "RGBA"):
                    img = img.convert("RGB")
                return _pil_to_png_base64(img), "image/png"

        raise InvoiceConversionError(
            f"Unsupported invoice file type '{suffix}'. Supported: PDF and common image formats."
        )
    except InvoiceConversionError:
        raise
    except Exception as exc:  # pragma: no cover - relies on external tools/files
        raise InvoiceConversionError(str(exc)) from exc
