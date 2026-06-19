"""
Generate static image assets for the Diabetes Prediction app.
Run once: python generate_assets.py
"""

from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# Doctor illustration (doctor.png)
# ---------------------------------------------------------------------------
def create_doctor_image(path: str, size: int = 320) -> None:
    """Create a simple doctor avatar PNG."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx, cy = size // 2, size // 2

    # Background circle
    draw.ellipse([20, 20, size - 20, size - 20], fill=(79, 172, 254, 40))

    # White coat body
    draw.polygon(
        [(cx - 70, cy + 20), (cx - 90, cy + 130), (cx + 90, cy + 130), (cx + 70, cy + 20)],
        fill=(255, 255, 255, 230),
    )

    # Head
    draw.ellipse([cx - 50, cy - 80, cx + 50, cy + 20], fill=(245, 197, 160, 255))

    # Hair
    draw.ellipse([cx - 52, cy - 90, cx + 52, cy - 10], fill=(74, 55, 40, 255))

    # Eyes
    draw.ellipse([cx - 22, cy - 30, cx - 8, cy - 16], fill=(255, 255, 255, 255))
    draw.ellipse([cx + 8, cy - 30, cx + 22, cy - 16], fill=(255, 255, 255, 255))
    draw.ellipse([cx - 18, cy - 26, cx - 10, cy - 18], fill=(45, 31, 14, 255))
    draw.ellipse([cx + 10, cy - 26, cx + 18, cy - 18], fill=(45, 31, 14, 255))

    # Stethoscope
    draw.arc([cx - 30, cy - 5, cx + 10, cy + 35], 0, 180, fill=(37, 99, 235, 255), width=3)

    # Cross badge
    draw.ellipse([cx + 40, cy - 60, cx + 90, cy - 10], fill=(37, 99, 235, 255))
    draw.rectangle([cx + 58, cy - 48, cx + 72, cy - 22], fill=(255, 255, 255, 255))
    draw.rectangle([cx + 52, cy - 42, cx + 78, cy - 28], fill=(255, 255, 255, 255))

    img.save(path, "PNG")
    print(f"Created: {path}")


# ---------------------------------------------------------------------------
# Background gradient (background.jpg)
# ---------------------------------------------------------------------------
def create_background_image(path: str, width: int = 1920, height: int = 1080) -> None:
    """Create a soft blue medical-themed background."""
    img = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(img)

    for y in range(height):
        ratio = y / height
        r = int(240 - ratio * 30)
        g = int(247 - ratio * 20)
        b = int(255 - ratio * 10)
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    # Soft circles
    for cx, cy, radius, color in [
        (300, 200, 200, (79, 172, 254, 30)),
        (1600, 400, 250, (0, 242, 254, 20)),
        (800, 800, 180, (37, 99, 235, 25)),
    ]:
        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        odraw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            fill=color,
        )
        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    img.save(path, "JPEG", quality=85)
    print(f"Created: {path}")


if __name__ == "__main__":
    create_doctor_image("static/images/doctor.png")
    create_background_image("static/images/background.jpg")
