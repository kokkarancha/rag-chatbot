"""Turn any PDF into an image-only (scanned-style) PDF to test the OCR path.
   python scripts/make_scanned_pdf.py in.pdf out_scanned.pdf [--pages 40]"""
import argparse
import fitz

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--pages", type=int, default=0)
ap.add_argument("--dpi", type=int, default=150)
a = ap.parse_args()
src, out = fitz.open(a.src), fitz.open()
for i, p in enumerate(src):
    if a.pages and i >= a.pages:
        break
    pix = p.get_pixmap(dpi=a.dpi)
    np_ = out.new_page(width=p.rect.width, height=p.rect.height)
    np_.insert_image(np_.rect, stream=pix.tobytes("jpeg"))
out.save(a.dst, deflate=True)
print("saved", a.dst, out.page_count, "image-only pages")
