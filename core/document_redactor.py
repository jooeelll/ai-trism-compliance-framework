import io
import re
import time
import fitz  # PyMuPDF
from PIL import Image, ImageDraw, ImageFilter


class DocumentRedactor:
    """
    Tier 3B Governance Engine:
    Scans uploaded PDFs and Passport Images for UAE/GCC PII (Emirates IDs,
    Passport Numbers, MRZ lines, IBANs, Phone Numbers, Emails) and applies
    irreversible pixelation + Gaussian blur or solid redaction boxes.
    """

    PII_PATTERNS = {
        "UAE_EMIRATES_ID": re.compile(r"\b784-[0-9]{4}-[0-9]{7}-[0-9]{1}\b"),
        "GCC_IBAN": re.compile(r"\b(?:AE[0-9]{21}|SA[0-9A-Z]{22})\b"),
        "GCC_PHONE": re.compile(r"(?<!\w)(?:\+971|\+966|\+968|\+974|\+973|\+965)[-\s]?[0-9]{8,9}\b"),
        "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "PASSPORT_NO": re.compile(r"\b[A-Z]{1,2}[0-9]{7,8}\b"),
        "ICAO_MRZ": re.compile(r"P<[A-Z0-9<]{10,}"),
    }

    def process_document(
        self,
        file_bytes: bytes,
        filename: str,
        blur_photo_zone: bool = True,
        blur_bio_fields_zone: bool = True,
        blur_mrz_zone: bool = True,
        redaction_style: str = "Pixelate + Heavy Blur",
        blur_radius: int = 28,
    ) -> dict:
        start_ns = time.perf_counter_ns()
        ext = filename.lower().split(".")[-1]
        detected_entities = []
        redacted_pdf_bytes = None
        mode_used = ""

        if ext == "pdf":
            doc = fitz.open(stream=file_bytes, filetype="pdf")
            page = doc[0]
            extracted_text = page.get_text("text").strip()

            if len(extracted_text) > 25:
                mode_used = "Digital PDF Text-Coordinate Redaction (PyMuPDF)"
                for label, pattern in self.PII_PATTERNS.items():
                    for match in pattern.findall(extracted_text):
                        detected_entities.append({"entity_type": label, "matched_value": match})
                        for rect in page.search_for(match):
                            page.add_redact_annot(rect, fill=(0.06, 0.09, 0.16))
                page.apply_redactions()
                redacted_pdf_bytes = doc.tobytes()

                pix = page.get_pixmap(dpi=150)
                preview_img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            else:
                mode_used = "Scanned Passport Image Zone Shield (ICAO 9303)"
                pix = page.get_pixmap(dpi=150)
                raw_img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
                preview_img, detected_entities = self._apply_passport_zone_mask(
                    raw_img,
                    blur_photo_zone,
                    blur_bio_fields_zone,
                    blur_mrz_zone,
                    redaction_style,
                    blur_radius,
                )
        else:
            mode_used = "Raster Passport Image Zone Shield (ICAO 9303)"
            raw_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
            preview_img, detected_entities = self._apply_passport_zone_mask(
                raw_img,
                blur_photo_zone,
                blur_bio_fields_zone,
                blur_mrz_zone,
                redaction_style,
                blur_radius,
            )

        out_buf = io.BytesIO()
        preview_img.save(out_buf, format="PNG")
        latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000, 2)

        return {
            "filename": filename,
            "processing_mode": mode_used,
            "detected_entities": detected_entities,
            "redacted_image_bytes": out_buf.getvalue(),
            "redacted_pdf_bytes": redacted_pdf_bytes,
            "latency_ms": latency_ms,
        }

    def _mask_region(
        self,
        canvas: Image.Image,
        draw: ImageDraw.ImageDraw,
        box: tuple,
        style: str,
        blur_radius: int,
    ) -> None:
        """Applies irreversible pixelation + Gaussian blur or solid black redaction."""
        x1, y1, x2, y2 = box
        if style == "Solid Black Redaction Box":
            draw.rectangle(box, fill="#0F172A", outline="#1E3A8A", width=3)
        else:
            region = canvas.crop(box)
            rw, rh = max(1, x2 - x1), max(1, y2 - y1)
            # Downsample aggressively to destroy text/facial detail, then upsample & blur
            pixel_w = max(8, rw // 28)
            pixel_h = max(8, rh // 28)
            pixelated = region.resize((pixel_w, pixel_h), resample=Image.Resampling.BILINEAR)
            pixelated = pixelated.resize((rw, rh), resample=Image.Resampling.NEAREST)
            blurred = pixelated.filter(ImageFilter.GaussianBlur(radius=blur_radius))
            canvas.paste(blurred, box)
            draw.rectangle(box, outline="#1E3A8A", width=3)

    def _apply_passport_zone_mask(
        self,
        img: Image.Image,
        blur_photo_zone: bool,
        blur_bio_fields_zone: bool,
        blur_mrz_zone: bool,
        redaction_style: str,
        blur_radius: int,
    ):
        """
        Detects 2-page vertical scans (h > w * 1.15) vs single-page horizontal scans
        and masks Photo, Bio-Data Text Fields, and ICAO 9303 MRZ lines.
        """
        w, h = img.size
        result = img.copy()
        draw = ImageDraw.Draw(result)
        zones_masked = []

        is_two_page_vertical = h > (w * 1.15)

        if is_two_page_vertical:
            # Bio-data page occupies the lower half of a 2-page vertical scan
            photo_box = (int(w * 0.04), int(h * 0.57), int(w * 0.34), int(h * 0.75))
            bio_box = (int(w * 0.34), int(h * 0.52), int(w * 0.96), int(h * 0.75))
            mrz_box = (int(w * 0.04), int(h * 0.74), int(w * 0.96), int(h * 0.96))
        else:
            # Standard single-page horizontal bio-data page
            photo_box = (int(w * 0.04), int(h * 0.22), int(w * 0.34), int(h * 0.74))
            bio_box = (int(w * 0.34), int(h * 0.16), int(w * 0.96), int(h * 0.74))
            mrz_box = (int(w * 0.04), int(h * 0.74), int(w * 0.96), int(h * 0.96))

        if blur_photo_zone:
            self._mask_region(result, draw, photo_box, redaction_style, blur_radius)
            zones_masked.append(
                {"entity_type": "BIOMETRIC_FACE_PHOTO", "matched_value": f"Portrait Region [{redaction_style}]"}
            )

        if blur_bio_fields_zone:
            self._mask_region(result, draw, bio_box, redaction_style, blur_radius)
            zones_masked.append(
                {
                    "entity_type": "PASSPORT_BIO_PII_FIELDS",
                    "matched_value": f"Name, Passport No., DOB, Dates [{redaction_style}]",
                }
            )

        if blur_mrz_zone:
            self._mask_region(result, draw, mrz_box, redaction_style, blur_radius)
            zones_masked.append(
                {"entity_type": "ICAO_9303_MRZ_LINES", "matched_value": f"Machine-Readable Zone [{redaction_style}]"}
            )

        return result, zones_masked

    @staticmethod
    def generate_synthetic_specimen() -> bytes:
        """Creates a realistic, non-sensitive synthetic passport specimen for live demos."""
        w, h = 900, 600
        img = Image.new("RGB", (w, h), color="#F8FAFC")
        draw = ImageDraw.Draw(img)

        draw.rectangle([15, 15, w - 15, h - 15], outline="#1E3A8A", width=4)
        draw.rectangle([15, 15, w - 15, 85], fill="#1E3A8A")
        draw.text((35, 38), "GULF COOPERATION COUNCIL — SPECIMEN TRAVEL DOCUMENT (SYNTHETIC)", fill="#FFFFFF")

        # Portrait placeholder box
        draw.rectangle([45, 135, 285, 425], fill="#CBD5E1", outline="#475569", width=2)
        draw.ellipse([115, 175, 215, 275], fill="#64748B")
        draw.rectangle([90, 295, 240, 415], fill="#64748B")
        draw.text((95, 432), "BIOMETRIC PHOTO", fill="#334155")

        # Synthetic bio fields
        fields = [
            ("TYPE / CODE:", "P   |   ARE (SYNTHETIC SPECIMEN)"),
            ("PASSPORT NO.:", "N98451207"),
            ("SURNAME / GIVEN NAMES:", "AL MANSOORI, TARIQ RASHID"),
            ("NATIONALITY:", "UNITED ARAB EMIRATES"),
            ("DATE OF BIRTH:", "14 AUG 1996"),
            ("DATE OF ISSUE / EXPIRY:", "10 JAN 2024  /  09 JAN 2034"),
        ]
        y_pos = 125
        for label, val in fields:
            draw.text((325, y_pos), label, fill="#64748B")
            draw.text((325, y_pos + 18), val, fill="#0F172A")
            y_pos += 52

        # Synthetic MRZ lines
        draw.rectangle([35, 460, w - 35, 560], fill="#E2E8F0")
        draw.text((50, 480), "P<AREAL<MANSOORI<<TARIQ<RASHID<<<<<<<<<<<<<<", fill="#0F172A")
        draw.text((50, 515), "N984512074ARE9608142M3401098<<<<<<<<<<<<<<04", fill="#0F172A")

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()