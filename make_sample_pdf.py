"""Generate a sample PDF (data/acme_handbook.pdf) for testing the RAG chatbot.

Uses zero external dependencies — emits a minimal, valid PDF by hand so you
can run it inside the project's existing venv. Re-run any time to regenerate.
"""

import io
from pathlib import Path

PAGES: list[list[str]] = [
    [
        "Acme Corp Employee Handbook",
        "",
        "Welcome to Acme Corp. This handbook describes the most",
        "important policies that every employee should know.",
        "",
        "Mission",
        "Acme Corp builds reliable industrial widgets used in",
        "factories around the world. Our mission is to ship safe,",
        "well-tested products that our customers can depend on.",
        "",
        "Working Hours",
        "Standard working hours are 9:00 to 17:00, Monday through",
        "Friday. Employees may shift their hours by up to two hours",
        "in either direction with manager approval.",
        "",
        "Remote Work",
        "Employees may work remotely up to three days per week.",
        "Tuesdays and Thursdays are designated in-office days for",
        "all engineering teams to support collaboration.",
    ],
    [
        "Vacation Policy",
        "",
        "Full-time employees accrue 20 days of paid vacation per",
        "year, plus 10 public holidays. Vacation requests should be",
        "submitted at least two weeks in advance through the HR",
        "portal. Up to 5 unused days may be carried into the next",
        "calendar year.",
        "",
        "Sick Leave",
        "Employees receive 10 paid sick days per year. A doctor's",
        "note is required for any absence longer than three",
        "consecutive working days.",
        "",
        "Parental Leave",
        "Acme Corp offers 16 weeks of fully paid parental leave to",
        "all new parents, regardless of gender. Leave must be taken",
        "within the first 12 months of the child's arrival.",
    ],
    [
        "Refund Policy",
        "",
        "Customers may request a refund within 30 days of purchase.",
        "Refunds are issued to the original payment method within",
        "5 to 7 business days after the returned product is",
        "received and inspected at our warehouse.",
        "",
        "Damaged or defective items qualify for a full refund or",
        "free replacement at the customer's choice. Shipping costs",
        "for defective returns are covered by Acme Corp.",
        "",
        "Code of Conduct",
        "All employees are expected to treat colleagues, customers,",
        "and partners with respect. Harassment, discrimination, and",
        "retaliation are strictly prohibited and will result in",
        "disciplinary action up to and including termination.",
        "",
        "Contact",
        "For questions about this handbook, email hr@acmecorp.com",
        "or visit the HR office on the third floor of Building A.",
    ],
]


def _escape(line: str) -> str:
    return line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _content_stream(lines: list[str]) -> bytes:
    parts = ["BT", "/F1 12 Tf", "50 750 Td"]
    for i, line in enumerate(lines):
        if i > 0:
            parts.append("0 -16 Td")
        parts.append(f"({_escape(line)}) Tj")
    parts.append("ET")
    return "\n".join(parts).encode("latin-1")


def build_pdf(pages: list[list[str]]) -> bytes:
    catalog_id, pages_id, font_id = 1, 2, 3
    next_id = 4
    page_ids, content_ids = [], []
    for _ in pages:
        page_ids.append(next_id); next_id += 1
        content_ids.append(next_id); next_id += 1

    objects: dict[int, bytes] = {}
    objects[catalog_id] = b"<< /Type /Catalog /Pages 2 0 R >>"
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>"
    ).encode()
    objects[font_id] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"

    for i, lines in enumerate(pages):
        pid, cid = page_ids[i], content_ids[i]
        objects[pid] = (
            f"<< /Type /Page /Parent {pages_id} 0 R "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/MediaBox [0 0 612 792] /Contents {cid} 0 R >>"
        ).encode()
        stream = _content_stream(lines)
        objects[cid] = (
            f"<< /Length {len(stream)} >>\nstream\n".encode()
            + stream
            + b"\nendstream"
        )

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: dict[int, int] = {}
    for obj_id in sorted(objects):
        offsets[obj_id] = out.tell()
        out.write(f"{obj_id} 0 obj\n".encode())
        out.write(objects[obj_id])
        out.write(b"\nendobj\n")

    xref_offset = out.tell()
    out.write(f"xref\n0 {next_id}\n".encode())
    out.write(b"0000000000 65535 f \n")
    for obj_id in range(1, next_id):
        out.write(f"{offsets[obj_id]:010d} 00000 n \n".encode())
    out.write(
        f"trailer\n<< /Size {next_id} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode()
    )
    return out.getvalue()


def main() -> None:
    out_path = Path("data") / "acme_handbook.pdf"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_bytes(build_pdf(PAGES))
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes, {len(PAGES)} pages).")


if __name__ == "__main__":
    main()
