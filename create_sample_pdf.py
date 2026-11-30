"""
Utility script to generate a realistic sample corporate policy PDF
for testing the Enterprise Knowledge Co-Pilot RAG pipeline.
"""
from pathlib import Path

def create_sample_pdf(output_path: str = "data/sample_policy.pdf"):
    # Clean PDF 1.4 template with 3 distinct pages
    pdf_content = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>\nendobj\n"
        # Page 1: IT & Cloud Security Policy
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 6 0 R >> >> /Contents 7 0 R >>\nendobj\n"
        b"7 0 obj\n<< /Length 280 >>\nstream\n"
        b"BT\n/F1 18 Tf 50 720 Td (ACME CORP - ENTERPRISE SECURITY POLICY 2026) Tj\n"
        b"/F1 12 Tf 0 -40 Td (Section 1: Data Classification & Encryption) Tj\n"
        b"0 -25 Td (All company confidential documents must be encrypted at rest using AES-256.) Tj\n"
        b"0 -20 Td (Employees are prohibited from uploading proprietary code to public cloud AI tools.) Tj\n"
        b"0 -20 Td (Violations may result in immediate suspension and IT credential revocation.) Tj\n"
        b"ET\nendstream\nendobj\n"
        # Page 2: Remote Work & Equipment
        b"4 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 6 0 R >> >> /Contents 8 0 R >>\nendobj\n"
        b"8 0 obj\n<< /Length 290 >>\nstream\n"
        b"BT\n/F1 18 Tf 50 720 Td (ACME CORP - REMOTE WORK GUIDELINES) Tj\n"
        b"/F1 12 Tf 0 -40 Td (Section 2: Work From Home & Equipment Allowance) Tj\n"
        b"0 -25 Td (Full-time employees receive a one-time home office reimbursement of $750.) Tj\n"
        b"0 -20 Td (Company-issued laptops must use hardware-level MFA with YubiKey or Authenticator.) Tj\n"
        b"0 -20 Td (Core working hours across all time zones are 10:00 AM to 3:00 PM Eastern Standard Time.) Tj\n"
        b"ET\nendstream\nendobj\n"
        # Page 3: Leave and Health Benefits
        b"5 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 6 0 R >> >> /Contents 9 0 R >>\nendobj\n"
        b"9 0 obj\n<< /Length 270 >>\nstream\n"
        b"BT\n/F1 18 Tf 50 720 Td (ACME CORP - LEAVE & BENEFITS POLICY) Tj\n"
        b"/F1 12 Tf 0 -40 Td (Section 3: Annual Paid Time Off) Tj\n"
        b"0 -25 Td (Employees accrue 22 days of paid time off per calendar year.) Tj\n"
        b"0 -20 Td (Up to 5 unused PTO days can be rolled over into the next fiscal year.) Tj\n"
        b"0 -20 Td (Health insurance premium is 100 percent subsidized by Acme Corp for the employee.) Tj\n"
        b"ET\nendstream\nendobj\n"
        # Font definition
        b"6 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
        b"xref\n0 10\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n"
        b"0000000125 00000 n \n0000000244 00000 n \n0000000363 00000 n \n"
        b"0000000482 00000 n \n0000000552 00000 n \n0000000885 00000 n \n"
        b"0000001228 00000 n \ntrailer\n<< /Size 10 /Root 1 0 R >>\nstartxref\n1551\n%%EOF\n"
    )
    
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(pdf_content)
    print(f"Sample PDF created successfully at: {path.resolve()}")

if __name__ == "__main__":
    create_sample_pdf()
