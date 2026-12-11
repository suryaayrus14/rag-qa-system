"""generate_corpus.py - Generate 33 company documents (.md, .txt, .docx, .pdf) and access_rules.json."""
import json
import re
from pathlib import Path
from docx import Document
from fpdf import FPDF

ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "data" / "docs"
RULES_PATH = ROOT / "data" / "access_rules.json"

ALL_ROLES = ["intern", "employee", "hr_manager", "finance_manager", "executive"]
STAFF_ROLES = ["employee", "hr_manager", "finance_manager", "executive"]
HR_EXEC = ["hr_manager", "executive"]
FIN_EXEC = ["finance_manager", "executive"]
PAYROLL_ROLES = ["hr_manager", "finance_manager", "executive"]
EXEC_ONLY = ["executive"]

# (doc_id, dept, format, title, allowed_roles, sensitivity, last_updated, sections)
CORPUS = [
    # ==================== HR DEPARTMENT (9 docs) ====================
    ("hr_travel_policy", "hr", "md", "Travel and Expense Policy", ALL_ROLES, "internal", "2026-01-15", [
        ("Overview", "This policy defines reimbursable travel expenses for all ACME Corp personnel on approved business trips."),
        ("Meals", "Employees can claim up to $75 per day for meals when travelling. Alcohol is excluded from meal reimbursement."),
        ("Accommodation and Flights",
         "| Expense Category | Domestic Limit | International Limit |\n| --- | --- | --- |\n"
         "| Hotel Nightly Rate | $200 per night | $300 per night |\n"
         "| Flight Class (< 6 hours) | Economy | Economy |\n"
         "| Flight Class (>= 6 hours) | Premium Economy | Premium Economy |"),
        ("Submission Rules", "Expense claims must be submitted within 30 days of travel completion. Itemized receipts are mandatory for any expense over $25.")
    ]),
    ("hr_leave_policy", "hr", "pdf", "Annual and Parental Leave Policy", ALL_ROLES, "internal", "2026-02-01", [
        ("Annual and Sick Leave", "Full-time employees receive 20 days of paid annual leave and 10 paid sick days per calendar year. Interns accrue 1 day of paid leave per month."),
        ("Parental Leave", "Primary and secondary caregivers are eligible for 16 weeks of fully paid parental leave."),
        ("Carryover and Notice", "Up to 5 unused annual leave days may carry over into Q1 of the following year. Leave requests longer than 3 consecutive days require at least 2 weeks advance notice.")
    ]),
    ("hr_code_of_conduct", "hr", "md", "Code of Conduct and Ethics", ALL_ROLES, "internal", "2025-11-10", [
        ("Gifts and Hospitality", "Employees must declare any gift or hospitality worth more than $50 to their direct manager within 5 business days."),
        ("Conflicts of Interest", "Potential conflicts of interest must be disclosed in writing to Compliance within 10 days."),
        ("Reporting Violations", "Suspected ethical violations can be reported confidentially to ethics@acme.example.")
    ]),
    ("hr_onboarding_guide", "hr", "docx", "New Hire Onboarding Guide", ALL_ROLES, "internal", "2026-01-20", [
        ("First Day Logistics", "New hire orientation takes place every Monday at 9:30 AM in Room 4B and via Zoom. Company laptops are issued on day 1."),
        ("Mandatory Training", "Information security and data privacy training must be completed within the first 7 days of employment."),
        ("Intern Mentorship", "Every intern is paired with a dedicated engineering or business buddy for their first 30 days.")
    ]),
    ("hr_remote_work_policy", "hr", "md", "Hybrid and Remote Work Policy", ALL_ROLES, "internal", "2026-03-01", [
        ("Eligibility and Schedule", "Full-time staff and interns may work remotely up to 3 days per week with manager coordination."),
        ("Core Hours and Connectivity", "Core collaboration hours are 10:00 to 16:00 local office time. Remote workers receive a $40 monthly home internet stipend, and VPN connection is mandatory.")
    ]),
    ("hr_salary_bands", "hr", "docx", "Engineering Compensation and Salary Bands 2026", HR_EXEC, "restricted", "2026-01-05", [
        ("Base Salary Bands",
         "| Level | Role Title | Minimum Base | Maximum Base | Target Bonus |\n| --- | --- | --- | --- | --- |\n"
         "| L3 | Software Engineer I | $85,000 | $110,000 | 10% |\n"
         "| L4 | Software Engineer II | $110,000 | $140,000 | 10% |\n"
         "| L5 | Senior Software Engineer | $140,000 | $175,000 | 15% |"),
        ("Equity Refreshers", "Annual equity refreshers are granted in March based on performance ratings of 4 or higher.")
    ]),
    ("hr_performance_review", "hr", "md", "Performance Review Process", STAFF_ROLES, "internal", "2025-12-12", [
        ("Review Cycle", "Formal performance reviews occur twice per year, in June and December."),
        ("Rating Scale and Promotions", "Performance is scored on a 1 to 5 scale. Promotion to the next level requires 2 consecutive ratings of 4 or higher.")
    ]),
    ("hr_benefits_overview", "hr", "txt", "Employee Benefits Overview", STAFF_ROLES, "internal", "2026-01-10", [
        ("Health and Retirement", "ACME Corp pays 80% of medical, dental, and vision insurance premiums. The company matches 401k contributions up to 4% of base salary."),
        ("Learning and Wellness", "Each full-time employee receives a $1,200 annual learning budget and a $50 monthly wellness allowance.")
    ]),
    ("hr_disciplinary_procedure", "hr", "md", "Disciplinary Action Procedure", HR_EXEC, "confidential", "2025-10-18", [
        ("Progressive Discipline", "Standard disciplinary action follows 3 steps: verbal warning, written warning, and final written warning."),
        ("Investigation Timeline", "HR investigations must be completed within 21 calendar days. Case logs are restricted exclusively to HR managers and executives.")
    ]),

    # ==================== FINANCE DEPARTMENT (9 docs) ====================
    ("fin_expense_procedure", "finance", "md", "Expense Reimbursement Procedure", STAFF_ROLES, "internal", "2026-01-18", [
        ("Payout Schedule", "Approved expense reimbursements are disbursed every second Friday via direct deposit."),
        ("Approval Thresholds", "All claims are submitted through Expensify. Any single claim exceeding $500 requires written manager approval.")
    ]),
    ("fin_corporate_card_policy", "finance", "md", "Corporate Credit Card Policy", STAFF_ROLES, "internal", "2025-11-30", [
        ("Card Limits", "The default monthly spending limit on a corporate card is $5,000. Personal purchases are strictly prohibited."),
        ("Lost or Stolen Cards", "A lost or stolen corporate card must be reported to Finance and the card issuer within 24 hours.")
    ]),
    ("fin_procurement_policy", "finance", "md", "Procurement and Purchasing Policy", STAFF_ROLES, "internal", "2026-02-10", [
        ("Competitive Bidding", "Any vendor purchase above $10,000 requires at least 3 competing written quotes."),
        ("Executive Sign-Off", "Capital or software purchases exceeding $50,000 require direct CFO approval prior to contract signature.")
    ]),
    ("fin_q3_revenue_report", "finance", "docx", "Q3 2026 Financial Revenue Report", FIN_EXEC, "restricted", "2026-10-14", [
        ("Top-Line Performance", "Q3 2026 revenue was $48.2 million, representing 12% year-over-year growth. Operating margin in Q3 was 18%."),
        ("Regional Breakdown",
         "| Region | Q3 2026 Revenue | YoY Growth |\n| --- | --- | --- |\n"
         "| North America | $27.5 million | 11% |\n"
         "| EMEA | $14.1 million | 15% |\n"
         "| APAC | $6.6 million | 10% |")
    ]),
    ("fin_annual_budget_2026", "finance", "md", "Annual Operating Budget 2026", FIN_EXEC, "restricted", "2026-01-03", [
        ("Company Total", "The approved total operating budget for fiscal year 2026 is $62 million."),
        ("Department Allocations", "Engineering is allocated $24 million, Sales is allocated $15 million, Marketing receives $8 million, and G&A receives $15 million.")
    ]),
    ("fin_vendor_payment_terms", "finance", "md", "Vendor Payment Terms and AP Rules", FIN_EXEC, "confidential", "2025-12-05", [
        ("Payment Windows", "Standard vendor payment terms are net 45 days. A 2% early-payment discount applies when invoices are settled within 10 days."),
        ("Top Vendors", "Cloudcore Infrastructure is ACME Corp's largest vendor by annual spend at $3.8 million.")
    ]),
    ("fin_payroll_schedule", "finance", "md", "Monthly Payroll Schedule", PAYROLL_ROLES, "confidential", "2026-01-02", [
        ("Pay Dates", "Monthly payroll is paid on the 25th of each month, or the preceding Friday if the 25th falls on a weekend."),
        ("Cutoff Date", "The payroll cutoff for salary changes, bonuses, or tax adjustments is the 18th of each month.")
    ]),
    ("fin_audit_findings_2025", "finance", "pdf", "Internal Audit Findings 2025", FIN_EXEC, "confidential", "2026-02-22", [
        ("Control Deficiencies", "The 2025 internal audit identified a segregation of duties gap in accounts payable where one analyst could both create vendors and approve invoices."),
        ("Reconciliation and PO Gaps", "Monthly bank reconciliations were completed late by an average of 9 days, and 14 purchase orders lacked documented manager approvals."),
        ("Remediation Deadline", "Full remediation of all 2025 audit findings is due by 31 March 2027.")
    ]),
    ("fin_tax_filing_calendar", "finance", "md", "Corporate Tax Filing Calendar", FIN_EXEC, "confidential", "2026-01-12", [
        ("Federal Estimated Taxes", "Quarterly federal estimated tax payments are due on 15 April, 15 June, 15 September, and 15 January."),
        ("Sales Tax", "State sales tax returns are filed monthly on or before the 20th.")
    ]),

    # ==================== ENGINEERING DEPARTMENT (8 docs) ====================
    ("eng_coding_standards", "engineering", "md", "Backend Coding Standards", ALL_ROLES, "internal", "2026-02-14", [
        ("Language and Build", "All backend microservices are standardized on Java 21 with Maven 3.9."),
        ("Pull Requests and Quality", "Every pull request requires at least 2 peer approvals and a minimum automated test coverage of 80%. Direct commits to main are blocked.")
    ]),
    ("eng_oncall_runbook", "engineering", "md", "Production On-Call Runbook", STAFF_ROLES, "internal", "2026-03-04", [
        ("Rotation Schedule", "The primary on-call rotation runs weekly with handover every Monday at 10:00 UTC."),
        ("Acknowledgement SLAs", "PagerDuty alerts must be acknowledged within 5 minutes. Unacknowledged alerts automatically escalate to the secondary on-call after 15 minutes.")
    ]),
    ("eng_incident_response", "engineering", "md", "Incident Response Plan", STAFF_ROLES, "internal", "2026-01-28", [
        ("SEV1 Response", "For a SEV1 customer-impacting incident, assigned responders must join the incident bridge within 15 minutes."),
        ("Communication and Postmortems", "The public status page must be updated every 30 minutes during an active incident. A blameless postmortem is due within 5 business days.")
    ]),
    ("eng_deployment_process", "engineering", "docx", "Production Deployment Process", STAFF_ROLES, "internal", "2026-02-19", [
        ("Deployment Windows", "Production deployments are permitted Tuesday through Thursday between 09:00 and 16:00. Friday deployments are prohibited."),
        ("Canary Rollout and Rollback", "Every release routes to 10% of production traffic as a canary for 30 minutes. Automated rollback triggers immediately if the 5xx error rate exceeds 2%.")
    ]),
    ("eng_api_design_guidelines", "engineering", "md", "REST API Design Guidelines", STAFF_ROLES, "internal", "2025-12-18", [
        ("Versioning and Pagination", "Public REST APIs use URI versioning such as /v1/orders. Collection endpoints default to 50 items per page with a hard maximum of 200."),
        ("Rate Limiting", "Default API rate limit is 1000 requests per minute per API key.")
    ]),
    ("eng_dev_environment_setup", "engineering", "md", "Developer Environment Setup", ALL_ROLES, "internal", "2026-01-08", [
        ("Required Toolchain", "Install Java 21, Maven 3.9, and Docker Desktop. IntelliJ IDEA is the supported standard IDE."),
        ("Repository Access", "Connect to the corporate WireGuard VPN before cloning private GitHub repositories.")
    ]),
    ("eng_security_architecture", "engineering", "md", "Security Architecture and Penetration Testing", EXEC_ONLY, "restricted", "2026-03-15", [
        ("Encryption Controls", "All customer and financial data at rest is encrypted using AES-256. KMS encryption keys are rotated automatically every 90 days."),
        ("Penetration Test Findings", "The March 2026 external penetration test identified 2 high-severity IDOR issues in the legacy billing API, currently scheduled for patching.")
    ]),
    ("eng_tech_roadmap_2027", "engineering", "md", "Engineering Technology Roadmap 2027", EXEC_ONLY, "restricted", "2026-03-20", [
        ("Key Initiatives", "The customer-facing AI assistant launches in Q2 2027, and the monolith-to-microservices migration concludes in Q3 2027."),
        ("Allocated Capital", "The dedicated 2027 engineering roadmap transformation budget is $6 million.")
    ]),

    # ==================== LEGAL DEPARTMENT (3 docs) ====================
    ("legal_nda_guidance", "legal", "md", "Non-Disclosure Agreement (NDA) Guidance", STAFF_ROLES, "internal", "2025-11-05", [
        ("Standard Terms", "Mutual and one-way NDAs are valid for a standard confidentiality term of 3 years."),
        ("Template Usage", "Always use approved NDA template v4. Any redlines or non-standard clauses require Legal Counsel review.")
    ]),
    ("legal_data_privacy_policy", "legal", "pdf", "Customer Data Privacy and Retention Policy", ALL_ROLES, "internal", "2026-02-05", [
        ("Retention Period", "Customer account and transaction records are retained for 7 years to satisfy statutory audit obligations."),
        ("Data Subject Requests", "Verified GDPR and CCPA deletion requests must be fulfilled within 30 days. Contact the Data Protection Officer at privacy@acme.example.")
    ]),
    ("legal_pending_litigation", "legal", "md", "Pending Litigation Summary", EXEC_ONLY, "confidential", "2026-03-10", [
        ("Active Patent Dispute", "Orion Systems Inc. filed a patent infringement lawsuit against ACME Corp in the District of Delaware."),
        ("Financial Reserve and Hearing", "Finance and Legal have established a $2.5 million litigation reserve. The Markman claim-construction hearing is scheduled for 14 March 2027.")
    ]),

    # ==================== EXECUTIVE & COMPANY (4 docs) ====================
    ("exec_acquisition_plan", "executive", "md", "Project Northwind Acquisition Plan", EXEC_ONLY, "restricted", "2026-03-25", [
        ("Deal Valuation", "ACME Corp plans to acquire Northwind Analytics for $85 million in a cash-and-stock transaction."),
        ("Governance Timeline", "The final board of directors vote is scheduled for 20 January 2027.")
    ]),
    ("exec_board_minutes_q3", "executive", "md", "Board of Directors Minutes Q3 2026", EXEC_ONLY, "restricted", "2026-10-22", [
        ("Hiring Freeze", "The board approved an immediate hiring freeze on all non-engineering roles until Q2 2027."),
        ("Next Session", "The next regular board meeting is scheduled for 10 February 2027.")
    ]),
    ("company_overview", "executive", "md", "ACME Corp Company Overview", ALL_ROLES, "public", "2026-01-01", [
        ("Company Profile", "ACME Corp was founded in 2012 and employs 850 full-time staff globally."),
        ("Global Offices", "ACME operates engineering and commercial offices in Chennai, Austin, and London.")
    ]),
    ("company_holiday_calendar", "executive", "txt", "Company Holiday Calendar 2026", ALL_ROLES, "public", "2026-01-01", [
        ("Annual Holidays", "ACME Corp observes 12 paid company holidays per calendar year."),
        ("Year-End Shutdown", "All global offices are closed for the winter break from 24 December through 1 January.")
    ]),
]


def to_markdown(title: str, sections: list[tuple[str, str]]) -> str:
    parts = [f"# {title}"]
    for heading, body in sections:
        parts.append(f"\n## {heading}\n\n{body}")
    return "\n".join(parts) + "\n"


def write_docx(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    doc = Document()
    doc.add_heading(title, level=0)
    for heading, body in sections:
        doc.add_heading(heading, level=1)
        lines = body.splitlines()
        if lines and lines[0].startswith("|"):
            rows = []
            for ln in lines:
                cells = [c.strip() for c in ln.strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
            tbl = doc.add_table(rows=len(rows), cols=len(rows[0]))
            tbl.style = "Table Grid"
            for r_idx, row in enumerate(rows):
                for c_idx, val in enumerate(row):
                    tbl.cell(r_idx, c_idx).text = val
        else:
            doc.add_paragraph(body)
    doc.save(str(path))


def write_pdf(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 9, title, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    for idx, (heading, body) in enumerate(sections, start=1):
        pdf.set_font("Helvetica", "B", 13)
        pdf.multi_cell(0, 8, f"{idx}. {heading}", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, body, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)
    pdf.output(str(path))


def main() -> None:
    rules: dict[str, dict] = {}
    for doc_id, dept, fmt, title, roles, sensitivity, last_updated, sections in CORPUS:
        rules[doc_id] = {
            "title": title,
            "department": dept,
            "sensitivity": sensitivity,
            "allowed_roles": roles,
            "last_updated": last_updated,
        }
        out_path = DOCS_DIR / dept / f"{doc_id}.{fmt}"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if fmt in {"md", "txt"}:
            out_path.write_text(to_markdown(title, sections), encoding="utf-8")
        elif fmt == "docx":
            write_docx(out_path, title, sections)
        elif fmt == "pdf":
            write_pdf(out_path, title, sections)

    RULES_PATH.parent.mkdir(parents=True, exist_ok=True)
    RULES_PATH.write_text(json.dumps(rules, indent=2) + "\n", encoding="utf-8")

    # Document with NO entry in access_rules.json -> must default to most restrictive setting
    unlabeled = DOCS_DIR / "uncategorized" / "unlabeled_project_falcon.md"
    unlabeled.parent.mkdir(parents=True, exist_ok=True)
    unlabeled.write_text(
        "# Project Falcon Brief\n\n## Codename\n\n"
        "The internal codename for the unannounced stealth hardware product is Project Falcon.\n",
        encoding="utf-8",
    )
    print(f"Generated {len(CORPUS)} configured docs + 1 unlabeled doc across 5 departments.")


if __name__ == "__main__":
    main()
