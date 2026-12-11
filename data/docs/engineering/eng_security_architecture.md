# Security Architecture and Penetration Testing

## Encryption Controls

All customer and financial data at rest is encrypted using AES-256. KMS encryption keys are rotated automatically every 90 days.

## Penetration Test Findings

The March 2026 external penetration test identified 2 high-severity IDOR issues in the legacy billing API, currently scheduled for patching.
