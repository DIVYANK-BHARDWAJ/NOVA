# Security Policy

## Scope

Report vulnerabilities affecting NOVA's original code and configuration on the `main` branch. No guaranteed support period or response SLA is offered.

## Reporting a vulnerability

Use GitHub private vulnerability reporting if enabled under the repository Security tab. Otherwise contact a maintainer privately through an available contact channel on their GitHub profile. Do not post exploit details, credentials, or sensitive data in public issues.

Include the affected version or commit, impact, minimal safe reproduction steps, and suggested mitigation if available. Redact secrets and personal information. Allow reasonable time for investigation before public disclosure.

## Safe testing

Use offline simulation and synthetic market data. Never test against live trading accounts or competition infrastructure without authorization. Protect API credentials, order integrity, risk controls and reconciliation state.

Never commit credentials. Rotate exposed secrets immediately. This policy does not authorize access to third-party systems or override the repository license.
