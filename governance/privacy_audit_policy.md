# Privacy Audit Policy

## Logged Fields

The rotating JSON-lines log records UTC timestamp, run identifier, operating
system or Airflow user, role, action, function name, input/output dataset paths,
row counts, columns added or removed, output SHA-256, status, and exception type.
Denied access attempts are also logged.

## Never Logged

The audit system must not log patient identifiers, names, diagnoses, pseudonym
mapping values, data rows, cells, source record values, or the pseudonym salt.
Reports and logs contain aggregate counts or technical metadata only.

## Review Process

1. A Data Engineer confirms that pipeline files are written successfully.
2. A QA reviewer or Auditor checks the audit log schema and exceptions.
3. Suspected identifiers or sensitive values trigger incident handling.
4. Denied access attempts are reviewed for least-privilege failures.
5. Logs are retained for 12 months, rotated, and then deleted.

## Review Cadence

The Data Engineer reviews logs after each run. An Auditor performs monthly
spot checks and a formal pre-release review. Role changes trigger an immediate
access-log review.
