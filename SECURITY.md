# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability (such as parser resource-exhaustion, path traversal, symlink bypass, or evidence-integrity bypass), please report it privately to the repository owner through the repository's private security advisory channel rather than opening a public issue.

## Security Design Principles in EVVE

- No `eval`, `exec`, or arbitrary Python expression evaluation.
- No `pickle` deserialization.
- No external network fetches during verification.
- Strict JSON parsing: bounded file size (`10 MiB`), bounded nesting depth (`64`), duplicate key rejection, `NaN`/`Infinity` rejection, and strict UTF-8 decoding.
- Path traversal and symlink checks on file I/O and `EvidenceStore`.
- Atomic file writes via temporary file + `os.replace`.

## Private disclosure on GitHub

Use **Security → Report a vulnerability** when available. If the option is unavailable, request a private contact without describing the issue publicly. Include affected versions, impact and a small synthetic reproduction. Remove credentials, local account names and proprietary model data.
