# engineering-verification-validation-engine v0.6.0

Experimental preview for local use. Evaluate analytical references, convergence, uncertainty and scientific acceptance criteria with traceable evidence.

## Try the release

Use Python 3.14 in an activated virtual environment. Start at the root of a fresh source checkout. The commands below target the core example. See the README for additional interfaces and platform requirements.

~~~shell
python -m pip install -e ".[dev]"
evve verify examples/analytical_verification.json
~~~

## Verification

128 tests passed, including failure and acceptance cases. These results come from local Windows verification. They exclude hosted CI for this release. No physical validation or security certification is claimed.

## Operating limits and security

Check reference provenance before relying on a decision. Synthetic observations demonstrate the method without validating hardware. Follow the private reporting guidance in SECURITY.md. Remove credentials, local paths and proprietary inputs from reproductions.

## Further work

Add independently documented reference cases.
