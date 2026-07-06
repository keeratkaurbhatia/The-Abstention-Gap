# Software Environment Report

Generated: 2026-06-23T08:06:53.049449+00:00

## Python

| Field | Value |
| --- | --- |
| Version | 3.12.13 |
| Implementation | CPython |
| Executable name | python |

## Platform

| Field | Value |
| --- | --- |
| system | Darwin |
| release | 25.5.0 |
| machine | arm64 |
| processor | arm |

## Core Python Packages

| Package | Version | Status |
| --- | --- | --- |
| numpy | 2.5.0 | installed |
| pandas | 3.0.3 | installed |
| scikit-learn | 1.9.0 | installed |
| scipy | 1.18.0 | installed |
| matplotlib | 3.11.0 | installed |
| seaborn | 0.13.2 | installed |
| pyyaml | 6.0.3 | installed |
| joblib | 1.5.3 | installed |
| requests | 2.34.2 | installed |

## CLI Tools

| Tool | Available | Version summary |
| --- | --- | --- |
| python | true | Python 3.12.13 |
| pdflatex | false | n/a |
| git | true | git version 2.50.1 (Apple Git-155) |

## Requirements File

- Path: `requirements.txt`
- Status: present
- Bytes: 123
- SHA-256: `3e801bb9935360adcc05e10f054e1419968187b184ba9595166f138f28f727fe`

## Notes

- This report records the local software environment used for the classical baseline pipeline.
- Transformer baselines run separately in Colab and write their own Colab run manifest.
- Missing pdflatex is expected locally; final PDF rendering is done in Overleaf or a TeX Live environment.
