# BharatVault

BharatVault is a multilingual land-record digitization and verification API for extracting information from scanned documents.

## Features

- FastAPI authentication and role-based record access
- PaddleOCR or Tesseract OCR support
- English and Indian language document processing
- AI-assisted text normalization
- SQLite record storage and audit logs
- PDF and image upload support

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --reload
```

Open `http://localhost:8000/docs` for the API interface.

## Configuration

Set `SECRET_KEY` in production. OCR and optional AI providers are configured through environment variables documented in `.env.example`.

## Contributing

1. Fork the repository.
2. Create a focused branch.
3. Add or update tests for extraction and API behavior.
4. Do not commit documents, database files, uploads, or API keys.
5. Open a pull request with reproduction and verification details.
