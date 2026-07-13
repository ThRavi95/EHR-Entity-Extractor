# EHR-Entity-Extractor: Smart Prescription Digitizer

A production-ready Deep Learning and Computer Vision REST API designed to digitize handwritten or printed medical prescriptions and extract structured clinical entities.

## 📌 Overview

**The Problem:**
Small healthcare clinics rely heavily on printed paper prescriptions, requiring manual data entry into digital health records. This is slow, unscalable, and prone to human error, creating a major bottleneck in digitizing Electronic Health Records (EHR).

**The Solution:**
This microservice provides an end-to-end pipeline. It utilizes an interactive web UI with **Tesseract OCR** to extract raw text from prescription images directly in the browser. The text is then processed by a secure FastAPI backend, where a specialized Transformer model (`blaze999/Medical-NER`) categorizes critical data points like Medications, Dosages, and Conditions.

## 🛠️ Tech Stack & Architecture

*   **Backend Framework:** FastAPI, Uvicorn (Asynchronous ASGI)
*   **Deep Learning / NLP:** Hugging Face `transformers`, PyTorch (`torch`)
*   **Model:** `blaze999/Medical-NER` (Clinical Transformer)
*   **Computer Vision (OCR):** `Tesseract.js` (Client-side Optical Character Recognition)
*   **Data Validation:** Pydantic (Strict API data contracts)
*   **Frontend:** Vanilla JS, HTML5, Tailwind CSS

## 🔒 Enterprise Production Features

1. **Lifespan Lifecycle Management:** The PyTorch model is instantiated securely during the server's boot phase (via FastAPI `lifespan`), preventing memory leaks and avoiding multi-loading during concurrent requests.
2. **Strict Data Contracts:** Pydantic schemas enforce payload lengths and types, preventing malicious payloads from causing Denial of Service (DoS) attacks on the Deep Learning engine.
3. **Secure Error Handling:** Raw Python exceptions are intercepted and logged securely server-side. The API never leaks internal stack traces, returning sanitized `500` errors.
4. **Client-Side CV:** To save backend memory, image OCR is offloaded to the client's browser via Tesseract.js, sending only clean text to the NLP API.

## 🚀 Quick Start (Local Development)

### 1. Clone & Setup
```bash
git clone [https://github.com/your-username/EHR-Entity-Extractor.git](https://github.com/your-username/EHR-Entity-Extractor.git)
cd EHR-Entity-Extractor
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt