from __future__ import annotations

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from model import ClinicalNER


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ExtractionRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=5000)


class EntitySchema(BaseModel):
    entity: str
    label: str
    confidence: float


class ExtractionResponse(BaseModel):
    status: str
    entities: list[EntitySchema]


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting ClinicalNER model loading")
    app.state.ner_engine = ClinicalNER()
    logger.info("ClinicalNER model loaded successfully")
    yield


app = FastAPI(title="EHR Entity Extractor", lifespan=lifespan)


@app.get("/")
def root() -> HTMLResponse:
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Smart Prescription Digitizer</title>
        <script src="https://cdn.tailwindcss.com"></script>
        <script src="https://cdn.jsdelivr.net/npm/tesseract.js@5/dist/tesseract.min.js"></script>
        <style>
            .entity-badge {
                padding: 0.375rem 0.75rem;
                border-radius: 9999px;
                font-size: 0.875rem;
                font-weight: 600;
                display: inline-block;
                margin: 0.25rem;
            }
            .entity-drug { background-color: #dcfce7; color: #166534; }
            .entity-dosage { background-color: #dbeafe; color: #0c4a6e; }
            .entity-route { background-color: #fce7f3; color: #831843; }
            .entity-frequency { background-color: #fef08a; color: #713f12; }
            .entity-duration { background-color: #f3e8ff; color: #6b21a8; }
            .entity-strength { background-color: #fed7aa; color: #92400e; }
            .entity-symptom { background-color: #ccfbf1; color: #134e4a; }
            .entity-disease { background-color: #fee2e2; color: #7f1d1d; }
            .entity-medication { background-color: #dcfce7; color: #166534; }
            .entity-medical_condition { background-color: #fee2e2; color: #7f1d1d; }
            .entity-default { background-color: #d1d5db; color: #374151; }
            .loading-spinner {
                border: 3px solid #e5e7eb;
                border-top: 3px solid #3b82f6;
                border-radius: 50%;
                width: 20px;
                height: 20px;
                animation: spin 1s linear infinite;
            }
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
            .file-input-label {
                display: flex;
                align-items: center;
                justify-content: center;
                padding: 2rem;
                border: 2px dashed #3b82f6;
                border-radius: 0.5rem;
                background-color: #f0f9ff;
                cursor: pointer;
                transition: all 0.3s ease;
            }
            .file-input-label:hover {
                border-color: #1d4ed8;
                background-color: #e0f2fe;
            }
            #prescriptionImage {
                display: none;
            }
        </style>
    </head>
    <body class="bg-gradient-to-br from-blue-50 to-indigo-100 min-h-screen">
        <div class="container mx-auto px-4 py-12 max-w-6xl">
            <!-- Header -->
            <div class="text-center mb-12">
                <h1 class="text-5xl font-bold text-gray-900 mb-4">Smart Prescription Digitizer</h1>
                <p class="text-xl text-gray-600">Upload prescription images or paste clinical notes to extract medical entities</p>
            </div>

            <!-- Main Content -->
            <div class="bg-white rounded-2xl shadow-2xl overflow-hidden">
                <div class="grid grid-cols-1 lg:grid-cols-2 gap-8 p-8">
                    <!-- Input Section -->
                    <div class="flex flex-col">
                        <h2 class="text-2xl font-bold text-gray-900 mb-4">Input Methods</h2>
                        
                        <!-- File Upload -->
                        <div class="mb-6">
                            <h3 class="text-lg font-semibold text-gray-800 mb-3">Upload Prescription Image</h3>
                            <label class="file-input-label" for="prescriptionImage">
                                <div class="text-center">
                                    <div class="text-4xl mb-2">📸</div>
                                    <p class="text-gray-700 font-medium">Click to upload or drag image here</p>
                                    <p class="text-sm text-gray-500">PNG, JPG, or PDF</p>
                                </div>
                            </label>
                            <input type="file" id="prescriptionImage" accept="image/*" />
                            <div id="tesseractStatus" class="hidden mt-3 p-3 bg-blue-50 border border-blue-200 rounded-lg">
                                <div class="flex items-center gap-2">
                                    <div class="loading-spinner"></div>
                                    <span id="tesseractStatusText" class="text-blue-700 font-medium">Extracting text from image...</span>
                                </div>
                            </div>
                        </div>

                        <!-- Text Input -->
                        <div>
                            <h3 class="text-lg font-semibold text-gray-800 mb-3">Clinical Notes</h3>
                            <textarea
                                id="clinicalText"
                                placeholder="Paste your unstructured clinical notes here..."
                                class="w-full flex-1 min-h-64 p-4 border-2 border-gray-300 rounded-lg focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-200 resize-none text-gray-700"
                            ></textarea>
                        </div>

                        <button
                            id="extractBtn"
                            onclick="extractEntities()"
                            class="mt-6 px-8 py-3 bg-gradient-to-r from-blue-600 to-indigo-600 text-white font-bold rounded-lg hover:from-blue-700 hover:to-indigo-700 transition-all duration-200 shadow-lg hover:shadow-xl disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2"
                        >
                            <span id="btnText">Extract Entities</span>
                            <div id="btnSpinner" class="loading-spinner hidden"></div>
                        </button>
                    </div>

                    <!-- Results Section -->
                    <div class="flex flex-col">
                        <h2 class="text-2xl font-bold text-gray-900 mb-4">Extracted Entities</h2>
                        <div
                            id="resultsContainer"
                            class="flex-1 p-4 bg-gray-50 rounded-lg border-2 border-gray-200 overflow-y-auto"
                        >
                            <p class="text-gray-500 text-center py-8">Results will appear here</p>
                        </div>
                    </div>
                </div>

                <!-- Results Grid -->
                <div id="tableContainer" class="hidden px-8 pb-8">
                    <h3 class="text-xl font-bold text-gray-900 mb-4">Entity Summary</h3>
                    <div class="overflow-x-auto">
                        <table class="w-full border-collapse">
                            <thead>
                                <tr class="bg-gray-100 border-b-2 border-gray-300">
                                    <th class="px-4 py-3 text-left text-gray-900 font-bold">Entity</th>
                                    <th class="px-4 py-3 text-left text-gray-900 font-bold">Label</th>
                                    <th class="px-4 py-3 text-left text-gray-900 font-bold">Confidence</th>
                                </tr>
                            </thead>
                            <tbody id="tableBody">
                            </tbody>
                        </table>
                    </div>
                </div>

                <!-- Error Section -->
                <div id="errorContainer" class="hidden px-8 pb-8">
                    <div class="p-4 bg-red-50 border-l-4 border-red-500 rounded-lg">
                        <p id="errorMessage" class="text-red-700 font-semibold"></p>
                    </div>
                </div>
            </div>
        </div>

        <script>
            function getDynamicEntityColor(label) {
                const lowerLabel = label.toLowerCase();
                if (lowerLabel.includes('medication') || lowerLabel.includes('drug')) {
                    return 'bg-green-100 text-green-800';
                } else if (lowerLabel.includes('disease') || lowerLabel.includes('medical_condition') || lowerLabel.includes('condition')) {
                    return 'bg-red-100 text-red-800';
                } else {
                    return 'bg-gray-200 text-gray-800';
                }
            }

            const labelColorMap = {
                'DRUG': 'entity-drug',
                'DOSAGE': 'entity-dosage',
                'ROUTE': 'entity-route',
                'FREQUENCY': 'entity-frequency',
                'DURATION': 'entity-duration',
                'STRENGTH': 'entity-strength',
                'SYMPTOM': 'entity-symptom',
                'DISEASE': 'entity-disease',
                'MEDICATION': 'entity-medication',
                'MEDICAL_CONDITION': 'entity-medical_condition',
            };

            function getEntityClass(label) {
                return labelColorMap[label] || 'entity-default';
            }

            document.getElementById('prescriptionImage').addEventListener('change', async (event) => {
                const file = event.target.files[0];
                if (!file) return;

                const tesseractStatus = document.getElementById('tesseractStatus');
                const tesseractStatusText = document.getElementById('tesseractStatusText');
                const clinicalText = document.getElementById('clinicalText');

                tesseractStatus.classList.remove('hidden');
                tesseractStatusText.textContent = 'Extracting text from image...';

                try {
                    const reader = new FileReader();
                    reader.onload = async (e) => {
                        try {
                            const { data: { text } } = await Tesseract.recognize(e.target.result);
                            clinicalText.value = text;
                            tesseractStatusText.textContent = '✓ Text extracted successfully!';
                            setTimeout(() => {
                                tesseractStatus.classList.add('hidden');
                            }, 2000);
                        } catch (error) {
                            showError('Failed to extract text from image: ' + error.message);
                            tesseractStatus.classList.add('hidden');
                        }
                    };
                    reader.readAsDataURL(file);
                } catch (error) {
                    showError('Error reading file: ' + error.message);
                    tesseractStatus.classList.add('hidden');
                }
            });

            async function extractEntities() {
                const text = document.getElementById('clinicalText').value.trim();
                const extractBtn = document.getElementById('extractBtn');
                const btnText = document.getElementById('btnText');
                const btnSpinner = document.getElementById('btnSpinner');
                const resultsContainer = document.getElementById('resultsContainer');
                const tableContainer = document.getElementById('tableContainer');
                const errorContainer = document.getElementById('errorContainer');

                if (!text) {
                    showError('Please enter or upload clinical text to extract entities from.');
                    return;
                }

                extractBtn.disabled = true;
                btnText.textContent = 'Extracting...';
                btnSpinner.classList.remove('hidden');
                resultsContainer.innerHTML = '';
                tableContainer.classList.add('hidden');
                errorContainer.classList.add('hidden');

                try {
                    const response = await fetch('/extract/', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({ text: text }),
                    });

                    if (!response.ok) {
                        throw new Error('Failed to extract entities. Please try again.');
                    }

                    const data = await response.json();

                    if (data.status === 'success' && data.entities && data.entities.length > 0) {
                        displayResults(data.entities);
                    } else {
                        resultsContainer.innerHTML = '<p class="text-gray-500 text-center py-8">No entities extracted from the provided text.</p>';
                    }
                } catch (error) {
                    showError(error.message || 'An error occurred while extracting entities.');
                } finally {
                    extractBtn.disabled = false;
                    btnText.textContent = 'Extract Entities';
                    btnSpinner.classList.add('hidden');
                }
            }

            function displayResults(entities) {
                const resultsContainer = document.getElementById('resultsContainer');
                const tableContainer = document.getElementById('tableContainer');
                const tableBody = document.getElementById('tableBody');

                let html = '<div class="space-y-3">';
                tableBody.innerHTML = '';

                entities.forEach((entity, index) => {
                    const entityClass = getEntityClass(entity.label);
                    const confidencePercent = (entity.confidence * 100).toFixed(1);

                    html += `<div class="p-3 bg-white border-l-4 border-blue-500 rounded-lg">
                        <div class="flex items-center justify-between gap-2 flex-wrap">
                            <span class="entity-badge ${entityClass}">${entity.entity}</span>
                            <span class="text-sm text-gray-600">
                                <strong>Label:</strong> ${entity.label} | 
                                <strong>Confidence:</strong> ${confidencePercent}%
                            </span>
                        </div>
                    </div>`;

                    const row = document.createElement('tr');
                    if (index % 2 === 0) {
                        row.className = 'bg-white border-b border-gray-200 hover:bg-blue-50 transition-colors';
                    } else {
                        row.className = 'bg-gray-50 border-b border-gray-200 hover:bg-blue-50 transition-colors';
                    }

                    const dynamicColor = getDynamicEntityColor(entity.label);
                    row.innerHTML = `
                        <td class="px-4 py-3 text-gray-900 font-medium">${entity.entity}</td>
                        <td class="px-4 py-3"><span class="px-3 py-1 rounded-full text-sm font-semibold ${dynamicColor}">${entity.label}</span></td>
                        <td class="px-4 py-3 text-gray-700">${confidencePercent}%</td>
                    `;
                    tableBody.appendChild(row);
                });

                html += '</div>';
                resultsContainer.innerHTML = html;
                tableContainer.classList.remove('hidden');
            }

            function showError(message) {
                const errorContainer = document.getElementById('errorContainer');
                const errorMessage = document.getElementById('errorMessage');
                errorMessage.textContent = message;
                errorContainer.classList.remove('hidden');
            }

            document.getElementById('clinicalText').addEventListener('keydown', (event) => {
                if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
                    extractEntities();
                }
            });

            const fileLabel = document.querySelector('.file-input-label');
            const fileInput = document.getElementById('prescriptionImage');
            
            fileLabel.addEventListener('dragover', (e) => {
                e.preventDefault();
                fileLabel.style.borderColor = '#1d4ed8';
                fileLabel.style.backgroundColor = '#e0f2fe';
            });

            fileLabel.addEventListener('dragleave', (e) => {
                e.preventDefault();
                fileLabel.style.borderColor = '#3b82f6';
                fileLabel.style.backgroundColor = '#f0f9ff';
            });

            fileLabel.addEventListener('drop', (e) => {
                e.preventDefault();
                fileLabel.style.borderColor = '#3b82f6';
                fileLabel.style.backgroundColor = '#f0f9ff';
                fileInput.files = e.dataTransfer.files;
                fileInput.dispatchEvent(new Event('change', { bubbles: true }));
            });
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "healthy"}


@app.post("/extract/")
def extract_entities(request: Request, payload: ExtractionRequest) -> ExtractionResponse:
    logger.info("Extraction request started")
    try:
        engine: ClinicalNER = request.app.state.ner_engine
        extracted_entities = engine.extract(payload.text)
        logger.info("Extraction request completed successfully")
        return ExtractionResponse(status="success", entities=extracted_entities)
    except Exception as e:
        logger.error("Inference failed", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Internal server error during extraction.",
        ) from e


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)