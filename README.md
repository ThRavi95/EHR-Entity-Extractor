# EHR-Entity-Extractor
A Deep Learning REST API for extracting and structuring medical entities from unstructured clinical text using Transformer models.

The Problem:
Hospitals and health tech platforms generate massive amounts of unstructured clinical text (doctor's notes, patient histories, and discharge summaries). Manually reading and extracting critical data points from these texts is time-consuming, unscalable, and prone to human error, creating a bottleneck in digitizing Electronic Health Records (EHR).

The Solution:
A lightweight, Deep Learning-powered REST API that ingests raw clinical text and utilizes a fine-tuned Transformer model (BERT architecture) to instantly identify, extract, and structure key medical entities. This automates the transition from unstructured notes to queryable medical data.