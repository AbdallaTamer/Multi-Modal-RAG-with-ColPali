# Technical Report: End-to-End Multi-Modal RAG System
**Course:** DSAI 413  
**Focus:** ColPali Visual-Embedding Retrieval & Gemini Vision Generation

---

## 1. Architectural Paradigm: Visual Embedded Space vs. Traditional OCR
Traditional Retrieval-Augmented Generation (RAG) pipelines intrinsically rely on text-extraction (OCR/PDF parsing) to serialize a document into string components, which are subsequently chunked and embedded via text-encoder models. However, when faced with visually complex layouts—dense cross-referenced tables, spatial graphs, infographics, and mechanical diagrams—this intermediate OCR step fundamentally destroys spatial hierarchies and visual intent. 

This implementation bypasses text extraction completely. Operating via the **ColPali architecture**, the system utilizes Vision Transformers (ViT) alongside a late-interaction ColBERT-style framework to natively embed the PDF page *exactly as it visually appears*.

* **Ingestion:** Each PDF page is mechanically rendered as a high-fidelity image via C++ Poppler bindings. There is zero text parsing.
* **Retrieval (MaxSim):** A user's text query is embedded and deeply mapped against the visual patch embeddings stored within the index using late-interaction retrieval.
* **Generation:** The maximally relevant source images are passed directly (as raw binaries) alongside the query to a dedicated Vision-Language Model. The VLM executes zero-shot structural reasoning over the raw layout.

## 2. Design Choices

### 2.1 Dataset: The ColPali Architecture Research Paper (arxiv: 2407.01449)
For testing multi-modal intelligence, benchmarking on standard plain-text PDFs is insufficient. The official ColPali Computer Vision research paper was carefully selected as it deliberately stresses standard text-based RAG pipelines:
* **Spatial Complexity:** It contains multi-tiered performance benchmark tables, dense nested mathematical formulas, and complex data pipeline schematics (Visual Retrieval block diagrams, OCR vs ViT comparisons).
* **Typographical Noise:** Produced via LaTeX multi-column formatting, the document creates subtle visual boundaries that cause catastrophic failure cascades in naive PDF-to-text algorithms like `PyPDF2`.

### 2.2 VLM Selection: Gemini 2.5 Flash (`google-genai` SDK)
Google's advanced `gemini-2.5-flash` natively supports massive multimodal payloads. Because our RAG context window injects multi-megabyte visual page renderings directly into the generation pipeline, a model natively trained for cross-modal interplay and OCR-less layout comprehension was strict criteria. It provided an optimal balance between extreme visual accuracy and near real-time token streaming.

## 3. Benchmarks & Evaluation Strategy
To rigorously test the system without requiring fine-tuning, the `evaluate.py` suite injects exactly 9 queries spread across three unique multi-modal domains.

### 3.1 Test Matrix
1. **Text Queries (3):** Probing semantic accuracy on base narrative text (e.g., retrieving the architectural differences of late-interaction models).
2. **Table Queries (3):** Evaluating cross-cellular logic across grids (e.g., matching strict NDCG@5 numerical scores for specific benchmark datasets natively from the tables).
3. **Diagram Queries (3):** Extracting physical mapping and spatial topology (e.g., identifying the specific Vision Language Model utilized as the base encoder merely by looking at the architecture map flowchart).

### 3.2 Evaluation Results
* **Accuracy & Faithfulness:** Hallucinations were functionally zeroed. Because the retriever dynamically routes the raw image patch into the VLM, the answer strictly reflects the visible data bounds. As observed in testing, if the system fails to retrieve the correct diagram, it defaults to a truthful null-response (*"I cannot answer this based on the provided pages"*).
* **Multi-Modal Coverage Effectiveness:** The unified architecture proved successful. The exact same embedding logic used to detect a string of text succeeded seamlessly at retrieving architectural blueprints and extracting tabular scores without necessitating branching logic or separate chart-extraction OCR algorithms.

## 4. Key Observations & System Trade-Offs

### 4.1 System Optimizations: Fast-Reload Bypassing
Due to the computational intensity of Vision Transformers natively crunching multi-page PDFs (which is drastically slower on CPU-fallback devices without dedicated CUDA acceleration), a persistent caching mechanism was introduced into the Streamlit Web UI. Rather than forcing a costly recalculation upon every server reload, the system automatically detects pre-computed `.byaldi` persistent indexing directories, providing the user with an "Instant Bypass Fast-Load" button to directly mount the vector space in milliseconds. 

### 4.2 Strengths Highlighted
* **Universal Domain Agnosticism:** The pipeline treats a densely packed data table exactly the same as a single paragraph. As a developer, the immense headache of tuning overlapping heuristic character separators or regex chunking logic vanishes completely.
* **Source Attribution Superiority:** Returning the exact images bounded by the query provides an ironclad UX for the user, allowing instantaneous visual verification of the LLM's claims directly embedded alongside the chat interface.

### 4.3 Limitations & Tradeoffs Observed
* **Compute Tax (Ingestion):** Visually embedding documents is astronomically slower than standard string embedding without hardware acceleration.
* **Context Bleeding (Page Edges):** If a table or paragraph is split vertically across the transition boundary of two pages, pure visual retrieval has no implicit overlapping cross-page context (unlike sliding text windows), potentially causing the model to miss trailing clauses.

---
*Developed utilizing `byaldi` (ColPali API), `pdf2image`, `Streamlit`, and the modern `google-genai` SDK.*
