# RAG Evaluation System

> An evaluation framework for analyzing and comparing the quality of a Retrieval-Augmented Generation (RAG) pipeline using DeepEval, LangChain, and OpenAI.

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/RAG-LangChain-1C3C3C)
![DeepEval](https://img.shields.io/badge/Evaluation-DeepEval-147D64)
![OpenAI](https://img.shields.io/badge/Models-OpenAI-412991?logo=openai&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![uv](https://img.shields.io/badge/Packages-uv-DE5FE9)

The **RAG Evaluation System** is a project for evaluating a document-based Retrieval-Augmented Generation pipeline using DeepEval. It uses a research paper about penguins, [`Penguins_ACL.pdf`](pdfs/Penguins_ACL.pdf), as its knowledge source and a dataset of 20 question-and-answer pairs to evaluate generated responses.

The project implements a LangChain-based RAG pipeline using OpenAI embeddings and GPT-4o, evaluates its outputs across four metrics, and provides a Streamlit dashboard for comparing saved evaluation runs.

The primary focus is understanding RAG response quality and investigating how retrieval configuration, particularly the number of retrieved document chunks (`k`), relates to evaluation performance.

![Streamlit dashboard showing saved RAG evaluation results](screenshots/screenshot_1.png)

## Contents

- [Project Overview](#1-project-overview)
- [Project Objectives](#2-project-objectives)
- [Technology Stack](#3-technology-stack)
- [System Architecture](#4-system-architecture)
- [Evaluation Metrics](#5-evaluation-metrics)
- [Retrieval Experiments](#6-retrieval-experiments)
- [Evaluation Results](#7-evaluation-results)
- [Streamlit Dashboard](#8-streamlit-dashboard)
- [Project Structure](#9-project-structure)
- [Installation and Setup](#10-installation-and-setup)
- [Running the Project](#11-running-the-project)
- [Implementation Considerations](#12-implementation-considerations)
- [Current Limitations](#13-current-limitations)
- [Future Improvements](#14-future-improvements)
- [Conclusion](#15-conclusion)

---

## 1. Project Overview

The RAG Evaluation System is designed to evaluate the performance and response quality of a Retrieval-Augmented Generation pipeline.

The project implements a document-based RAG system using LangChain and OpenAI and evaluates its outputs using the DeepEval evaluation framework.

The system uses a research paper about penguins (`Penguins_ACL.pdf`) as its knowledge source. An evaluation dataset containing 20 questions and their corresponding expected answers is used to test the RAG pipeline.

The primary objective is to investigate how retrieval configuration, particularly the number of retrieved document chunks (`k`), influences RAG response quality.

Three evaluation runs are maintained for the intended retrieval configurations:

| Experiment | Intended retrieval configuration |
|---|---:|
| Experiment V1 | k = 3 |
| Experiment V2 | k = 1 |
| Experiment V3 | k = 2 |

The evaluation results are stored in JSONL files and presented through an interactive Streamlit dashboard for comparison and analysis.

**Data validation note:** The current saved evaluation summaries report `retriever_k = 3` for all three runs, despite their experiment labels indicating different retrieval configurations. The actual configurations must be verified against the original execution outputs before interpreting these runs as a valid comparison of k=1, k=2, and k=3.

## 2. Project Objectives

The main objectives of this project are:

- Build a functional RAG pipeline using LangChain.
- Extract and process information from PDF documents.
- Generate vector embeddings using OpenAI embedding models.
- Retrieve relevant document chunks based on user queries.
- Generate context-aware answers using an LLM.
- Evaluate RAG responses using DeepEval.
- Analyze answer relevancy, faithfulness, contextual relevancy, and correctness.
- Experiment with different retrieval configurations.
- Store evaluation results for future comparison.
- Visualize evaluation results through an interactive Streamlit dashboard.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12+ | Core programming language |
| LangChain | RAG pipeline and agent implementation |
| OpenAI GPT-4o | LLM-based answer generation |
| OpenAI text-embedding-3-large | Text embedding generation |
| DeepEval | RAG evaluation framework |
| PyMuPDF | PDF text extraction |
| InMemoryVectorStore | Vector storage and similarity search |
| Streamlit | Interactive evaluation dashboard |
| Plotly | Interactive charts for comparing evaluation scores |
| Pydantic | Structured response representation |
| uv | Python dependency and environment management |

## 4. System Architecture

The project consists of two primary workflows:

1. **RAG Pipeline:** Document ingestion, indexing, information retrieval, and answer generation.
2. **Evaluation Pipeline:** Dataset execution, metric calculation, result storage, summary generation, and visualization.

### 4.1 Architecture Diagram

```mermaid
flowchart TB

    subgraph RAG["RAG Pipeline"]
        PDF["Penguins_ACL.pdf"]
        Reader["PDF Text Extraction<br/>PyMuPDF"]
        Index["Document Indexing"]
        Embed["OpenAI Embeddings<br/>text-embedding-3-large"]
        Store["InMemoryVectorStore"]

        Query["Evaluation Question"]
        Agent["LangChain Agent<br/>GPT-4o"]
        Tool["collecting_info<br/>Retrieval Tool"]
        Retrieve["Similarity Search<br/>Top-k Chunks"]
        Answer["Generated Answer + Retrieved Context"]

        PDF --> Reader
        Reader --> Index
        Index --> Embed
        Embed --> Store

        Query --> Agent
        Agent --> Tool
        Tool --> Retrieve
        Store --> Retrieve
        Retrieve --> Agent
        Agent --> Answer
    end

    subgraph EVAL["Evaluation Pipeline"]
        Dataset["Evaluation Dataset<br/>20 Q&A Pairs"]
        Runner["Evaluation Runner"]
        Results["RAG Outputs"]
        Metrics["DeepEval Metrics"]
        Scored["Scored Evaluation Results"]
        Summary["Evaluation Summary"]
        Dashboard["Streamlit Dashboard"]

        Dataset --> Runner
        Answer --> Runner
        Runner --> Results
        Results --> Metrics
        Metrics --> Scored
        Scored --> Summary
        Summary --> Dashboard
    end
```

### 4.2 RAG Pipeline Workflow

**Step 1: Document Loading**

The source PDF is processed using PyMuPDF to extract its textual content.

Implementation: [`RAG1/file_reader.py`](RAG1/file_reader.py)

**Step 2: Document Indexing**

The extracted content is prepared as documents and embedded using OpenAI's `text-embedding-3-large` embedding model.

The resulting embeddings are stored in LangChain's `InMemoryVectorStore`.

Implementation: [`RAG1/indexing.py`](RAG1/indexing.py)

**Step 3: Information Retrieval**

A retrieval tool named `collecting_info` performs similarity search against the vector store.

The retriever uses the configurable `k` parameter to determine how many relevant document chunks are returned.

Implementation: [`RAG1/tools.py`](RAG1/tools.py)

**Step 4: Answer Generation**

A LangChain agent powered by GPT-4o uses the retrieval tool to obtain relevant information and generate an answer.

The response contains:

- The generated answer.
- The retrieved context used to generate the answer.

Implementation: [`RAG1/agent.py`](RAG1/agent.py)

### 4.3 Evaluation Pipeline Workflow

**Step 1: Evaluation Dataset**

The system uses [`eval_dataset.jsonl`](eval_dataset.jsonl), containing 20 questions and their corresponding expected answers.

**Step 2: RAG Execution**

The evaluation runner processes each question through the same RAG pipeline and stores the generated answers and retrieved contexts.

**Step 3: Metric Evaluation**

DeepEval evaluates the generated responses using four evaluation metrics.

**Step 4: Result Storage**

Individual evaluation results are saved in JSONL files containing the evaluation outputs and scores.

**Step 5: Evaluation Summary**

The summary scripts calculate average metric scores across the evaluation dataset.

**Step 6: Visualization**

The Streamlit dashboard reads the saved experiment summaries and presents comparative evaluation results through interactive visualizations.

## 5. Evaluation Metrics

The project uses four evaluation metrics to measure different aspects of RAG performance.

| Metric | DeepEval Implementation | What It Evaluates |
|---|---|---|
| Answer Relevancy | `AnswerRelevancyMetric` | Whether the generated answer addresses the user's question |
| Faithfulness | `FaithfulnessMetric` | Whether the generated answer is supported by the retrieved context |
| Contextual Relevancy | `ContextualRelevancyMetric` | Whether the retrieved context is relevant to the input question |
| Correctness | `GEval` | Whether the generated answer is factually correct compared with the expected answer |

### 5.1 Answer Relevancy

Evaluates whether the generated response appropriately addresses the input question.

A higher score indicates that the response is more relevant to the question.

**Inputs:**
- Input question
- Actual generated answer

### 5.2 Faithfulness

Evaluates whether the generated answer is grounded in the retrieved context rather than containing unsupported information.

A higher score indicates stronger alignment between the generated answer and its supporting context.

**Inputs:**
- Actual generated answer
- Retrieved context

### 5.3 Contextual Relevancy

Evaluates whether the retrieved context contains information relevant to answering the input question.

A higher score indicates that the retrieval process provides more useful context.

**Inputs:**
- Input question
- Retrieved context

### 5.4 Correctness

Uses DeepEval's `GEval` metric to assess the factual correctness of generated answers against reference answers using defined evaluation criteria.

**Inputs:**
- Input question
- Actual generated answer
- Expected answer

### 5.5 Evaluation Threshold

The evaluation scripts use a threshold of `0.7` for the configured metrics.

The threshold represents the minimum score required for an individual test case to pass the corresponding metric's evaluation criteria.

Metric scores are not absolute guarantees of correctness because LLM-based evaluation can introduce variability.

## 6. Retrieval Experiments

An important objective of this project is to investigate how the number of retrieved document chunks affects RAG performance.

The `k` parameter controls the number of document chunks returned by similarity search.

The project maintains three experiment versions:

| Experiment | Intended k Value | Summary File |
|---|---:|---|
| Experiment V1 | 3 | `experiment_v1.jsonl` |
| Experiment V2 | 1 | `experiment_v2.jsonl` |
| Experiment V3 | 2 | `experiment_v3.jsonl` |

All three experiments use the same RAG implementation. The experiment folders maintain separate execution scripts and saved evaluation results.

### Why Experiment with k?

Changing the number of retrieved chunks can influence:

- The amount of information supplied to the LLM.
- The relevance of the retrieved context.
- The presence of unnecessary or unrelated information.
- The faithfulness of the generated answer.
- The correctness of the generated response.

The objective is to understand how different retrieval configurations relate to the quality of generated answers.

**Experimental consideration:** For a scientifically meaningful comparison, the actual retrieval configuration and experiment metadata must accurately reflect the k value used during each run. Other experimental settings should also remain consistent.

## 7. Evaluation Results

The following table represents the currently saved evaluation summaries. Each result is an average across the 20 evaluation cases.

| Metric | V1 (k3 label) | V2 (k1 label) | V3 (k2 label) |
|---|---:|---:|---:|
| Answer Relevancy | 0.988 | 1.000 | 1.000 |
| Faithfulness | 1.000 | 1.000 | 1.000 |
| Contextual Relevancy | 0.733 | 0.781 | 0.787 |
| Correctness | 0.900 | 0.915 | 0.890 |

> **Data validation warning:** The saved summaries currently report `retriever_k = 3` for all three experiments. Therefore, these results should be treated as a comparison of saved evaluation summaries, not as verified evidence of the effect of changing k from 1 to 2 or 3.

### Initial Observations

Based on the currently saved metric values:

- All three runs achieved high answer relevancy and faithfulness scores.
- Experiment V3 recorded the highest contextual relevancy score of `0.787`.
- Experiment V2 recorded the highest correctness score of `0.915`.
- Contextual relevancy is comparatively lower than the other metrics, making retrieval quality an important area for further investigation.

These observations describe the saved scores only. They do not establish that a particular k value caused the differences.

The scores are saved evaluation snapshots and are not guaranteed to be identical across future runs because DeepEval uses LLM-based judges.

## 8. Streamlit Dashboard

The project includes an interactive dashboard built using Streamlit and Plotly to visualize and compare saved evaluation experiments.

Run the dashboard from the repository root:

```bash
uv run streamlit run dashboard.py
```

### Dashboard Features

**1. Interactive Run Comparison**

Filter which saved evaluation runs appear in the comparison.

The dashboard provides:
- A grouped bar chart displaying aggregate metric scores on a fixed 0-to-1 scale.
- A heatmap providing a compact view of metric scores across experiments.

**2. Saved Data and Metric Leaders**

View the underlying summary values and identify the highest recorded score and score range for each metric among the selected runs.

Tied best scores list all matching experiments.

**3. Experiment Inspector**

Inspect an individual evaluation run, including:
- Recorded retriever configuration.
- Number of evaluation test cases.
- Individual aggregate metric scores.

**Dashboard data note:** The dashboard visualizes aggregate values from the saved experiment summaries. It does not display per-test-case score distributions or calculate statistical significance.

All current summaries record `retriever_k = 3`, so the dashboard should not be interpreted as evidence of the effect of changing k.

### Dashboard Screenshots

**Experiment Comparison**

![Evaluation dashboard](screenshots/Comparision_graph.png)

**Metric Comparison Chart**

![Metric comparison](screenshots/HeatMap.png)

**Experiment Inspector**

![Experiment inspector](screenshots/screenshot_2.png)

**Best Score by Metric**

![Best metric scores](screenshots/Screenshot_3.png)

## 9. Project Structure

```text
RAG_Evaluation_System/
│
├── RAG1/
│   ├── agent.py
│   ├── tools.py
│   ├── indexing.py
│   ├── file_reader.py
│   ├── prompts.py
│   └── objects.py
│
├── pdfs/
│   └── Penguins_ACL.pdf
│
├── single_tests/
│   ├── test_single_eval_answer_relevancy.py
│   ├── test_single_eval_faithfulness.py
│   ├── test_single_eval_context_relevancy.py
│   └── test_single_eval_correctness.py
│
├── versions/
│   ├── v1/
│   │   ├── eval_runner1.py
│   │   ├── eval_all_metrics1_fast.py
│   │   └── evaluation_summary1.py
│   │
│   ├── v2/
│   │   ├── eval_runner2.py
│   │   ├── eval_all_metrics2_fast.py
│   │   └── evaluation_summary2.py
│   │
│   └── v3/
│       ├── eval_runner3.py
│       ├── eval_all_metrics3_fast.py
│       └── evaluation_summary3.py
│
├── screenshots/
│
├── eval_dataset.jsonl
├── experiment_v1.jsonl
├── experiment_v2.jsonl
├── experiment_v3.jsonl
│
├── dashboard.py
├── compare_experiments.py
├── save_experiment.py
├── main.py
│
├── pyproject.toml
├── uv.lock
└── README.md
```

**Note:** The tree shows the main documented files. Each `versions/vN/` folder also contains its saved evaluation outputs and other experiment artifacts.

### Important Files

| File | Purpose |
|---|---|
| `RAG1/agent.py` | LangChain agent and `ask(question)` entry point |
| `RAG1/tools.py` | Retrieval tool and active `k` setting |
| `RAG1/indexing.py` | PDF chunk embedding and in-memory vector store setup |
| `RAG1/file_reader.py` | PDF text extraction helper |
| `RAG1/prompts.py` | System prompt for the RAG assistant |
| `RAG1/objects.py` | Pydantic response schema |
| `eval_dataset.jsonl` | Evaluation questions and expected answers |
| `dashboard.py` | Streamlit evaluation dashboard |
| `compare_experiments.py` | Helper script for comparing saved experiments |
| `save_experiment.py` | Helper script for writing evaluation summaries |
| `pyproject.toml` | Project dependencies and configuration |
| `uv.lock` | Locked dependency versions |

The `versions/v1/`, `versions/v2/`, and `versions/v3/` folders are not separate RAG implementations. Each runner imports the same `RAG1.agent.ask` function. They maintain separate evaluation scripts and saved run outputs.

## 10. Installation and Setup

### Prerequisites

| Requirement | Purpose |
|---|---|
| Python 3.12 or higher | Run the project |
| uv | Dependency and environment management |
| OpenAI API key | Embeddings, answer generation, and LLM-based evaluation |

### Step 1: Clone the Repository

```bash
git clone <your-repository-url>
cd RAG_Evaluation_System
```

### Step 2: Install Dependencies

Run the following command from the repository root:

```bash
uv sync
```

This installs the project dependencies using the configuration and lockfile.

### Step 3: Configure Environment Variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

Keep your API key private. Do not commit the `.env` file to GitHub.

### Step 4: Inspect a Saved Evaluation Run

To inspect an existing saved run without making API calls:

```bash
cd versions/v2
uv run python evaluation_summary2.py
cd ../..
```

The same approach can be used with `versions/v1/` or `versions/v3/`.

## 11. Running the Project

All commands in this section should be executed from the repository root unless stated otherwise.

### A. Run Individual Metric Tests

The project includes standalone examples for testing individual DeepEval metrics.

**Answer Relevancy**

```bash
uv run --env-file .env python single_tests/test_single_eval_answer_relevancy.py
```

**Faithfulness**

```bash
uv run --env-file .env python single_tests/test_single_eval_faithfulness.py
```

**Contextual Relevancy**

```bash
uv run --env-file .env python single_tests/test_single_eval_context_relevancy.py
```

**Correctness**

```bash
uv run --env-file .env python single_tests/test_single_eval_correctness.py
```

### B. Execute a Complete Evaluation Run

The following commands demonstrate the execution of the V3 script set.

**Step 1: Generate RAG Responses**

```bash
uv run --env-file .env python versions/v3/eval_runner3.py
```

The runner processes the 20 evaluation questions through the RAG pipeline and saves the generated responses and retrieved contexts.

**Step 2: Evaluate Generated Responses**

```bash
uv run --env-file .env python versions/v3/eval_all_metrics3_fast.py
```

This script evaluates the generated responses using the configured DeepEval metrics and saves the scored results.

The `*_fast.py` scripts use `deepeval.evaluate(...)` to batch evaluation and write the evaluated outputs.

**Step 3: Generate Evaluation Summary**

```bash
uv run python versions/v3/evaluation_summary3.py
```

The summary script calculates the aggregate metric scores for the evaluation run.

The same execution pattern can be used with V1 and V2 by changing the script paths.

When commands are executed from the repository root, generated `resultsN.jsonl` and `evaluated_resultsN.jsonl` files are written to the root directory. The checked-in saved copies are maintained under their corresponding `versions/vN/` folders.

### C. Change Retrieval Configuration

The retrieval size is configured in:

```text
RAG1/tools.py
```

For example:

```python
docs = vectore_store.similarity_search(query, k=2)
```

Change the value of `k` to experiment with different retrieval configurations.

After changing the configuration:

1. Run the evaluation runner again.
2. Evaluate the generated responses.
3. Generate the updated evaluation summary.
4. Verify that the recorded `retriever_k` value matches the configuration actually used.
5. Save the results under the corresponding experiment version.

Ensure that the experiment label accurately reflects the retrieval setting.

### D. Launch the Dashboard

Run the following command from the repository root:

```bash
uv run streamlit run dashboard.py
```

The dashboard reads the saved root-level experiment summaries and displays their evaluation results.

## 12. Important Implementation Considerations

- **In-memory vector storage:** The vector store uses `InMemoryVectorStore`, so the indexing workflow must execute when initializing a fresh application process.
- **LLM-based evaluation:** Evaluation scores depend on LLM-based judging and may vary between runs.
- **Dataset scope:** The current evaluation dataset contains 20 question-answer pairs based on one source PDF.
- **Shared RAG implementation:** All experiment versions use the same RAG implementation rather than maintaining separate RAG architectures.
- **Saved dashboard results:** The dashboard displays saved evaluation summaries; it does not independently execute the RAG pipeline or evaluation process.
- **Experiment metadata:** Experiment labels and stored retrieval configurations must remain consistent for reliable comparisons.
- **API usage:** OpenAI API calls are required for embedding generation, answer generation, and LLM-based evaluation. These operations may incur API costs.

## 13. Current Limitations

The project has some limitations that should be considered when interpreting its results:

1. **Limited evaluation dataset:** The evaluation currently covers only 20 question-and-answer pairs.
2. **Single-document corpus:** The RAG pipeline is evaluated using one PDF document.
3. **LLM-based evaluation variability:** DeepEval scores may vary due to the probabilistic nature of LLM-based judging.
4. **In-memory vector storage:** The current vector store does not provide persistent storage between application runs.
5. **Limited experiment scope:** The current experiments primarily focus on retrieval chunk count.
6. **Experiment metadata consistency:** The saved summaries require verification of their recorded retrieval configurations.
7. **Aggregate-only dashboard:** The dashboard compares saved aggregate scores rather than individual test-case distributions or statistical significance.

## 14. Future Improvements

Potential improvements to extend this project include:

- Expand the evaluation dataset with more diverse questions and reference answers.
- Evaluate the RAG pipeline using multiple documents.
- Compare different chunk sizes and chunk overlap configurations.
- Experiment with different embedding models.
- Compare similarity search with alternative retrieval strategies.
- Implement reranking to improve retrieved context quality.
- Introduce retrieval-specific metrics such as Contextual Precision and Contextual Recall.
- Evaluate retrieval quality separately from answer-generation quality.
- Add repeated evaluation runs to study score variability.
- Automate experiment tracking and comparison.
- Introduce persistent vector storage.
- Add automated tests and a reproducible evaluation workflow.

## 15. Conclusion

The RAG Evaluation System demonstrates an end-to-end approach to building and evaluating a Retrieval-Augmented Generation pipeline.

Instead of focusing only on answer generation, the project incorporates multiple evaluation metrics to assess answer relevancy, faithfulness, contextual relevancy, and correctness.

By maintaining evaluation runs, storing metric results, and visualizing performance through a Streamlit dashboard, the project provides a foundation for understanding and improving RAG system quality.

The project also establishes a starting point for further experimentation with retrieval configurations, evaluation datasets, and RAG optimization techniques.

---

**Built with Python, LangChain, OpenAI, DeepEval, and Streamlit.**