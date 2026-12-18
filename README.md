# MarketMind X – AI-Powered Marketing Budget Optimization

**HackerRank Orchestrate – December 2026**

An intelligent marketing decision-support system that helps marketing agencies optimize campaign budgets using historical performance data, campaign objectives, eligibility constraints and evidence-based recommendations.

## Project Overview

MarketMind X is an AI-powered marketing allocation and optimization system developed for the HackerRank Orchestrate December 2026 hackathon.

The system analyzes campaign performance, understands client objectives, evaluates advertising opportunities and recommends how remaining marketing budgets should be allocated.

It combines deterministic decision-making, data analytics and AI-assisted reasoning to produce structured, evidence-based campaign recommendations.

## Problem Statement

Marketing agencies manage multiple client campaigns with limited budgets, different business objectives and performance constraints.

The challenge is to determine:

- Which advertisements should receive additional funding?
- Which platforms and placements are suitable?
- How much budget should be allocated?
- Which performance metrics need protection?
- When should the system recommend further experimentation instead of making an unsupported decision?

MarketMind X addresses these challenges through an automated campaign allocation and decision-support workflow.

## Key Features

- **Campaign Analytics:** Analyzes campaign performance and historical data.
- **Budget Optimization:** Ranks eligible allocation opportunities and recommends budget distribution.
- **Decision Intelligence:** Generates structured recommendations based on campaign objectives and available evidence.
- **Request Understanding:** Interprets incoming allocation requests using a deterministic request-understanding layer.
- **Evidence-Based Decisions:** Uses available historical performance evidence to support recommendations.
- **Query Service:** Provides read-only access to case information and allocation explanations.
- **Dashboard:** Provides a visual interface for exploring campaign insights and allocation results.
- **Testing and Validation:** Includes automated tests and output validation.

## System Architecture

The project is organized into the following major components:

| Component | Responsibility |
|---|---|
| Data Foundation | Data preparation and access |
| Analytics Engine | Campaign performance analysis |
| Optimizer | Allocation candidate ranking and budget optimization |
| Decision Agent | Decision-making and recommendation generation |
| Request Understanding | Structured interpretation of requests |
| Query Service | Read-only case and allocation information |
| Dashboard | Visual representation of system results |
| Tests | Functional and validation testing |

## Technology Stack

- **Programming Language:** Python
- **Backend:** Flask
- **Data Processing:** Pandas, NumPy
- **AI Integration:** Hybrid LLM and deterministic processing
- **Testing:** Pytest
- **Version Control:** Git and GitHub

## Project Structure

```text
hackerrank-orchestrate-december26/
│
├── code/
│   ├── data_foundation.py
│   ├── analytics.py
│   ├── optimizer.py
│   ├── decision_agent.py
│   ├── request_understanding.py
│   ├── query_service.py
│   └── tests/
│
├── dashboard_backup/
├── marketmind_dashboard/
├── dataset/
│
├── README.md
├── SUBMISSION.md
├── AGENTS.md
├── .gitignore
└── requirements.txt
```

*Note: The structure above is representative. Refer to the actual repository for the complete file listing.*

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Shivani160207/MarketMind-X.git
```

### 2. Navigate to the project directory

```bash
cd MarketMind-X/hackerrank-orchestrate-december26
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure environment variables

Create a local `.env` file for any required credentials. Never commit API keys or private credentials.

### 7. Run the application

Use the appropriate entry point and execution command documented in the corresponding application directory.

## Testing and Validation

The project underwent iterative development and functional testing.

Validation included:

- Unit testing of individual components.
- Optimizer and allocation logic testing.
- Decision-agent testing.
- Query-service testing.
- Output format and data validation.
- Integration testing.

**Recorded test result:** 87 tests passed during the final development validation.

**Recorded output validation:** 500 allocation records.

## Development Approach

The implementation followed an iterative engineering approach:

1. Data foundation and project setup.
2. Analytics and performance evaluation.
3. Budget optimization.
4. Decision-agent implementation.
5. Deterministic request understanding.
6. Allocation refinement.
7. Query-service implementation.
8. Testing, debugging and output validation.

## Future Enhancements

- Advanced campaign performance forecasting.
- More comprehensive interactive analytics.
- Improved explainability of budget allocation decisions.
- Real-time campaign performance integration.
- Production-ready deployment with authentication and monitoring.

## Hackathon

**Event:** HackerRank Orchestrate – December 2026  
**Project:** MarketMind X  
**Category:** AI Agents and Marketing Optimization

## Author

**Shivani Ballani**

GitHub: [Shivani160207](https://github.com/Shivani160207)

---

*MarketMind X demonstrates the application of AI-assisted development, deterministic optimization, data analytics and structured decision-making to marketing budget allocation.*
