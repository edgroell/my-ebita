# My EBITA

An AI Financial Sidekick. My EBITA stands for Earnings Beat Indicator & Text Analyzer.

This application is designed for the discerning investor who wants to look past the numbers. It provides a simple, clean interface to acquire earnings call transcripts and analyze them with Mistral. The report provides a concise look at management sentiment, confidence, key topics, and potential red flags.

![alt text](static/images/image.png)

## Installation

To install this app, simply clone the repository and install the dependencies in requirements.txt using `pip`

```bash
   pip install -r requirements.txt
```

You'll also need to configure API keys in a `.env` file. Set `ALPHA_VANTAGE_API_KEY` for company lookup and transcript acquisition, and `MISTRAL_API_KEY` for analysis, chatbot responses, and transcript embeddings for RAG retrieval. `STAAN_API_KEY` (available from [staan.ai](https://staan.ai)) is optional and enables the chatbot's web-search tool; without it, transcript search remains available but web search is not.

## Usage

_The app is currently a local Flask application, not publicly deployed._

**#TODO URL if deployed**

To use this app, run the following command `python app.py`
> - The app supports multiple users with individual analysis reports. You will be prompted to log in or register a new account.
> - The core of the app is the Dashboard, where you can acquire new earnings call transcripts and run your analysis.
- Saved transcripts are grouped by ticker. Use **Check Qx YYYY** to check the fiscal quarter after that ticker's latest saved transcript. Each check makes one Alpha Vantage transcript request and does not repeat company-profile or logo lookups.
- Checks are user-triggered; if a transcript is not available yet, you can retry later. When one is found, the app saves it and automatically generates an AI report.

Acquiring a Transcript
> - On the dashboard, search for a company by name or ticker, select the matching exchange-specific symbol, and choose a Fiscal Year and Fiscal Quarter. You can also enter a ticker directly.
> - Company names and logos are cached locally after lookup so they can be reused without repeating those Alpha Vantage requests.
> - If a transcript already exists, you will be notified and can proceed to analysis.
> - Transcripts are stored and can be viewed or deleted from the dashboard.

Running an AI Analysis
> - To analyze a saved transcript manually, use its "Analyze" action or enter its Transcript ID into the "Analyze Transcript" form.
> - The app will then send the transcript to Mistral and save its analysis as a report.
> - Analysis reports are stored per user and can be viewed or deleted from the dashboard.
> - Each report has its own persistent chatbot conversations. The report chat lists previous conversations, and replies use up to the six most recent completed exchanges in the selected conversation as context.
> - Conversation search defaults to the current report. When "My transcripts" is enabled, the agent can search the user's other transcripts for cross-call comparisons.
> - The dashboard chatbot has a separate persistent history and searches across all transcripts owned by the signed-in user.
> - Both chat panels start hidden and provide Show/Hide Chat and Show/Hide History controls. Conversation actions let you rename, download, or delete a conversation.

## Project Status

As of _29-NOV-2026_, project is: _MVP_

## API Documentation

Interactive API documentation is available at `/api/docs` when running the application locally.

The API provides comprehensive endpoints for:
- **Authentication** - User login, logout, and registration
- **Transcripts** - Fetch, retrieve, and delete earnings call transcripts
- **Analysis** - Run AI analysis and manage reports
- **Chatbot** - Report-scoped and dashboard-wide conversational AI with persistent history
- **User** - Profile and statistics management

### Key Endpoints

- `POST /api/v1/companies/search` - Search for a company or ticker
- `POST /api/v1/acquire_transcript` - Acquire a transcript
- `POST /api/v1/analysis` - Run AI analysis on a transcript
- `GET /api/v1/reports/{report_id}/chat/conversations` - List conversations for an analysis report
- `POST /api/v1/reports/{report_id}/chat/conversations` - Create a conversation for an analysis report
- `GET /api/v1/chat/conversations/{conversation_id}` - Load a conversation and its messages
- `PATCH /api/v1/chat/conversations/{conversation_id}` - Rename a conversation or set its search scope
- `DELETE /api/v1/chat/conversations/{conversation_id}` - Delete a conversation and its messages
- `POST /api/v1/chat` - Send a message (`conversation_id` and `message` required; 20 req/min)
- `GET /api/v1/chat/conversations/{conversation_id}/export` - Download a conversation as JSON
- `GET /api/v1/dashboard/chat/conversations` - List dashboard-wide conversations
- `POST /api/v1/dashboard/chat/conversations` - Create a dashboard-wide conversation
- `GET /api/v1/dashboard/chat/conversations/{conversation_id}` - Load a dashboard conversation and its messages
- `PATCH /api/v1/dashboard/chat/conversations/{conversation_id}` - Rename a dashboard conversation
- `DELETE /api/v1/dashboard/chat/conversations/{conversation_id}` - Delete a dashboard conversation and its messages
- `POST /api/v1/dashboard/chat` - Search all transcripts owned by the user
- `GET /api/v1/dashboard/chat/conversations/{conversation_id}/export` - Download a dashboard conversation as JSON

New conversations are automatically titled from the first exchange. Report and dashboard chats have separate histories; dashboard chat searches all transcripts owned by the signed-in user. Use each conversation's actions to rename, download, or delete it.

Protected API endpoints and pages require authentication. Public routes include `/`, `/api/v1/status`, `/login`, and `/register`.

## Roadmap

✅ app.py & frontend updates
✅ pydantic_ai agent bot
✅ user profile page
✅ download report feature
✅ Log and API limits
✅ API Docs
✅ LangFuse integration
✅ Persistent chatbot conversations
✅ Dashboard-wide chatbot and transcript search
✅ Staan web-search integration

Elevate dashboard agentic chatbot to actual agent being able to look for transcript and run the analysis.

## Acknowledgements

A special thanks to the entire team at Masterschool, and especially to my AI Mentor Zisis Batzos, for providing the guidance (and the patience) in building this app.

## Contributing

I welcome any contributions! If you'd like to contribute to this project, please reach out to [email@edgroell.com](mailto:email@edgroell.com)