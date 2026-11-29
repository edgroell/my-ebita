# My EBITA

An AI Financial Sidekick. My EBITA stands for Earnings Beat Indicator & Text Analyzer.

This application is designed for the discerning investor who wants to look past the numbers. It provides a simple, clean interface to acquire earnings call transcripts and analyze them with Mistral. The report provides a concise look at management sentiment, confidence, key topics, and potential red flags.

![alt text](static/images/image.png)

## Installation

To install this app, simply clone the repository and install the dependencies in requirements.txt using `pip`

```bash
   pip install -r requirements.txt
```
You'll also need to configure your API keys for the AI models and data acquisition service in a `.env` file. Set `MISTRAL_API_KEY` to enable Mistral analysis, chatbot responses, and transcript embeddings for RAG indexing and retrieval. Set `STAAN_API_KEY` (available from [staan.ai](https://staan.ai)) to enable current web search in the chatbot; without it, the chatbot only searches the earnings-call transcript.

## Usage

_The app is currently a local Flask application, not publicly deployed._

**TODO URL if deployed**

To use this app, run the following command `python app.py`
> - The app supports multiple users with individual analysis reports. You will be prompted to log in or register a new account.
> - The core of the app is the Dashboard, where you can acquire new earnings call transcripts and run your analysis.

Acquiring a Transcript
> - On the dashboard, search for a company by name or ticker, select the matching exchange-specific symbol, and choose a Fiscal Year and Fiscal Quarter. You can also enter a ticker directly.
> - Company names and logos are cached locally after lookup so they can be reused without repeating those Alpha Vantage requests.
> - If a transcript already exists, you will be notified and can proceed to analysis.
> - Transcripts are stored and can be viewed or deleted from the dashboard.

Running an AI Analysis
> - Once a transcript is acquired, enter its Transcript ID into the "Analyze Transcript" form.
> - The app will then send the transcript to Mistral and save its analysis as a report.
> - Analysis reports are stored per user and can be viewed or deleted from the dashboard.
> - Each report has its own persistent chatbot conversations. The report chat lists previous conversations, and replies use up to the six most recent completed exchanges in the selected conversation as context.
> - Conversation search defaults to the current report. When "My transcripts" is enabled, the agent can search the user's other transcripts for cross-call comparisons.

## Project Status

As of _21-NOV-2026_, project is: _MVP_

## API Documentation

Interactive API documentation is available at `/api/docs` when running the application locally.

The API provides comprehensive endpoints for:
- **Authentication** - User login, logout, and registration
- **Transcripts** - Fetch, retrieve, and delete earnings call transcripts
- **Analysis** - Run AI analysis and manage reports
- **Chatbot** - Conversational AI with conversation history
- **User** - Profile and statistics management

### Key Endpoints

- `POST /api/v1/transcripts/fetch` - Fetch new transcript
- `POST /api/v1/analysis/run` - Run AI analysis
- `GET /api/v1/reports/{report_id}/chat/conversations` - List conversations for an analysis report
- `POST /api/v1/reports/{report_id}/chat/conversations` - Create a conversation for an analysis report
- `GET /api/v1/chat/conversations/{conversation_id}` - Load a conversation and its messages
- `PATCH /api/v1/chat/conversations/{conversation_id}` - Rename a conversation or set its search scope
- `DELETE /api/v1/chat/conversations/{conversation_id}` - Delete a conversation and its messages
- `POST /api/v1/chat` - Send a message (`conversation_id` and `message` required; 20 req/min)
- `GET /api/v1/chat/conversations/{conversation_id}/export` - Download a conversation as JSON

New conversations are automatically titled from the first exchange. Use the per-conversation actions in the report chat to rename, download, or delete a conversation.

All endpoints require authentication except `/login` and `/register`.

## Room for Improvement

✅ app.py & frontend updates
✅ pydantic_ai agent bot
✅ user profile page
✅ download report feature
✅ Log and API limits
✅ API Docs
✅ LangFuse integration
✅ Persistent chatbot conversations

-> Moving web search agent tool to staan

## Acknowledgements

A special thanks to the entire team at Masterschool, and especially to my AI Mentor Zisis Batzos, for providing the guidance (and the patience) in building this app.

## Contributing

I welcome any contributions! If you'd like to contribute to this project, please reach out to [email@edgroell.com](mailto:email@edgroell.com)