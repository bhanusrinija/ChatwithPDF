# Chat With PDF - AI Document Assistant

An intelligent Streamlit application that lets you chat with your PDF documents using Google's Gemini AI. Upload PDFs and ask questions to get accurate, context-aware answers extracted from your documents.

## Features

- **PDF Text Extraction**: Upload multiple PDF files and extract text content
- **AI-Powered Q&A**: Ask questions about your documents and get intelligent responses using Google Gemini
- **Vector Search**: Uses FAISS for efficient semantic search across document chunks
- **Beautiful UI**: Modern, gradient-based chat interface with message bubbles
- **Rate Limit Protection**: Built-in retry mechanisms to handle API rate limits
- **Chat History**: Maintains conversation history throughout your session
- **Batch Processing**: Processes documents in batches to optimize API usage
- **Enhanced Text Processing**: Preserves financial data patterns, dates, and currency formats

## Screenshots

The application features a professional purple gradient interface with:
- Modern chat bubbles for user and AI messages
- Real-time document processing with progress indicators
- Sidebar document manager for easy PDF uploads
- Responsive layout optimized for desktop use

## Prerequisites

- Python 3.7 or higher
- Google AI Studio API key (Gemini API)

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd chatwithpdf-gemini
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root:
```bash
GOOGLE_API_KEY=your_google_api_key_here
```

To get a Google API key:
- Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
- Create a new API key
- Copy and paste it into your `.env` file

## Usage

1. Start the Streamlit application:
```bash
streamlit run app.py
```

2. Open your browser and navigate to the URL shown in the terminal (typically `http://localhost:8501`)

3. Upload PDF files using the sidebar document manager

4. Click "Process Documents" to analyze the PDFs

5. Start asking questions in the chat interface

6. Press Enter or click "Send Message" to get AI-powered answers

## How It Works

1. **Document Processing**:
   - Extracts text from uploaded PDF files
   - Splits text into smaller, manageable chunks (800 characters with 100-character overlap)
   - Preserves important formatting like dates, currency amounts, and account numbers

2. **Vector Store Creation**:
   - Creates embeddings using Google's `embedding-001` model
   - Stores embeddings in a FAISS vector database for fast retrieval
   - Processes documents in batches to respect API rate limits

3. **Question Answering**:
   - Converts user questions into embeddings
   - Performs semantic similarity search to find relevant document chunks
   - Uses Gemini 1.5 Flash model to generate accurate answers based on context

## Technologies Used

- **Streamlit**: Web application framework
- **LangChain**: Framework for building LLM applications
- **Google Gemini AI**: Large language model for text generation
- **FAISS**: Vector database for similarity search
- **PyPDF2**: PDF text extraction
- **Google Generative AI**: Embeddings and chat models

## Project Structure

```
chatwithpdf-gemini/
├── app.py                 # Main application file
├── requirements.txt       # Python dependencies
├── .env                   # Environment variables (API keys)
├── faiss_index/          # Generated vector store (created after processing)
└── README.md             # Project documentation
```

## Configuration

### Chunk Size Settings
The application uses optimized chunk sizes to minimize API calls:
- Chunk size: 800 characters
- Chunk overlap: 100 characters
- Batch size: 10 documents per batch

### Model Settings
- **Embedding Model**: `models/embedding-001`
- **Chat Model**: `gemini-1.5-flash`
- **Temperature**: 0.1 (for more accurate responses)
- **Max Output Tokens**: 2048

## Rate Limit Handling

The application includes built-in protection against API rate limits:
- Automatic retry mechanism with exponential backoff
- Batch processing with delays between requests
- Clear user notifications when limits are reached
- Suggestions for upgrading to higher-tier API plans

## Tips for Best Results

1. **Upload clear, text-based PDFs**: Scanned images may not extract well
2. **Ask specific questions**: More specific queries yield better answers
3. **Wait for processing**: Allow time for the vector store to build
4. **Respect rate limits**: Free tier has limited requests per minute
5. **Process smaller PDFs first**: Test with smaller files to verify functionality

## Troubleshooting

### Rate Limit Errors
- Wait 15-60 minutes before retrying
- Consider upgrading to Gemini Pro API
- Process fewer or smaller PDF files
- Check quota usage in Google AI Studio

### No Text Extracted
- Ensure PDFs contain actual text (not just images)
- Try OCR preprocessing for scanned documents
- Verify PDF files are not corrupted

### Slow Processing
- Reduce the number of PDFs uploaded at once
- Break large PDFs into smaller files
- Check internet connection stability

## Security Notes

- Never commit your `.env` file to version control
- Keep your Google API key confidential
- The `.env` file is included in `.gitignore`
- Use environment variables for all sensitive data

## API Costs

This application uses Google's Gemini API:
- Free tier includes limited requests per minute
- Embedding requests: Limited on free tier
- Text generation: Limited on free tier
- Consider upgrading for production use

For detailed pricing, visit [Google AI Pricing](https://ai.google.dev/pricing)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is open source and available under the MIT License.

## Acknowledgments

- Built with [Streamlit](https://streamlit.io/)
- Powered by [Google Gemini AI](https://deepmind.google/technologies/gemini/)
- Vector search by [FAISS](https://github.com/facebookresearch/faiss)
- LLM framework by [LangChain](https://www.langchain.com/)

## Support

For issues, questions, or suggestions, please open an issue on GitHub or contact the maintainer.

---

Made with ❤️ using Streamlit and Google Gemini AI
