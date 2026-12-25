import { useState } from 'react';
import './App.css';

function App() {
  const [file, setFile] = useState(null);
  const [filename, setFilename] = useState('');
  const [message, setMessage] = useState('');
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState('');
  const [sources, setSources] = useState([]);
  const [loading, setLoading] = useState(false);

  const uploadPDF = async () => {
    if (!file) {
      setMessage('Please select a PDF file first.');
      return;
    }

    const formData = new FormData();
    formData.append('file', file);

    try {
      setMessage('Uploading PDF...');

      const response = await fetch('http://127.0.0.1:8000/upload', {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || 'Upload failed');
      }

      setFilename(data.filename);
      setMessage('PDF uploaded successfully!');
      setAnswer('');
      setSources([]);
    } catch (error) {
      setMessage(error.message);
    }
  };

  const askQuestion = async () => {
    if (!question.trim()) {
      setAnswer('Please enter a question.');
      return;
    }

    try {
      setLoading(true);
      setAnswer('');
      setSources([]);

      const response = await fetch('http://127.0.0.1:8000/ask', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          question: question,
          filename: filename,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || 'Unable to get answer');
      }

      setAnswer(data.answer);
      setSources(data.sources || []);
    } catch (error) {
      setAnswer(error.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      <header>
        <h1>AI Document Assistant</h1>
        <p>Upload your PDF and get instant answers using AI.</p>
      </header>

      <main>
        <section className="upload-section">
          <h2>Upload Your Document</h2>

          <input
            type="file"
            accept=".pdf,application/pdf"
            onChange={(e) => {
              setFile(e.target.files[0]);
              setFilename('');
              setMessage('');
            }}
          />

          <button onClick={uploadPDF}>Upload PDF</button>

          {message && <p>{message}</p>}
          {filename && <p>Uploaded file: {filename}</p>}
        </section>

        <section className="question-section">
          <h2>Ask a Question</h2>

          <input
            type="text"
            placeholder="Ask something about your document..."
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') askQuestion();
            }}
            disabled={!filename || loading}
          />

          <button
            onClick={askQuestion}
            disabled={!filename || loading}
          >
            {loading ? 'Thinking...' : 'Ask AI'}
          </button>
        </section>

        <section className="answer-section">
          <h2>AI Answer</h2>

          {loading ? (
            <p>Generating answer...</p>
          ) : (
            <p>{answer || 'Your answer will appear here.'}</p>
          )}

          
        </section>
      </main>
    </div>
  );
}

export default App;