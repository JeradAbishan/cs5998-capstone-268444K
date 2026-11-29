# LexAdaptive AI frontend

React and Tailwind CSS workspace for the legal retrieval service. The chatbot opens at `/` and the document collection at `/documents`.

## Run locally

Start the FastAPI service using the [backend setup guide](../rag-service/README.md). Initialize the PostgreSQL index to enable document management. Set the Gemini API key in the backend environment to generate cited answers.

From the frontend directory, run:

```powershell
npm ci
npm run dev
```

Open the URL printed by Vite. Development and preview servers proxy `/api` requests to `http://127.0.0.1:8000`. To use a different backend, set `API_TARGET` in `.env.local` and restart Vite.

## Use

- Ask a question or select a suggested question and send it. Open a citation to read its source passage. Conversation history is saved in this browser. The backend retrieves evidence for each submitted question independently.
- Drop PDFs or UTF-8 text files on the document page. Open a document marked **Review**, inspect its extracted text, then select **Index document**. PDF page numbers are preserved in citations. Image-only pages use bundled English OCR in the browser. Pending uploads stay in memory until indexed or discarded.
- The document library reads indexed sources from PostgreSQL. Re-uploading identical file contents replaces the existing source when indexed.

## Production build

```powershell
npm run build
npm run preview
```

For a static deployment, serve `dist/`, rewrite page routes to `index.html`, and reverse proxy `/api/*` to FastAPI with the `/api` prefix removed. The Gemini key belongs in the backend environment.
