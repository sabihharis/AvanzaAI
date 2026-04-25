# Deploy NimbusRAG on Render

## 1) Push project to GitHub
- Create a new repo and push this project.

## 2) Create Render service
- In Render dashboard, choose **New +** -> **Blueprint**.
- Select your GitHub repo.
- Render will detect `render.yaml`.

## 3) Set secret environment variable
- In Render service settings, set:
  - `GROQ_API_KEY` = your Groq API key

## 4) Deploy
- Click deploy.
- Once build completes, use the Render service URL as your API base URL.

## 5) Use Postman collection
- Import `NimbusRAG.postman_collection.json`.
- Change `baseUrl` variable to your Render URL:
  - `https://<your-service>.onrender.com`

## Notes
- This deployment is configured for:
  - `RAG_PROVIDER=groq` (LLM)
  - `EMBEDDING_PROVIDER=fastembed` (free local embeddings in container)
- Data and Chroma DB persist on Render disk under `/app/db`.
