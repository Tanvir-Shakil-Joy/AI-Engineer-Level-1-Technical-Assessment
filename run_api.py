import uvicorn
from main import initialize_rag_system
from src.api import set_rag_pipeline, app
from config import Config

def main():
    rag_pipeline = initialize_rag_system()
    set_rag_pipeline(rag_pipeline)
    
    uvicorn.run(app, host=Config.API_HOST, port=Config.API_PORT)

if __name__ == "__main__":
    main()