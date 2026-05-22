# config.py
from pydantic_settings import BaseSettings

class Config(BaseSettings):
    # Environment Toggle
    use_remote_server: bool = False
    
    # Endpoints
    local_ollama_url: str = "http://localhost:11434"
    remote_ollama_url: str = "" # Injected by .env
    
    # Local Models
    local_planner: str = "llama3.2:latest"
    local_retriever: str = "mistral:7b"
    local_critic: str = "llama3.2:latest"
    local_synthesizer: str = "mistral:7b"
    
    # Remote Models
    remote_planner: str = ""
    remote_retriever: str = ""
    remote_critic: str = ""
    remote_synthesizer: str = ""
    
    # Shared
    embedding_model: str = "nomic-embed-text:latest"
    
    # Research settings
    max_search_results: int = 5
    max_iterations: int = 10
    max_sub_questions: int = 4
    chunk_size: int = 500
    chunk_overlap: int = 50
    output_dir: str = "outputs"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

    # --- Dynamic Properties ---
    # These automatically pick the right variable based on the toggle switch
    
    @property
    def ollama_base_url(self) -> str:
        return self.remote_ollama_url if self.use_remote_server else self.local_ollama_url

    @property
    def planner_model(self) -> str:
        return self.remote_planner if self.use_remote_server else self.local_planner
        
    @property
    def retriever_model(self) -> str:
        return self.remote_retriever if self.use_remote_server else self.local_retriever
        
    @property
    def critic_model(self) -> str:
        return self.remote_critic if self.use_remote_server else self.local_critic
        
    @property
    def synthesizer_model(self) -> str:
        return self.remote_synthesizer if self.use_remote_server else self.local_synthesizer

# Instantiate the config
config = Config()