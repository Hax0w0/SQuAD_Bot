from pydantic import BaseModel

class IngestRequest(BaseModel):
    num_samples: int = 500
