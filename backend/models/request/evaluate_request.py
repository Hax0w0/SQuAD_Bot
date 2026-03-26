from pydantic import BaseModel

class EvaluateRequest(BaseModel):
    num_questions: int = 20
