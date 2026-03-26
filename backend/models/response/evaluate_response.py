from pydantic import BaseModel

class EvaluateResponse(BaseModel):
    context_precision: float | None
    num_questions: int
