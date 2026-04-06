from pydantic import BaseModel
from typing import List, Optional

class Observation(BaseModel):
    current_text: str
    step_count: int
    remaining_steps: int
    score: float

class Action(BaseModel):
    action_type: str
    content: Optional[str] = None

class Reward(BaseModel):
    value: float
    reason: str