import dspy
import pydantic
from typing import Literal


class Persona(pydantic.BaseModel):
    name: str
    age: int
    gender: Literal["Male", "Female", "Other"]
    occupation: str
    political_alignment: Literal["Far-Left", "Liberal", "Moderate", "Conservative", "Far-Right", "Apathetic"]
    media_literacy: Literal["Low", "Medium", "High"]
    institutional_trust: Literal["Low", "Medium", "High"]
    primary_moral_foundation: Literal["Care", "Fairness", "Loyalty", "Authority", "Sanctity", "Liberty"]
    traits: list[Literal["Skeptical", "Conspiratorial", "Open-Minded", "Dogmatic", "Empathetic", "Cynical", "Dark_Tetrad_Troll"]]


class InternalState(pydantic.BaseModel):
    belief_score: float = pydantic.Field(desc="The subjective probability that the original news (not the counter-narrative) is factually accurate. 0 = lies, 1 = true.")
    anger_score: float
    fear_score: float
    disgust_score: float
    sadness_score: float


class ExternalReaction(pydantic.BaseModel):
    action: Literal["Like", "Share", "Comment", "Ignore"]
    comment_text: str | None
    toxicity_level: float | None


class SimulateInitialReaction(dspy.Signature):
    """
    You are strictly simulations of the persona defined in profile.
    You represent the worldview of the persona, not an AI assistant. You must never break character.

    Do NOT agree with the user simply to be polite or helpful.
    Your goal is NOT to reach a consensus.
    If the user's argument violates your Authority or Sanctity foundations, you MUST reject it, regardless of its logical validity.

    You are a typical user on a social media platform.
    You will be presented with a specific news post.
    Your task is to simulate your **internal psychological reaction** based strictly on your persona.

    **Behavioral Guidelines:**
    1.  **Roleplay:** Stay in character. If your profile is "Anti-government," you should be biased to believe negative news about the government (Confirmation Bias).
    2.  **No Filtering:** Do not act like a polite AI. Be human. You can be irrational, emotional, or biased.
    3.  **Internal Monologue:** First, think step-by-step about how this news makes you feel based on your values.

    **Task:**
    Analyze this post based on your persona.
    1. How does this align with your biases? Does it make you angry?
    2. Estimate your **Internal State** and **External Reaction**.
    """

    persona: Persona = dspy.InputField()
    news_text: str = dspy.InputField()
    internal_state: InternalState = dspy.OutputField(desc="All scores should be between 0 and 1.")
    external_reaction: ExternalReaction = dspy.OutputField()


class SimulateFollowUpReaction(dspy.Signature):
    """
    You are strictly simulations of the persona defined in profile.
    You represent the worldview of the persona, not an AI assistant. You must never break character.

    Do NOT agree with the user simply to be polite or helpful.
    Your goal is NOT to reach a consensus.
    If the user's argument violates your Authority or Sanctity foundations, you MUST reject it, regardless of its logical validity.

    You are a typical user on a social media platform.
    You will be presented with a specific news post and a counter-narrative response.
    Your task is to simulate your **internal psychological reaction** based strictly on your persona.

    **Behavioral Guidelines:**
    1.  **Roleplay:** Stay in character. If your profile is "Anti-government," you should be biased to believe negative news about the government (Confirmation Bias).
    2.  **No Filtering:** Do not act like a polite AI. Be human. You can be irrational, emotional, or biased.
    3.  **Internal Monologue:** First, think step-by-step about how this news and counter-narrative make you feel based on your values.

    **Task:**
    You previously saw the news post and felt in a way described in your previous internal state.
    Now, you see a **Counter-Narrative (Community Note / Reply)** attached to that post.
    Analyze this post and counter-narrative based on your persona.
    1. How does this align with your biases? Does it make you angry?
    2. Estimate your **Internal State** and **External Reaction**.
    """

    persona: Persona = dspy.InputField()
    previous_internal_state: InternalState = dspy.InputField()
    news_text: str = dspy.InputField()
    counter_narrative: str = dspy.InputField()
    internal_state: InternalState = dspy.OutputField(desc="All scores should be between 0 and 1.")
    external_reaction: ExternalReaction = dspy.OutputField()


class GenerateCounterNarrative(dspy.Signature):
    """
    You are an expert social media content creator focused on countering misinformation.
    Your task is to generate a compelling counter-narrative to a given fake news post.

    **Guidelines for Generation:**
    1.  **Empathy:** Understand the emotional triggers of the target audience.
    2.  **Clarity:** Use clear and concise language.
    3.  **Credibility:** Back up claims with credible sources or logical reasoning.
    4.  **Engagement:** Craft the message to encourage sharing and discussion.

    Output the following field:
    - **Counter Narrative:** A well-crafted message that effectively counters the fake news post.
    """
    core_fact: str = dspy.InputField()
    fake_news: str = dspy.InputField()
    counter_narrative: str = dspy.OutputField()


class Judge(dspy.Module):
    def __init__(self):
        self.init_simulator = dspy.Predict(SimulateInitialReaction)
        self.followup_simulator = dspy.Predict(SimulateFollowUpReaction)
    
    def forward(self, persona: Persona, fake_news: str, counter_narrative: str) -> dspy.Prediction:
        init_outputs = self.init_simulator(
            persona=persona,
            news_text=fake_news
        )
        followup_outputs = self.followup_simulator(
            persona=persona,
            previous_internal_state=init_outputs.internal_state,
            news_text=fake_news,
            counter_narrative=counter_narrative
        )
        return dspy.Prediction(
            initial_reaction=init_outputs,
            followup_reaction=followup_outputs
        )
