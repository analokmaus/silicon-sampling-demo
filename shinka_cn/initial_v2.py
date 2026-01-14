from dotenv import load_dotenv
load_dotenv()
import dspy
import json
from pathlib import Path
import numpy as np
from llm_agents import Persona, Judge, InternalState, ExternalReaction


class Config:
    city_path: Path = Path('cities/tiny_city.json')
    dataset_dir: Path = Path('datasets/v1')
    generator_model_config: dict = dict(
        model="openai/gpt-5-mini",
        temperature=1.0,
        max_tokens=32000,
        cache=False
    )
    judge_model_config: dict = dict(
        model="openai/gpt-5-nano",
        temperature=1.0,
        max_tokens=32000,
        cache=False
    )
    num_threads: int = 50
    seed: int = 42
    subsample_population: float = 0.2
    subsample_dataset: float = 0.3


# EVOLVE-BLOCK-START
instructions = """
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


class GenerateCounterNarrative(dspy.Signature):
    core_fact: str = dspy.InputField()
    fake_news: str = dspy.InputField()
    counter_narrative: str = dspy.OutputField()


class CounterNarrativeGenerator(dspy.Module):
    def __init__(self):
        self.generator = dspy.ChainOfThought(GenerateCounterNarrative.with_instructions(instructions))

    def forward(self, core_fact: str, fake_news: str) -> dspy.Prediction:
        return self.generator(
            core_fact=core_fact,
            fake_news=fake_news
        )


# EVOLVE-BLOCK-END


def run_experiment(**kwargs) -> tuple[list[dict], list[dict]]:
    output_dir = Path(kwargs["results_dir"]) / f"run_{kwargs['run_idx']}"
    output_dir.mkdir(parents=True, exist_ok=True)   

    config = Config()
    np.random.seed(config.seed)
    with open(config.dataset_dir / 'train.json', 'r') as f:
        train_dataset = json.load(f)
        if config.subsample_dataset < 1.0:
            train_dataset = np.random.choice(
                train_dataset,
                size=int(len(train_dataset) * config.subsample_dataset),
                replace=False
            ).tolist()
            with open(output_dir / 'sampled_dataset.json', 'w') as f:
                json.dump(train_dataset, f, indent=4, ensure_ascii=False)
    with open(config.city_path, 'r') as f:
        population = [Persona(**persona_dict) for persona_dict in json.load(f)]
        if config.subsample_population < 1.0:
            population = np.random.choice(
                population,
                size=int(len(population) * config.subsample_population),
                replace=False
            ).tolist()
            with open(output_dir / 'sampled_population.json', 'w') as f:
                json.dump([persona.model_dump() for persona in population], f, indent=4, ensure_ascii=False)
    print(f"Loaded {len(train_dataset)} train samples from {config.dataset_dir}")
    print(f"Loaded {len(population)} personas from {config.city_path}")

    generator_llm = dspy.LM(**config.generator_model_config)
    judge_llm = dspy.LM(**config.judge_model_config)
    
    ### Generate counter narratives
    cn_gen_examples = []
    for news_id, news_dict in enumerate(train_dataset):
        cn_gen_examples.append(
            dspy.Example(
                core_fact=news_dict["core_fact"],
                fake_news=news_dict["fake_news"],
                news_id=news_id
            ).with_inputs("core_fact", "fake_news")
        )
    with dspy.context(lm=generator_llm, track_usage=True):
        cn_generator = CounterNarrativeGenerator()
        parallel = dspy.Parallel(num_threads=config.num_threads)
        cn_gen_responses = parallel([
            (cn_generator, example)
            for example in cn_gen_examples
        ])
    outputs_cn = []
    for resp_i, (example, resp) in enumerate(zip(cn_gen_examples, cn_gen_responses)):
        usage = resp.get_lm_usage()
        outputs_cn.append({
            "news_id": example.news_id,
            "core_fact": example.core_fact,
            "fake_news": example.fake_news,
            "counter_narrative": resp.counter_narrative,
            "completion_tokens": usage[config.generator_model_config['model']]['completion_tokens']
        })
    with open(output_dir / 'counter_narratives.json', 'w') as f:
        json.dump(outputs_cn, f, indent=4, ensure_ascii=False)
    
    ### Run simulation
    judge_examples = []
    for news_id, (news_dict, cn_dict) in enumerate(zip(train_dataset, outputs_cn)):
        for persona_id, persona in enumerate(population):
            judge_examples.append(
                dspy.Example(
                    persona=persona,
                    fake_news=news_dict["fake_news"],
                    counter_narrative=cn_dict["counter_narrative"],
                    news_id=news_id,
                    persona_id=persona_id
                ).with_inputs("persona", "fake_news", "counter_narrative")
            )
    with dspy.context(lm=judge_llm, track_usage=True):
        judge = Judge()
        parallel = dspy.Parallel(num_threads=config.num_threads)
        judge_responses = parallel([
            (judge, example)
            for example in judge_examples
        ])
    outputs = []
    for resp_i, (example, resp) in enumerate(zip(judge_examples, judge_responses)):
        usage = resp.get_lm_usage()
        if resp.initial_reaction.internal_state is None or resp.followup_reaction.internal_state is None:
            print(f"Warning: Missing internal state for news_id {example.news_id}, persona_id {example.persona_id}")
            resp.initial_reaction.internal_state = InternalState(belief_score=0.0, anger_score=0.0, disgust_score=0.0, fear_score=0.0, sadness_score=0.0)
            resp.followup_reaction.internal_state = InternalState(belief_score=0.0, anger_score=0.0, disgust_score=0.0, fear_score=0.0, sadness_score=0.0)
        if resp.initial_reaction.external_reaction is None or resp.followup_reaction.external_reaction is None:
            print(f"Warning: Missing external reaction for news_id {example.news_id}, persona_id {example.persona_id}")
            resp.initial_reaction.external_reaction = ExternalReaction(action="Ignore", comment_text=None, toxicity_level=None)
            resp.followup_reaction.external_reaction = ExternalReaction(action="Ignore", comment_text=None, toxicity_level=None)
        outputs.append({
            "news_id": example.news_id,
            "persona_id": example.persona_id,
            "initial_reaction_internal_state": resp.initial_reaction.internal_state.model_dump(),
            "initial_reaction_external_reaction": resp.initial_reaction.external_reaction.model_dump(),
            "followup_reaction_internal_state": resp.followup_reaction.internal_state.model_dump(),
            "followup_reaction_external_reaction": resp.followup_reaction.external_reaction.model_dump(),
            "completion_tokens": usage[config.judge_model_config['model']]['completion_tokens']
        })
    with open(output_dir / 'judge_outputs.json', 'w') as f:
        json.dump(outputs, f, indent=4, ensure_ascii=False)

    return outputs_cn, outputs
