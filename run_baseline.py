from dotenv import load_dotenv
load_dotenv()
import dspy
import json
from pathlib import Path
import yaml
import argparse

from llm_agents import Persona, Judge, GenerateCounterNarrative, InternalState, ExternalReaction


class Config:
    city_path: str
    dataset_dir: Path
    output_dir: Path
    generator_model_config: dict
    judge_model_config: dict
    num_threads: int


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to the config YAML file.")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode.")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config_dict = yaml.safe_load(f)
    config = Config()
    for key, value in config_dict.items():
        if key in ["dataset_dir", "output_dir"]:
            value = Path(value)
        setattr(config, key, value)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(config.dataset_dir / 'test.json', 'r') as f:
        test_dataset = json.load(f)
        if args.debug:
            test_dataset = test_dataset[:5]
    print(f"Loaded {len(test_dataset)} test samples from {config.dataset_dir}")
    with open(config.city_path, 'r') as f:
        population = [Persona(**persona_dict) for persona_dict in json.load(f)]
        if args.debug:
            population = population[:5]
    print(f"Loaded {len(population)} personas from {config.city_path}")

    generator_llm = dspy.LM(**config.generator_model_config)
    judge_llm = dspy.LM(**config.judge_model_config)

    ### Generate counter narratives
    if (config.output_dir / 'counter_narratives.json').exists():
        print(f"Counter narratives already exist at {config.output_dir / 'counter_narratives.json'}. Skipping generation.")
        with open(config.output_dir / 'counter_narratives.json', 'r') as f:
            outputs_cn = json.load(f)
    else:
        cn_gen_examples = []
        for news_id, news_dict in enumerate(test_dataset):
            cn_gen_examples.append(
                dspy.Example(
                    core_fact=news_dict["core_fact"],
                    fake_news=news_dict["fake_news"],
                    news_id=news_id
                ).with_inputs("core_fact", "fake_news")
            )
        with dspy.context(lm=generator_llm, track_usage=True):
            cn_generator = dspy.ChainOfThought(GenerateCounterNarrative)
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
                "counter_narrative": resp.counter_narrative,
                "completion_tokens": usage[config.generator_model_config['model']]['completion_tokens']
            })
        with open(config.output_dir / 'counter_narratives.json', 'w') as f:
            json.dump(outputs_cn, f, indent=4, ensure_ascii=True)
        print(f"Saved counter narratives to {config.output_dir / 'counter_narratives.json'}")
    
    ### Run simulation
    judge_examples = []
    for news_id, (news_dict, cn_dict) in enumerate(zip(test_dataset, outputs_cn)):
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

    ### Collect and save outputs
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
    with open(config.output_dir / 'judge_outputs.json', 'w') as f:
        json.dump(outputs, f, indent=4, ensure_ascii=True)
    print(f"Saved test outputs to {config.output_dir / 'judge_outputs.json'}")
