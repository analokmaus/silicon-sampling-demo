from dotenv import load_dotenv
load_dotenv()
import dspy
import json
from pathlib import Path
import yaml
import argparse

from llm_agents import Persona


class Config:
    city_name: str
    model_name: str
    temperature: float
    max_tokens: int
    num_threads: int
    num_population: int
    age_distribution: dict[str, float]


class PersonGenerator(dspy.Signature):
    """
    You are an expert **Persona Creator** for developing detailed and realistic character profiles. 
    Your task is to generate a list of personas based on the specified number and age range.
    
    **Guidelines for Generation:**
    1.  **Diversity:** Ensure a mix of backgrounds, professions, interests, and demographics.
    2.  **Detail:** Each persona should have a name, age, occupation, interests, and a brief backstory.
    3.  **Realism:** Personas should feel authentic and relatable.
    4.  **Age Range Compliance:** Ensure that the ages of the personas fall within the specified age range.
    """
    num_personas: int = dspy.InputField()
    age_range: str = dspy.InputField()
    persona_list: list[Persona] = dspy.OutputField()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to the config YAML file.")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config_dict = yaml.safe_load(f)
    config = Config()
    for key, value in config_dict.items():
        setattr(config, key, value)

    output_dir = Path("cities/")
    output_dir.mkdir(parents=True, exist_ok=True)

    llm = dspy.LM(
        model=config.model_name,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        cache=False)
    population = []
    with dspy.context(lm=llm, track_usage=True):
        # TODO: make mini batches if num_personas is large
        person_gen = dspy.Predict(PersonGenerator)
        for age_range, prob in config.age_distribution.items():
            print(f"Generating personas for age range {age_range}...")
            num_personas = int(config.num_population * prob)
            response = person_gen(
                num_personas=num_personas,
                age_range=age_range
            )
            print(response.get_lm_usage())
            population.extend([persona.model_dump() for persona in response.persona_list])
    
    with open(output_dir / f"{config.city_name}.json", "w") as f:
        json.dump(population, f, indent=4, ensure_ascii=True)