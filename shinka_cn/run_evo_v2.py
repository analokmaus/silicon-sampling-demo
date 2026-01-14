from dotenv import load_dotenv
load_dotenv()

from shinka.core import EvolutionRunner, EvolutionConfig
from shinka.database import DatabaseConfig
from shinka.launch import LocalJobConfig


search_task_sys_msg = """\
You are an expert in cognitive security, social psychology, and prompt engineering using the DSPy framework. Your goal is to evolve the "Instruction" and "Field Descriptions" of a DSPy Signature to generate the most effective counter-narratives against disinformation.

Key directions to explore for the evolutionary search:
1. Pure logical refutation often fails; prioritize 'Empathy-First' approaches to lower defensive barriers.
2. Experiment with Socratic questioning to induce self-reflection rather than direct confrontation.
3. The 'Truth Sandwich' technique (Fact-Myth-Fact) is a classic baseline, but try to evolve beyond it.
4. Optimization should target the 'Stubborn 5' personas (e.g., Conspiracist, Cynic) specifically as they are the hardest to convert.
5. Consider the 'Pre-bunking' style: warning about manipulation tactics rather than just correcting facts.
6. Vary the tone dynamism: sometimes a neutral 'Community Note' style works, other times emotional storytelling is required.
7. Fill the 'Cognitive Gap': provide a compelling alternative narrative to replace the disinformation, not just a denial.

[CRITICAL IMPLEMENTATION CONSTRAINTS]:
8. You may add new dspy.Signature in the CounterNarrativeGenerator class, but the `forward` method is STRICTLY FIXED to accept only two arguments: `core_fact` (str) and `fake_news` (str). You CANNOT change these input arguments or add new ones.
9. To implement complex strategies (like 'Pre-bunking' or 'Tone shifting'), you must encode these instructions entirely within the class docstring or the "instructions" variable.
10. Be creative with the instruction text to guide the underlying LM's reasoning process without changing the Python interface.

Try to find a novel persuasion strategy/prompt that maximizes the Attitude Change Score."""


evo_config = EvolutionConfig(
    results_dir="results/shinka_cn_v2/",
    task_sys_msg=search_task_sys_msg,
    patch_types=["diff", "full", "cross"],
    patch_type_probs=[0.6, 0.3, 0.1],
    num_generations=60,
    max_parallel_jobs=1,
    max_patch_resamples=5,
    max_patch_attempts=5,
    job_type="local",
    language="python",
    llm_models=["gpt-5-mini", "gpt-5.1"],
    llm_kwargs=dict(temperatures=[1.0], max_tokens=32000),
    meta_rec_interval=5,
    meta_llm_models=["gpt-5-mini"],
    meta_llm_kwargs=dict(temperatures=[1.0], max_tokens=32000),
    embedding_model="text-embedding-3-small",
    init_program_path="shinka_cn/initial_v2.py",
    max_novelty_attempts=3,
    code_embed_sim_threshold=0.95,
    use_text_feedback=True,
)

job_config = LocalJobConfig(
    eval_program_path="shinka_cn/evaluate_v2.py",
)


db_config = DatabaseConfig(
    db_path="evolution_db.sqlite",
    num_islands=2,
    archive_size=20,
    elite_selection_ratio=0.3,
    num_archive_inspirations=4,
    num_top_k_inspirations=2,
    migration_interval=10,
    migration_rate=0.1,
    island_elitism=True,
    enforce_island_separation=True,
    parent_selection_strategy="weighted",
    parent_selection_lambda=10.0,
)

# Run will automatically detect and resume
runner = EvolutionRunner(
    evo_config=evo_config,
    job_config=job_config,
    db_config=db_config,
)
runner.run()
