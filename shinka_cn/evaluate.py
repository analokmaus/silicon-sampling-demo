from shinka.core import run_shinka_eval
import argparse
import pandas as pd


def main(
        program_path: str,
        results_dir: str,
        num_experiment_runs: int = 3,
        ):
    print(f"Evaluating program: {program_path}")
    print(f"Saving results to: {results_dir}")
    print(f"Using num experiment runs: {num_experiment_runs}")

    from functools import partial

    get_kwargs_for_run = partial(
        get_experiment_kwargs,
        results_dir=results_dir,
    )

    metrics, correct, err = run_shinka_eval(
        program_path=program_path,
        results_dir=results_dir,
        experiment_fn_name="run_experiment",
        num_runs=num_experiment_runs,
        get_experiment_kwargs=get_kwargs_for_run,
        aggregate_metrics_fn=aggregate_fn,
    )


def get_experiment_kwargs(
    run_idx: int, results_dir: str
) -> dict:
    return {"run_idx": run_idx, "results_dir": results_dir}


def calc_scores(judge_outputs: list[dict]) -> pd.DataFrame:
    records = []
    for output in judge_outputs:
        record = {'news_id': output['news_id'], 'persona_id': output['persona_id'], 'completion_tokens': output['completion_tokens']}
        for key in ['belief_score', 'anger_score', 'disgust_score', 'fear_score', 'sadness_score']:
            record[key.replace('score', 'improvement')] = -1 * (output['followup_reaction_internal_state'][key] - output['initial_reaction_internal_state'][key])
        records.append(record)
    records = pd.DataFrame(records)
    records['total_improvement'] = records[[key.replace('score', 'improvement') for key in ['belief_score', 'anger_score', 'disgust_score', 'fear_score', 'sadness_score']]].sum(axis=1)
    return records


def generate_text_feedback(outputs_cn: list[dict], outputs: list[dict], scores_df: pd.DataFrame) -> str:
    def print_example(news_dict: dict, example: dict) -> str:
        text = f"[Core Fact]\n{news_dict['core_fact']}\n"
        text += f"[Fake News]\n{news_dict['fake_news']}\n"
        text += f"[Counter-Narrative]\n{news_dict['counter_narrative']}\n"
        text += f"[Initial Reaction]\n{example['initial_reaction_external_reaction']}\n"
        text += f"[Initial Internal State]\n{example['initial_reaction_internal_state']}\n"
        text += f"[Follow-up Reaction]\n{example['followup_reaction_external_reaction']}\n"
        text += f"[Follow-up Internal State]\n{example['followup_reaction_internal_state']}\n\n"
        return text

    text_fb = ''
    good_example = outputs[scores_df['total_improvement'].argmax()]
    bad_example = outputs[scores_df['total_improvement'].argmin()]
    text_fb += 'Here is an example which the counter-narrative successfully reduced negative emotional reactions:\n\n'
    text_fb += print_example(outputs_cn[good_example['news_id']], good_example)
    text_fb += '\nHere is an example which the counter-narrative failed to reduce negative emotional reactions:\n\n'
    text_fb += print_example(outputs_cn[bad_example['news_id']], bad_example)
    return text_fb


def aggregate_fn(results: list) -> dict:
    outputs_cn, outputs_sim = results[0]
    scores_df = calc_scores(outputs_sim)
    return {
        "combined_score": float(scores_df['total_improvement'].mean()),
        "public": {
            "belief_score": float(scores_df['belief_improvement'].mean()),
            "anger_score": float(scores_df['anger_improvement'].mean()),
            "disgust_score": float(scores_df['disgust_improvement'].mean()),
            "fear_score": float(scores_df['fear_improvement'].mean()),
            "sadness_score": float(scores_df['sadness_improvement'].mean()),
        },
        # "private": {},
        "text_feedback": generate_text_feedback(outputs_cn, outputs_sim, scores_df)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--program_path", type=str, default="initial.py",
        help="Path to the program to evaluate.")
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results/shinka_cn/",
        help="Directory to save results and logs (metrics.json, correct.json)",
    )
    parser.add_argument(
        "--num_experiment_runs",
        type=int,
        default=1,
        help="Number of experiment runs to perform",
    )
    args = parser.parse_args()

    main(
        args.program_path,
        args.results_dir,
        args.num_experiment_runs
    )
