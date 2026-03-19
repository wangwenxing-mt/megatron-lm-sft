"""
OpenCompass evaluation config.

Usage:
    python -m opencompass.cli.main /path/to/this/eval_opencompass_config.py
"""

from opencompass.models import HuggingFaceCausalLM
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_evaluator import AccEvaluator
from opencompass.datasets import MMLUDataset
from opencompass.utils.text_postprocessors import match_answer_pattern

MODEL_PATH = "/home/tsinghua/sa/models/hf_exports/llama3_8b"

models = [
    dict(
        type=HuggingFaceCausalLM,
        abbr="llama3-8b-sft",
        path=MODEL_PATH,
        tokenizer_path=MODEL_PATH,
        model_kwargs=dict(
            device_map="auto",
            torch_dtype="torch.bfloat16",
        ),
        tokenizer_kwargs=dict(
            padding_side="left",
            truncation_side="left",
        ),
        max_seq_len=4096,
        max_out_len=1024,
        batch_size=4,
        run_cfg=dict(num_gpus=1),
    ),
]

# ---- MMLU (subsampled) ----

MMLU_SAMPLE_SIZE = '[:100]'  # take 100 items per subject; set to None for full eval

MMLU_QUERY_TEMPLATE = """
Answer the following multiple choice question. The last line of your response should be of the following format: 'ANSWER: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

{input}

A) {A}
B) {B}
C) {C}
D) {D}
""".strip()

mmlu_reader_cfg = dict(
    input_columns=['input', 'A', 'B', 'C', 'D'],
    output_column='target',
    train_split='dev',
    test_range=MMLU_SAMPLE_SIZE,
)

mmlu_all_sets = [
    'college_biology', 'college_chemistry', 'college_computer_science',
    'college_mathematics', 'college_physics', 'electrical_engineering',
    'astronomy', 'anatomy', 'abstract_algebra', 'machine_learning',
    'clinical_knowledge', 'global_facts', 'management', 'nutrition',
    'marketing', 'professional_accounting', 'high_school_geography',
    'international_law', 'moral_scenarios', 'computer_security',
    'high_school_microeconomics', 'professional_law', 'medical_genetics',
    'professional_psychology', 'jurisprudence', 'world_religions',
    'philosophy', 'virology', 'high_school_chemistry', 'public_relations',
    'high_school_macroeconomics', 'human_sexuality', 'elementary_mathematics',
    'high_school_physics', 'high_school_computer_science',
    'high_school_european_history', 'business_ethics', 'moral_disputes',
    'high_school_statistics', 'miscellaneous', 'formal_logic',
    'high_school_government_and_politics', 'prehistory', 'security_studies',
    'high_school_biology', 'logical_fallacies', 'high_school_world_history',
    'professional_medicine', 'high_school_mathematics', 'college_medicine',
    'high_school_us_history', 'sociology', 'econometrics',
    'high_school_psychology', 'human_aging', 'us_foreign_policy',
    'conceptual_physics',
]

mmlu_datasets = []
for _name in mmlu_all_sets:
    mmlu_datasets.append(
        dict(
            abbr=f'lukaemon_mmlu_{_name}',
            type=MMLUDataset,
            path='opencompass/mmlu',
            name=_name,
            reader_cfg=mmlu_reader_cfg,
            infer_cfg=dict(
                prompt_template=dict(
                    type=PromptTemplate,
                    template=dict(round=[dict(role='HUMAN', prompt=MMLU_QUERY_TEMPLATE)]),
                ),
                retriever=dict(type=ZeroRetriever),
                inferencer=dict(type=GenInferencer),
            ),
            eval_cfg=dict(
                evaluator=dict(type=AccEvaluator),
                pred_postprocessor=dict(
                    type=match_answer_pattern,
                    answer_pattern=r'(?i)ANSWER\s*:\s*([A-D])',
                ),
            ),
        )
    )

datasets = [*mmlu_datasets]
