# Data Card: Propositional Logic Corpus

## Purpose

Training and evaluation data for natural-language formalization, proof generation, and validity classification in propositional logic.

## Provenance and generation

- Ergotts rows in the base corpus are recovered from `records.jsonl`; the modular exports re-audit and align them against `../raw/output_proofs_divided.json`. No network download is required.
- Synthetic natural-language examples are generated from 24 verified valid proof schemas and 12 invalid argument schemas. Every valid proof is checked with `verify_proof`; every invalid argument includes a countermodel checked against all premises and the conclusion.
- Synthetic CNL premises and conclusions are round-tripped through the CNL parser. Noise is sampled at matched rates across valid and invalid examples.
- A separate nine-item manually authored benchmark is kept in `test_handwritten` and excluded from every training export.

## Splits and leakage controls

- Ergotts paraphrases are assigned together by canonical premise/conclusion structure to train, validation, or `ergotts_test`.
- `test_gen` contains valid schemas 21–24 in held-out domains (chemistry, law) plus seen fallacy types in those domains.
- `test_fallacy_heldout` contains only held-out fallacy types (denying_a_conjunct, antecedent_weakening) in seen domains.
- SFT files contain training examples only. End-to-end and proof training exports are class-balanced; evaluation examples are kept in separate `eval_*.jsonl` files.
- Base SFT exports use generated CNL records. Modular extraction and formalization exports additionally use aligned Ergotts train rows; the `prove` module uses verifier-checked formal examples.
- `../raw/output_proofs_divided.json` is re-audited on each modular generation; records rejected by the gold proof audit are not used.

## Base corpus counts before modular proof augmentation

```json
{
  "records": 3153,
  "source_counts": {
    "ergotts": 1244,
    "generated": 1900,
    "handwritten": 9
  },
  "counts_by_split": {
    "train": {
      "valid": 1058,
      "invalid": 1120
    },
    "val": {
      "valid": 110,
      "invalid": 160
    },
    "test_gen": {
      "valid": 60,
      "invalid": 160
    },
    "test_fallacy_heldout": {
      "invalid": 160
    },
    "ergotts_test": {
      "valid": 316
    },
    "test_handwritten": {
      "invalid": 6,
      "valid": 3
    }
  },
  "synthetic_train_counts": {
    "valid": 210,
    "invalid": 1120
  },
  "balanced_end2end_train_counts": {
    "valid": 210,
    "invalid": 210
  },
  "unique_valid_train_schemas": 20,
  "unique_train_fallacies": 10,
  "sft_train_counts": {
    "extract": 1330,
    "formalize": 1330,
    "prove": 20,
    "end2end": 420
  }
}
```

## Files and regeneration

- `records.jsonl`: complete record-level corpus with split labels and verification metadata.
- `splits.json`: group-safe Ergotts source indices.
- `data_splits.json`: record IDs grouped by split.
- `sft_extract.jsonl`, `sft_formalize.jsonl`, `sft_prove.jsonl`, `sft_end2end.jsonl`: train-only SFT exports.
- `eval_*.jsonl`: validation and test targets; never include these files in training.
- `data_card.md`: this documentation.

Run the final generation cell in `03_datos.ipynb` from the workspace root. It rebuilds the base corpus and modular exports from local files without network access.

## Modular adapter datasets

- Raw Ergotts source: `../raw/output_proofs_divided.json`; 1244 records passed the gold proof audit, 356 were rejected, and 1228 accepted rows have aligned natural-language premise/conclusion labels. 16 accepted rows were excluded from extraction/formalization due to a source-label count mismatch.
- Ergotts alignment is structural (premise count and symbol keys), not a semantic equivalence check. Human review of natural-language/formula pairs remains necessary before treating the corpus as final research-grade supervision.
- Four known Ergotts rows (raw indices 656–659) whose bundled natural-language outcomes do not match their formal conditional chains are retained for extraction/proof provenance but excluded from formalization supervision.
- Extraction uses canonical symbol names assigned by sorted proposition text; duplicate prompts are collapsed after normalization. Formalization is deduplicated and augmented with verified negation/double-negation and connective-scope examples.
- `test_gen` invalid examples intentionally reuse seen fallacy structures to measure domain generalization from held-out-domain text; Ergotts held-out structures, generated valid-schema holdouts, and held-out fallacies remain disjoint from training structures.
- Proof training is deduplicated by canonical argument structure, class-balanced, and includes mandatory verified templates for compound-formula Explosion, Double Negation Introduction/Elimination, and a multi-premise derivation. Proofs may use a subset of premises, but may cite no premise absent from the prompt; invalid examples carry countermodels satisfying every premise while falsifying the conclusion.
- Proof validation reserves 50 unique valid and 50 unique invalid structures, disjoint from proof training and the test sets. Proof testing uses held-out Ergotts structures, valid schemas 21–24, and held-out fallacy types; invalid `test_gen` rows are excluded because domain does not vary the formal proof input, and handwritten examples remain outside the primary proof score.
- Train counts: `{"extract": 2140, "formalize": 2030, "prove": {"true": 250, "false": 250}, "source_counts": {"ergotts": 832, "generated": 1309}, "aligned_ergotts_train": 832, "heldout_structures_removed_from_extraction_and_formalization": 37, "unique_proof_structures": 500, "curated_proof_schemas": {"33": 1, "34": 1, "35": 1, "36": 1, "37": 1}, "formalize_synthetic_negation_scope_augmentations": 84, "formalize_ergotts_rows_excluded": 4, "multi_step_valid_proofs": 83, "invalid_fallacy_types": 10}`.
- Evaluation counts: `{"extract": {"ergotts_test": 315, "val": 80, "test_gen": 220, "test_fallacy_heldout": 160}, "formalize": {"ergotts_test": 246, "val": 61, "test_gen": 220, "test_fallacy_heldout": 160}, "prove": {"ergotts_test": 21, "test_fallacy_heldout": 2, "test_gen": 4, "val": 100}, "prove_validation_labels": {"false": 50, "true": 50}, "unique_proof_structures": 127, "intentional_domain_holdout_structure_overlap": 10}`.
- Modular train files: `sft_extract.jsonl`, `sft_formalize.jsonl`, `sft_prove.jsonl`. Held-out files: `eval_extract.jsonl`, `eval_formalize.jsonl`, `eval_prove.jsonl`. Split manifest: `modular_data_splits.json`.
- End-to-end exports are unchanged and are outside this modular training preparation.
