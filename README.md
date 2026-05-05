# Enabling Cross-Study Comparison: A Framework for Automated BIM-QA Evaluation

Supplementary materials for the paper published at the 2026 European Conference on Computing in Construction (EC3 2026), Corfu, Greece.

Authors: Sylvain Hellin, Stefan Fuchs, Stavros Nousias, Andre Borrmann (Technical University of Munich)

## Repository Structure

### `prompts/`

The LLM judge prompt template used in the evaluation experiment. Written in [BAML](https://docs.boundaryml.com/) (a domain-specific language for structured LLM calls). The file `answer_verifier.baml` contains the full evaluation rubric, including category-specific rules, criterion definitions, and critical guidelines. It references two output types defined inline: `CriterionResult` (Yes/No/Na enum) and `AnswerEvaluationResult` (the 5-field structured output). The two LLM judges used are GLM-4.7 (via Z.AI) and Gemini 3 Pro (via Google AI).

### `data/`

All evaluation data produced by the study:

- `ratings/` -- the three blind rating files (two human experts, one LLM judge) containing per-question multi-criteria assessments (Abstention, Faithfulness, Completeness, Transparency, Relevance) plus justifications.
- `inter_criteria_correlations/` -- Spearman correlation matrices between criteria, computed separately for each of the four evaluators (Stefan, Sylvain, GLM, Gemini).
- `computed/` -- aggregated statistics: Krippendorff's alpha, percentage agreement, Spearman correlations, discriminative power, category breakdowns, ceiling/floor effects, criteria-vs-binary comparison, and evaluation disagreements.

### `analysis/`

Python scripts to reproduce the statistical analysis and regenerate figures from the CSV data. See `analysis/README.md` for instructions.

### `figures/`

Pre-rendered PNG figures used in the paper and supplementary discussion: Krippendorff heatmap, agreement bars, cross-system comparison, discriminative power, category breakdowns, and per-evaluator inter-criteria correlation matrices.

## Evaluation Framework

The framework assesses BIM-QA system responses across five criteria:

1. Abstention -- did the system explicitly decline to answer?
2. Faithfulness -- are claims numerically accurate and grounded in valid sources for the question category?
3. Completeness -- are all relevant facts included?
4. Transparency -- are sources and methods explicitly disclosed?
5. Relevance -- does the response directly address the question?

Questions are categorized into four types:

1. Direct Retrieval -- reading element properties, no computation
2. Computational Aggregation -- counting, summing, averaging over BIM data
3. Geometric/Spatial -- complex spatial reasoning and geometric computation
4. Incomplete Information -- required data absent from the model, may require assumptions

## Reproducing the Analysis

```bash
cd analysis
uv run regenerate_figures.py   # regenerates figures from CSV data
uv run main.py                 # runs the full statistical analysis pipeline
```

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/). Dependencies are locked in `uv.lock`.

Note: `main.py` expects a `results.csv` file one directory above (`../results.csv`). In this repository the raw ratings are in `data/ratings/`; `regenerate_figures.py` operates on the pre-computed CSVs in `data/computed/` and writes to `figures/`.

## Citation

```bibtex
@inproceedings{hellin2026enabling,
  title     = {Enabling Cross-Study Comparison: A Framework for Automated BIM-QA Evaluation},
  author    = {Hellin, Sylvain and Fuchs, Stefan and Nousias, Stavros and Borrmann, Andr{\'e}},
  booktitle = {Proceedings of the European Council on Computing in Construction (EC3 2026)},
  year      = {2026},
}
```

## Archival

A versioned snapshot of this repository will be archived on Zenodo with a citable DOI upon publication.

## License

Code and data are released under the MIT License. See [LICENSE](LICENSE).
