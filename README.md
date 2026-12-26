# HA-ORG

HA-ORG links the human who requested a software change to the coding agent that opened a pull request, the people and agents who reviewed it, and the account that merged it. The ontology extends PROV-O, SIOC and SKOS.

This repository accompanies *From Delegation to Review Bottlenecks: Provenance-Aware Semantic Modeling and Governance for Hybrid Human-AI Software Organizations* (SCSN-AI 2027).

## Explore the audit

The [ontology](ontology/ha_org.ttl) defines the actors, activities and decisions. The [SPARQL queries](queries/) cover six questions about review and delegation. Each question has a summary query and a detail query.

| Question | Summary | Detail |
| --- | --- | --- |
| Which merges lack a human approval? | [CQ1](queries/cq1_summary.rq) | [By agent](queries/cq1_detail.rq) |
| How concentrated is delegation? | [CQ2](queries/cq2_summary.rq) | [Delegation counts](queries/cq2_detail.rq) |
| How concentrated is review? | [CQ3](queries/cq3_summary.rq) | [Review counts](queries/cq3_detail.rq) |
| How often do reviewers request changes? | [CQ4](queries/cq4_summary.rq) | [Change requests](queries/cq4_detail.rq) |
| Which feedback topics precede rejection or merge? | [CQ5](queries/cq5_summary.rq) | [Outcomes](queries/cq5_detail.rq) |
| Does a human other than the requester review the change? | [CQ6](queries/cq6_summary.rq) | [Merges](queries/cq6_detail.rq) and [coverage](queries/cq6_coverage.rq) |

[Listing 2](queries/example_hidden_self_approval.rq) finds merged pull requests where the requester approved and merged the change and no other human formally reviewed it. A recorded approval alone cannot establish whether a branch protection rule counted it.

The SPARQL and Python implementations returned the same 24 pull requests on the 3,092-PR graph. The Python implementation found 15,804 matches across 332,047 pull requests in 8,214 repositories. The [comparison](expected/crosscheck.json) checks the query translation. Both implementations use the same inferred identities.

## Reproduce the study

Use Python 3.12 in a clean checkout. Download the eight Parquet files listed in [inputs.sha256](inputs.sha256) from the [AIDev v5 snapshot](https://huggingface.co/datasets/hao-li/AIDev/tree/b37f9fd1613cfec55886105bb76721918d015dc7). Place them in `data/hf/` with their original filenames. The analysis ran on a Mac with 16 GB of RAM and used swap space.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sh run.sh
```

The [runner](run.sh) verifies the raw files, builds the graph, runs the statistical analyses, generates figures and tables, and compares the results with the [reference values](expected/). Derived records are cached under `data/derived/`. Use a fresh checkout if the inputs or classification rules change.

| Output | Location after running |
| --- | --- |
| RDF graph and SPARQL results | `outputs/ha_org_kg_slice.nt.gz` and `outputs/phase1_kg_sparql.json` |
| Review networks and feedback models | `outputs/phase2_network.json` and `outputs/phase2_semantic_gap.json` |
| Figures and LaTeX tables | `paper/figures/` and `paper/tables/` |
| Blinded forms and scoring keys | `validation/` and `outputs/audit/` |

## Interpreting the results

- **Family labels.** Agent A and Agent B denote the two largest human-authored families in the pinned release. Their raw counts are 172,597 and 62,731 pull requests respectively. The loader assigns these labels before repository filtering and derives account identifiers from the local source tables. All six families remain in the analysis.
- **Time window.** The [cutoff check](expected/cutoff.json) uses comment creation times and review submission times before 1 April 2026 UTC. Later closures and merges are censored. Timeline commits lack timestamps. The analysis retains undated commits up to the first observed late event per PR. Snapshot commit counts, edited text and issue links may reflect later activity.
- **Participation.** The [six-agent comparison](expected/participation.csv) counts distinct human authors, reviewers, non-protocol commenters and mergers through merge time. It requires a known requester and merger. The bounds assign all excluded merges to either extreme. The [Devin comparison](expected/devin.csv) separates PRs by requester resolution. The formal review measure includes acts through the cutoff, even after a merge.
- **Feedback.** The [primary model](expected/models.json) uses feedback from other humans on PRs with a resolved requester. Both Poisson specifications use the same observations and repository-clustered standard errors. The adjusted specification includes the log of one plus the human feedback count.

## Human validation

Follow the [coding guide](Guide.md). Keep responses, derived records and scoring keys private. The forms are generated locally. The repository includes the audit protocol and scorer. Human validation results are pending.

```sh
python scripts/09_score.py /path/to/lexicon-answers.json
python scripts/09_score.py /path/to/delegator-answers.json
```

The feedback sample includes 13 observations from each of five single-topic strata, 15 with multiple topics and 20 without a label. For each stratum, the scoring weight is the population size divided by the sample size. The identity audit samples 25 cases each from Copilot work starts, Jules starts, Devin explicit mentions and Devin bare logins. Report agreement among verifiable cases alongside the unknown count and bounds.

## License and data

The code and documentation use the [MIT license](LICENSE). Li et al. distribute [AIDev](https://huggingface.co/datasets/hao-li/AIDev) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Obtain the source data from the dataset authors.
