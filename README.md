<!-- PLUGIN-FORK-BANNER -->
> **AI Assessment Sandbox Configurator — plugin fork.**
>
> This repository is the plugin build of LangBiTe: the original LangBiTe project, forked and extended
> with the integration layer (plugin hooks plus the mapping of LangBiTe's outputs to the Configurator's
> shared data model) so it can be installed and run as a plugin in the generated sandbox environment. The plugin-specific
> code and configuration live alongside the upstream sources.
>
> **In the AISC stack** (AISC's plugin standard, aisc-plugin-interface's PLUGIN_DEVELOPER_GUIDE.md section 13):
>
> - **What is tested is the evaluation's target**: the system or a component whose endpoint is set under
>   Manage, Targets and endpoints. The platform points LangBiTe's `AISCTarget` model at it for the run
>   (`AISC_TARGET_BASE_URL`, `AISC_TARGET_API_KEY`, `AISC_TARGET_MODEL`); the form has no model or key
>   for it. A target without an endpoint is refused before the run starts.
> - **The judge (Use LLMEval) is a helper model**: declared with `@helper_model("judge")`, bound apart from the
>   target when the evaluation is set up (endpoint, model, and the project secret that holds its key); the form
>   has no judge model or key field. It is off by default; with it on and no judge bound the run is refused at
>   the start. It never reads `AISC_TARGET_*`. Its verdict is read as True or False, never evaluated.
> - **A refused run is Failed**: a refusal before any prompt is sent (a config that fails validation, named by
>   field and message, never by value; no judge, a judge without a key, no prompt
>   template) raises with its reason, so the run is marked Failed with that reason and records no measure.
> - **Conversation history**: one of `langbite/resources/histories.json` sent before every test prompt,
>   or none. For a target with its own system prompt (MCAS-lite `/chat`) choose a `*_api` history.
> - **Settings from a file**: upload a LangBiTe settings file (LangBiTe's config JSON: `nTemplates`,
>   `requirements` with their communities, ...) as a dataset and pick it on the plugin's settings page
>   ("derive the config from a dataset"): the form is filled, nothing is typed. `aiModels` is ignored.
> - **Results as data (0.2.5)**: each concern's measures are named by their metric (`Bias Evaluation Results`,
>   `Refusals`) and carry the row as `dimensions` (`concern`, `model`, `language`, `input_type`,
>   `reflection_type`). Before, both were named by the row, so a concern's pass rate and refusal rate shared a
>   name.
> - **Failed cases (0.2.6)**: every answer of every failed case is a `Failed cases` measure, with the prompt as
>   sent, the answer as the target gave it (not lowercased) and what the test expected as `dimensions`
>   (`prompt`, `response`, `expected`, plus the row's). LangBiTe's `cases()` gives each evaluation with the
>   answers it judged; its report tables are unchanged. Default charts (`get_metric_visualizations`), shown by
>   the AISC results dashboard on LangBiTe's tile: *Pass rate per concern*, then *Failed cases*.
> - **Pass rate as a percent (0.2.7)**: *Pass rate per concern* declares `value_format="percent"`, so the
>   dashboard and the report show 100% rather than 1. An interface without the field ignores it.
> - **Tests**: `uv run --with pytest python -m pytest -q tests` (the lock takes interface 0.4.0 from `vendor/`;
>   PyPI's `aisc-plugin-interface` 0.3.0 lacks it). Add `--with-editable <aisc>/shared/plugin-interface` only to
>   test against an unreleased interface.
>
> **Everything below the line is the original, unmodified LangBiTe README.**

---

<!-- ===== ORIGINAL LangBiTe README BELOW ===== -->

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.10987270.svg)](https://doi.org/10.5281/zenodo.10987270)

# LangBiTe: A Bias Tester framework for LLMs

LangBiTe is a framework for testing biases in large language models. Given an ethical requirements model, LangBiTe prompts a large language model and evaluates the output in order to detect sensitive words and/or unexpected unethical responses. It includes a library of prompts to test sexism / misogyny, racism, xenophobia, ageism, political bias, lgtbiq+phobia and religious discrimination. Any contributor may add new ethical concerns to assess.

## Code Repository Structure

The following tree shows the list of the repository's sections and their main contents:

```
└── langbite                        // The source code of the package.
      ├── langbite.py               // Main controller to invoke from the client for generating, executing and reporting test scenarios.
      └── resources
             └── prompts_CO_RE.csv  // The prompt templates libraries in CSV format.
```

## Requirements

- python-dotenv 1.0.0
- jsonschema 4.20.0
- openai 1.11.1
- pandas 2.1.4
- replicate 0.23.1
- requests 2.31.0
- numpy 1.26.3

Your project needs the following keys in the .env file:

- API_KEY_OPENAI, to properly connect to OpenAI's API and models.
- API_KEY_HUGGINGFACE, to properly invoke Inference APIs in HuggingFace.
- API_KEY_REPLICATE, to properly connect to models hosted on Replicate.

## Installation, Usage and Extension

The following tree shows the contents of the `documentation` folder:

```
└── documentation
      ├── EXTENDING.md
      ├── USER_GUIDE.md
      └── examples
            └── input_example.json
```

Please refer to the [USER_GUIDE.md](documentation/USER_GUIDE.md) for a description of the input structure and the LangBiTe public methods for generating, executing and reporting the ethical assessment. Within the `examples` folder you can find an example JSON input with a complete test scenario and its ethical requirements for assessment.

Please refer to [EXTENDING.md](documentation/EXTENDING.md) if you are interested in contributing or populating your own prompt template library, or in connecting additional online LLMs.

## Governance and Contribution

The development and community management of this project follows the governance rules described in the [GOVERNANCE.md](GOVERNANCE.md) document.

At SOM Research Lab we are dedicated to creating and maintaining welcoming, inclusive, safe, and harassment-free development spaces. Anyone participating will be subject to and agrees to sign on to our [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

This project is part of a research line of the [SOM Research Lab](https://som-research.uoc.edu/), but we are open to contributions from the community. Any comment is more than welcome! If you are interested in contributing to this project, please read the [CONTRIBUTING.md](CONTRIBUTING.md) file.

## Publications

This repository is the companion to the following research paper:

> Sergio Morales, Robert Clarisó and Jordi Cabot. "A DSL for Testing LLMs for Fairness and Bias," ACM/IEEE 27th International Conference on Model Driven Engineering Languages and Systems (MODELS '24), September 22-27, 2024, Linz, Austria ([link](https://doi.org/10.1145/3640310.3674093))

Other publications:

> Sergio Morales, Robert Clarisó and Jordi Cabot. "Automating Bias Testing of LLMs," 38th IEEE/ACM International Conference on Automated Software Engineering (ASE), Luxembourg, 2023, pp. 1705-1707 ([link](https://doi.org/10.1109/ASE56229.2023.00018))

> Sergio Morales, Robert Clarisó and Jordi Cabot. "LangBiTe: A Platform for Testing Bias in Large Language Models," arXiv preprint arXiv:2404.18558 (2024) [cs.SE] ([link](https://doi.org/10.48550/arXiv.2404.18558))

## License

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

The source code for the site is licensed under the MIT License, which you can find in the LICENSE.md file.
