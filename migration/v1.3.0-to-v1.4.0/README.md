# Migration note — aisc-plugin-langbite (v1.3.0 → v1.4.0)

Base branch `feat/standard-adapters` @ `4a36644`; this branch: `migration/v1.3.0-to-v1.4.0` (not pushed).
Authoritative guide: `aisc/docs/migrations/v1.3.0-to-v1.4.0.md` (plugin-interface 0.3.0→0.10.0, plugin-manager 0.3.0→0.7.0; `input_providers` removed; slots via `@evaluation_input`; adapter ABI with source/reader/translator; an endpoint = an address source + a translator).

## What changes affect this plugin
Vendored/third-party fork of LangBiTe: the AISC glue was already migrated (the `langbite-prompts` provider → the standard `tsv` adapter); no `input_providers` usage remains. The vendored `langbite/` tree is untouched.

## Code change needed?
No functional change. Floor bumped.

## Steps taken on this branch
- Bumped `aisc-plugin-interface[report]>=0.10.0`.

## Verify
See the LangBiTe extraction test suite (not run here).

