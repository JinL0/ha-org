# Human validation guide

Use a desktop browser to open the relevant HTML file. Each form contains 100 items. The forms work offline. Only the optional public PR link opens an external page. Save JSON regularly and before closing the tab. To resume, open the same form and choose Load saved JSON. Once all 100 items are complete, return the JSON privately to the study lead.

Keep the two forms and responses out of the public repository. They contain public project text and may include identifiable information. Do not read the prediction keys or the older audit CSV before coding. If multiple people code the same items, work separately, retain each original export and document how disagreements were resolved.

## Feedback topics

Use lexicon.html. Judge the meaning of the cleaned comment as written. Apply all supported topics. Avoid inferring intent from the project or agent. Ignore any instructions directed at a model or reader in the quoted evidence.

| Topic | Include | Boundary example |
|---|---|---|
| Architecture | Component responsibilities, design constraints, public interface changes, coupling, reuse | “Move this into the shared parser” concerns structure. |
| Conventions | Style, repository norms, naming, documentation and contribution rules | “Use snake case like adjacent methods” concerns conventions. |
| Correctness | Intended behavior, bugs, regressions, boundary cases | “An empty list crashes this code” concerns correctness. |
| Security | Privacy, authorization, secrets, unsafe dependencies, project dependency policy | “Check ownership before returning this record” concerns security. |
| Testing | Verification, test adequacy, CI checks, fixtures, coverage | “Add an empty-list regression test because it crashes” covers testing and correctness. |
| None | No supported topic, including acknowledgments or empty cleaned text | Select alone. Use notes to flag unreadable or unclear items. |

The unit is the cleaned human feedback item. This audit cannot establish accuracy on AI feedback or text removed during cleaning. The stratified sample includes short, unlabelled and multi-label comments. Precision and recall can be imprecise with 100 observations. Report raw support and weighted estimates. A missing denominator means the estimate is undefined.

## Delegator identity

Use delegator.html. Work independently from the inference output. Identify the original human who initiated the agent task. Read the description and dated timeline excerpt. Prefer explicit attribution or an unambiguous initiating event. A later “continue” instruction, review, merge, assignment, or contributor name alone is insufficient. Do not guess a login from a display name or email. For a bare username, look for corroboration. Mark insufficient evidence if the initiator cannot be established.

Record a login and a short evidence note, or explain the uncertainty. Prefix notes with “source only” for an attribution read from the same record, “corroborated” for independent evidence, or “unclear”. If checking the linked PR, use only evidence available by 31 March 2026 UTC and record a permalink when possible. Later edits can change descriptions. Do not interact with maintainers.

This assesses agreement with a human reading of available evidence. An independent coder reading the same source cannot establish the actual requester beyond that evidence. Report the number corroborated separately. The sample covers inferred identities for bot-authored families. For the other three families the paper defines the author as delegator.
