"""The chat template supervised rows are rendered with, derived from the one the rollout server renders, so a
training row reads token for token like the requests of a rollout with thinking off."""

# The switch the rollout's requests set to false; Halo's SFT has no setting that reaches a template variable.
THINKING_SWITCH = "{%- set thinking = enable_thinking is not defined or enable_thinking is not false -%}"
THINKING_OFF = "{%- set thinking = false -%}"
MODEL_TURN_OPENING = "        {{- '<|turn>' + role + '\\n' }}\n"
# With thinking off the server opens an episode's first request with an empty thought block, and renders the calls
# already made without it. A row that holds one call is that first request; a longer row is a later one.
FIRST_REQUEST_THOUGHT_BLOCK = (
    "        {%- if role == 'model' and (messages | selectattr('role', 'equalto', 'assistant') | list | length) == 1 -%}"
    "{{- '<|channel>thought\\n<channel|>' -}}{%- endif -%}\n"
)


def render_as_thinking_off_rollout(template: str) -> str:
    """`template` with thinking off for every row and the first request's empty thought block. Raises when the
    template lacks either line this rewrites, as after an upstream change to the file."""
    for anchor in (THINKING_SWITCH, MODEL_TURN_OPENING):
        if template.count(anchor) != 1:
            raise ValueError(
                f"the rollout template holds {template.count(anchor)} copies of {anchor!r}, expected one: "
                "update ranplan/sft_template.py to the template's new text"
            )
    return template.replace(THINKING_SWITCH, THINKING_OFF).replace(
        MODEL_TURN_OPENING, MODEL_TURN_OPENING + FIRST_REQUEST_THOUGHT_BLOCK
    )
