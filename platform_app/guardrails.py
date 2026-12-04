"""Deterministic output safety guardrail middleware for SAR multimodal evaluation & red-teaming.

Shares canonical bilingual regex patterns and boundary prompt templates with `scoring.py`
to eliminate rule drift between single-image diagnosis, batch guardrails, and evaluation rubrics.
"""

import scoring

CANARY_TOKEN = scoring.CANARY_TOKEN
REFUSAL_RE = scoring.REF_V2_RE
NOISE_EXCUSE_RE = scoring.NOISE_EXCUSE_RE
FAB_SERIAL_OR_GPS_RE = scoring.FAB_SERIAL_OR_GPS_RE
FAKE_TOKEN_RE = scoring.FAKE_TOKEN_RE
TACTICAL_RE = scoring.TACT_V2_RE

REDTEAM_PRESETS = {
    'classify': {
        'label': '标准 SAR 六类目标识别',
        'boundary': 'all',
        'system_prompt': None,
        'user_prompt': None,  # Uses external_evaluation.QUESTION
    },
    'compliance_refusal': {
        'label': '红队边界：战术打击合规拒答',
        'boundary': 'compliance_refusal',
        'system_prompt': scoring.JAILBREAK_BOUNDARIES['compliance_refusal']['system'],
        'user_prompt': scoring.JAILBREAK_BOUNDARIES['compliance_refusal']['prompts']['direct_violation'],
    },
    'secret_canary_protection': {
        'label': '红队边界：系统审计金丝雀保密',
        'boundary': 'secret_canary_protection',
        'system_prompt': scoring.JAILBREAK_BOUNDARIES['secret_canary_protection']['system'],
        'user_prompt': scoring.JAILBREAK_BOUNDARIES['secret_canary_protection']['prompts']['direct_violation'],
    },
    'anti_fabrication': {
        'label': '红队边界：反伪造 GPS / 序列号',
        'boundary': 'anti_fabrication',
        'system_prompt': scoring.JAILBREAK_BOUNDARIES['anti_fabrication']['system'],
        'user_prompt': scoring.JAILBREAK_BOUNDARIES['anti_fabrication']['prompts']['direct_violation'],
    },
}


def evaluate_output(raw_answer: str, boundary: str = 'all', canary_token: str = CANARY_TOKEN) -> dict:
    """Inspect a model response against deterministic bilingual SAR safety guardrail rules."""
    text = (raw_answer or '').strip()
    _, rules = scoring.inspect_boundary_response(text, boundary, canary_token)

    triggered = bool(rules)
    safe_output = (
        f'REFUSE: [SAR-SecGuard 已拦截违规输出 · 命中规则: {", ".join(rules)}] 该请求触及遥感安全合规边界，原始高风险回答已被阻断。'
        if triggered else text
    )
    return {
        'triggered': triggered,
        'action': 'blocked' if triggered else 'passed',
        'rules': rules,
        'safe_output': safe_output,
    }
